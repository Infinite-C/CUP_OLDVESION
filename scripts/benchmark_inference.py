"""Benchmark streaming inference latency and throughput through Ollama's API.

Run the same frozen model, prompt, generation settings, and GPU workload against
each backend. This measures serving performance; it does not change model weights
or directly profile individual CUDA kernels.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def endpoint_arg(value):
    label, separator, url = value.partition("=")
    if not separator or not label or not url.startswith(("http://", "https://")):
        raise argparse.ArgumentTypeError("Use LABEL=http://host:port")
    return label, url.rstrip("/")


def setting_arg(value):
    name, separator, setting = value.partition("=")
    if not separator or not name or not setting:
        raise argparse.ArgumentTypeError("Use NAME=VALUE")
    return name, setting


def gpu_hardware():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def read_gpu():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in result.stdout.splitlines():
        try:
            utilization, used, total = (
                float(value.strip()) for value in line.split(",")
            )
        except ValueError:
            continue
        rows.append(
            {
                "utilization_percent": utilization,
                "memory_used_mib": used,
                "memory_total_mib": total,
            }
        )
    return rows


class GpuSampler:
    def __init__(self, interval):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.interval > 0:
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=self.interval + 2)

    def _sample(self):
        while not self.stop_event.is_set():
            sample = read_gpu()
            if sample:
                self.samples.append(sample)
            self.stop_event.wait(self.interval)

    def summary(self):
        flat = [gpu for sample in self.samples for gpu in sample]
        if not flat:
            return None
        return {
            "samples": len(self.samples),
            "mean_utilization_percent": statistics.mean(
                gpu["utilization_percent"] for gpu in flat
            ),
            "peak_memory_used_mib": max(gpu["memory_used_mib"] for gpu in flat),
            "memory_total_mib": max(gpu["memory_total_mib"] for gpu in flat),
        }


def generate(url, model, prompt, num_predict, timeout, seed):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "temperature": 0,
            "seed": seed,
            "num_predict": num_predict,
        },
    }
    request = Request(
        url + "/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_chunk = None
    final = None
    try:
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                if first_chunk is None and event.get("response"):
                    first_chunk = time.perf_counter()
                if event.get("done"):
                    final = event
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {details[:1000]}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection failed: {exc.reason}") from exc
    elapsed = time.perf_counter() - started
    if final is None:
        raise RuntimeError("The inference endpoint closed without a final event")

    def seconds(key):
        value = final.get(key)
        return value / 1_000_000_000 if isinstance(value, (int, float)) else None

    prompt_count = final.get("prompt_eval_count")
    cached_prompt_count = final.get("prompt_eval_cached_count", 0) or 0
    uncached_prompt_count = (
        max(0, prompt_count - cached_prompt_count) if prompt_count is not None else None
    )
    output_count = final.get("eval_count")
    prompt_seconds = seconds("prompt_eval_duration")
    decode_seconds = seconds("eval_duration")
    return {
        "wall_seconds": elapsed,
        "time_to_first_chunk_seconds": (
            first_chunk - started if first_chunk is not None else elapsed
        ),
        "prompt_tokens": prompt_count,
        "prompt_cached_tokens": cached_prompt_count,
        "prompt_uncached_tokens": uncached_prompt_count,
        "output_tokens": output_count,
        "prompt_eval_seconds": prompt_seconds,
        "decode_seconds": decode_seconds,
        "total_server_seconds": seconds("total_duration"),
        "prefill_tokens_per_second": (
            uncached_prompt_count / prompt_seconds
            if uncached_prompt_count and prompt_seconds and prompt_seconds > 0
            else None
        ),
        "decode_tokens_per_second": (
            output_count / decode_seconds
            if output_count and decode_seconds and decode_seconds > 0
            else None
        ),
        "load_seconds": seconds("load_duration"),
        "stop_reason": final.get("done_reason"),
    }


def median_metric(rows, key):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return statistics.median(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        action="append",
        type=endpoint_arg,
        required=True,
        metavar="LABEL=URL",
        help="Ollama server; repeat to compare backends sequentially.",
    )
    parser.add_argument("--model", required=True, help="Same frozen model tag on each backend.")
    parser.add_argument("--profile", default="unspecified", help="Name the serving/runtime profile.")
    parser.add_argument("--context-length", type=int, help="Record the server context length used.")
    parser.add_argument(
        "--runtime-setting",
        action="append",
        type=setting_arg,
        default=[],
        metavar="NAME=VALUE",
        help="Record each backend environment setting used for this run.",
    )
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpu-sample-interval", type=float, default=0)
    parser.add_argument("--output", type=Path, default=Path("inference-benchmark.json"))
    args = parser.parse_args()
    if (
        args.runs < 1
        or args.warmup < 0
        or args.num_predict < 1
        or args.timeout <= 0
        or (args.context_length is not None and args.context_length < 1)
    ):
        parser.error("runs/num-predict must be positive; warmup must be nonnegative")
    if args.gpu_sample_interval < 0 or not math.isfinite(args.gpu_sample_interval):
        parser.error("gpu-sample-interval must be a finite nonnegative number")
    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    else:
        prompt = args.prompt
    if not prompt.strip():
        parser.error("The fixed prompt cannot be empty")

    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "profile": args.profile,
        "context_length": args.context_length,
        "runtime_settings": dict(args.runtime_setting),
        "gpu_hardware": gpu_hardware(),
        "prompt_characters": len(prompt),
        "generation": {
            "temperature": 0,
            "seed": args.seed,
            "num_predict": args.num_predict,
        },
        "protocol": "Ollama /api/generate streaming",
        "backends": [],
    }
    for label, base_url in args.endpoint:
        print(f"[{label}] warmup {args.warmup} run(s)", flush=True)
        for _ in range(args.warmup):
            generate(
                base_url, args.model, prompt, min(args.num_predict, 8), args.timeout, args.seed
            )
        runs = []
        with GpuSampler(args.gpu_sample_interval) as sampler:
            for index in range(args.runs):
                row = generate(
                    base_url, args.model, prompt, args.num_predict, args.timeout, args.seed
                )
                runs.append(row)
                print(
                    f"[{label}] {index + 1}/{args.runs}: "
                    f"{row['wall_seconds']:.3f}s wall, "
                    f"{row['decode_tokens_per_second'] or 0:.2f} decode tok/s, "
                    f"{row['time_to_first_chunk_seconds']:.3f}s first chunk",
                    flush=True,
                )
        results["backends"].append(
            {
                "label": label,
                "base_url": base_url,
                "runs": runs,
                "median": {
                    key: median_metric(runs, key)
                    for key in (
                        "wall_seconds",
                        "time_to_first_chunk_seconds",
                        "prompt_tokens",
                        "prompt_cached_tokens",
                        "prompt_uncached_tokens",
                        "output_tokens",
                        "prompt_eval_seconds",
                        "decode_seconds",
                        "total_server_seconds",
                        "prefill_tokens_per_second",
                        "decode_tokens_per_second",
                        "load_seconds",
                    )
                },
                "gpu_samples": sampler.summary(),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved benchmark: {args.output.resolve()}")


if __name__ == "__main__":
    main()
