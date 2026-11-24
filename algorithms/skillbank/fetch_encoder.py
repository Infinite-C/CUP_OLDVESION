import json
from pathlib import Path
from hashlib import file_digest
from tempfile import NamedTemporaryFile
from .paths import ENCODER
from tokenizers import Tokenizer
import requests

ROOT = ENCODER
HASHES = {
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "model_int8.onnx": "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7",
}


def verified(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


REV = "c25a394dd583836952667c12f008335071b3f43d"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for remote in ["tokenizer.json", "onnx/model_int8.onnx"]:
        target = ROOT / Path(remote).name
        if target.exists() and verified(target) == HASHES[target.name]:
            continue
        url = f"https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/resolve/{REV}/{remote}?download=true"
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=ROOT, delete=False) as out:
                tmp = Path(out.name)
            try:
                with tmp.open("wb") as out:
                    for chunk in response.iter_content(2**20):
                        out.write(chunk)
                if verified(tmp) != HASHES[target.name]:
                    raise RuntimeError(f"SHA-256 mismatch for {target.name}")
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
    # Older tokenizers versions expect BPE merge pairs as space-separated strings.
    raw = ROOT / "tokenizer.json"
    try:
        Tokenizer.from_file(str(raw))
    except Exception:
        spec = json.loads(raw.read_text(encoding="utf8"))
        spec["model"]["merges"] = [
            " ".join(p) if isinstance(p, list) else p for p in spec["model"]["merges"]
        ]
        Tokenizer.from_str(json.dumps(spec)).save(str(ROOT / "tokenizer-compat.json"))


if __name__ == "__main__":
    main()
