"""Replay the official method interface and a live HotpotQA document search."""

import argparse
import json
from pathlib import Path
import torch
from algorithms import create_algorithm
from algorithms.base import PlanningInput
from algorithms.protocol import guidance_to_json, guidance_from_json, state_from_json
from algorithms.skillbank.bank import DOMAINS, write_json
from skillbank_prepare import DEFAULT_DATA, WORK, read_rows
from environments.hotpotqa import Adapter


def run(data):
    torch.set_num_threads(3)
    results = []
    for d in DOMAINS:
        corpus = read_rows(data, d)
        algo = create_algorithm(
            Path(__file__).parent / "algorithms/methods/skillbank.py", domain=d
        )
        algo.prepare(corpus)
        task = json.loads(
            (data / d / "tasks.jsonl").read_text(encoding="utf8").splitlines()[0]
        )

        def show(state, label):
            answer = guidance_from_json(guidance_to_json(algo.get_guidance(state)))
            record = dict(
                domain=d, case=label, goal=state.goal, **algo.last, guidance=answer.text
            )
            assert set(answer.retrieved_ids) <= algo.valid_ids
            results.append(record)
            print(d, label, record["route"], record.get("skills", ()), flush=True)

        if d == "hotpotqa":
            env = Adapter(data / d, task["task_id"])
            try:
                env.reset()
                initial = env.planning_input()
                algo.reset(initial, corpus)
                show(initial, "official development environment, initial")
                env.step("search[" + initial.goal + "]")
                show(
                    env.planning_input(),
                    "official development environment, after actual search",
                )
            finally:
                env.close()
        else:
            # The development goal is real. These observation/affordance fixtures are illustrative.
            obs, actions = (
                ("You see a desk and a drawer.", ("go to desk 1", "go to drawer 1"))
                if d == "alfworld"
                else ("Search for products.", ())
            )
            initial = PlanningInput(task["task_id"], task["goal"], obs, actions, (), d)
            algo.reset(initial, corpus)
            show(initial, "development goal, illustrative initial state")
        if d == "alfworld":
            ordered = PlanningInput(
                "ordered-example",
                "take the bowl then use the desklamp",
                "A bowl and desk lamp are visible.",
                ("take bowl 1 from desk 1", "use desklamp 1"),
                (),
                d,
            )
            algo.reset(ordered, corpus)
            show(ordered, "explicit ordered goal, naturally absent macro")
            assert algo.last["route"] == "composition" and algo.last["skills"] == (
                "take",
                "use",
            )
            unknown = PlanningInput(
                "diagnostic",
                "scan the barcode",
                "The barcode reader is ready.",
                ("scan barcode 1", "go to desk 1"),
                (),
                d,
            )
            algo.reset(unknown, corpus)
            show(unknown, "synthetic missing primitive")
            assert algo.last["route"] == "fallback" and algo.temporary.shape == (1024,)
        if d == "hotpotqa":
            # Controlled missing-macro experiment: temporarily hide the exact multi-step card only.
            # Keep primitive cards, model, weights, ranking and current state fixed.
            algo.reset(initial, corpus)
            algo.get_guidance(initial)
            seq = tuple(algo.last.get("skills", ()))
            if len(seq) > 1:
                card = algo.index.pop(seq, None)
                try:
                    show(
                        initial,
                        "diagnostic: exact macro unavailable during plan lookup",
                    )
                    assert (
                        algo.last["route"] == "composition"
                        and tuple(algo.last["skills"]) == seq
                    )
                finally:
                    if card is not None:
                        algo.index[seq] = card
    WORK.mkdir(exist_ok=True, parents=True)
    write_json(WORK / "demo.json", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument(
        "--state", type=Path, help="JSON state in the official PlanningInput format"
    )
    args = p.parse_args()
    if args.state:
        state = state_from_json(json.loads(args.state.read_text(encoding="utf-8-sig")))
        if state.domain not in DOMAINS:
            p.error("unknown domain")
        torch.set_num_threads(3)
        algo = create_algorithm(
            Path(__file__).parent / "algorithms/methods/skillbank.py",
            domain=state.domain,
        )
        corpus = read_rows(args.data, state.domain)
        algo.prepare(corpus)
        algo.reset(state, corpus)
        advice = algo.get_guidance(state)
        print(json.dumps({**algo.last, **guidance_to_json(advice)}, indent=2))
    else:
        run(args.data)
