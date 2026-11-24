"""Exercise the competition method using synthetic states and source IDs stored on frozen cards."""

import json
from pathlib import Path
import torch
from algorithms import create_algorithm
from algorithms.protocol import state_from_json, guidance_to_json
from algorithms.skillbank.paths import ROOT


def main():
    root = Path(__file__).resolve().parent
    model = create_algorithm(
        root / "algorithms/methods/skillbank.py", domain="alfworld"
    )
    cards = json.loads((ROOT / "alfworld/cards.json").read_text(encoding="utf8"))
    corpus = [{"task_id": k} for k in sorted({c["source"] for c in cards})]
    torch.set_num_threads(3)
    model.prepare(corpus)
    for sample in json.loads(
        (root / "examples/states.json").read_text(encoding="utf8")
    ):
        state = state_from_json(sample["state"])
        model.reset(state, corpus)
        guidance = model.get_guidance(state)
        if model.last["route"] != sample["expected"]:
            raise RuntimeError(f"Unexpected route for {state.task_id}: {model.last}")
        print(
            json.dumps({**model.last, **guidance_to_json(guidance)}, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
