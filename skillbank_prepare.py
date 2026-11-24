import argparse
import os
from pathlib import Path
import numpy as np
from algorithms.skillbank.bank import (
    DOMAINS,
    ROOT,
    Encoder,
    discover,
    partition,
    write_json,
    group,
    group_hash,
)
import json

DEFAULT_DATA = Path(os.environ.get("SKILLBANK_DATA", Path(__file__).resolve().parent / "data"))
WORK = Path(os.environ.get("SKILLBANK_RUNS", Path(__file__).resolve().parent / "skillbank_runs"))


def read_rows(data, d):
    return [
        json.loads(line)
        for line in (data / d / "trajectories.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]


def save_profiles(d, bank, cards):
    from algorithms.skillbank.behavior import learn_profiles

    profiles, counts = learn_profiles(d, bank, cards)
    np.save(ROOT / d / "behavior.npy", profiles)
    write_json(WORK / (d + "_evidence.json"), counts)


def prepare(data):
    enc = Encoder()
    WORK.mkdir(exist_ok=True, parents=True)
    for d in DOMAINS:
        bank, train = partition(read_rows(data, d))
        dest = ROOT / d
        dest.mkdir(exist_ok=True, parents=True)
        cards, audit = discover(d, bank)
        save_profiles(d, bank, cards)
        write_json(dest / "cards.json", cards)
        write_json(WORK / (d + "_governance.json"), audit)
        write_json(
            WORK / (d + "_split.json"),
            dict(
                bank=[r["task_id"] for r in bank],
                training=[r["task_id"] for r in train],
            ),
        )
        vec = np.stack([[enc.encode(f) for f in c["fields"]] for c in cards])
        np.save(dest / "vectors.npy", vec)
        queries = {}
        for r in train:
            key = group_hash(group(r))
            queries[key] = enc.encode(r["goal"])
        np.savez(WORK / (d + "_queries.npz"), **queries)
        print(d, len(bank), len(train), len(cards), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prepare(p.parse_args().data)
