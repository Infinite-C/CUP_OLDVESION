"""Remove complete trajectories containing a specified adjacent pair before bank discovery and fitting."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from skillbank_prepare import DEFAULT_DATA, WORK, read_rows
from skillbank_train import fit, tensors
from algorithms.skillbank.bank import (
    ROOT,
    Encoder,
    group,
    partition,
    discover,
    action_key,
    write_json,
)
from algorithms.skillbank.behavior import learn_profiles

PAIRS = {
    "alfworld": ("open", "take"),
    "webshop": ("option", "inspect"),
    "hotpotqa": ("read", "query"),
}


def run(data):
    torch.set_num_threads(3)
    report = {}
    for domain, pair in PAIRS.items():

        def contains(row):
            seq = [action_key(domain, s["action"]) for s in row["steps"]]
            return pair in zip(seq, seq[1:])

        bank, remaining = partition(read_rows(data, domain))
        bank = [r for r in bank if not contains(r)]
        withheld = {group(r) for r in remaining if contains(r)}
        test = [r for r in remaining if contains(r)]
        train = [r for r in remaining if group(r) not in withheld]
        assert not any(contains(r) for r in bank + train)
        cards, _ = discover(domain, bank)
        atoms = [c["seq"][0] for c in cards if len(c["seq"]) == 1]
        target = [atoms.index(k) + 1 for k in pair]
        profiles, _ = learn_profiles(domain, bank, cards)
        # Reuse only deterministic text embeddings. Recompute all corpus-dependent features.
        dest = ROOT / domain
        cache = {
            field: v
            for c, vec in zip(
                json.loads((dest / "cards.json").read_text()),
                np.load(dest / "vectors.npy"),
            )
            for field, v in zip(c["fields"], vec)
        }
        missing = {f for c in cards for f in c["fields"] if f not in cache}
        if missing:
            enc = Encoder()
            for f in sorted(missing):
                cache[f] = enc.encode(f)
        vec = np.stack([[cache[f] for f in c["fields"]] for c in cards])
        with np.load(WORK / (domain + "_queries.npz")) as queries:
            training, _ = tensors(train, domain, cards, vec, queries, profiles)
            testing, _ = tensors(test, domain, cards, vec, queries, profiles)
        model = fit(
            training, range(len(training)), vec[[len(c["seq"]) == 1 for c in cards]], 5
        )
        text, hist, rnd, prior, y = testing.tensors
        idx = torch.where((y[:, :2] == torch.tensor(target)).all(1))[0]
        hits = 0
        with torch.inference_mode():
            for ids in idx.split(128):
                state, c = model.encode(text[ids], hist[ids], rnd[ids])
                last = torch.zeros_like(rnd[ids])
                state, s = model.step(state, c, last, prior[ids])
                s[:, 0] = -torch.inf
                a = s.argmax(1)
                _, s = model.step(state, c, a, prior[ids])
                hits += int(((a == target[0]) & (s.argmax(1) == target[1])).sum())
        report[domain] = dict(
            pair=pair,
            bank_trajectories=len(bank),
            train_trajectories=len(train),
            heldout_trajectories=len(test),
            target_states=len(idx),
            two_step_top1_hits=hits,
        )
        write_json(WORK / "composition_holdout.json", report)
        print(domain, report[domain], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run(p.parse_args().data)
