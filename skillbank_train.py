import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, Subset
from algorithms.skillbank.bank import (
    ROOT,
    DOMAINS,
    action_key,
    group,
    group_hash,
    partition,
    write_json,
)
from algorithms.skillbank.planner import Planner, HORIZON, features, recall
from algorithms.skillbank.behavior import state_prior
from skillbank_prepare import DEFAULT_DATA, WORK, read_rows


def tensors(rows, domain, cards, vec, queries, profiles=None):
    atoms = [c["seq"][0] for c in cards if len(c["seq"]) == 1]
    if profiles is None:
        profiles = np.load(ROOT / domain / "behavior.npy")
    groups = []
    examples = []
    for row in rows:
        g = group_hash(group(row))
        prior = recall(cards, vec, queries[g])
        history = []
        obs = row["initial_observation"]
        seq = [action_key(domain, s["action"]) for s in row["steps"]]
        for i, step in enumerate(row["steps"]):
            future = seq[i : i + HORIZON]
            label = [atoms.index(k) + 1 if k in atoms else -100 for k in future]
            if len(label) < HORIZON:
                label.append(0)
            label.extend([-100] * (HORIZON - len(label)))
            examples.append(
                (
                    *features(
                        row["goal"],
                        obs,
                        history,
                        domain,
                        atoms,
                        state_prior(cards, profiles, prior, row["goal"], obs),
                    ),
                    np.array(label, dtype=np.int64),
                )
            )
            groups.append(g)
            history.append(step)
            obs = step["observation"]
    return TensorDataset(
        *(torch.as_tensor(np.stack(v)) for v in zip(*examples))
    ), np.array(groups)


def fit(dataset, ids, fields, epochs):
    torch.manual_seed(2027)
    model = Planner(fields)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018)
    for _ in range(epochs):
        for *x, y in DataLoader(Subset(dataset, ids), batch_size=96, shuffle=True):
            logits = model(*x, y)
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), ignore_index=-100
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


@torch.no_grad()
def metrics(model, data, ids, known_plans):
    novel_total = novel_hit = 0
    hit = plan = total = 0
    confidence = []
    for text, hist, rnd, prior, y in DataLoader(Subset(data, ids), batch_size=128):
        state, cards = model.encode(text, hist, rnd)
        last = torch.zeros_like(rnd)
        pred = []
        for t in range(HORIZON):
            state, s = model.step(state, cards, last, prior)
            if t == 0:
                s[:, 0] = -torch.inf
                confidence.extend(s.softmax(1).amax(1).tolist())
            last = s.argmax(1)
            pred.append(last)
        p = torch.stack(pred, 1)
        hit += (p[:, 0] == y[:, 0]).sum().item()
        plan += ((p == y) | (y == -100)).all(1).sum().item()
        for target, predicted in zip(y.tolist(), p.tolist()):
            seq = tuple(k for k in target if k > 0)
            if len(seq) >= 2 and seq not in known_plans:
                novel_total += 1
                novel_hit += int(
                    all(a == -100 or a == b for a, b in zip(target, predicted))
                )
        total += len(y)
    return dict(
        states=total,
        primitive_top1=hit / total,
        plan_exact=plan / total,
        unseen_plan_states=novel_total,
        unseen_plan_exact_hits=novel_hit,
    ), confidence


def train(data, epochs):
    torch.set_num_threads(3)
    report = {}
    for d in DOMAINS:
        dest = ROOT / d
        cards = json.loads((dest / "cards.json").read_text())
        vec = np.load(dest / "vectors.npy")
        fields = vec[[len(c["seq"]) == 1 for c in cards]]
        rows = partition(read_rows(data, d))[1]
        with np.load(WORK / (d + "_queries.npz")) as queries:
            dataset, groups = tensors(rows, d, cards, vec, queries)
        folds = np.array_split(sorted(set(groups)), 3)
        scores, conf = [], []
        for idx, fold in enumerate(folds):
            test = np.isin(groups, fold)
            model = fit(dataset, np.where(~test)[0], fields, epochs)
            atoms = [c["seq"][0] for c in cards if len(c["seq"]) == 1]
            known_plans = {tuple(atoms.index(k) + 1 for k in c["seq"]) for c in cards}
            for ys in dataset.tensors[-1][np.where(~test)[0]].tolist():
                known_plans.add(tuple(k for k in ys if k > 0))
            score, values = metrics(model, dataset, np.where(test)[0], known_plans)
            scores.append(score)
            conf.extend(values)
        model = fit(dataset, range(len(dataset)), fields, epochs)
        torch.save(model.state_dict(), dest / "planner.pt")
        # A low-confidence routing threshold calibrated only on out-of-fold known states.
        write_json(
            dest / "calibration.json",
            dict(min_confidence=float(np.quantile(conf, 0.025))),
        )
        report[d] = dict(
            trajectories=len(rows),
            folds=scores,
            grouping="normalized goal",
            epochs=epochs,
        )
        write_json(WORK / "cross_validation.json", report)
        print(d, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    train(args.data, args.epochs)
