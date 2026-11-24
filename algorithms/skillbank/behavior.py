"""Estimate skill applicability and effects from real before/after observations."""

from collections import Counter
import numpy as np
from .bank import action_key
from .planner import lexical


def learn_profiles(domain, rows, cards):
    index = {tuple(c["seq"]): i for i, c in enumerate(cards)}
    sums = np.zeros((len(cards), 2, 128), np.float32)
    counts = Counter()
    failures = Counter()
    for r in rows:
        steps = r["steps"]
        seq = [action_key(domain, s["action"]) for s in steps]
        observations = [lexical(r["initial_observation"])] + [
            lexical(s["observation"]) for s in steps
        ]
        for i in range(len(seq)):
            for n in (1, 2, 3):
                if i + n > len(seq):
                    break
                j = index.get(tuple(seq[i : i + n]))
                if j is None:
                    continue
                if any(
                    s["observation"].strip().lower()
                    in ("[]", "nothing happens.", "invalid action.")
                    for s in steps[i : i + n]
                ):
                    failures[j] += 1
                    continue
                sums[j, 0] += observations[i]
                sums[j, 1] += observations[i + n] - observations[i]
                counts[j] += 1
    norms = np.linalg.norm(sums, axis=2, keepdims=True)
    return sums / np.maximum(norms, 1e-8), [
        dict(seq=c["seq"], supported_spans=counts[i], failed_spans=failures[i])
        for i, c in enumerate(cards)
    ]


def state_prior(cards, profiles, base, goal, obs):
    score = profiles[:, 0] @ lexical(obs) + profiles[:, 1] @ lexical(goal)
    atoms = [c["seq"][0] for c in cards if len(c["seq"]) == 1]
    return base + 0.35 * np.array(
        [max(score[j] for j, c in enumerate(cards) if c["seq"][0] == k) for k in atoms],
        np.float32,
    )
