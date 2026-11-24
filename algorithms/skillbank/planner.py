from functools import lru_cache
import re
import zlib
import numpy as np
import torch
from torch import nn
from .bank import action_key

HISTORY = 6
HORIZON = 3


@lru_cache(maxsize=32768)
def lexical(text):
    v = np.zeros(128, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower())[:256]:
        h = zlib.crc32(word.encode())
        v[h % 128] += 1 if h & 256 else -1
    return v / max(1, np.linalg.norm(v))


def recall(cards, vectors, query):
    # Each field votes independently; macros can retrieve an otherwise missed primitive.
    sims = (vectors @ query) @ np.array([0.25, 0.50, 0.25], dtype=np.float32)
    order = np.argsort(-sims)
    atoms = [c["seq"][0] for c in cards if len(c["seq"]) == 1]
    prior = np.array(
        [max(float(sims[j]) for j in order if cards[j]["seq"][0] == k) for k in atoms],
        np.float32,
    )
    return prior


def features(goal, obs, hist, domain, atoms, prior):
    aidx = {k: i + 1 for i, k in enumerate(atoms)}
    # Padding uses 0, the end-of-plan class. Invalid actions supply observation feedback only.
    prev = [
        aidx.get(action_key(domain, h["action"]), 0) if h.get("valid", True) else 0
        for h in hist[-HISTORY:]
    ]
    return (
        np.stack([lexical(goal), lexical(obs)]),
        np.array(([0] * HISTORY + prev)[-HISTORY:]),
        np.int64(min(len(hist), 63)),
        prior,
    )


class Planner(nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.register_buffer("fields", torch.as_tensor(fields.copy()))
        width = 48
        self.project = nn.Linear(1024, width)
        self.words = nn.Linear(128, width)
        self.round = nn.Embedding(64, width)
        self.role = nn.Embedding(3, width)
        self.pos = nn.Parameter(torch.randn(3 + 3 * HISTORY, width) * 0.03)
        layer = nn.TransformerEncoderLayer(width, 4, 96, 0.08, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.cell = nn.GRUCell(width, width)
        self.stop = nn.Linear(width, 1)
        self.start = nn.Parameter(torch.zeros(width))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.query = nn.Linear(width, width)

    def encode(self, text, hist, rnd):
        cards = self.project(self.fields)
        pad = torch.cat([torch.zeros_like(cards[:1]), cards])
        batch = text.shape[0]
        # AGENT goal/observation, ROUND, and three separate SKILL field tokens per previous action.
        seq = torch.cat(
            [
                self.words(text) + self.role.weight[0],
                (self.round(rnd) + self.role.weight[1])[:, None],
                (pad[hist] + self.role.weight[2]).reshape(batch, 3 * HISTORY, -1),
            ],
            1,
        )
        mask = torch.cat(
            [
                torch.zeros(batch, 3, dtype=torch.bool, device=text.device),
                hist.eq(0).repeat_interleave(3, 1),
            ],
            1,
        )
        state = self.transformer(seq + self.pos, src_key_padding_mask=mask)[:, 2]
        return state, cards

    def step(self, state, cards, last, prior):
        table = torch.cat([self.start[None], cards.mean(1)])
        state = self.cell(table[last], state)
        field_scores = torch.einsum("bd,kfd->bkf", self.query(state), cards) / np.sqrt(
            state.shape[-1]
        )
        scores = field_scores.amax(2) + prior * self.prior_scale
        return state, torch.cat([self.stop(state), scores], 1)

    def forward(self, text, hist, rnd, prior, labels):
        state, cards = self.encode(text, hist, rnd)
        last = torch.zeros_like(rnd)
        logits = []
        for t in range(HORIZON):
            state, s = self.step(state, cards, last, prior)
            logits.append(s)
            last = labels[:, t].clamp_min(0)
        return torch.stack(logits, 1)


def beam(model, x, allowed, transition, beam_size=5, required=()):
    text, hist, rnd, prior = (torch.as_tensor(v)[None] for v in x)
    state, cards = model.encode(text, hist, rnd)
    beams = [(0.0, [], state, False)]
    for t in range(HORIZON):
        choices = []
        for score, seq, h, done in beams:
            if done:
                choices.append((score, seq, h, True))
                continue
            h, logits = model.step(
                h, cards, torch.tensor([seq[-1] if seq else 0]), prior
            )
            logp = logits[0].log_softmax(0).tolist()
            for i, p in enumerate(logp):
                if required and i != (required[t] if t < len(required) else 0):
                    continue
                if t == 0 and i not in allowed:
                    continue
                if i and not transition(seq, i):
                    continue
                choices.append((score + p, seq + ([i] if i else []), h, i == 0))
        if not choices:
            break
        beams = sorted(
            choices,
            key=lambda b: b[0] / max(1, len(b[1]) + int(b[3])) ** 0.7,
            reverse=True,
        )[:beam_size]
    return beams[0][1]
