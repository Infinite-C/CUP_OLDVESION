"""Offline skill discovery. The parser supplies action semantics; traces supply membership and support."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re
import numpy as np

from .paths import ROOT, ENCODER
DOMAINS = ("alfworld", "webshop", "hotpotqa")
# Fields: precondition, parameterized procedure, observable effect.
SCHEMA = {
    "go": (
        "a destination is available",
        "go to the relevant receptacle to locate the target",
        "room contents at this location are visible",
    ),
    "open": (
        "a closed container is reachable",
        "open the relevant container",
        "container contents become visible",
    ),
    "take": (
        "target currently visible at source",
        "take the requested object from its current receptacle",
        "target is held",
    ),
    "move": (
        "target held and destination reachable",
        "place the held target in the specified destination",
        "target placed",
    ),
    "heat": (
        "target held and microwave reachable",
        "heat the target with the microwave",
        "target heated",
    ),
    "cool": (
        "target held and fridge reachable",
        "cool the target with the fridge",
        "target cooled",
    ),
    "clean": (
        "target held and sink reachable",
        "clean the target with the sink",
        "target clean",
    ),
    "use": ("lamp reachable", "switch on the relevant lamp for inspection", "light on"),
    "query": (
        "question or intermediate entity available",
        "search documents for specific entity names and bridge terms",
        "candidate evidence snippets and document IDs available",
    ),
    "read": (
        "a document ID was returned",
        "read a relevant document using its returned ID",
        "document evidence available",
    ),
    "answer": (
        "evidence supports the answer",
        "submit a concise answer grounded in retrieved evidence",
        "episode ends",
    ),
    "search": (
        "product search page visible",
        "search catalog using requested product attributes",
        "matching products listed",
    ),
    "product": (
        "a listed product ID is visible",
        "open a matching product detail page",
        "specifications and options visible",
    ),
    "option": (
        "requested option visible on product page",
        "select the variant matching the instruction",
        "variant selected",
    ),
    "inspect": (
        "detail tab available",
        "inspect product details for requested attributes",
        "additional product information visible",
    ),
    "back": (
        "navigation control visible",
        "return to results or previous page to compare candidates",
        "previous page visible",
    ),
    "restart": (
        "back to search available",
        "return to the search page",
        "search enabled",
    ),
    "next": (
        "more results available",
        "open next page of results",
        "more products visible",
    ),
    "buy": (
        "all required attributes verified",
        "purchase the selected matching variant",
        "episode ends",
    ),
}


def action_key(domain, action):
    a = action.strip().lower()
    verb = re.split(r"[\s\[]", a)[0]
    if domain == "hotpotqa":
        return {"search": "query", "finish": "answer", "read": "read"}.get(
            verb, "?" + verb
        )
    if domain == "alfworld":
        return (
            verb
            if verb in ("go", "open", "take", "move", "clean", "cool", "heat", "use")
            else "?" + verb
        )
    if verb == "search":
        return "search"
    if verb != "click":
        return "?" + verb
    label = a[6:-1].strip()
    if re.fullmatch(r"[a-z0-9]{10}", label) and any(c.isdigit() for c in label):
        return "product"
    return {
        "buy now": "buy",
        "back to search": "restart",
        "< prev": "back",
        "next >": "next",
        "description": "inspect",
        "features": "inspect",
        "reviews": "inspect",
        "attributes": "inspect",
    }.get(label, "option")


def group(row):
    return " ".join(re.findall(r"\w+", row["goal"].casefold()))


def group_hash(key):
    return hashlib.sha256(("skillbank-v1/" + key).encode()).hexdigest()


def partition(rows):
    groups = sorted({group(r) for r in rows}, key=group_hash)
    # Cut only between complete groups nearest 70% of all trajectories.
    from collections import Counter

    counts = Counter(group(r) for r in rows)
    cut = (
        int(np.argmin(np.abs(np.cumsum([counts[g] for g in groups]) - 0.7 * len(rows))))
        + 1
    )
    bank_groups = set(groups[:cut])
    return [r for r in rows if group(r) in bank_groups], [
        r for r in rows if group(r) not in bank_groups
    ]


def schema_for(key):
    if key in SCHEMA:
        return SCHEMA[key]
    verb = key.lstrip("?")
    return (
        f"a {verb} tool and its required arguments are available",
        f"use {verb} with arguments grounded in the current task",
        f"the environment returns a result for {verb}",
    )


def discover(domain, rows):
    occurrences = defaultdict(set)
    for r in rows:
        seq = [action_key(domain, s["action"]) for s in r["steps"]]
        for n in (1, 2, 3):
            for i in range(len(seq) - n + 1):
                occurrences[tuple(seq[i : i + n])].add(r["task_id"])
    cards, audit = [], []
    for seq, ids in sorted(occurrences.items(), key=lambda x: (len(x[0]), x[0])):
        # Remove a shorter macro only when a longer realization has exactly the same coverage.
        status = "keep"
        if any(k not in SCHEMA and len(occurrences[(k,)]) < 2 for k in seq):
            status = "reject_unconfirmed_tool"
        elif len(seq) > 1 and len(ids) < 4:
            status = "reject_low_support"
        elif len(seq) == 2 and any(
            len(other) == 3 and seq in (other[:2], other[1:]) and v == ids
            for other, v in occurrences.items()
        ):
            status = "deprecate_redundant"
        audit.append(dict(seq=seq, status=status, support=len(ids)))
        if status == "keep":
            cards.append(
                dict(
                    seq=seq,
                    support=len(ids),
                    source=min(ids),
                    fields=[
                        schema_for(seq[0])[0],
                        " then ".join(schema_for(k)[1] for k in seq),
                        schema_for(seq[-1])[2],
                    ],
                )
            )
    return cards, audit


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = ENCODER / "tokenizer-compat.json"
        self.tokens = Tokenizer.from_file(
            str(path if path.exists() else ENCODER / "tokenizer.json")
        )
        self.encode = lru_cache(maxsize=4096)(self._encode)
        self.tokens.enable_truncation(max_length=95)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(ENCODER / "model_int8.onnx"),
            opt,
            providers=["CPUExecutionProvider"],
        )
        self.empty = {
            i.name: np.empty((1, 8, 0, 128), np.float32)
            for i in self.session.get_inputs()
            if i.name.startswith("past_key_values.")
        }

    def _encode(self, text):
        ids = np.array(
            [self.tokens.encode(text, add_special_tokens=True).ids], dtype=np.int64
        )
        if ids.size == 0:
            return np.zeros(1024, np.float32)
        feeds = dict(
            self.empty,
            input_ids=ids,
            attention_mask=np.ones_like(ids),
            position_ids=np.arange(ids.size, dtype=np.int64)[None],
        )
        v = self.session.run(["last_hidden_state"], feeds)[0][0, -1].copy()
        return v / max(np.linalg.norm(v), 1e-8)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
