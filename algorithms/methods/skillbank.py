"""Official competition entry point for the frozen SkillBank."""

import json
import re
import numpy as np
import torch
from algorithms.skillbank.behavior import state_prior
from algorithms.skillbank.subgoals import ordered_requirements
from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.skillbank.bank import ROOT, schema_for, Encoder, action_key
from algorithms.skillbank.planner import Planner, features, recall, beam


def inputs_for(domain, state, atoms):
    actions = state.available_actions
    visible = {action_key(domain, a) for a in actions}
    keys = set(visible)
    if domain == "hotpotqa":
        keys.add("query")
        if any(
            h.get("valid", True)
            and action_key(domain, h["action"]) in ("query", "read")
            and h.get("observation", "").strip() not in ("", "[]")
            for h in state.history
        ):
            keys.add("answer")
    if domain == "webshop":
        search_available = (
            state.history[-1].get("search_available") if state.history else None
        )
        if search_available or (search_available is None and not actions):
            keys.add("search")
    # ALFWorld exposes exact admissible commands. WebShop clicks and QA reads must bind to visible labels.
    return {i + 1 for i, k in enumerate(atoms) if k in keys}


def plausible(domain, history, seq):
    if any(k in ("answer", "buy") for k in seq[:-1]):
        return False
    if domain == "alfworld":
        held = False
        for k in history + seq[:-1]:
            if k == "take":
                held = True
            if k == "move":
                held = False
        if seq[-1] in ("move", "clean", "heat", "cool") and not held:
            return False
    if domain == "webshop" and len(seq) >= 2:
        if seq[-2] == "search" and seq[-1] in ("buy", "option"):
            return False
        if seq[-2] == "restart" and seq[-1] != "search":
            return False
    return True


class SkillBank(PlanningAlgorithm):
    def __init__(self, config):
        self.domain = config["domain"]

    def prepare(self, corpus):
        dest = ROOT / self.domain
        self.cards = json.loads((dest / "cards.json").read_text(encoding="utf8"))
        self.index = {tuple(c["seq"]): c for c in self.cards}
        self.atoms = [c["seq"][0] for c in self.cards if len(c["seq"]) == 1]
        self.profiles = np.load(dest / "behavior.npy")
        self.vec = np.load(dest / "vectors.npy")
        self.encoder = Encoder()
        self.model = Planner(self.vec[[len(c["seq"]) == 1 for c in self.cards]])
        self.model.load_state_dict(
            torch.load(dest / "planner.pt", weights_only=True, map_location="cpu")
        )
        self.model.eval().requires_grad_(False)
        self.floor = json.loads((dest / "calibration.json").read_text())[
            "min_confidence"
        ]
        self.valid_ids = {r["task_id"] for r in corpus}

    def reset(self, initial, corpus):
        self.prior = recall(self.cards, self.vec, self.encoder.encode(initial.goal))
        self.temporary = None
        self.last = {}

    def fallback(self, state, reason):
        # The temporary encoding is episode-local and has no authoritative action schema.
        self.temporary = self.encoder.encode(
            state.goal
            + " "
            + state.observation[:300]
            + " "
            + " ".join(state.available_actions[:4])
        )
        self.last = dict(
            route="fallback", reason=reason, temporary_dim=self.temporary.size
        )
        return Guidance(
            "No supported procedure was identified for this state. Inspect the current observation and available tools, check their arguments, and use the next observation to reassess."
        )

    @torch.inference_mode()
    def get_guidance(self, state):
        allowed = inputs_for(self.domain, state, self.atoms)
        goal_words = set(re.findall(r"[a-z]+", state.goal.casefold()))
        for command in state.available_actions:
            key = action_key(self.domain, command)
            if key.startswith("?") and key not in self.atoms and key[1:] in goal_words:
                return self.fallback(
                    state,
                    "goal explicitly requests an available but unrepresented operation",
                )
        if not allowed:
            return self.fallback(state, "no grounded primitive")
        hist = [
            action_key(self.domain, h["action"])
            for h in state.history
            if h.get("valid", True)
        ]
        current_prior = state_prior(
            self.cards, self.profiles, self.prior, state.goal, state.observation
        )
        x = features(
            state.goal,
            state.observation,
            state.history,
            self.domain,
            self.atoms,
            current_prior,
        )
        t = [torch.as_tensor(v)[None] for v in x]
        h, c = self.model.encode(*t[:3])
        _, logits = self.model.step(h, c, torch.zeros(1, dtype=torch.long), t[3])
        probs = logits[0, 1:].softmax(0)
        required = ordered_requirements(
            state.goal, self.atoms, state.history, self.domain
        )
        if required and required[0] not in allowed:
            required = []
        if not required and max(probs[i - 1].item() for i in allowed) < self.floor:
            return self.fallback(
                state, "insufficient calibrated support for admissible skills"
            )
        # Semantic shortlist plus the best currently admissible candidate; the decoder can compose unseen combinations.
        ranked = sorted(
            allowed, key=lambda i: float(current_prior[i - 1]), reverse=True
        )[:6]
        allowed = set(ranked) | {max(allowed, key=lambda i: float(probs[i - 1]))}

        def feasible(prefix, i):
            if not prefix:
                return True  # first step already grounded in the live environment
            return plausible(
                self.domain, hist, [self.atoms[a - 1] for a in prefix + [i]]
            )

        if required:
            allowed.add(required[0])
        ids = beam(self.model, x, allowed, feasible, required=required)
        keys = tuple(self.atoms[i - 1] for i in ids)
        if not keys:
            return self.fallback(state, "no feasible plan")
        cards = (
            [self.index[keys]]
            if keys in self.index
            else [self.index[(k,)] for k in keys]
        )
        route = "reuse" if keys in self.index else "composition"
        source = tuple(
            dict.fromkeys(c["source"] for c in cards if c["source"] in self.valid_ids)
        )
        matches = [
            a for a in state.available_actions if action_key(self.domain, a) == keys[0]
        ]
        words = set(re.findall(r"\w+", state.goal.lower()))
        matches.sort(
            key=lambda a: -len(words.intersection(re.findall(r"\w+", a.lower())))
        )
        parts = [
            f"When {schema_for(k)[0]}, {schema_for(k)[1]}. Check that {schema_for(k)[2]}."
            for k in keys
        ]
        advice = (
            "Suggested procedure, conditional on each new observation: "
            + " ".join(parts)
        )
        if matches:
            advice += (
                " Current matching commands (check target and location): "
                + ", ".join(matches[:3])
                + "."
            )
        self.last = dict(
            route=route, skills=keys, source_ids=source, explicit_order=bool(required)
        )
        return Guidance(advice, source)


def create_algorithm(config):
    return SkillBank(config)
