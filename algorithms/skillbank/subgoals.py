"""Bind explicit, ordered requests to primitive skills. Implicit tasks use the learned planner."""

import re

ALIASES = {
    "place": "move",
    "put": "move",
    "pick": "take",
    "switch": "use",
    "turn": "use",
    "purchase": "buy",
    "submit": "answer",
    "finish": "answer",
    "fetch": "read",
}
STOP = {
    "the",
    "a",
    "an",
    "to",
    "from",
    "in",
    "on",
    "at",
    "with",
    "of",
    "please",
    "then",
    "and",
    "up",
    "it",
}


def ordered_requirements(goal, atoms, history, domain):
    clauses = re.split(
        r"\s+(?:and then|then|and subsequently|and)\s+", goal.lower().strip().strip(".")
    )
    if len(clauses) < 2:
        return []
    bound = []
    for clause in clauses:
        words = re.findall(r"[a-z0-9]+", clause)
        if words[:1] == ["please"]:
            words = words[1:]
        if not words:
            return []
        verb = words[0]
        name = (
            "query"
            if verb == "search" and domain == "hotpotqa"
            else ALIASES.get(verb, verb)
        )
        key = next((k for k in atoms if k.lstrip("?") == name), None)
        if key is None:
            return []
        bound.append((key, set(words[1:]) - STOP))
    from .bank import action_key

    for h in history:
        if not bound:
            break
        key, args = bound[0]
        if h.get("valid", True) and action_key(domain, h["action"]) == key:
            terms = set(re.findall(r"[a-z0-9]+", h["action"].lower()))
            if not args or terms & args:
                bound.pop(0)
    return [atoms.index(key) + 1 for key, _ in bound]
