"""Small, deterministic state helpers for the no-vector harness."""

from collections import Counter
import re


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def recent_loop(history, window=8, minimum_repeats=2):
    """Return repeated action evidence from the current task's recent history."""
    recent = history[-window:]
    signatures = []
    for index, event in enumerate(recent):
        action = str(event.get("action", "")).strip()
        if not action:
            continue
        before = event.get("before")
        if not before and index:
            before = recent[index - 1].get("observation", "")
        result = event.get("observation", "")
        error = event.get("error", "")
        signatures.append(
            (
                normalize(before or ""),
                normalize(action),
                normalize(result),
                normalize(error),
                action,
            )
        )
    counts = Counter(item[:4] for item in signatures)
    repeated = [item for item in signatures if counts[item[:4]] >= minimum_repeats]
    if not repeated:
        return None
    item = repeated[-1]
    return {
        "action": item[4],
        "before": item[0],
        "observation": item[2],
        "count": counts[item[:4]],
    }


def blocked_actions(state):
    loop = recent_loop(state.history)
    if loop is None:
        return set()
    current = normalize(state.observation)
    if loop["before"] and current not in {loop["before"], loop["observation"]}:
        return set()
    return {normalize(loop["action"])}


def goal_terms(text):
    stop = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "get", "give", "how", "in", "into", "is", "it", "its", "of", "on",
        "or", "please", "put", "that", "the", "their", "then", "this", "to",
        "was", "what", "when", "where", "which", "who", "why", "with",
    }
    return [word for word in normalize(text).split() if len(word) > 1 and word not in stop]
