"""Per-observation dynamic guidance without skill embeddings or vector retrieval."""

import json
import re

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.harness.alfworld_state import grounded_commands, parse_goal
from algorithms.harness.state import blocked_actions, goal_terms, normalize, recent_loop


def _loop_note(state):
    loop = recent_loop(state.history)
    if loop is None:
        return ""
    return (
        f"The exact action {loop['action']!r} produced the same state/result "
        f"{loop['count']} times. Do not repeat it from this state. Re-read the "
        "latest observation and choose an alternative that changes a required fact. "
    )


def _alfworld(state):
    note = _loop_note(state)
    goal = parse_goal(state.goal)
    blocked = blocked_actions(state)
    if goal is not None:
        commands, priority = grounded_commands(state, goal)
        options = [
            command
            for group in commands.values()
            for command in group
            if normalize(command) not in blocked
        ]
        if options:
            preferred = f"The next subgoal is {priority}. " if priority else ""
            return Guidance(
                note
                + preferred
                + "For the current state, consider one exact available action: "
                + ", ".join(options[:4])
                + ". Execute one action, inspect its observation, update the object/location/treatment state, then replan."
            )
    alternatives = [
        action
        for action in state.available_actions
        if normalize(action) not in blocked
    ]
    if alternatives:
        return Guidance(
            note
            + "Use the goal and latest observation to choose one exact available action. "
            + "Prefer a new location or a direct examination over reopening an already checked location. "
            + "Available alternatives: "
            + ", ".join(alternatives[:8])
            + ". Verify the returned observation before planning the next step."
        )
    return Guidance(
        note
        + "Reconcile the goal with the latest observation and available actions. "
        "If no grounded action is available, inspect the current state and replan without repeating a failed command."
    )


def _hotpotqa(state):
    note = _loop_note(state)
    read_ids = {
        match.group(1)
        for event in state.history
        if (match := re.fullmatch(r"\s*read\[([^]]+)\]\s*", event.get("action", ""), re.I))
    }
    searches = [
        match.group(1)
        for event in state.history
        if (match := re.fullmatch(r"\s*search\[(.*)\]\s*", event.get("action", ""), re.I | re.S))
    ]
    read_actions = []
    for action in state.available_actions:
        match = re.fullmatch(r"\s*read\[([^]]+)\]\s*", action, re.I)
        if match and match.group(1) not in read_ids:
            read_actions.append(action)
    if read_actions:
        evidence = {}
        observations = [state.observation]
        observations.extend(event.get("observation", "") for event in state.history[-6:])
        for raw_observation in observations:
            try:
                observation = json.loads(raw_observation)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(observation, list):
                for row in observation:
                    if isinstance(row, dict) and row.get("id"):
                        evidence[f"read[{row['id']}]".casefold()] = " ".join(
                            str(row.get(field, "")) for field in ("title", "snippet")
                        )
        terms = set(goal_terms(state.goal))
        ranked = sorted(
            read_actions,
            key=lambda action: sum(
                term in normalize(evidence.get(action.casefold(), "")) for term in terms
            ),
            reverse=True,
        )
        return Guidance(
            note
            + "Read a new document whose title/snippet matches the question or the bridge entity. "
            "Copy the returned read command exactly: "
            + ", ".join(ranked[:5])
            + ". After reading, record the supporting fact and replan."
        )
    searched_terms = set(goal_terms(" ".join(searches)))
    remaining = [term for term in goal_terms(state.goal) if term not in searched_terms]
    suggestion = " ".join(remaining[:4]) or "a specific entity from the question or latest evidence"
    return Guidance(
        note
        + f"Search for a concrete entity or relation using actual words, for example search[{suggestion}]. "
        "Read only IDs returned by search. For a bridge question, search the entity discovered in the evidence; "
        "for a comparison, gather evidence for both sides before finishing. Do not submit an answer until the required facts are supported."
    )


def _webshop(state):
    note = _loop_note(state)
    blocked = blocked_actions(state)
    terms = set(goal_terms(state.goal))
    prior_searches = [
        match.group(1)
        for event in state.history
        if (match := re.fullmatch(r"\s*search\[(.*)\]\s*", event.get("action", ""), re.I | re.S))
    ]
    search_available = (
        bool(state.history[-1].get("search_available")) if state.history else True
    )
    clicks = [
        action
        for action in state.available_actions
        if action.casefold().startswith("click[") and normalize(action) not in blocked
    ]
    click_ranked = sorted(
        clicks,
        key=lambda action: sum(term in normalize(action) for term in terms),
        reverse=True,
    )
    last_action = (
        state.history[-1].get("action", "").casefold() if state.history else ""
    )
    best_click_score = (
        sum(term in normalize(click_ranked[0]) for term in terms)
        if click_ranked
        else 0
    )
    should_search = search_available and (
        not state.history
        or (
            last_action.startswith("search[")
            and (not click_ranked or best_click_score == 0)
        )
    )
    if should_search:
        searched = set(goal_terms(" ".join(prior_searches)))
        fresh = [term for term in goal_terms(state.goal) if term not in searched]
        query = " ".join(fresh[:5] or goal_terms(state.goal)[:5])
        if query and all(normalize(query) != normalize(old) for old in prior_searches):
            return Guidance(
                note
                + f"Search using the concrete product/type and requested attributes: search[{query}]. "
                "If this query made no progress, change the terms rather than repeating it."
            )
    if clicks:
        choices = [
            action for action in click_ranked if "buy now" not in action.casefold()
        ]
        return Guidance(
            note
            + "Inspect the current product details and required options. Choose an exact listed click that "
            "advances an unverified requirement; do not buy until every required attribute is confirmed. "
            "Relevant available clicks: "
            + ", ".join((choices or click_ranked)[:6])
            + ". Then check the resulting page and replan."
        )
    return Guidance(
        note
        + "Read the current product/page observation, compare it with every requested attribute, "
        "and search with a changed concrete query if the current result is irrelevant."
    )


class DynamicHarness(PlanningAlgorithm):
    """Symbolic, task-local planner; it never embeds or retrieves skills."""

    requires_corpus = False

    def __init__(self, config):
        self.domain = config.get("domain", "alfworld")

    def reset(self, initial, corpus):
        self.task_id = initial.task_id

    def get_guidance(self, state):
        if state.domain == "alfworld":
            return _alfworld(state)
        if state.domain == "hotpotqa":
            return _hotpotqa(state)
        if state.domain == "webshop":
            return _webshop(state)
        return Guidance(
            _loop_note(state)
            + "Use the current goal, latest observation, and currently available actions. "
            "Choose one action, verify its result, and replan from the updated state."
        )


def create_algorithm(config):
    return DynamicHarness(config)
