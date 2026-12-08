"""Ground ALFWorld guidance in the public instruction and observed tool results."""

from collections import defaultdict
from dataclasses import dataclass
import re


TREATMENTS = {"clean": "clean", "cool": "cool", "hot": "heat"}
APPLIANCES = {"clean": "sinkbasin", "cool": "fridge", "heat": "microwave"}
ENTITY = r"[a-z][a-z0-9_]* \d+"
COMMAND = re.compile(
    rf"(?:(go) to ({ENTITY})|(open|use) ({ENTITY})|"
    rf"(take|move|clean|cool|heat) ({ENTITY}) (from|to|with) ({ENTITY}))"
)


@dataclass(frozen=True)
class Goal:
    item: str
    destination: str
    treatment: str = ""
    count: int = 1


def parse_goal(text):
    text = " ".join(text.casefold().split()).removeprefix("please ").rstrip(".")
    if match := re.fullmatch(
        r"put (a|an|some|the|two) (?:(clean|cool|hot) )?(\w+) (?:in|on) (\w+)",
        text,
    ):
        quantity, attribute, item, destination = match.groups()
        return Goal(
            item,
            destination,
            TREATMENTS.get(attribute, ""),
            2 if quantity == "two" else 1,
        )
    if match := re.fullmatch(
        r"(clean|cool|heat) (?:a|an|some|the) (\w+) and (?:then )?put it (?:in|on) (\w+)",
        text,
    ):
        treatment, item, destination = match.groups()
        return Goal(item, destination, treatment)
    if match := re.fullmatch(r"find two (\w+) and put them (?:in|on) (\w+)", text):
        return Goal(*match.groups(), count=2)
    if match := re.fullmatch(
        r"(?:look at|examine) (?:the |a |an )?(\w+) (?:under|with) (?:the )?(desklamp)",
        text,
    ):
        return Goal(*match.groups(), treatment="use")
    return None


def parse_command(text):
    match = COMMAND.fullmatch(text.strip().casefold())
    if match is None:
        return None
    go, place, simple, subject, verb, obj, preposition, other = match.groups()
    if go or simple:
        return go or simple, place or subject, ""
    if preposition == {"take": "from", "move": "to"}.get(verb, "with"):
        return verb, obj, other
    return None


def entity_type(entity):
    return entity.rsplit(" ", 1)[0]


def grounded_commands(state, goal):
    """Return suitable exact commands and an optional priority verb."""
    held, lit, visited = set(), set(), set()
    attributes = defaultdict(set)
    placed = {}
    lamp_locations = set()
    location = ""
    for event in state.history:
        if not event.get("valid", True) or event.get("error"):
            continue
        command = parse_command(event["action"])
        if command is None:
            continue
        verb, obj, other = command
        observed = event.get("observation", "").strip().casefold()
        if verb == "go" and observed.startswith(f"you arrive at {obj}."):
            location = obj
            visited.add(obj)
        elif verb == "take" and observed.startswith(
            f"you pick up the {obj} from the {other}."
        ):
            held.add(obj)
            placed.pop(obj, None)
        elif verb == "move" and observed.startswith(
            f"you move the {obj} to the {other}."
        ):
            held.discard(obj)
            placed[obj] = other
        elif verb in APPLIANCES and observed.startswith(
            f"you {verb} the {obj} using the {other}."
        ):
            attributes[obj].add(verb)
            if verb in ("heat", "cool"):
                attributes[obj].discard("cool" if verb == "heat" else "heat")
        elif verb == "use" and observed.startswith(f"you turn on the {obj}."):
            lit.add(obj)
        elif verb == "use" and observed.startswith(f"you turn off the {obj}."):
            lit.discard(obj)
        if (
            goal.treatment == "use"
            and location
            and any(
                action.startswith("use desklamp ")
                for action in event.get("available_actions", ())
            )
        ):
            lamp_locations.add(location)

    def ready(obj):
        return not goal.treatment or goal.treatment in attributes[obj]

    by_destination = defaultdict(set)
    for obj, destination in placed.items():
        if (
            entity_type(obj) == goal.item
            and entity_type(destination) == goal.destination
            and ready(obj)
        ):
            by_destination[destination].add(obj)
    destination = max(
        by_destination, key=lambda dest: len(by_destination[dest]), default=""
    )
    completed = by_destination.get(destination, set())
    if len(completed) >= goal.count:
        return {}, None
    target_held = {obj for obj in held if entity_type(obj) == goal.item}
    if goal.treatment == "use":
        next_places = lamp_locations if target_held else set()
    elif any(ready(obj) for obj in target_held):
        next_places = {destination or goal.destination}
    else:
        next_places = {APPLIANCES[goal.treatment]} if target_held else set()

    actions = defaultdict(list)
    destination_actions = defaultdict(list)
    for action in state.available_actions:
        command = parse_command(action)
        if command is None:
            continue
        verb, obj, other = command
        if verb in ("go", "open"):
            if verb == "go" and obj == location:
                continue
            if obj in next_places or entity_type(obj) in next_places:
                destination_actions[verb].append(action)
            if verb == "open" or obj not in visited:
                actions[verb].append(action)
        elif verb == "use":
            if (
                goal.treatment == "use"
                and target_held
                and entity_type(obj) == goal.destination
                and obj not in lit
            ):
                actions[verb].append(action)
        elif entity_type(obj) == goal.item and obj not in completed:
            if verb == "take" and not target_held and obj not in held:
                actions[verb].append(action)
            elif (
                verb == "move"
                and goal.treatment != "use"
                and obj in target_held
                and (
                    other == destination
                    if destination
                    else entity_type(other) == goal.destination
                )
                and ready(obj)
            ):
                actions[verb].append(action)
            elif (
                verb in APPLIANCES
                and verb == goal.treatment
                and obj in target_held
                and entity_type(other) == APPLIANCES[verb]
                and not ready(obj)
            ):
                actions[verb].append(action)

    for verb in ("move", goal.treatment, "take"):
        if verb and actions.get(verb):
            return {verb: actions[verb]}, verb
    for verb in ("open", "go"):
        if destination_actions.get(verb):
            return {verb: destination_actions[verb]}, verb
    return dict(actions), None
