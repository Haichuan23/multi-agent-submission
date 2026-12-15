"""Self-contained TravelPlanner (sole-planning) scorer.

A faithful re-implementation of TravelPlanner's commonsense + hard-constraint
metrics that operates purely over a parsed JSON plan and the structured
``validation_ref_info.jsonl`` for a single case. No LLM, no network, no
full-sandbox database -- everything needed is in the case's ``ref_info`` dict.

Plan schema (one object per day)::

    {"plan":[
      {"day":1,"current_city":"from A to B","transportation":"Flight Number: ...",
       "breakfast":"<Restaurant>, <City>","lunch":"...","dinner":"...",
       "attraction":"<Attr>, <City>; <Attr2>, <City>",
       "accommodation":"<Accommodation NAME>, <City>"},
      ...
    ]}

``current_city`` is either ``"<City>"`` (staying) or ``"from <A> to <B>"``
(travel day). Fields may be ``"-"`` when not applicable.

Differences vs. the official full-sandbox evaluation (honest notes):
  * Budget uses a documented cost model (see ``_estimate_cost``): transportation
    + meals + accommodation, scaled by ``people_number`` and nights. The official
    eval pulls the same fields from its sandbox; numbers should match closely but
    we do not model per-segment ground-transfer between attractions.
  * We do not verify opening hours / geographic distances of attractions; the
    sole-planning reference info does not expose those reliably.
  * Everything else (in-sandbox validity, in-current-city checks, no-repeat
    rules, city-route reasonableness, transportation-mode consistency,
    minimum-nights, room rule/type, cuisine, transportation constraint) mirrors
    the official checks.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import reference as ref_lookup

MEAL_KEYS = ("breakfast", "lunch", "dinner")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_plan(final_answer_text: str) -> list[dict[str, Any]]:
    """Extract the ``plan`` list from a model's final answer.

    Tolerant of ```json fences and surrounding prose. Returns ``[]`` when the
    text cannot be parsed into a plan (which the evaluator treats as a delivery
    failure).
    """
    if not isinstance(final_answer_text, str) or not final_answer_text.strip():
        return []

    text = final_answer_text.strip()

    # Strip code fences (```json ... ``` or ``` ... ```).
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates: list[str] = []
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(text)

    for candidate in candidates:
        plan = _try_extract_plan(candidate)
        if plan is not None:
            return plan
    return []


def _try_extract_plan(text: str) -> list[dict[str, Any]] | None:
    # Try direct load first, then the widest brace-delimited object.
    for blob in _json_object_candidates(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        plan = _coerce_plan(obj)
        if plan is not None:
            return plan
    return None


def _json_object_candidates(text: str) -> list[str]:
    candidates = [text.strip()]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start:end + 1])
    # Also a bare list form ``[ {...}, ... ]``.
    lstart = text.find("[")
    lend = text.rfind("]")
    if lstart != -1 and lend != -1 and lend > lstart:
        candidates.append(text[lstart:lend + 1])
    return candidates


def _coerce_plan(obj: Any) -> list[dict[str, Any]] | None:
    if isinstance(obj, dict) and isinstance(obj.get("plan"), list):
        obj = obj["plan"]
    if isinstance(obj, list) and all(isinstance(item, dict) for item in obj) and obj:
        return obj
    return None


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #
def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text == "-"


def _split_name_city(entry: Any) -> tuple[str, str] | None:
    """Parse a ``"<Name>, <City>"`` field. Returns ``(name, city)`` or None."""
    if _is_blank(entry):
        return None
    text = str(entry).strip()
    if "," not in text:
        return (text, "")
    name, city = text.rsplit(",", 1)
    return (name.strip(), city.strip())


def _attractions_of_day(day: dict[str, Any]) -> list[tuple[str, str]]:
    raw = day.get("attraction")
    if _is_blank(raw):
        return []
    parts: list[tuple[str, str]] = []
    for chunk in str(raw).split(";"):
        parsed = _split_name_city(chunk)
        if parsed and parsed[0]:
            parts.append(parsed)
    return parts


def _current_cities(day: dict[str, Any]) -> list[str]:
    """Cities relevant to a day's ``current_city`` field."""
    raw = str(day.get("current_city", "")).strip()
    match = re.match(r"from\s+(.+?)\s+to\s+(.+)$", raw, flags=re.IGNORECASE)
    if match:
        return [match.group(1).strip(), match.group(2).strip()]
    if raw and raw != "-":
        return [raw]
    return []


def _flight_numbers(transport: str) -> list[str]:
    return re.findall(r"Flight Number:\s*([A-Za-z0-9]+)", transport)


# --------------------------------------------------------------------------- #
# Commonsense checks
# --------------------------------------------------------------------------- #
def is_not_absent(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    if len(plan) != record["days"]:
        return False
    any_meal = False
    any_attraction = False
    for idx, day in enumerate(plan):
        if "current_city" not in day or _is_blank(day.get("current_city")):
            return False
        if any(not _is_blank(day.get(meal)) for meal in MEAL_KEYS):
            any_meal = True
        if _attractions_of_day(day):
            any_attraction = True
        is_last = idx == len(plan) - 1
        # Accommodation required except on the final day.
        if not is_last and _is_blank(day.get("accommodation")):
            return False
    return any_meal and any_attraction


def is_valid_information_in_sandbox(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    ref = record["ref_info"]
    for day in plan:
        cities = _current_cities(day)
        # Restaurants exist somewhere in the case.
        for meal in MEAL_KEYS:
            parsed = _split_name_city(day.get(meal))
            if not parsed:
                continue
            name, city = parsed
            pool = ref_lookup.restaurants(ref, city) if city else {}
            if name not in pool and not _name_in_any(ref_lookup.restaurants, ref, cities, name):
                return False
        # Attractions exist.
        for name, city in _attractions_of_day(day):
            pool = ref_lookup.attractions(ref, city) if city else set()
            if name not in pool and not _name_in_any_set(ref_lookup.attractions, ref, cities, name):
                return False
        # Accommodation exists.
        parsed = _split_name_city(day.get("accommodation"))
        if parsed:
            name, city = parsed
            pool = ref_lookup.accommodations(ref, city) if city else {}
            if name not in pool and not _name_in_any(ref_lookup.accommodations, ref, cities, name):
                return False
        # Transportation references real flights or real self-driving/taxi.
        if not _transport_valid(day, ref):
            return False
    return True


def _name_in_any(getter, ref, cities, name) -> bool:
    return any(name in getter(ref, c) for c in cities)


def _name_in_any_set(getter, ref, cities, name) -> bool:
    return any(name in getter(ref, c) for c in cities)


def _transport_valid(day: dict[str, Any], ref: dict[str, Any]) -> bool:
    transport = day.get("transportation")
    if _is_blank(transport):
        return True
    text = str(transport)
    cities = _current_cities(day)
    if len(cities) < 2:
        # Travel string present but current_city is not a travel leg -> invalid.
        return False
    a, b = cities[0], cities[1]
    numbers = _flight_numbers(text)
    if numbers:
        pool = ref_lookup.flights(ref, a, b)
        return all(num in pool for num in numbers)
    lower = text.lower()
    if "self-driving" in lower:
        return ref_lookup.self_driving(ref, a, b) is not None
    if "taxi" in lower:
        return ref_lookup.taxi(ref, a, b) is not None
    return False


def is_valid_information_in_current_city(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    ref = record["ref_info"]
    for day in plan:
        cities = {c.lower() for c in _current_cities(day)}
        if not cities:
            continue
        for meal in MEAL_KEYS:
            parsed = _split_name_city(day.get(meal))
            if parsed and parsed[1] and parsed[1].lower() not in cities:
                return False
        for _name, city in _attractions_of_day(day):
            if city and city.lower() not in cities:
                return False
        parsed = _split_name_city(day.get("accommodation"))
        if parsed and parsed[1] and parsed[1].lower() not in cities:
            return False
    return True


def _city_route(plan: list[dict[str, Any]]) -> list[str]:
    """Ordered list of cities visited (deduplicating consecutive repeats)."""
    route: list[str] = []
    for day in plan:
        for city in _current_cities(day):
            if not route or route[-1].lower() != city.lower():
                route.append(city)
    return route


def is_reasonable_visiting_city(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    route = _city_route(plan)
    if not route:
        return False
    org = record["org"]
    if route[0].lower() != org.lower() or route[-1].lower() != org.lower():
        return False
    visited = [c for c in route if c.lower() != org.lower()]
    distinct = []
    for c in visited:
        if c.lower() not in {d.lower() for d in distinct}:
            distinct.append(c)
    if len(distinct) != record["visiting_city_number"]:
        return False
    # No city (other than org) appears in two non-consecutive blocks.
    seen: set[str] = set()
    prev: str | None = None
    for c in route:
        key = c.lower()
        if key == org.lower():
            prev = key
            continue
        if key in seen and prev != key:
            return False
        seen.add(key)
        prev = key
    return True


def is_valid_restaurants(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    seen: set[str] = set()
    for day in plan:
        for meal in MEAL_KEYS:
            parsed = _split_name_city(day.get(meal))
            if not parsed:
                continue
            key = parsed[0].lower()
            if key in seen:
                return False
            seen.add(key)
    return True


def is_valid_attractions(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    seen: set[str] = set()
    for day in plan:
        for name, _city in _attractions_of_day(day):
            key = name.lower()
            if key in seen:
                return False
            seen.add(key)
    return True


def _transport_modes(plan: list[dict[str, Any]]) -> set[str]:
    modes: set[str] = set()
    for day in plan:
        transport = day.get("transportation")
        if _is_blank(transport):
            continue
        text = str(transport).lower()
        if "flight number" in text or "flight" in text:
            modes.add("flight")
        if "self-driving" in text:
            modes.add("self-driving")
        if "taxi" in text:
            modes.add("taxi")
    return modes


def is_valid_transportation(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    modes = _transport_modes(plan)
    # Self-driving cannot be mixed with flight or taxi.
    if "self-driving" in modes and ("flight" in modes or "taxi" in modes):
        return False
    return True


def _accommodation_nights(plan: list[dict[str, Any]]) -> dict[str, int]:
    """Consecutive nights stayed per accommodation NAME."""
    nights: dict[str, int] = {}
    for day in plan:
        parsed = _split_name_city(day.get("accommodation"))
        if not parsed:
            continue
        nights[parsed[0]] = nights.get(parsed[0], 0) + 1
    return nights


def is_valid_accommodation(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    ref = record["ref_info"]
    nights = _accommodation_nights(plan)
    for day in plan:
        parsed = _split_name_city(day.get("accommodation"))
        if not parsed:
            continue
        name, city = parsed
        rec = ref_lookup.accommodations(ref, city).get(name) if city else None
        if rec is None:
            rec = _find_accommodation(ref, _current_cities(day), name)
        if rec is None:
            continue  # validity-in-sandbox handles missing names.
        minimum = rec.get("minimum nights")
        if minimum is not None and nights.get(name, 0) < float(minimum):
            return False
    return True


def _find_accommodation(ref, cities, name):
    for c in cities:
        rec = ref_lookup.accommodations(ref, c).get(name)
        if rec is not None:
            return rec
    return None


# --------------------------------------------------------------------------- #
# Hard checks
# --------------------------------------------------------------------------- #
def _estimate_cost(plan: list[dict[str, Any]], record: dict[str, Any]) -> float:
    """Documented cost model used for the budget check.

    total = sum over days of:
      * transportation: flight ``Price`` * people, OR self-driving/taxi ``cost``
        (ground transport is a per-trip flat cost, not scaled by people).
      * meals: each chosen restaurant's ``Average Cost`` * people.
      * accommodation: ``price`` * (nights stayed there counts once per night,
        i.e. per day the accommodation is listed).
    """
    ref = record["ref_info"]
    people = record["people_number"]
    total = 0.0
    for day in plan:
        cities = _current_cities(day)
        # Transportation.
        transport = day.get("transportation")
        if not _is_blank(transport) and len(cities) >= 2:
            a, b = cities[0], cities[1]
            text = str(transport)
            numbers = _flight_numbers(text)
            if numbers:
                pool = ref_lookup.flights(ref, a, b)
                for num in numbers:
                    rec = pool.get(num)
                    if rec is not None:
                        total += float(rec.get("Price", 0)) * people
            elif "self-driving" in text.lower():
                rec = ref_lookup.self_driving(ref, a, b)
                if rec:
                    total += float(rec.get("cost", 0))
            elif "taxi" in text.lower():
                rec = ref_lookup.taxi(ref, a, b)
                if rec:
                    total += float(rec.get("cost", 0))
        # Meals.
        for meal in MEAL_KEYS:
            parsed = _split_name_city(day.get(meal))
            if not parsed:
                continue
            name, city = parsed
            rec = ref_lookup.restaurants(ref, city).get(name) if city else None
            if rec is None:
                rec = _find_restaurant(ref, cities, name)
            if rec is not None:
                total += float(rec.get("Average Cost", 0)) * people
        # Accommodation (one night per listed day).
        parsed = _split_name_city(day.get("accommodation"))
        if parsed:
            name, city = parsed
            rec = ref_lookup.accommodations(ref, city).get(name) if city else None
            if rec is None:
                rec = _find_accommodation(ref, cities, name)
            if rec is not None:
                total += float(rec.get("price", 0))
    return total


def _find_restaurant(ref, cities, name):
    for c in cities:
        rec = ref_lookup.restaurants(ref, c).get(name)
        if rec is not None:
            return rec
    return None


def check_budget(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    return _estimate_cost(plan, record) <= float(record["budget"])


def _chosen_accommodations(plan: list[dict[str, Any]], record: dict[str, Any]):
    ref = record["ref_info"]
    out = []
    for day in plan:
        parsed = _split_name_city(day.get("accommodation"))
        if not parsed:
            continue
        name, city = parsed
        rec = ref_lookup.accommodations(ref, city).get(name) if city else None
        if rec is None:
            rec = _find_accommodation(ref, _current_cities(day), name)
        if rec is not None:
            out.append(rec)
    return out


_HOUSE_RULE_PHRASES = {
    "parties": "no parties",
    "pets": "no pets",
    "smoking": "no smoking",
    "visitors": "no visitors",
    "children under 10": "no children under 10",
}


def check_room_rule(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    rule = record["local_constraint"].get("house rule")
    if not rule:
        return True
    phrase = _HOUSE_RULE_PHRASES.get(str(rule).strip().lower())
    if phrase is None:
        return True
    for rec in _chosen_accommodations(plan, record):
        rules = str(rec.get("house_rules", "") or "").lower()
        if phrase in rules:
            return False
    return True


_ROOM_TYPE_MAP = {
    "entire room": "entire home/apt",
    "private room": "private room",
    "shared room": "shared room",
}


def check_room_type(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    required = record["local_constraint"].get("room type")
    if not required:
        return True
    req = str(required).strip().lower()
    chosen = _chosen_accommodations(plan, record)
    if not chosen:
        return True
    for rec in chosen:
        actual = str(rec.get("room type", "") or "").strip().lower()
        if req == "not shared room":
            if actual == "shared room":
                return False
        else:
            expected = _ROOM_TYPE_MAP.get(req)
            if expected is not None and actual != expected:
                return False
    return True


def check_cuisine(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    required = record["local_constraint"].get("cuisine")
    if not required:
        return True
    ref = record["ref_info"]
    covered: set[str] = set()
    for day in plan:
        cities = _current_cities(day)
        for meal in MEAL_KEYS:
            parsed = _split_name_city(day.get(meal))
            if not parsed:
                continue
            name, city = parsed
            rec = ref_lookup.restaurants(ref, city).get(name) if city else None
            if rec is None:
                rec = _find_restaurant(ref, cities, name)
            if rec is None:
                continue
            for cuisine in str(rec.get("Cuisines", "")).split(","):
                covered.add(cuisine.strip().lower())
    return all(str(c).strip().lower() in covered for c in required)


def check_transportation(plan: list[dict[str, Any]], record: dict[str, Any]) -> bool:
    constraint = record["local_constraint"].get("transportation")
    if not constraint:
        return True
    constraint = str(constraint).strip().lower()
    modes = _transport_modes(plan)
    if constraint == "no flight" and "flight" in modes:
        return False
    if constraint == "no self-driving" and "self-driving" in modes:
        return False
    return True


# --------------------------------------------------------------------------- #
# Top-level scorer
# --------------------------------------------------------------------------- #
COMMONSENSE_CHECKS = {
    "is_not_absent": is_not_absent,
    "is_valid_information_in_sandbox": is_valid_information_in_sandbox,
    "is_valid_information_in_current_city": is_valid_information_in_current_city,
    "is_reasonable_visiting_city": is_reasonable_visiting_city,
    "is_valid_restaurants": is_valid_restaurants,
    "is_valid_attractions": is_valid_attractions,
    "is_valid_transportation": is_valid_transportation,
    "is_valid_accommodation": is_valid_accommodation,
}

# (check_fn, constraint_getter) -- constraint None => skipped (not penalized).
HARD_CHECKS = {
    "budget": (check_budget, lambda r: r["budget"]),
    "room_rule": (check_room_rule, lambda r: r["local_constraint"].get("house rule")),
    "room_type": (check_room_type, lambda r: r["local_constraint"].get("room type")),
    "cuisine": (check_cuisine, lambda r: r["local_constraint"].get("cuisine")),
    "transportation": (check_transportation, lambda r: r["local_constraint"].get("transportation")),
}


def evaluate_plan(plan_list: list[dict[str, Any]], record: dict[str, Any]) -> dict[str, Any]:
    """Score a parsed plan against a case record.

    Returns a dict with ``delivered``, per-check ``commonsense``/``hard`` bools,
    macro pass flags, ``final_pass`` and a graded ``score`` in [0, 1].
    """
    delivered = bool(plan_list)

    commonsense: dict[str, bool] = {}
    if delivered:
        for name, fn in COMMONSENSE_CHECKS.items():
            try:
                commonsense[name] = bool(fn(plan_list, record))
            except Exception:
                commonsense[name] = False
    else:
        commonsense = {name: False for name in COMMONSENSE_CHECKS}

    hard: dict[str, bool] = {}
    hard_applicable: dict[str, bool] = {}
    for name, (fn, getter) in HARD_CHECKS.items():
        constraint = getter(record)
        applicable = constraint is not None
        hard_applicable[name] = applicable
        if not applicable:
            continue
        if not delivered:
            hard[name] = False
            continue
        try:
            hard[name] = bool(fn(plan_list, record))
        except Exception:
            hard[name] = False

    commonsense_macro_pass = delivered and all(commonsense.values())
    hard_macro_pass = delivered and all(hard.values())  # vacuously True if none apply
    final_pass = bool(commonsense_macro_pass and hard_macro_pass and delivered)

    if final_pass:
        score = 1.0
    else:
        applicable_results = [1.0 if delivered else 0.0]
        applicable_results.extend(1.0 if v else 0.0 for v in commonsense.values())
        applicable_results.extend(1.0 if v else 0.0 for v in hard.values())
        score = sum(applicable_results) / len(applicable_results)

    return {
        "delivered": delivered,
        "commonsense": commonsense,
        "hard": hard,
        "hard_applicable": hard_applicable,
        "commonsense_macro_pass": commonsense_macro_pass,
        "hard_macro_pass": hard_macro_pass,
        "final_pass": final_pass,
        "score": score,
        "estimated_cost": _estimate_cost(plan_list, record) if delivered else None,
    }
