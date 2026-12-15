"""Structured reference lookups over one TravelPlanner case's ref-info dict.

A case's ``ref_info`` is a dict keyed by human-readable description strings
(e.g. ``"Attractions in Myrtle Beach"``, ``"Flight from A to B on DATE"``).
This module turns those strings + their structured values into clean,
case-insensitive lookups used by the evaluator.

All helpers are pure and robust to missing keys/cities (return empty
containers / ``None`` instead of raising).
"""

from __future__ import annotations

import re
from typing import Any


def _norm(text: Any) -> str:
    return str(text).strip().lower()


def attractions(ref: dict[str, Any], city: str) -> set[str]:
    """Set of attraction names available in ``city`` (case-insensitive key)."""
    target = _norm(city)
    names: set[str] = set()
    for key, value in ref.items():
        if not key.lower().startswith("attractions in "):
            continue
        if _norm(key[len("Attractions in "):]) != target:
            continue
        for item in value or []:
            name = item.get("Name")
            if name:
                names.add(str(name).strip())
    return names


def restaurants(ref: dict[str, Any], city: str) -> dict[str, dict[str, Any]]:
    """Map restaurant name -> record for ``city``."""
    target = _norm(city)
    out: dict[str, dict[str, Any]] = {}
    for key, value in ref.items():
        if not key.lower().startswith("restaurants in "):
            continue
        if _norm(key[len("Restaurants in "):]) != target:
            continue
        for item in value or []:
            name = item.get("Name")
            if name:
                out[str(name).strip()] = item
    return out


def accommodations(ref: dict[str, Any], city: str) -> dict[str, dict[str, Any]]:
    """Map accommodation NAME -> record for ``city``."""
    target = _norm(city)
    out: dict[str, dict[str, Any]] = {}
    for key, value in ref.items():
        if not key.lower().startswith("accommodations in "):
            continue
        if _norm(key[len("Accommodations in "):]) != target:
            continue
        for item in value or []:
            name = item.get("NAME")
            if name:
                out[str(name).strip()] = item
    return out


def flights(ref: dict[str, Any], a: str, b: str) -> dict[str, dict[str, Any]]:
    """Map flight number -> record for the ``a -> b`` leg (any date)."""
    a_n, b_n = _norm(a), _norm(b)
    out: dict[str, dict[str, Any]] = {}
    for key, value in ref.items():
        match = re.match(r"flight from (.+?) to (.+?) on ", key, flags=re.IGNORECASE)
        if not match:
            continue
        if _norm(match.group(1)) != a_n or _norm(match.group(2)) != b_n:
            continue
        for item in value or []:
            number = item.get("Flight Number")
            if number:
                out[str(number).strip()] = item
    return out


def _parse_route_string(text: str) -> dict[str, Any] | None:
    """Parse a self-driving / taxi description string into a dict.

    Example input::

        "self-driving, from A to B, duration: 6 hours 47 mins,
         distance: 693 km, cost: 34"
    """
    if not isinstance(text, str) or not text.strip():
        return None
    record: dict[str, Any] = {"raw": text.strip()}
    cost = re.search(r"cost:\s*([\d.]+)", text)
    distance = re.search(r"distance:\s*([\d.]+)\s*km", text)
    duration = re.search(r"duration:\s*([^,]+)", text)
    if cost:
        record["cost"] = float(cost.group(1))
    if distance:
        record["distance"] = float(distance.group(1))
    if duration:
        record["duration"] = duration.group(1).strip()
    return record


def self_driving(ref: dict[str, Any], a: str, b: str) -> dict[str, Any] | None:
    """Parsed self-driving record for ``a -> b`` (or ``None`` if absent)."""
    a_n, b_n = _norm(a), _norm(b)
    for key, value in ref.items():
        match = re.match(r"self-driving from (.+?) to (.+)$", key, flags=re.IGNORECASE)
        if not match:
            continue
        if _norm(match.group(1)) == a_n and _norm(match.group(2)) == b_n:
            return _parse_route_string(value)
    return None


def taxi(ref: dict[str, Any], a: str, b: str) -> dict[str, Any] | None:
    """Parsed taxi record for ``a -> b`` (or ``None`` if absent)."""
    a_n, b_n = _norm(a), _norm(b)
    for key, value in ref.items():
        match = re.match(r"taxi from (.+?) to (.+)$", key, flags=re.IGNORECASE)
        if not match:
            continue
        if _norm(match.group(1)) == a_n and _norm(match.group(2)) == b_n:
            return _parse_route_string(value)
    return None


def cities_in_ref(ref: dict[str, Any]) -> set[str]:
    """All cities mentioned across Attractions/Restaurants/Accommodations keys."""
    cities: set[str] = set()
    for key in ref.keys():
        for prefix in ("Attractions in ", "Restaurants in ", "Accommodations in "):
            if key.lower().startswith(prefix.lower()):
                cities.add(key[len(prefix):].strip())
    return cities
