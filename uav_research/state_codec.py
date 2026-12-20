"""Lossless, self-contained receipt deduplication for host checkpoints.

Only a formal-record-shaped object's receipt is replaced. Reference paths live
in an outer versioned envelope, so no application key is reserved. Every
snapshot has its own complete table; there are no cross-snapshot dependencies.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math

CODEC_SCHEMA = "uav-receipt-table-state/v1"
_ENVELOPE_KEYS = {"schema", "state", "receipts", "references"}


class StateCodecError(ValueError):
    """An encoded checkpoint is malformed or cannot be represented safely."""


def _require(condition, message):
    if not condition:
        raise StateCodecError(message)


def _string(value):
    _require(type(value) is str, "JSON object keys must be plain strings")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise StateCodecError("Invalid Unicode in checkpoint") from exc


def _scalar(value):
    kind = type(value)
    if value is None or kind in (bool, int):
        return value
    if kind is str:
        _string(value)
        return value
    if kind is float:
        _require(math.isfinite(value), "Non-finite checkpoint number")
        return value
    raise TypeError(f"Unsupported checkpoint value: {kind.__name__}")


def _plain_copy(value):
    """Match the ledger's JSON normalization, detaching mutable data."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return _scalar(value)
    if kind is dict or isinstance(value, Mapping):
        for key in value:
            _string(key)
        return {key: _plain_copy(item) for key, item in value.items()}
    if kind in (list, tuple) or isinstance(value, (list, tuple)):
        return [_plain_copy(item) for item in value]
    if kind.__module__.startswith("numpy"):
        return _plain_copy(value.tolist())
    return _scalar(value)


def _record_shape(value, *, raw=False):
    sequence = (list, tuple) if raw else (list,)
    return (isinstance(value, Mapping) and type(value.get("call_id")) is int
            and value["call_id"] >= 0 and type(value.get("u")) in sequence
            and type(value.get("positions")) in sequence)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def compact_state(state):
    """Return a detached envelope without dropping application data.

    Deduplication keys are entire canonical receipt bytes, not call_id or
    numeric equality. Different receipts for one call remain distinct.
    Tuple/NumPy normalization matches ordinary ledger JSON serialization.
    """
    _require(isinstance(state, Mapping), "Checkpoint state must be a mapping")
    receipts, references, by_bytes = [], [], {}

    def visit(value, path):
        kind = type(value)
        if value is None or kind in (bool, int, float, str):
            return _scalar(value)
        if kind is dict or isinstance(value, Mapping):
            for key in value:
                _string(key)
            record = _record_shape(value, raw=True) and isinstance(value.get("receipt"), Mapping)
            result = {}
            # Canonical ordering also makes table ordering independent of
            # input dictionary insertion order.
            for key in sorted(value):
                item = value[key]
                if record and key == "receipt":
                    receipt = _plain_copy(item)
                    identity = _canonical(receipt)
                    index = by_bytes.get(identity)
                    if index is None:
                        index = len(receipts)
                        by_bytes[identity] = index
                        receipts.append(receipt)
                    references.append({"path": path+[key], "index": index})
                    result[key] = None
                else:
                    result[key] = visit(item, path+[key])
            return result
        if kind in (list, tuple) or isinstance(value, (list, tuple)):
            return [visit(item, path+[index]) for index, item in enumerate(value)]
        if kind.__module__.startswith("numpy"):
            return visit(value.tolist(), path)
        return _scalar(value)

    return {"schema": CODEC_SCHEMA, "state": visit(state, []),
            "receipts": receipts, "references": references}


def _validate_plain(value):
    """Check parsed JSON without copying its tree or expanding references."""
    kind = type(value)
    if kind is dict:
        for key, item in value.items():
            _string(key)
            _validate_plain(item)
    elif kind is list:
        for item in value:
            _validate_plain(item)
    else:
        _scalar(value)


def _reference_parent(state, path):
    _require(type(path) is list and bool(path), "Reference path must be a nonempty list")
    _require(type(path[-1]) is str and path[-1] == "receipt", "Reference must address a receipt")
    cursor = state
    for part in path[:-1]:
        if type(cursor) is dict:
            _require(type(part) is str and part in cursor, "Missing dictionary reference path")
        elif type(cursor) is list:
            _require(type(part) is int and 0 <= part < len(cursor), "Invalid list reference index")
        else:
            raise StateCodecError("Reference traverses a scalar")
        cursor = cursor[part]
    _require(type(cursor) is dict and _record_shape(cursor), "Reference parent is not a formal record")
    _require("receipt" in cursor and cursor["receipt"] is None, "Receipt placeholder is missing")
    return cursor


def validate_state(encoded):
    """Check wire-format invariants after ledger digest validation; no expansion."""
    _require(type(encoded) is dict and set(encoded) == _ENVELOPE_KEYS, "Invalid codec envelope")
    _require(encoded["schema"] == CODEC_SCHEMA, "Unsupported checkpoint codec")
    _require(type(encoded["state"]) is dict, "Encoded state must be a JSON object")
    _require(type(encoded["receipts"]) is list and type(encoded["references"]) is list,
             "Receipt table and references must be lists")
    _validate_plain(encoded)
    table = encoded["receipts"]
    _require(all(type(receipt) is dict for receipt in table), "Receipt table entries must be objects")
    seen_paths, used = set(), set()
    for reference in encoded["references"]:
        _require(type(reference) is dict and set(reference) == {"path", "index"}, "Invalid reference entry")
        index, path = reference["index"], reference["path"]
        _require(type(index) is int and 0 <= index < len(table), "Reference points outside receipt table")
        _reference_parent(encoded["state"], path)
        path_key = tuple(path)
        _require(path_key not in seen_paths, "Duplicate receipt reference path")
        seen_paths.add(path_key)
        used.add(index)
    _require(used == set(range(len(table))), "Unreferenced receipt table entry")


def expand_state(encoded):
    """Return independent mutable objects at every original receipt position."""
    validate_state(encoded)
    state = deepcopy(encoded["state"])
    for reference in encoded["references"]:
        parent = _reference_parent(state, reference["path"])
        parent["receipt"] = deepcopy(encoded["receipts"][reference["index"]])
    return state
