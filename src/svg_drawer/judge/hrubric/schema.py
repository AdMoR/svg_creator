"""Hierarchical rubric schema + tree validation/pruning."""
from __future__ import annotations

CATEGORIES = ["composition", "background", "object", "count", "shape", "color", "position", "relation", "style", "line"]

RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "level": {"type": "integer", "enum": [1, 2, 3]},
                    "parent": {"type": "string", "description": "id of the parent item, empty string for level 1"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "text": {"type": "string"},
                },
                "required": ["id", "level", "parent", "category", "text"],
            },
        }
    },
    "required": ["items"],
}


def normalise(items: list[dict]) -> list[dict] | None:
    """Re-order parents-first with `parent_idx`; orphans (missing/wrong-level parent) are dropped with their subtree. None if unusable."""
    by_id = {}
    for i in items:
        by_id.setdefault(i["id"], i)
    ok = {}
    for i in sorted(by_id.values(), key=lambda i: i["level"]):
        if i["level"] == 1 and not i["parent"]:
            ok[i["id"]] = i
        elif i["level"] > 1 and i["parent"] in ok and ok[i["parent"]]["level"] == i["level"] - 1:
            ok[i["id"]] = i
    if not ok:
        return None
    order = sorted(ok.values(), key=lambda i: (i["level"], str(i["id"])))
    pos = {i["id"]: k for k, i in enumerate(order)}
    return [{**i, "parent_idx": pos[i["parent"]] if i["parent"] else -1} for i in order]


def prune(items: list[dict], ok: list[bool]) -> list[dict]:
    """Keep verified items whose whole ancestor chain is verified (items are parents-first with parent_idx);
    re-index parent_idx for the survivors."""
    keep: list[bool] = []
    for it, o in zip(items, ok):
        keep.append(o and (it["parent_idx"] < 0 or keep[it["parent_idx"]]))
    new_idx = {}
    out = []
    for k, (it, kp) in enumerate(zip(items, keep)):
        if kp:
            new_idx[k] = len(out)
            out.append({**it, "parent_idx": new_idx[it["parent_idx"]] if it["parent_idx"] >= 0 else -1})
    return out


def valid_final(items: list[dict]) -> bool:
    lv = [i["level"] for i in items]
    # every L2 needs a surviving L1 (guaranteed by prune); require a real tree
    return lv.count(1) >= 1 and lv.count(2) >= 2 and lv.count(3) >= 2 and len(items) >= 6
