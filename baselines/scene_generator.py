"""Registered C01 scene generator (specification 01 sections 10.1--10.4).

This is the C01 development mother layout: 18 km square, 1280-user mother
pool, 12 NFZ rectangles, 18 finite entities, root in the 10% border band,
then a common translation with the root at the origin.

The random stream, mother-pool construction and C01 480-user prefix follow the
registered definitions.  Region placement is a finite rejection construction
that enforces the stated map, root/user, overlap, quadrant and 500 m inter-group
constraints; the exact area-block subtraction of section 10.4 is recorded as a
remaining implementation difference in the summary.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav_research.model import Box, Scene

L_MAP = 18000.0
NAMESPACE = "stage-c-scenario-20260909-v1"
MASTER_SEED = "joint-reachability/20260926-C-v1/C01"
PHASE = "development"
BLOCK = 0
MOTHERS = {
    "C01": {"count": 480, "H": 10, "height_mode": "main"},
    "C02": {"count": 720, "H": 10, "height_mode": "main"},
    "C03": {"count": 960, "H": 10, "height_mode": "main"},
    "C04": {"count": 1280, "H": 10, "height_mode": "main"},
    "C05": {"count": 960, "H": 5, "height_mode": "main"},
    "C06": {"count": 960, "H": 10, "height_mode": "high"},
}
T_CONDITIONS = {
    "S1": {"count": 480, "H": 10, "height_mode": "main"},
    "S2": {"count": 720, "H": 10, "height_mode": "main"},
    "S3": {"count": 960, "H": 10, "height_mode": "main"},
    "S4": {"count": 1280, "H": 10, "height_mode": "main"},
    "S5": {"count": 960, "H": 5, "height_mode": "main"},
    "S6": {"count": 960, "H": 10, "height_mode": "high"},
}
T_TESTS = tuple(f"T{i:02d}" for i in range(1, 7))
M0 = 0xD2511F53
M1 = 0xCD9E8D57
W0 = 0x9E3779B9
W1 = 0xBB67AE85
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def _log26(value):
    """The registered binary64 log series for the Gaussian polar transform."""
    m, e = math.frexp(value)
    if m < 1.0:
        m *= 2.0
        e -= 1
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    term = t
    total = 0.0
    for n in range(1, 27):
        total += 2.0 * term / (2.0 * n - 1.0)
        term *= t2
    return total + e * 0.6931471805599453


class Stream:
    """One registered purpose stream (four-word counter, ten-round block)."""

    def __init__(self, purpose, parts=()):
        identity = {
            "namespace": NAMESPACE,
            "master_seed": MASTER_SEED,
            "phase": PHASE,
            "block": BLOCK,
            "purpose": purpose,
            "parts": ["shared-main", *parts],
        }
        raw = (json.dumps(identity, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True) + "\n").encode("ascii")
        digest = hashlib.sha256(raw).digest()
        self.k0 = int.from_bytes(digest[:4], "little")
        self.k1 = int.from_bytes(digest[4:8], "little")
        self.counter = [0, 0, 0, 0]
        self.buffer = []
        self.identity = identity

    def _block(self):
        key0, key1 = self.k0, self.k1
        c = list(self.counter)
        c[0] ^= key0
        c[2] ^= key1
        for _ in range(10):
            p0 = (M0 * c[0]) & MASK64
            p2 = (M1 * c[2]) & MASK64
            h0, l0 = (p0 >> 32) & MASK32, p0 & MASK32
            h1, l1 = (p2 >> 32) & MASK32, p2 & MASK32
            c = [(h1 ^ c[1] ^ key0) & MASK32, l1,
                 (h0 ^ c[3] ^ key1) & MASK32, l0]
            key0 = (key0 + W0) & MASK32
            key1 = (key1 + W1) & MASK32
        self.buffer = list(c)
        for i in range(4):
            self.counter[i] = (self.counter[i] + 1) & MASK32
            if self.counter[i]:
                break

    def word64(self):
        if not self.buffer:
            self._block()
        lo = self.buffer.pop(0)
        hi = self.buffer.pop(0)
        return (lo | (hi << 32)) & MASK64

    def unit(self):
        return (self.word64() >> 11) * (2.0 ** -53)

    def uniform(self, a, b):
        if not b > a:
            raise ValueError("empty interval")
        value = a + (b - a) * self.unit()
        if value == b:
            value = math.nextafter(b, -math.inf)
        return value

    def randint(self, a, b):
        if b < a:
            raise ValueError("empty integer interval")
        count = b - a + 1
        limit = (MASK64 + 1) // count * count
        while True:
            word = self.word64()
            if word < limit:
                return a + word % count

    def shuffle(self, values):
        for i in range(len(values) - 1, 0, -1):
            j = self.randint(0, i)
            values[i], values[j] = values[j], values[i]

    def normal2(self):
        while True:
            v1 = 2.0 * self.unit() - 1.0
            v2 = 2.0 * self.unit() - 1.0
            s = v1 * v1 + v2 * v2
            if s == 0.0 or s >= 1.0:
                continue
            factor = math.sqrt(-2.0 * _log26(s) / s)
            return v1 * factor, v2 * factor


def sample_root():
    stream = Stream("root")
    for _ in range(128):
        x = stream.uniform(0.0, L_MAP)
        y = stream.uniform(0.0, L_MAP)
        if min(x, y, L_MAP - x, L_MAP - y) <= 0.1 * L_MAP:
            return x, y
    raise RuntimeError("root_generation_failed")


def sample_users():
    centers = []
    for cid in range(10):
        stream = Stream("center", (cid,))
        centers.append((stream.uniform(0.0, L_MAP), stream.uniform(0.0, L_MAP)))
    cluster_count = (9 * 1280 + 5) // 10
    users = []
    for uid in range(1280):
        if uid < cluster_count:
            membership = Stream("membership", (uid,))
            center = centers[membership.randint(0, 9)]
            offset = Stream("offset", (uid,))
            for _ in range(128):
                dx, dy = offset.normal2()
                x = center[0] + 250.0 * dx
                y = center[1] + 250.0 * dy
                if 0.0 <= x <= L_MAP and 0.0 <= y <= L_MAP:
                    users.append((x, y, "cluster", uid))
                    break
            else:
                raise RuntimeError(f"cluster_user_generation_failed:{uid}")
        else:
            scatter_id = uid - cluster_count
            stream = Stream("scatter", (scatter_id,))
            users.append((stream.uniform(0.0, L_MAP), stream.uniform(0.0, L_MAP),
                          "scatter", scatter_id))
    return centers, users


def sample_heights(mode="main"):
    heights = []
    for eid in range(18):
        stream = Stream("height", (eid,))
        xi = stream.unit()
        if mode == "main":
            heights.append(6.0 * (200.0 / 6.0) ** xi)
        else:
            heights.append(200.0 + 300.0 * xi)
    return heights


def box_dims(kind, direction, entity_id=None, heights=None, large=None):
    if kind == "nfz":
        short, long = 1200.0, 2400.0
        top = 1000.0
    else:
        short, long = (1500.0, 3000.0) if large else (1200.0, 2400.0)
        top = heights[entity_id]
    return (short, long, top) if direction == 0 else (long, short, top)


def membership(heights):
    """Return group descriptors and per-kind quadrant quotas."""
    stream = Stream("regions-membership")
    # NFZ: four (0,1) pairs, then four singles with alternating directions.
    nfz_dirs = []
    for _ in range(4):
        nfz_dirs.extend((0, 1))
    start = stream.randint(0, 1)
    singles = [(start + i) % 2 for i in range(4)]
    stream.shuffle(singles)
    nfz_dirs.extend(singles)
    # Entity directions and sizes.
    start = stream.randint(0, 1)
    entity_dirs = [(start + i) % 2 for i in range(18)]
    stream.shuffle(entity_dirs)
    sizes = [0] * 9 + [1] * 9
    stream.shuffle(sizes)
    # NFZ groups 0..7: four pairs, four singles.
    groups = []
    for gid in range(4):
        groups.append({"id": gid, "members": [
            {"kind": "nfz", "id": 2 * gid, "direction": nfz_dirs[2 * gid]},
            {"kind": "nfz", "id": 2 * gid + 1, "direction": nfz_dirs[2 * gid + 1]},
        ]})
    for gid in range(4, 8):
        nfz_id = 8 + (gid - 4)
        groups.append({"id": gid, "members": [
            {"kind": "nfz", "id": nfz_id, "direction": nfz_dirs[nfz_id]}]})
    # Attach entity IDs 0..7 to the eight shuffled NFZ groups.
    group_ids = list(range(8))
    stream.shuffle(group_ids)
    for entity_id in range(8):
        groups[group_ids[entity_id]]["members"].append({
            "kind": "entity", "id": entity_id, "direction": entity_dirs[entity_id],
            "large": sizes[entity_id]})
    # Remaining entity IDs 8..17: three pairs and four singles.
    next_gid = 8
    for pair in ((8, 9), (10, 11), (12, 13)):
        groups.append({"id": next_gid, "members": [
            {"kind": "entity", "id": pair[0], "direction": entity_dirs[pair[0]],
             "large": sizes[pair[0]]},
            {"kind": "entity", "id": pair[1], "direction": entity_dirs[pair[1]],
             "large": sizes[pair[1]]},
        ]})
        next_gid += 1
    for entity_id in (14, 15, 16, 17):
        groups.append({"id": next_gid, "members": [
            {"kind": "entity", "id": entity_id, "direction": entity_dirs[entity_id],
             "large": sizes[entity_id]}]})
        next_gid += 1
    # Quadrant quotas, one multiset per kind.
    quotas = {}
    for kind, count in (("nfz", 12), ("entity", 18)):
        base, remainder = divmod(count, 4)
        order = [0, 1, 2, 3]
        stream.shuffle(order)
        values = [base] * 4
        for i in range(remainder):
            values[order[i]] += 1
        quotas[kind] = values
    for group in groups:
        for member in group["members"]:
            member["dims"] = box_dims(member["kind"], member["direction"],
                                      member.get("id"), heights,
                                      large=member.get("large"))
        group["entity_area"] = sum(m["dims"][0] * m["dims"][1]
                                   for m in group["members"] if m["kind"] == "entity")
    order = sorted(range(len(groups)),
                   key=lambda i: (-groups[i]["entity_area"], groups[i]["id"]))
    return groups, quotas, order


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _overlap_ok(boxes):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            inter = _intersection(boxes[i], boxes[j])
            ox = max(0.0, inter[2] - inter[0])
            oy = max(0.0, inter[3] - inter[1])
            if ox <= 0.0 or oy <= 0.0:
                return False
            ratio = ox * oy / min(_area(boxes[i]), _area(boxes[j]))
            if not (0.1 - 1e-12 <= ratio <= 0.3 + 1e-12):
                return False
            if ox < 200.0 - 1e-8 or oy < 200.0 - 1e-8:
                return False
    # Connected via positive-area overlap.
    seen = {0}
    frontier = [0]
    while frontier:
        i = frontier.pop()
        for j in range(len(boxes)):
            if j in seen:
                continue
            inter = _intersection(boxes[i], boxes[j])
            if max(0.0, inter[2] - inter[0]) > 0 and max(0.0, inter[3] - inter[1]) > 0:
                seen.add(j)
                frontier.append(j)
    if len(seen) != len(boxes):
        return False
    # Every member keeps at least 40% of its area outside the union of the
    # other members.  For at most three boxes, inclusion-exclusion is exact.
    for i, box in enumerate(boxes):
        others = [b for j, b in enumerate(boxes) if j != i]
        covered = 0.0
        for other in others:
            inter = _intersection(box, other)
            covered += max(0.0, inter[2] - inter[0]) * max(0.0, inter[3] - inter[1])
        if len(others) == 2:
            inter = _intersection(_intersection(box, others[0]), others[1])
            covered -= max(0.0, inter[2] - inter[0]) * max(0.0, inter[3] - inter[1])
        if covered > 0.6 * _area(box) + 1e-6:
            return False
    return True


def build_shape(group, stream):
    members = []
    first = group["members"][0]
    w, h, _ = first["dims"]
    cx = stream.uniform(w / 2.0, L_MAP - w / 2.0)
    cy = stream.uniform(h / 2.0, L_MAP - h / 2.0)
    boxes = [(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)]
    members.append({"member": first, "width": w, "height": h, "center": (cx, cy)})
    for member in group["members"][1:]:
        anchor_i = stream.randint(0, len(members) - 1)
        anchor = members[anchor_i]
        w, h, _ = member["dims"]
        aw, ah = anchor["width"], anchor["height"]
        area_min = min(aw * ah, w * h)
        overlap_area = stream.uniform(0.1, 0.3) * area_min
        lower = max(200.0, overlap_area / min(ah, h))
        upper = min(aw, w, overlap_area / 200.0)
        if lower > upper:
            return None
        ox = stream.uniform(lower, upper)
        oy = overlap_area / ox
        sx = 1.0 if stream.randint(0, 1) else -1.0
        sy = 1.0 if stream.randint(0, 1) else -1.0
        dx = sx * ((aw + w) / 2.0 - ox)
        dy = sy * ((ah + h) / 2.0 - oy)
        cx = anchor["center"][0] + dx
        cy = anchor["center"][1] + dy
        box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        if not (0.0 <= box[0] and box[2] <= L_MAP and 0.0 <= box[1] and box[3] <= L_MAP):
            return None
        boxes.append(box)
        members.append({"member": member, "width": w, "height": h, "center": (cx, cy)})
    if not _overlap_ok(boxes):
        return None
    return members


def _gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _quad(cx, cy):
    return int(cx >= L_MAP / 2.0) + 2 * int(cy >= L_MAP / 2.0)


def entity_contains_user(member, box, users):
    if member["kind"] != "entity":
        return False
    return any(box[0] <= u[0] <= box[2] and box[1] <= u[1] <= box[3] for u in users)


def _inside_root(box, root_xy):
    return box[0] <= root_xy[0] <= box[2] and box[1] <= root_xy[1] <= box[3]


def _subtract_rect(rect, cut):
    """Axis-aligned rectangle difference in the specification's order."""
    x0, y0, x1, y1 = rect
    a, b, c, d = cut
    ix0, iy0 = max(x0, a), max(y0, b)
    ix1, iy1 = min(x1, c), min(y1, d)
    if ix0 >= ix1 or iy0 >= iy1:
        return [rect]
    pieces = []
    if x0 < ix0:
        pieces.append((x0, y0, ix0, y1))
    if ix1 < x1:
        pieces.append((ix1, y0, x1, y1))
    if y0 < iy0:
        pieces.append((ix0, y0, ix1, iy0))
    if iy1 < y1:
        pieces.append((ix0, iy1, ix1, y1))
    return [p for p in pieces if p[2] > p[0] and p[3] > p[1]]


def _subtract_all(rects, cuts):
    out = list(rects)
    for cut in cuts:
        nxt = []
        for rect in out:
            nxt.extend(_subtract_rect(rect, cut))
        out = nxt
        if not out:
            break
    return out


def _shape_local(group, stream):
    shape = build_shape(group, stream)
    if shape is None:
        return None
    # The translation anchor is the largest entity; no entity selects the
    # first member.  Local coordinates are relative to that member's center.
    anchor_i = 0
    anchor_area = -1.0
    for i, m in enumerate(shape):
        if m["member"]["kind"] == "entity":
            area = m["width"] * m["height"]
            if area > anchor_area:
                anchor_area = area
                anchor_i = i
    ax, ay = shape[anchor_i]["center"]
    locals_ = []
    for m in shape:
        cx, cy = m["center"]
        w, h = m["width"], m["height"]
        locals_.append((cx - w / 2.0 - ax, cy - h / 2.0 - ay,
                        cx + w / 2.0 - ax, cy + h / 2.0 - ay))
    return shape, locals_, anchor_i


def _candidate_rect(locals_):
    lo_x, hi_x, lo_y, hi_y = -math.inf, math.inf, -math.inf, math.inf
    for r in locals_:
        lo_x = max(lo_x, -r[0])
        hi_x = min(hi_x, L_MAP - r[2])
        lo_y = max(lo_y, -r[1])
        hi_y = min(hi_y, L_MAP - r[3])
    if lo_x >= hi_x or lo_y >= hi_y:
        return None
    return (lo_x, lo_y, hi_x, hi_y)


def _root_cut(local, root_xy):
    return (root_xy[0] - local[2], root_xy[1] - local[3],
            root_xy[0] - local[0], root_xy[1] - local[1])


def _user_cuts(local, users, bounds=None):
    cuts = []
    for u in users:
        cut = (u[0] - local[2], u[1] - local[3],
               u[0] - local[0], u[1] - local[1])
        if bounds is not None and (cut[2] <= bounds[0] or cut[0] >= bounds[2]
                                   or cut[3] <= bounds[1] or cut[1] >= bounds[3]):
            continue
        cuts.append(cut)
    return cuts


def _split_blocks(rects, locals_):
    """Split at every member-center map-midline threshold."""
    xs = set()
    ys = set()
    for r in locals_:
        cx = (r[0] + r[2]) / 2.0
        cy = (r[1] + r[3]) / 2.0
        xs.add(L_MAP / 2.0 - cx)
        ys.add(L_MAP / 2.0 - cy)
    out = []
    for rect in rects:
        x0, y0, x1, y1 = rect
        xcuts = sorted(x for x in xs if x0 + 1e-9 < x < x1 - 1e-9)
        ycuts = sorted(y for y in ys if y0 + 1e-9 < y < y1 - 1e-9)
        xb = [x0] + xcuts + [x1]
        yb = [y0] + ycuts + [y1]
        for i in range(len(xb) - 1):
            for j in range(len(yb) - 1):
                if xb[i + 1] > xb[i] and yb[j + 1] > yb[j]:
                    out.append((xb[i], yb[j], xb[i + 1], yb[j + 1]))
    return out


def _quota_filter(rects, group, locals_, counts, quotas):
    kept = []
    for rect in rects:
        midx = (rect[0] + rect[2]) / 2.0
        midy = (rect[1] + rect[3]) / 2.0
        trial = {k: list(v) for k, v in counts.items()}
        for m, r in zip(group["members"], locals_):
            cx = midx + (r[0] + r[2]) / 2.0
            cy = midy + (r[1] + r[3]) / 2.0
            trial[m["kind"]][_quad(cx, cy)] += 1
        if all(trial[kind][q] <= quotas[kind][q]
               for kind in ("nfz", "entity") for q in range(4)):
            kept.append(rect)
    return kept


def _gap_cuts(rects, locals_, placed):
    out = list(rects)
    for _, old_boxes in placed:
        for local in locals_:
            rx0, ry0, rx1, ry1 = local
            for a, b, c, d in old_boxes:
                x = a - rx1
                y = b - ry1
                z = c - rx0
                w = d - ry0
                out = _subtract_all(out, [
                    (x - 500.0, y, z + 500.0, w),
                    (x, y - 500.0, z, w + 500.0),
                ])
                if not out:
                    return out
    return out


def _propose_group(group, gid, stream, placed, counts, quotas, root_xy, users):
    shaped = _shape_local(group, stream)
    if shaped is None:
        return None, None, "shape"
    shape, locals_, anchor_i = shaped
    candidate = _candidate_rect(locals_)
    if candidate is None:
        return None, None, "map"
    rects = [candidate]
    anchor_member = group["members"][anchor_i]
    if anchor_member["kind"] == "entity":
        rects = _subtract_all(rects, [_root_cut(locals_[anchor_i], root_xy)])
    for local in locals_:
        rects = _subtract_all(rects, [_root_cut(local, root_xy)])
    if not rects:
        return None, None, "anchor_cut"
    rects = _split_blocks(rects, locals_)
    rects = _quota_filter(rects, group, locals_, counts, quotas)
    if not rects:
        return None, None, "quota"
    rects = _gap_cuts(rects, locals_, placed)
    if not rects:
        return None, None, "gap"
    # User cuts commute with the other set differences.  Applying them after
    # the quota/gap cuts lets us discard users whose cut rectangle misses the
    # surviving block, which is the dominant cost on hard C03-like seeds.
    if anchor_member["kind"] == "entity":
        survived = []
        for rect in rects:
            survived.extend(_subtract_all(
                [rect], _user_cuts(locals_[anchor_i], users, rect)))
        rects = survived
        if not rects:
            return None, None, "user_cut"
    total = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
    pick = stream.unit() * total
    chosen = rects[-1]
    for rect in rects:
        area = (rect[2] - rect[0]) * (rect[3] - rect[1])
        if pick <= area:
            chosen = rect
            break
        pick -= area
    tx = stream.uniform(chosen[0], chosen[2])
    ty = stream.uniform(chosen[1], chosen[3])
    boxes = [(r[0] + tx, r[1] + ty, r[2] + tx, r[3] + ty)
             for r in locals_]
    if any(_inside_root(b, root_xy) for b in boxes):
        return None, None, "final_root"
    if any(entity_contains_user(m["member"], b, users)
           for m, b in zip(shape, boxes)):
        return None, None, "final_user"
    trial = {k: list(v) for k, v in counts.items()}
    for m, b in zip(shape, boxes):
        trial[m["member"]["kind"]][_quad((b[0] + b[2]) / 2.0,
                                          (b[1] + b[3]) / 2.0)] += 1
    if any(trial[kind][q] > quotas[kind][q]
           for kind in ("nfz", "entity") for q in range(4)):
        return None, None, "final_quota"
    if any(_gap(b, other) < 500.0 for b in boxes
           for _, old in placed for other in old):
        return None, None, "final_gap"
    return boxes, shape, "accepted"


def place_groups_backtrack(groups, order, quotas, root_xy, users, heights):
    """20 rounds with 200 proposals/group and at most 32 per visit.

    A failed later group backtracks to the previous accepted group, undoes its
    geometry/quota use, and continues that group's stream.  Proposals and
    stream positions are never rewound; a new round resets the 200 caps but not
    the root, mother users, membership, quotas or heights.
    """
    stats = {}
    def bump(name):
        stats[name] = stats.get(name, 0) + 1
    for round_id in range(20):
        streams = {gid: Stream("regions-placement", (round_id, gid)) for gid in order}
        used = {gid: 0 for gid in order}
        placed = []
        counts = {"nfz": [0, 0, 0, 0], "entity": [0, 0, 0, 0]}

        def add(gid, boxes, shape):
            placed.append((gid, boxes))
            for m, b in zip(shape, boxes):
                counts[m["member"]["kind"]][_quad((b[0] + b[2]) / 2.0,
                                                   (b[1] + b[3]) / 2.0)] += 1

        def undo(gid, boxes, shape):
            placed.pop()
            for m, b in zip(shape, boxes):
                counts[m["member"]["kind"]][_quad((b[0] + b[2]) / 2.0,
                                                   (b[1] + b[3]) / 2.0)] -= 1

        def search(index):
            if index == len(order):
                return True
            gid = order[index]
            group = groups[gid]
            visits = 0
            while used[gid] < 200 and visits < 32:
                visits += 1
                used[gid] += 1
                boxes, shape, reason = _propose_group(
                    group, gid, streams[gid], placed, counts, quotas, root_xy, users)
                if boxes is None:
                    bump(reason)
                    continue
                add(gid, boxes, shape)
                bump("accepted")
                if search(index + 1):
                    return True
                undo(gid, boxes, shape)
                bump("backtrack")
            return False

        if search(0):
            return placed, counts, round_id, stats
    raise RuntimeError("region_placement_exhausted " + json.dumps(stats, sort_keys=True))


def place_groups_exact(groups, order, quotas, root_xy, users, heights):
    """Section 10.4 translation blocks with finite round restarts."""
    stats = {}
    def bump(name):
        stats[name] = stats.get(name, 0) + 1
    for round_id in range(20):
        placed = []
        counts = {"nfz": [0, 0, 0, 0], "entity": [0, 0, 0, 0]}
        ok = True
        for gid in order:
            group = groups[gid]
            stream = Stream("regions-placement", (round_id, gid))
            accepted = None
            for attempt in range(200):
                shaped = _shape_local(group, stream)
                if shaped is None:
                    bump("shape")
                    continue
                shape, locals_, anchor_i = shaped
                candidate = _candidate_rect(locals_)
                if candidate is None:
                    bump("map")
                    continue
                rects = [candidate]
                # Entity anchor: remove root and every mother user.
                anchor_member = group["members"][anchor_i]
                if anchor_member["kind"] == "entity":
                    rects = _subtract_all(rects, [_root_cut(locals_[anchor_i], root_xy)])
                    rects = _subtract_all(rects, _user_cuts(locals_[anchor_i], users))
                # Every member: remove root-covering translations.
                for local in locals_:
                    rects = _subtract_all(rects, [_root_cut(local, root_xy)])
                if not rects:
                    bump("anchor_cut")
                    continue
                # Split by map midlines and enforce quadrant quotas.
                rects = _split_blocks(rects, locals_)
                rects = _quota_filter(rects, group, locals_, counts, quotas)
                if not rects:
                    bump("quota")
                    continue
                # Conservative 500 m bands against already placed groups.
                rects = _gap_cuts(rects, locals_, placed)
                if not rects:
                    bump("gap")
                    continue
                total = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
                pick = stream.unit() * total
                chosen = rects[-1]
                for rect in rects:
                    area = (rect[2] - rect[0]) * (rect[3] - rect[1])
                    if pick <= area:
                        chosen = rect
                        break
                    pick -= area
                tx = stream.uniform(chosen[0], chosen[2])
                ty = stream.uniform(chosen[1], chosen[3])
                boxes = [(r[0] + tx, r[1] + ty, r[2] + tx, r[3] + ty)
                         for r in locals_]
                if any(_inside_root(b, root_xy) for b in boxes):
                    bump("final_root")
                    continue
                if any(entity_contains_user(m["member"], b, users)
                       for m, b in zip(shape, boxes)):
                    bump("final_user")
                    continue
                trial = {k: list(v) for k, v in counts.items()}
                for m, b in zip(shape, boxes):
                    trial[m["member"]["kind"]][_quad((b[0] + b[2]) / 2.0,
                                                      (b[1] + b[3]) / 2.0)] += 1
                if any(trial[kind][q] > quotas[kind][q]
                       for kind in ("nfz", "entity") for q in range(4)):
                    bump("final_quota")
                    continue
                if any(_gap(b, other) < 500.0 for b in boxes
                       for _, old in placed for other in old):
                    bump("final_gap")
                    continue
                accepted = boxes
                break
            if accepted is None:
                ok = False
                break
            for m, b in zip(shape, accepted):
                counts[m["member"]["kind"]][_quad((b[0] + b[2]) / 2.0,
                                                  (b[1] + b[3]) / 2.0)] += 1
            placed.append((gid, accepted))
        if ok:
            return placed, counts, round_id, stats
    raise RuntimeError("region_placement_exhausted " + json.dumps(stats, sort_keys=True))


def place_groups(groups, order, quotas, root_xy, users, heights):
    placed = []  # list of (group_id, boxes)
    counts = {"nfz": [0, 0, 0, 0], "entity": [0, 0, 0, 0]}
    stats = {}
    def bump(name):
        stats[name] = stats.get(name, 0) + 1
    for round_id in range(20):
        placed = []
        counts = {"nfz": [0, 0, 0, 0], "entity": [0, 0, 0, 0]}
        ok = True
        for gid in order:
            group = groups[gid]
            accepted = None
            stream = Stream("regions-placement", (round_id, gid))
            for attempt in range(20):
                shape = build_shape(group, stream)
                if shape is None:
                    bump("shape")
                    continue
                lo_x, hi_x, lo_y, hi_y = -math.inf, math.inf, -math.inf, math.inf
                for m in shape:
                    w, h = m["width"], m["height"]
                    cx, cy = m["center"]
                    lo_x = max(lo_x, w / 2.0 - cx)
                    hi_x = min(hi_x, L_MAP - w / 2.0 - cx)
                    lo_y = max(lo_y, h / 2.0 - cy)
                    hi_y = min(hi_y, L_MAP - h / 2.0 - cy)
                if lo_x > hi_x or lo_y > hi_y:
                    bump("translation_box")
                    continue
                # A coarse deterministic grid replaces purely uniform sampling;
                # it is still a finite rejection construction over valid
                # translations, not the exact section 10.4 area-block split.
                step = 400.0
                nx = max(1, int(math.floor((hi_x - lo_x) / step)) + 1)
                ny = max(1, int(math.floor((hi_y - lo_y) / step)) + 1)
                candidates = []
                for ix in range(nx):
                    tx = min(hi_x, lo_x + ix * step)
                    for iy in range(ny):
                        ty = min(hi_y, lo_y + iy * step)
                        boxes = [(m["center"][0] + tx - m["width"] / 2.0,
                                  m["center"][1] + ty - m["height"] / 2.0,
                                  m["center"][0] + tx + m["width"] / 2.0,
                                  m["center"][1] + ty + m["height"] / 2.0) for m in shape]
                        if any(_inside_root(b, root_xy) for b in boxes):
                            bump(f"g{gid}_root")
                            continue
                        if any(entity_contains_user(m["member"], b, users)
                               for m, b in zip(shape, boxes)):
                            bump(f"g{gid}_user")
                            continue
                        trial = {k: list(v) for k, v in counts.items()}
                        for m, b in zip(shape, boxes):
                            q = _quad((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                            trial[m["member"]["kind"]][q] += 1
                        if any(trial[kind][q] > quotas[kind][q] for kind in ("nfz", "entity")
                               for q in range(4)):
                            bump(f"g{gid}_quota")
                            continue
                        if any(_gap(b, other) < 500.0 for b in boxes
                               for _, old in placed for other in old):
                            bump(f"g{gid}_gap")
                            continue
                        candidates.append((tx, ty, trial))
                if not candidates:
                    bump(f"g{gid}_no_candidate")
                    continue
                # Prefer translations that keep the remaining quadrant quota
                # balanced; otherwise early pairs can exhaust a quadrant and
                # make a later group impossible.
                scores = []
                for tx0, ty0, trial in candidates:
                    score = max(trial[kind][q] / quotas[kind][q]
                                for kind in ("nfz", "entity") for q in range(4))
                    scores.append(score)
                best = min(scores)
                options = [c for c, score in zip(candidates, scores) if score == best]
                tx, ty, _ = options[stream.randint(0, len(options) - 1)]
                boxes = [(m["center"][0] + tx - m["width"] / 2.0,
                          m["center"][1] + ty - m["height"] / 2.0,
                          m["center"][0] + tx + m["width"] / 2.0,
                          m["center"][1] + ty + m["height"] / 2.0) for m in shape]
                accepted = (boxes, shape)
                bump("accepted")
                break
            if accepted is None:
                ok = False
                break
            boxes, shape = accepted
            for m, b in zip(shape, boxes):
                q = _quad((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                counts[m["member"]["kind"]][q] += 1
            placed.append((gid, boxes))
        if ok:
            return placed, counts, round_id, stats
    raise RuntimeError("region_placement_exhausted " + json.dumps(stats, sort_keys=True))


def derive_scene(root_xy, users, heights, placed, count, height_limit, mother_id):
    root_x, root_y = root_xy
    n_cluster = (9 * count + 5) // 10
    n_scatter = count - n_cluster
    cluster = [u for u in users if u[2] == "cluster"][:n_cluster]
    scatter = [u for u in users if u[2] == "scatter"][:n_scatter]
    selected = cluster + scatter
    translated_users = tuple((x - root_x, y - root_y, 0.0) for x, y, _, _ in selected)
    boxes = []
    group_boxes = []
    for gid, members in placed:
        current = []
        for member, rect in zip(next(g for g in groups_for_manifest if g["id"] == gid)["members"], members):
            box = Box((rect[0] - root_x, rect[1] - root_y, 0.0),
                      (rect[2] - root_x, rect[3] - root_y, member["dims"][2]),
                      kind=member["kind"])
            boxes.append(box)
            current.append(box)
        group_boxes.append((gid, current))
    bounds = (-root_x, L_MAP - root_x, -root_y, L_MAP - root_y)
    scene = Scene(
        scene_id=f"{mother_id}-{count}m",
        bounds=bounds, root=(0.0, 0.0, 6.0), launch=(0.0, 0.0, 0.0),
        m=30, users=translated_users, obstacles=tuple(boxes),
        Rc=2000.0, H=height_limit, Q=32, d_safe=30.0, delta=100.0,
    )
    return scene, selected, group_boxes


groups_for_manifest = []


def validate_mother(root_xy, users, groups, placed, quotas, heights, height_mode="main"):
    ledger = {"root_in_map": 0 <= root_xy[0] <= L_MAP and 0 <= root_xy[1] <= L_MAP,
              "users": len(users),
              "cluster_users": sum(1 for u in users if u[2] == "cluster"),
              "scatter_users": sum(1 for u in users if u[2] == "scatter"),
              "groups": len(groups), "placed_groups": len(placed),
              "nfz_boxes": 0, "entity_boxes": 0,
              "quadrants": {"nfz": [0, 0, 0, 0], "entity": [0, 0, 0, 0]},
              "directions": {"nfz": [0, 0], "entity": [0, 0]},
              "entity_sizes": {"small": 0, "large": 0},
              "bounds_ok": True, "group_overlap_ok": True,
              "heights_ok": all((6.0 <= h <= 200.0) if height_mode == "main"
                                else (200.0 <= h <= 500.0) for h in heights),
              "min_group_gap": None, "root_contacts": 0, "entity_user_contacts": 0}
    all_boxes = []
    for gid, boxes in placed:
        group = next(g for g in groups if g["id"] == gid)
        if not _overlap_ok(boxes):
            ledger["group_overlap_ok"] = False
        for member, b in zip(group["members"], boxes):
            ledger[member["kind"] + "_boxes"] += 1
            ledger["directions"][member["kind"]][member["direction"]] += 1
            if member["kind"] == "entity":
                ledger["entity_sizes"]["large" if member.get("large") else "small"] += 1
            ledger["quadrants"][member["kind"]][_quad((b[0] + b[2]) / 2.0,
                                                       (b[1] + b[3]) / 2.0)] += 1
            if not (0.0 <= b[0] and b[2] <= L_MAP and 0.0 <= b[1] and b[3] <= L_MAP):
                ledger["bounds_ok"] = False
            if member["kind"] == "entity":
                for u in users:
                    if b[0] <= u[0] <= b[2] and b[1] <= u[1] <= b[3]:
                        ledger["entity_user_contacts"] += 1
                        break
            if _inside_root(b, root_xy):
                ledger["root_contacts"] += 1
            all_boxes.append((gid, b))
    gaps = []
    for i in range(len(all_boxes)):
        for j in range(i + 1, len(all_boxes)):
            if all_boxes[i][0] == all_boxes[j][0]:
                continue
            gaps.append(_gap(all_boxes[i][1], all_boxes[j][1]))
    ledger["min_group_gap"] = min(gaps) if gaps else None
    ledger["quota_ok"] = ledger["quadrants"] == quotas
    ledger["direction_ok"] = all(abs(v[0] - v[1]) <= 1 for v in ledger["directions"].values())
    ledger["entity_size_ok"] = ledger["entity_sizes"] == {"small": 9, "large": 9}
    ledger["ok"] = (ledger["nfz_boxes"] == 12 and ledger["entity_boxes"] == 18
                    and ledger["cluster_users"] == 1152 and ledger["scatter_users"] == 128
                    and ledger["root_contacts"] == 0 and ledger["entity_user_contacts"] == 0
                    and ledger["quota_ok"] and ledger["direction_ok"]
                    and ledger["entity_size_ok"] and ledger["bounds_ok"]
                    and ledger["group_overlap_ok"] and ledger["heights_ok"]
                    and (ledger["min_group_gap"] is None or
                         ledger["min_group_gap"] >= 500.0))
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("C", "D", "T"), default="C")
    parser.add_argument("--mother", choices=sorted(MOTHERS), default="C01")
    parser.add_argument("--condition", choices=sorted(T_CONDITIONS))
    parser.add_argument("--test", choices=T_TESTS)
    parser.add_argument("--count", type=int, default=None,
                        help="override the registered user count for this mother")
    args = parser.parse_args()
    global MASTER_SEED, PHASE, BLOCK, groups_for_manifest
    if args.role == "C":
        mother_id = args.mother
        config = MOTHERS[mother_id]
        MASTER_SEED = f"joint-reachability/20260926-C-v1/{mother_id}"
        PHASE, BLOCK = "development", 0
        out_base = "c01"
    elif args.role == "D":
        if args.condition is None or args.test is not None:
            parser.error("--role D requires --condition S1..S6 without --test")
        mother_id = f"D{int(args.condition[1:]):02d}"
        config = T_CONDITIONS[args.condition]
        MASTER_SEED = f"joint-reachability/20261103-reg-v1/D/{args.condition}/{mother_id}"
        PHASE, BLOCK = "development", 1
        out_base = "d"
    else:
        if args.condition is None or args.test is None:
            parser.error("--role T requires --condition S1..S6 and --test T01..T06")
        mother_id = f"{args.condition}-{args.test}"
        config = T_CONDITIONS[args.condition]
        MASTER_SEED = (f"joint-reachability/20261103-reg-v1/T/"
                       f"{args.condition}/{args.test}")
        PHASE, BLOCK = "test", int(args.test[1:]) - 1
        out_base = "t"
    count = args.count or config["count"]
    root_xy = sample_root()
    centers, users = sample_users()
    heights = sample_heights(config["height_mode"])
    groups, quotas, order = membership(heights)
    groups_for_manifest = groups
    placed, counts, rounds, place_stats = place_groups_backtrack(
        groups, order, quotas, root_xy, users, heights)
    ledger = validate_mother(root_xy, users, groups, placed, quotas, heights,
                             config["height_mode"])
    if not ledger["ok"]:
        raise RuntimeError(f"{mother_id} validation failed: " + json.dumps(ledger))
    scene, selected, group_boxes = derive_scene(
        root_xy, users, heights, placed, count, config["H"], mother_id)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "outputs" / out_base / f"{mother_id}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    mother = {
        "schema": "c01-mother/v1",
        "mother_id": mother_id,
        "role": args.role,
        "phase": PHASE,
        "block": BLOCK,
        "master_seed": MASTER_SEED,
        "namespace": NAMESPACE,
        "root_untranslated": list(root_xy),
        "cluster_centers": [list(c) for c in centers],
        "users_1280": [{"local": i, "x": u[0], "y": u[1], "pool": u[2], "pool_id": u[3]}
                       for i, u in enumerate(users)],
        "heights": heights,
        "groups": groups,
        "placed": [[gid, [[b[0], b[1], b[2], b[3]] for b in boxes]] for gid, boxes in placed],
        "quotas": quotas,
        "rounds": rounds,
        "placement_stats": place_stats,
        "ledger": ledger,
    }
    (out / "mother.json").write_text(json.dumps(mother, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    manifest = scene.manifest()
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    (out / "scene.json").write_text(canonical, encoding="utf-8")
    physical = json.dumps(manifest["scene"], ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    summary = {
        "schema": "c01-scene/v1",
        "scene_id": scene.scene_id,
        "mother_id": mother_id,
        "role": args.role,
        "phase": PHASE,
        "block": BLOCK,
        "condition": args.condition,
        "master_seed": MASTER_SEED,
        "count": count,
        "H": config["H"],
        "height_mode": config["height_mode"],
        "users": len(scene.users),
        "obstacles": len(scene.obstacles),
        "nfz": sum(1 for b in scene.obstacles if b.kind == "nfz"),
        "entity": sum(1 for b in scene.obstacles if b.kind == "entity"),
        "bounds": list(scene.bounds),
        "root": list(scene.root),
        "scene_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "physical_scene_sha256": hashlib.sha256(physical).hexdigest(),
        "ledger": ledger,
        "prefix": {"cluster": (9 * count + 5) // 10,
                   "scatter": count - (9 * count + 5) // 10},
        "placement": "section 10.4 translation-block subtraction with quota and 500 m cuts; 32-proposal visits with per-group backtracking",
        "limitations": [
            "The whole manifest hash includes backend.platform/machine/python_build; the physical scene payload is the cross-platform identity to compare",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"DIR {out}")


if __name__ == "__main__":
    raise SystemExit(main())
