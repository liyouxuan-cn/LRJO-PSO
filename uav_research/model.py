"""Immutable physical inputs, exact identities and candidate format checks.

Source: 01 model; 04 sections 2, 4, 9.1, 11.3 and 13.5.
No random scene generation and no search are performed by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import itertools
import json
import math
import struct
import functools
import importlib.metadata
import platform
import sys
from typing import Any

FEEDBACK_SCHEMA = "uav-violation/20261029-v2"
EVALUATOR_VERSION = "uav-l3/20261115-python-v1"
TOLERANCE_VERSION = "uav-tolerance/20261115-v1"
ENDPOINT_RULE = "nearest-actual-axis-center-plus26-and-independent-source/v1"
META_KEYS = {"scene_id", "config_hash", "evaluator_version", "tolerance_version", "call_id"}


@functools.lru_cache(maxsize=1)
def numeric_backend_identity():
    """Bind actual arithmetic/backend versions, without importing numeric code."""
    packages = {}
    for name in ("numpy", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    return {"python": platform.python_version(), "python_build": sys.version,
            "platform": platform.system(), "machine": platform.machine(),
            "float_mantissa_bits": sys.float_info.mant_dig,
            "float_max_exponent": sys.float_info.max_exp,
            "byteorder": sys.byteorder, **packages}


class InputError(ValueError):
    """Invalid physical data or request format, never a physical violation."""


def number(value: Any) -> float:
    if type(value) not in (int, float):
        raise InputError("expected a plain integer or float, not a boolean")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise InputError("number is not representable as binary64") from exc
    if not math.isfinite(result):
        raise InputError("non-finite binary64 input")
    return result


def positive_integer(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise InputError(f"{name} must be a positive non-boolean integer")
    return value


def valid_string(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeError:
        return False
    return True


def point(value: Any) -> tuple[float, float, float]:
    if type(value) not in (list, tuple) or len(value) != 3:
        raise InputError("point must have exactly three coordinates")
    return tuple(number(x) for x in value)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def strict_json_loads(text: str) -> Any:
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise InputError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj
    def constant(value):
        raise InputError(f"non-finite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Box:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    kind: str = "entity"

    def __post_init__(self):
        object.__setattr__(self, "lower", point(self.lower))
        object.__setattr__(self, "upper", point(self.upper))

    def contains(self, p):
        return all(lo <= x <= hi for lo, x, hi in zip(self.lower, p, self.upper))


@dataclass(frozen=True)
class Scene:
    scene_id: str = "fixture"
    bounds: tuple[float, float, float, float] = (0.0, 18000.0, 0.0, 18000.0)
    z_min: float = 7.0
    z_max: float = 1000.0
    root: tuple[float, float, float] = (0.0, 0.0, 6.0)
    launch: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m: int = 30
    users: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0),)
    obstacles: tuple[Box, ...] = ()
    Rc: float = 2000.0
    H: int = 10
    Q: int = 32
    d_safe: float = 30.0
    delta: float = 100.0
    start_cost: float = 1.0
    alpha_h: float = 1.0
    alpha_up: float = 1.2
    alpha_down: float = 0.8
    access_power: float = 2.0
    access_bandwidth: float = 20e6
    frequency: float = 2.14e9
    light_speed: float = 3e8
    los_a: float = 9.61
    los_b: float = 0.16
    eta_los: float = 1.0
    eta_nlos: float = 20.0
    noise_density: float = -174.0
    noise_figure: float = 9.0
    gamma_min: float = 24.0
    backhaul_power: float = 2.0

    def __post_init__(self):
        if type(self.bounds) not in (list, tuple) or len(self.bounds) != 4:
            raise InputError("bounds must be (xmin,xmax,ymin,ymax)")
        object.__setattr__(self, "bounds", tuple(number(v) for v in self.bounds))
        object.__setattr__(self, "root", point(self.root))
        object.__setattr__(self, "launch", point(self.launch))
        object.__setattr__(self, "users", tuple(point(p) for p in self.users))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        for field in fields(self):
            if field.name not in {"scene_id", "bounds", "root", "launch", "users", "obstacles", "m", "Q", "H"}:
                object.__setattr__(self, field.name, number(getattr(self, field.name)))
        self.validate()

    @property
    def N(self):
        return len(self.users)

    @property
    def D_S(self):
        a, b, c, d = self.bounds
        dx, dy, dz = b-a, d-c, self.z_max-self.z_min
        value = math.sqrt((dx*dx+dy*dy)+dz*dz)
        if not math.isfinite(value) or value <= 0:
            raise InputError("invalid derived scene scale")
        return value

    @property
    def tau_geom(self):
        return 1e-9 * self.D_S

    tau_dist = tau_geom
    tau_key = tau_geom

    @property
    def tau_snr(self):
        return 1e-9

    @property
    def hover_lower(self):
        return (self.bounds[0], self.bounds[2], self.z_min)

    @property
    def hover_upper(self):
        return (self.bounds[1], self.bounds[3], self.z_max)

    def validate(self):
        if not valid_string(self.scene_id):
            raise InputError("invalid scene_id")
        for name in ("m", "Q", "H"):
            positive_integer(getattr(self, name), name)
        positive_integer(self.N, "N")
        xmin, xmax, ymin, ymax = self.bounds
        if not xmin < xmax or not ymin < ymax:
            raise InputError("horizontal bounds must be increasing")
        if not 0 <= self.root[2] < self.z_min < self.z_max or self.z_min <= 0:
            raise InputError("invalid root or hover heights")
        if self.launch != (self.root[0], self.root[1], 0.0):
            raise InputError("launch must be at ground directly below root")
        if not (xmin <= self.root[0] <= xmax and ymin <= self.root[1] <= ymax):
            raise InputError("root outside map")
        positive = ("Rc", "d_safe", "delta", "start_cost", "alpha_h", "alpha_up", "alpha_down",
                    "access_power", "access_bandwidth", "frequency", "light_speed", "los_a", "los_b", "backhaul_power")
        for name in positive:
            if getattr(self, name) <= 0:
                raise InputError(f"{name} must be positive")
        if not self.eta_nlos >= self.eta_los >= 0:
            raise InputError("invalid excess path losses")
        for box in self.obstacles:
            if not isinstance(box, Box) or box.kind not in ("nfz", "entity"):
                raise InputError("invalid obstacle type")
            if not all(a < b for a, b in zip(box.lower, box.upper)) or box.lower[2] != 0:
                raise InputError("obstacle must have positive extent and ground bottom")
            if box.upper[2] > self.z_max or (box.kind == "nfz" and box.upper[2] != self.z_max):
                raise InputError("invalid obstacle height")
            if box.contains(self.root) or box.contains(self.launch):
                raise InputError("root or launch touches closed obstacle")
        for p in self.users:
            if not (xmin <= p[0] <= xmax and ymin <= p[1] <= ymax and p[2] == 0):
                raise InputError("user outside horizontal map or ground plane")
            if any(b.kind == "entity" and b.contains(p) for b in self.obstacles):
                raise InputError("user touches entity")
        if not math.isfinite(self.tau_geom) or self.tau_geom <= 0:
            raise InputError("unrepresentable geometry tolerance")

    def manifest(self):
        return {"scene": asdict(self), "endpoint_rule": ENDPOINT_RULE,
                "feedback_schema": FEEDBACK_SCHEMA, "evaluator_version": EVALUATOR_VERSION,
                "tolerance_version": TOLERANCE_VERSION, "tau_geom": self.tau_geom,
                "tau_dist": self.tau_dist, "tau_key": self.tau_key, "tau_snr": self.tau_snr,
                "navigation": "26-directed/all-visible-source/exact-upper-axes/canonical-dijkstra",
                "arithmetic": "binary64-ordered/exact-integer-flow", "backend": dict(numeric_backend_identity()),
                "full_cache_capacity": 0}

    @property
    def config_hash(self):
        return digest(self.manifest())

    def meta(self, call_id):
        return {"scene_id": self.scene_id, "config_hash": self.config_hash,
                "evaluator_version": EVALUATOR_VERSION, "tolerance_version": TOLERANCE_VERSION,
                "call_id": call_id}

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) - {f.name for f in fields(cls)}:
            raise InputError("unknown scene fields")
        data = dict(value)
        data["obstacles"] = tuple(Box(**b) if isinstance(b, dict) else b for b in data.get("obstacles", ()))
        return cls(**data)


def validate_candidate(scene, u, positions, meta=None):
    # Format and finiteness are checked before slot count and metadata.
    if type(u) not in (tuple, list) or type(positions) not in (tuple, list):
        raise InputError("u and positions must be lists or tuples")
    if any(type(x) is not int or x not in (0, 1) for x in u):
        raise InputError("u must contain integer 0 or 1")
    p = tuple(point(row) for row in positions)
    if len(u) != scene.m or len(p) != scene.m:
        raise InputError("slot count mismatch")
    if meta is not None:
        if type(meta) is not dict or set(meta) != META_KEYS:
            raise InputError("metadata must contain exactly five fields")
        for key in META_KEYS - {"call_id"}:
            if not valid_string(meta[key]):
                raise InputError(f"invalid metadata {key}")
        if type(meta["call_id"]) is not int or meta["call_id"] < 0:
            raise InputError("invalid call_id")
        if meta != scene.meta(meta["call_id"]):
            raise InputError("metadata does not match frozen evaluator")
    return tuple(u), p


def canonical_request(scene, u, positions):
    u, p = validate_candidate(scene, u, positions)
    return {"u": list(u), "positions": [list(p[i] if u[i] else scene.root) for i in range(scene.m)]}


def position_order(scene, u, positions):
    def key(i):
        values = tuple(0.0 if x == 0 else x for x in positions[i])
        quotients = tuple(x/scene.tau_key for x in values)
        if not all(math.isfinite(x) for x in quotients):
            raise ArithmeticError("canonical position key overflow")
        return (tuple(round(x) for x in quotients), values, i)
    return tuple(sorted((i for i in range(scene.m) if u[i]), key=key))


def content_key(scene, u, positions):
    u, p = validate_candidate(scene, u, positions)
    parts = [b"l3-full-result/uav-violation/20261029-v2"]
    parts += [v.encode("utf-8") for v in (scene.scene_id, scene.config_hash, EVALUATOR_VERSION,
                                         TOLERANCE_VERSION, FEEDBACK_SCHEMA)]
    parts.append(bytes(u))
    parts += [struct.pack(">d", value).hex().encode("ascii")
              for i in range(scene.m) if u[i] for value in p[i]]
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def physical_precheck(scene):
    """04 9.1 P1/P2: continuous first-hop necessary conditions, not a grid test."""
    if scene.Rc < scene.z_min - scene.root[2]:
        return {"state": "provably_infeasible", "reasons": ["P1"]}
    components = []
    for axis, (lo, hi) in enumerate(zip(scene.hover_lower, scene.hover_upper)):
        faces = {lo, hi}
        for box in scene.obstacles:
            faces.update(v for v in (box.lower[axis], box.upper[axis]) if lo <= v <= hi)
        faces = sorted(faces)
        items = []
        for i, face in enumerate(faces):
            items.append((face, face, True))
            if i+1 < len(faces):
                items.append((face, faces[i+1], False))
        components.append(items)
    radius2 = scene.Rc * scene.Rc
    if not math.isfinite(radius2):
        raise ArithmeticError("first-hop squared radius overflow")
    for cell in itertools.product(*components):
        rep = tuple(a + (b-a)*0.5 for a, b, _ in cell)
        if any(box.contains(rep) for box in scene.obstacles):
            continue
        offsets, attained = [], True
        for root, (lo, hi, single) in zip(scene.root, cell):
            offsets.append(max(lo-root, 0.0, root-hi))
            attained = attained and (single or lo < root < hi)
        d2 = (offsets[0]*offsets[0]+offsets[1]*offsets[1])+offsets[2]*offsets[2]
        if not math.isfinite(d2):
            raise ArithmeticError("first-hop squared distance overflow")
        if d2 < radius2 or (d2 == radius2 and attained):
            return {"state": "valid", "reasons": []}
    return {"state": "provably_infeasible", "reasons": ["P2"]}
