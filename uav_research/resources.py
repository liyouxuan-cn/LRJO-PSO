"""Measured resource accounting and admission; no claimed OS isolation.

The portable monitor can measure only its own process CPU. A separately
validated cgroup monitor is necessary for aggregate process-tree statistics
and hard enforcement. Offline time remains in the run wall clock. L2 time is
measured only inside explicit execution fragments, not across offline pauses.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import stat
import time
from typing import Callable
import uuid


GIB = 1024 ** 3
HOUR = 3600


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _FileAttributeData(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD),
                    ("created", wintypes.FILETIME), ("accessed", wintypes.FILETIME),
                    ("written", wintypes.FILETIME), ("size_high", wintypes.DWORD),
                    ("size_low", wintypes.DWORD)]

    _file_attributes = ctypes.WinDLL("kernel32").GetFileAttributesExW
    _file_attributes.argtypes = (wintypes.LPCWSTR, ctypes.c_int,
                                 ctypes.POINTER(_FileAttributeData))
    _file_attributes.restype = wintypes.BOOL


class ResourceError(RuntimeError):
    pass


class TimingUncertain(ResourceError):
    pass


@dataclass(frozen=True)
class ResourceLimits:
    ordinary_cpu_seconds: float = 154 * HOUR
    ordinary_wall_seconds: float = 231 * HOUR
    ordinary_output_bytes: int = 96 * GIB
    total_cpu_seconds: float = 168 * HOUR
    total_wall_seconds: float = 252 * HOUR
    memory_peak_bytes: int = 32 * GIB
    total_output_bytes: int = 192 * GIB

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Resource limits must be finite and nonnegative")
        if (self.ordinary_cpu_seconds > self.total_cpu_seconds or
                self.ordinary_wall_seconds > self.total_wall_seconds or
                self.ordinary_output_bytes > self.total_output_bytes):
            raise ValueError("Ordinary limits must fit inside total limits")


@dataclass(frozen=True)
class ResourceUsage:
    cpu_seconds: float
    wall_seconds: float
    l2_seconds: float
    memory_peak_bytes: int | None
    output_bytes: int
    cpu_scope: str
    memory_scope: str


@dataclass(frozen=True)
class Admission:
    allowed: bool
    reasons: tuple[str, ...]
    usage: ResourceUsage
    enforcement: str = "unsupported"


def directory_bytes(directory: str | Path) -> int:
    """Retained files including SQLite WAL, temporaries and snapshots.

    Do not follow symlinks; a run that stores external files must account for
    them separately. Errors propagate rather than silently undercounting.
    """
    pending = [os.fspath(directory)]
    total = 0
    attributes = (_FileAttributeData() if os.name == "nt" and isinstance(pending[0], str)
                  else None)
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                    continue
                # NTFS directory listings may retain an old size while a
                # writer still has the file open (including a SQLite WAL).
                # Query the name itself for current size. Unusual attributes
                # and failed Windows queries retain the standard lstat path.
                if (attributes is not None and _file_attributes(entry.path, 0, attributes)
                        and not attributes.attributes & (stat.FILE_ATTRIBUTE_DIRECTORY
                                                        | stat.FILE_ATTRIBUTE_REPARSE_POINT
                                                        | stat.FILE_ATTRIBUTE_DEVICE)):
                    total += (attributes.size_high << 32) | attributes.size_low
                    continue
                info = os.stat(entry.path, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    if entry.is_dir():  # directory links are excluded
                        continue
                    raise ResourceError("External/symlink output needs explicit accounting")
                total += info.st_size
    return total


class ResourceMonitor:
    """Single-writer local monitor, intended to share the RunLedger owner.

    Saving is explicit and happens at all measurement/admission boundaries.
    A crash can lose CPU since the last sample: exact crash-resistant full-tree
    CPU accounting is unsupported here, and is not silently certified.
    """
    def __init__(self, directory: str | Path, limits: ResourceLimits | None = None, *,
                 wall_clock: Callable[[], float] = time.time,
                 monotonic_clock: Callable[[], float] = time.monotonic,
                 cpu_clock: Callable[[], float] = time.process_time):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "resource-state.json"
        self.limits = limits or ResourceLimits()
        self._wall = wall_clock
        self._mono = monotonic_clock
        self._cpu = cpu_clock
        now, mono, cpu = self._wall(), self._mono(), self._cpu()
        if not all(math.isfinite(x) for x in (now, mono, cpu)):
            raise TimingUncertain("Non-finite clock reading")
        if self.path.exists():
            self._state = json.loads(self.path.read_text(encoding="utf-8"))
            if self._state["limits"] != asdict(self.limits):
                raise ResourceError("Frozen resource limits changed")
            if now < self._state["last_wall"]:
                raise TimingUncertain("Wall clock moved backwards across recovery")
            if self._state["l2_active"]:
                raise TimingUncertain("Interrupted L2 fragment requires original timing evidence")
            self._state["wall_seconds"] += now - self._state["last_wall"]
        else:
            self._state = {"schema": "resource-state/v1", "limits": asdict(self.limits),
                           "start_wall": now, "last_wall": now, "wall_seconds": 0.0,
                           "cpu_seconds": 0.0, "l2_seconds": 0.0, "l2_active": False,
                           "memory_peak_bytes": None, "output_bytes": 0,
                           "cpu_scope": "current_process_only",
                           "memory_scope": "unmeasured"}
        self._last_wall, self._last_mono, self._last_cpu = now, mono, cpu
        self._last_output_scan = None
        self._state["last_wall"] = now
        self._closed = False
        self._save()

    @property
    def capabilities(self) -> dict:
        return {"aggregate_process_cpu": False, "aggregate_memory_peak": False,
                "hard_limits": "unsupported", "cgroup_isolation": "unsupported",
                "crash_cpu_accounting": "unsupported",
                "directory_fsync": os.name != "nt"}

    def _save(self) -> None:
        data = json.dumps(self._state, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
        temp = self.path.with_name(self.path.name + ".tmp-" + uuid.uuid4().hex)
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.path)
        if os.name != "nt":
            fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _advance_clocks(self) -> None:
        if self._closed:
            raise ResourceError("Monitor is closed")
        now, mono, cpu = self._wall(), self._mono(), self._cpu()
        if not all(math.isfinite(x) for x in (now, mono, cpu)):
            raise TimingUncertain("Non-finite clock reading")
        if now < self._last_wall or mono < self._last_mono or cpu < self._last_cpu:
            raise TimingUncertain("Clock/accounting counter moved backwards")
        elapsed = mono - self._last_mono
        self._state["wall_seconds"] += max(now - self._last_wall, elapsed)
        self._state["cpu_seconds"] += cpu - self._last_cpu
        if self._state["l2_active"]:
            self._state["l2_seconds"] += elapsed
        self._last_wall, self._last_mono, self._last_cpu = now, mono, cpu
        self._state["last_wall"] = now

    def sample(self, *, memory_peak_bytes: int | None = None,
               memory_scope: str = "external_measurement",
               output_bytes: int | None = None) -> ResourceUsage:
        # A failed refresh or caller-supplied size must never prime the fast poll.
        self._last_output_scan = None
        self._advance_clocks()
        scanned = output_bytes is None
        if memory_peak_bytes is not None:
            if type(memory_peak_bytes) is not int or memory_peak_bytes < 0:
                raise ValueError("Memory peak must be a nonnegative integer")
            old = self._state["memory_peak_bytes"]
            if old is not None and self._state["memory_scope"] != memory_scope:
                raise ResourceError("Do not merge memory measurements with different scopes")
            self._state["memory_peak_bytes"] = max(old or 0, memory_peak_bytes)
            self._state["memory_scope"] = memory_scope
        if output_bytes is None:
            output_bytes = directory_bytes(self.directory)
        if type(output_bytes) is not int or output_bytes < 0:
            raise ValueError("Output size must be a nonnegative integer")
        self._state["output_bytes"] = output_bytes
        self._save()
        if scanned:
            self._last_output_scan = self._last_mono
        return ResourceUsage(**{key: self._state[key] for key in ResourceUsage.__dataclass_fields__})

    def check(self, *, finalization: bool = False,
              require_complete_accounting: bool = False, **measurements) -> Admission:
        usage = self.sample(**measurements)
        return self._admission(usage, finalization, require_complete_accounting)

    def check_inner(self) -> Admission:
        """Poll ordinary CPU/wall caps during single-writer, read-only L2 work.

        A new query/solve has its own full admission. Between admissions there
        are no ledger writes in this mode. Also rescan the directory at least
        once a second when polled, and on every poll near the output cap.
        """
        self._advance_clocks()
        if (self._last_output_scan is None or self._last_mono - self._last_output_scan >= 1.0
                or self.limits.ordinary_output_bytes - self._state["output_bytes"] <= 1024 ** 2):
            return self.check()
        usage = ResourceUsage(**{key: self._state[key] for key in ResourceUsage.__dataclass_fields__})
        admission = self._admission(usage, False, False)
        return admission if admission.allowed else self.check()

    def _admission(self, usage, finalization, require_complete_accounting):
        limits = self.limits
        reasons = []
        cpu_limit = limits.total_cpu_seconds if finalization else limits.ordinary_cpu_seconds
        wall_limit = limits.total_wall_seconds if finalization else limits.ordinary_wall_seconds
        output_limit = limits.total_output_bytes if finalization else limits.ordinary_output_bytes
        if usage.cpu_seconds >= cpu_limit:
            reasons.append("cpu_limit")
        if usage.wall_seconds >= wall_limit:
            reasons.append("wall_limit")
        if usage.output_bytes >= output_limit:
            reasons.append("output_limit")
        if usage.memory_peak_bytes is not None and usage.memory_peak_bytes >= limits.memory_peak_bytes:
            reasons.append("memory_limit")
        if require_complete_accounting:
            reasons.append("aggregate_accounting_and_enforcement_unsupported")
        return Admission(not reasons, tuple(reasons), usage)

    def start_l2(self) -> None:
        if self._state["l2_active"]:
            raise ResourceError("L2 fragment already active")
        self.sample()
        self._state["l2_active"] = True
        self._save()

    def stop_l2(self) -> None:
        if not self._state["l2_active"]:
            raise ResourceError("No active L2 fragment")
        self.sample()
        self._state["l2_active"] = False
        self._save()

    @contextmanager
    def l2_fragment(self):
        self.start_l2()
        try:
            yield self
        finally:
            self.stop_l2()

    def close(self) -> None:
        if self._closed:
            return
        if self._state["l2_active"]:
            self.stop_l2()
        else:
            self.sample()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class CgroupV2Reader:
    """Read-only adapter; neither creates cgroups nor claims their enforcement.

    Caller must verify run membership, isolation, permissions, and actual hard
    limits independently before treating these as this run's aggregate costs.
    memory.peak includes file cache/kernel accounting; it is not summed RSS.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def sample(self) -> dict:
        def fields(name):
            return {line.split()[0]: int(line.split()[1])
                    for line in (self.path / name).read_text().splitlines()}
        try:
            cpu = fields("cpu.stat")
            return {"supported": True, "enforcement": "unverified",
                    "membership": "unverified",
                    "cpu_seconds": cpu["usage_usec"] / 1_000_000,
                    "memory_current_bytes": int((self.path / "memory.current").read_text()),
                    "memory_peak_bytes": int((self.path / "memory.peak").read_text()),
                    "memory_stat": fields("memory.stat"),
                    "memory_scope": "cgroup_including_page_cache_and_kernel"}
        except (OSError, KeyError, ValueError) as exc:
            return {"supported": False, "enforcement": "unsupported", "reason": str(exc)}


# Explicit name for callers that prefer the lifecycle term used in the specs.
ResourceTracker = ResourceMonitor
