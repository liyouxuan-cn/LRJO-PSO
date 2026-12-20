"""Strict, CPU-only correctness-run entry point; no search or tuning.

Import this module and call ``configure_single_thread`` before importing any
numeric backend. ``CorrectnessRuntime`` does that automatically when used as
the first numeric entry point. Frozen runs bind exact environment, source and
specification bytes. The portable resource monitor explicitly does not provide
server cgroup isolation or crash-proof aggregate process accounting.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import os
from pathlib import Path
import platform
import sqlite3
import sys
import time
from typing import Any
import uuid

from .ledger import (IdentityConflict, PendingWork, RunLedger, canonical_bytes,
                     _publish)
from .resources import ResourceError, ResourceLimits, ResourceMonitor


EXPECTED_VERSIONS = {"python": "3.12.16", "numpy": "2.5.2", "scipy": "1.18.0",
                     "clarabel": "0.11.1"}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
SPEC_NAMES = ()
_configured_before_import = False


class EnvironmentMismatch(RuntimeError):
    pass


def configure_single_thread() -> dict[str, str]:
    """Set thread requests before numeric imports; do not silently fix late use."""
    global _configured_before_import
    loaded = [name for name in ("numpy", "scipy", "clarabel") if name in sys.modules]
    if loaded and not _configured_before_import:
        raise EnvironmentMismatch(
            "configure_single_thread must run before numeric imports: " + ", ".join(loaded))
    if _configured_before_import and any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
        raise EnvironmentMismatch("Single-thread configuration was changed after setup")
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    _configured_before_import = True
    return {name: os.environ[name] for name in THREAD_VARIABLES}


def assert_versions(observed: dict[str, str]) -> None:
    mismatches = {name: {"expected": version, "observed": observed.get(name)}
                  for name, version in EXPECTED_VERSIONS.items()
                  if observed.get(name) != version}
    if mismatches:
        raise EnvironmentMismatch(f"This environment is not the frozen target: {mismatches}")


def environment_manifest(*, strict_versions: bool = False) -> dict:
    """Read actual installed and imported versions/build details, without timing claims."""
    thread_config = configure_single_thread()
    observed = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "clarabel"):
        try:
            observed[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise EnvironmentMismatch(f"Required package is missing: {package}") from exc
    if strict_versions:
        assert_versions(observed)
    import numpy
    import scipy
    import clarabel
    imported = {"python": platform.python_version(), "numpy": numpy.__version__,
                "scipy": scipy.__version__, "clarabel": clarabel.__version__}
    if strict_versions:
        assert_versions(imported)
    numpy_build, scipy_build = io.StringIO(), io.StringIO()
    with redirect_stdout(numpy_build):
        numpy.show_config()
    with redirect_stdout(scipy_build):
        scipy.show_config()
    return {"schema": "uav-runtime-environment/20261115-v1", "versions": observed,
            "strict_version_match": all(imported.get(k) == v for k, v in EXPECTED_VERSIONS.items()),
            "python_executable": str(Path(sys.executable).resolve()),
            "python_build": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "sqlite_version": sqlite3.sqlite_version,
            "threads_requested": thread_config, "omp_dynamic": os.environ["OMP_DYNAMIC"],
            "mkl_dynamic": os.environ["MKL_DYNAMIC"],
            "numpy_build": numpy_build.getvalue(), "scipy_build": scipy_build.getvalue(),
            "clarabel_max_threads_policy": 1,
            "clarabel_actual_linear_backend": "not_selected_until_a_real_solve",
            "thread_runtime_enforcement": "environment_requests_only",
            "resource_enforcement": "portable_monitor_only_cgroup_unsupported"}


def fingerprint_sources(workspace: str | Path | None = None) -> dict:
    workspace = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    specifications = {}
    for name in SPEC_NAMES:
        path = workspace / name
        specifications[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    implementation = {}
    for path in sorted((workspace / "uav_research").rglob("*.py")):
        implementation[path.relative_to(workspace).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not implementation:
        raise EnvironmentMismatch("No implementation Python sources found")
    manifest = {"specifications": specifications, "implementation": implementation}
    manifest["sha256"] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    return manifest


class CorrectnessRuntime:
    """One immutable, strictly versioned correctness run with real L3 calls.

    ``max_fe`` belongs solely to this explicitly labelled test configuration;
    it neither changes V0 nor starts L1/L2 search. Normal L3 violations, including
    K=0, are saved as observations. Errors and uncertain calls stop new work.
    """
    def __init__(self, directory: str | Path, scene: Any, *, max_fe: int = 4,
                 workspace: str | Path | None = None, fault_hook=None):
        if type(max_fe) is not int or max_fe < 1:
            raise ValueError("Correctness max_fe must be a positive integer")
        self.directory = Path(directory).resolve()
        self.scene = scene
        self.evaluator = None
        self.monitor = None
        self.ledger = None
        self._closed = False
        self._last_budget_check = float("-inf")
        self._session = uuid.uuid4().hex
        self._fault_hook = fault_hook
        environment = environment_manifest()
        if workspace is not None and (Path(workspace).resolve() / "uav_research" / "runtime.py").resolve() != Path(__file__).resolve():
            raise EnvironmentMismatch("Workspace must contain the actually loaded implementation")
        sources = fingerprint_sources(workspace)
        scene.validate()
        self.frozen_config = {
            "schema": "uav-correctness-run/20261115-v1", "purpose": "correctness",
            "search_enabled": False, "tuning_enabled": False,
            "B_max": max_fe, "budget_identity": "independent_correctness_fixture",
            "scene": scene.manifest(), "environment": environment, "sources": sources,
            "resource_limits": ResourceLimits().__dict__, "full_result_cache_capacity": 0}
        try:
            # Initial ledger recovery checks immutable file/envelope structure.
            # Once navigation exists, every receipt is checked again with the
            # bound evaluator before any observation is consumed or committed.
            self.ledger = RunLedger(self.directory, self.frozen_config,
                                    receipt_validator=self._validate_saved_receipt,
                                    fault_hook=fault_hook)
            self.monitor = ResourceMonitor(self.directory)
            self._publish_manifest("run-manifest.json", {
                "run_id": self.ledger.run_id, "frozen_configuration": self.frozen_config,
                "ledger_durability": self.ledger.durability_capabilities,
                "resource_capabilities": self.monitor.capabilities})
            report = self.ledger.recover()
            if report.unknown or report.uncertain or report.errors or report.conflicts:
                self.initial_recovery = report
                return
            # Existing work is allowed to finish under the total resource cap,
            # even if no new FE or ordinary work time remains.
            self._recovery_only = bool(report.pending_receipts or report.pending_commits or
                                       self.ledger.remaining_fe == 0)
            self._check_resources(finalization=self._recovery_only, force=True)
            from .evaluator import Evaluator
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            self.evaluator = Evaluator(scene, check_budget=self._preprocessing_budget_check)
            self.evaluator.publish_preprocessing(self.directory / "preprocessing")
            self._publish_manifest("evaluation-identity.json", self.evaluator.identity)
            self.ledger.record_cost("preprocessing/" + self._session, {
                "category": "preprocessing_and_publication", "kind": "interval",
                "wall_seconds": time.perf_counter() - start_wall,
                "cpu_seconds": time.process_time() - start_cpu,
                "cpu_scope": "current_process_only", "formal_FE": 0})
            self.initial_recovery = self.recover_pending()
        except BaseException:
            self.close()
            raise

    def _publish_manifest(self, filename: str, payload: Any) -> None:
        _publish(self.directory / filename, canonical_bytes(payload))

    def _validate_saved_receipt(self, request: dict, receipt: dict) -> None:
        if self.evaluator is not None:
            self.evaluator.validate_receipt(request["u"], request["positions"], receipt,
                                            expected_meta=request["meta"])

    def _check_resources(self, *, finalization: bool = False, force: bool = False) -> None:
        now = time.monotonic()
        # The graph calls this frequently. Persist at most once per second,
        # plus every formal lifecycle boundary. This is cooperative checking,
        # not a claim that arbitrary native work has a hard one-second bound.
        if force or now - self._last_budget_check >= 1.0:
            report = self.monitor.check(finalization=finalization)
            self._last_budget_check = now
            if not report.allowed:
                raise ResourceError("Resource admission stopped: " + ", ".join(report.reasons))

    def _preprocessing_budget_check(self) -> None:
        self._check_resources(finalization=self._recovery_only)

    def _observation(self, call_id: int) -> dict:
        receipt = self.ledger.get_receipt(call_id)
        return {"kind": "observation", "purpose": "correctness", "call_id": call_id,
                "receipt_sha256": hashlib.sha256(canonical_bytes(receipt)).hexdigest()}

    def recover_pending(self):
        """Finish saved normal observations, never evaluate or invent state."""
        report = self.ledger.recover()
        if report.unknown or report.uncertain or report.errors or report.conflicts:
            return report
        if self.evaluator is None:
            if report.pending_receipts or report.pending_commits:
                raise PendingWork("Bound evaluator unavailable for trusted receipt checks")
            return report
        for call_id in sorted(report.pending_receipts + report.pending_commits):
            self._check_resources(finalization=True, force=True)
            observation = self._observation(call_id)
            if call_id in report.pending_commits:
                if canonical_bytes(self.ledger.get_decision(call_id)) != canonical_bytes(observation):
                    raise IdentityConflict("Correctness recovery accepts only the original observation decision")
                self.ledger.commit(call_id)
            else:
                self.ledger.commit(call_id, observation)
        return self.ledger.recover()

    def evaluate(self, u, positions, purpose: str = "correctness") -> dict:
        if purpose != "correctness":
            raise ValueError("This runtime is restricted to correctness fixtures")
        report = self.recover_pending()
        if not report.can_start_new_work:
            raise PendingWork(f"No new work admitted: {report}")
        if self.evaluator is None:
            raise PendingWork("Run is stopped before evaluator reconstruction")
        self._check_resources(force=True)
        from .model import validate_candidate
        # Validate before normalising inactive placeholders so an invalid
        # inactive coordinate cannot be silently hidden by replacing it.
        u, positions = validate_candidate(self.scene, u, positions, self.scene.meta(0))
        actual_positions = [list(p) if u[i] else list(self.scene.root)
                            for i, p in enumerate(positions)]
        meta = {key: value for key, value in self.scene.meta(0).items() if key != "call_id"}
        call_id = self.ledger.reserve({"u": list(u), "positions": actual_positions,
                                       "meta": meta, "purpose": purpose})
        request = self.ledger.get_request(call_id)
        self.ledger.dispatch(call_id)
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        try:
            result = self.evaluator.evaluate(request["u"], request["positions"], request["meta"],
                                             on_start=lambda: self.ledger.started(call_id))
            self.ledger.publish_receipt(call_id, result)
        finally:
            self.ledger.record_cost(f"formal/{call_id}", {
                "category": "formal_evaluation_and_receipt_publication", "kind": "interval",
                "wall_seconds": time.perf_counter() - start_wall,
                "cpu_seconds": time.process_time() - start_cpu,
                "cpu_scope": "current_process_only", "call_id": call_id})
            self.monitor.sample()
        if result["status"] != "implementation_error":
            self._check_resources(finalization=True, force=True)
            self.ledger.commit(call_id, self._observation(call_id))
        return result

    def read_receipt(self, call_id: int) -> dict:
        if self.evaluator is None:
            raise PendingWork("Stopped run lacks a bound evaluator for complete receipt checks")
        # This is an original-record read, not a call to evaluate or a new FE.
        self._check_resources(finalization=True, force=True)
        return self.ledger.get_receipt(call_id)

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.monitor is not None:
                self.monitor.close()
        finally:
            if self.ledger is not None:
                self.ledger.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
