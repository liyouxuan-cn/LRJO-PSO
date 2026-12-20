"""Unified single-run CLI for LRJO-PSO, ablation variants, and external baselines.

Supports:
  - Proposed & ablation methods: lrjo-pso, jo-pso, lr-pso, base-pso
  - External baselines: nsga2, coello-mopso, gde3, hwwo-hsa, sao-mpso,
    liu-mpso, afmpso, iw-pso
  - Initialization protocols: native or common (shared 60-FE feasible pool)
  - Execution modes: lightweight in-memory ledger (default, CPU-only) or
    optional full SQLite audit ledger and optional CUDA eligibility library.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter, process_time
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uav_research.runtime import configure_single_thread

INTERNAL_METHODS = {
    "lrjo-pso": "full",
    "jo-pso": "augment-only",
    "lr-pso": "repair-only",
    "base-pso": "off",
}
EXTERNAL_MO = frozenset(("nsga2", "coello-mopso", "gde3", "hwwo-hsa"))
EXTERNAL_PSO = frozenset(("sao-mpso", "liu-mpso", "afmpso", "iw-pso"))
ALL_METHODS = tuple(INTERNAL_METHODS) + tuple(sorted(EXTERNAL_MO)) + tuple(sorted(EXTERNAL_PSO))
COMMON_POPULATIONS = {
    "lrjo-pso": 40, "jo-pso": 40, "lr-pso": 40, "base-pso": 40,
    "nsga2": 60, "coello-mopso": 60, "gde3": 60, "hwwo-hsa": 40,
    "sao-mpso": 30, "liu-mpso": 50, "afmpso": 40, "iw-pso": 40,
}


def build_synthetic_demo_scene():
    """Build a compact 3-D disaster scenario for fast end-to-end verification."""
    from uav_research.model import Box, Scene

    rng = random.Random(2026)
    centers = [(220.0, 200.0), (520.0, 180.0), (260.0, 520.0), (560.0, 540.0)]
    users = []
    for cx, cy in centers:
        for _ in range(10):
            ux = min(780.0, max(20.0, cx + rng.gauss(0.0, 35.0)))
            uy = min(780.0, max(20.0, cy + rng.gauss(0.0, 35.0)))
            users.append((round(ux, 2), round(uy, 2), 0.0))
    obstacles = (
        Box(lower=(330.0, 290.0, 0.0), upper=(430.0, 410.0, 250.0), kind="nfz"),
        Box(lower=(120.0, 330.0, 0.0), upper=(210.0, 420.0, 60.0), kind="entity"),
    )
    return Scene(
        scene_id="synthetic-demo-800m",
        bounds=(0.0, 800.0, 0.0, 800.0),
        z_min=7.0,
        z_max=250.0,
        root=(0.0, 0.0, 6.0),
        launch=(0.0, 0.0, 0.0),
        m=6,
        users=tuple(users),
        obstacles=obstacles,
        Rc=450.0,
        H=4,
        Q=12,
        d_safe=30.0,
        delta=100.0,
    )


def load_scene(scene_path: Path):
    from uav_research.model import Scene

    payload = json.loads(scene_path.read_bytes())
    scene = Scene.from_dict(payload.get("scene", payload))
    scene.validate()
    return scene


def _pareto_front(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    unique: list[tuple[float, float]] = []
    for e, h in sorted(pairs):
        if any(
            abs(e - ue) <= 1e-9 * max(1.0, abs(e), abs(ue)) and abs(h - uh) <= 1e-9
            for ue, uh in unique
        ):
            continue
        unique.append((e, h))
    front: list[tuple[float, float]] = []
    for i, (ei, hi) in enumerate(unique):
        dominated = False
        for j, (ej, hj) in enumerate(unique):
            if i == j:
                continue
            te = 1e-9 * max(1.0, abs(ei), abs(ej))
            th = 1e-9
            if ej <= ei + te and hj <= hi + th and (ej < ei - te or hj < hi - th):
                dominated = True
                break
        if not dominated:
            front.append((ei, hi))
    return front


class WallClockCutoff(RuntimeError):
    """Raised when an optional wall-clock time limit is reached."""


class RunClock:
    def __init__(self, wall_seconds: float | None = None):
        self.origin = perf_counter()
        self.cpu_origin = process_time()
        self.wall_seconds = wall_seconds
        self.cutoff: str | None = None

    def elapsed(self) -> float:
        return perf_counter() - self.origin

    def cpu_elapsed(self) -> float:
        return process_time() - self.cpu_origin

    def check(self) -> None:
        if self.wall_seconds is not None and self.elapsed() >= self.wall_seconds:
            self.cutoff = "wall_seconds_exhausted"
            raise WallClockCutoff(self.cutoff)


class InMemoryLedger:
    """Zero-disk-I/O drop-in ledger preserving exact FE accounting and RNG streams."""

    def __init__(self, directory, frozen_config, *, max_fe=None, receipt_validator=None,
                 fault_hook=None, observer=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.frozen_config = dict(frozen_config)
        self.max_fe = int(max_fe if max_fe is not None else frozen_config.get("B_max", 500))
        self.receipt_validator = receipt_validator
        self.fault_hook = fault_hook
        self.observer = observer
        self.run_id = uuid.uuid4().hex
        self.is_new_run = True
        self._started_count = 0
        self._states: dict[int, str] = {}
        self._committed: set[int] = set()
        self._requests: dict[int, dict] = {}
        self._receipts: dict[int, dict] = {}
        self._decisions: dict[int, dict] = {}
        if observer is not None:
            observer.ledger = self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        pass

    @property
    def durability_capabilities(self):
        return {"mode": "in_memory", "fsync": False}

    @property
    def confirmed_fe(self) -> int:
        return self._started_count

    @property
    def remaining_fe(self) -> int:
        return max(0, self.max_fe - self._started_count)

    def reserve(self, request, *, call_id=None) -> int:
        from uav_research.ledger import IntegrityError

        cid = self._started_count if call_id is None else int(call_id)
        if cid in self._requests:
            return cid
        if self.remaining_fe <= 0 or cid >= self.max_fe:
            raise IntegrityError("FE budget exhausted")
        self._requests[cid] = dict(request)
        self._states[cid] = "RESERVED"
        return cid

    def get_request(self, call_id: int) -> dict:
        return self._requests[int(call_id)]

    def dispatch(self, call_id: int) -> bool:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if self._states.get(cid) != "RESERVED":
            raise PendingWork("Dispatch is allowed only once for an unstarted reservation")
        if self.observer is not None:
            self.observer.clock.check()
        self._states[cid] = "START_UNCERTAIN"
        return True

    def started(self, call_id: int) -> bool:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if self._states.get(cid) not in ("RESERVED", "START_UNCERTAIN"):
            raise PendingWork("Already-started call must not be evaluated twice")
        self._started_count += 1
        self._states[cid] = "UNKNOWN"
        return True

    def record_cost(self, event_key, metrics) -> bool:
        return True

    def cost_history(self):
        return ()

    def publish_receipt(self, call_id: int, receipt) -> bool:
        cid = int(call_id)
        self._receipts[cid] = receipt
        self._states[cid] = "ERROR" if receipt.get("status") == "implementation_error" else "RECEIPT"
        return True

    def get_receipt(self, call_id: int) -> dict:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if cid not in self._receipts:
            raise PendingWork("Missing original receipt")
        return self._receipts[cid]

    def request_for_original_receipt(self, call_id: int, receipt: dict) -> dict:
        return self._requests[int(call_id)]

    def prepare_commit(self, call_id: int, decision) -> bool:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if cid not in self._receipts or self._states.get(cid) == "ERROR":
            raise PendingWork("Only a saved normal receipt can support a commit")
        self._decisions[cid] = decision
        return True

    def commit(self, call_id: int, decision=None) -> bool:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if decision is not None:
            self.prepare_commit(cid, decision)
        if cid not in self._decisions:
            raise PendingWork("Save the original decision before committing")
        if cid in self._committed:
            return False
        self._committed.add(cid)
        if self.observer is not None:
            self.observer.committed(cid)
        return True

    def get_decision(self, call_id: int) -> dict:
        from uav_research.ledger import PendingWork

        cid = int(call_id)
        if cid not in self._decisions:
            raise PendingWork("No decision saved")
        return self._decisions[cid]

    def reconcile_calls(self, *, evaluator=None):
        from uav_research.ledger import RecoveryReport

        cids = sorted(self._states)
        return RecoveryReport(
            self.confirmed_fe,
            self.remaining_fe,
            tuple(c for c in cids if self._states[c] == "RESERVED"),
            tuple(c for c in cids if self._states[c] == "UNKNOWN"),
            tuple(c for c in cids if self._states[c] == "START_UNCERTAIN"),
            tuple(c for c in cids if self._states[c] == "RECEIPT" and c not in self._decisions),
            tuple(c for c in cids if c in self._decisions and c not in self._committed),
            tuple(c for c in cids if self._states[c] == "ERROR"),
            (),
        )

    def recover(self, *, evaluator=None):
        return self.reconcile_calls(evaluator=evaluator)

    def save_snapshot(self, state, arrays=None, *, compact_receipts=False, compress_state=False):
        return "in-memory-noop"

    def load_latest_snapshot(self):
        return None


class TraceObserver:
    def __init__(self, clock: RunClock):
        self.clock = clock
        self.ledger = None
        self.rows: list[dict] = []
        self.best_k = 0
        self.k_init = 0

    def committed(self, call_id: int):
        req = self.ledger.get_request(call_id)
        rec = self.ledger.get_receipt(call_id)
        feas = rec.get("status") == "feasible_G"
        vals = rec.get("values") or {}
        k_call = int(vals["K"]) if feas and vals.get("K") is not None else None
        if k_call is not None and k_call > self.best_k:
            self.best_k = k_call
        if req.get("purpose") == "initialization":
            self.k_init = self.best_k
        self.rows.append({
            "FE": self.ledger.confirmed_fe,
            "call_id": call_id,
            "purpose": req.get("purpose"),
            "status": rec.get("status"),
            "K_call": k_call,
            "K_best": self.best_k,
            "E": vals.get("E") if feas else None,
            "h_bar": vals.get("h_bar") if feas else None,
            "elapsed_s": round(self.clock.elapsed(), 4),
        })


class ExternalObjective:
    """Ledger-backed evaluator adapter shared by all eight external baselines."""

    def __init__(self, scene, ledger, evaluator, clock: RunClock):
        self.scene = scene
        self.ledger = ledger
        self.evaluator = evaluator
        self.clock = clock

    def check(self) -> None:
        self.clock.check()

    def remaining(self) -> int:
        return self.ledger.remaining_fe

    def __call__(self, u, positions, purpose: str):
        from uav_research.ledger import PendingWork
        from uav_research.model import canonical_request

        self.check()
        request = canonical_request(self.scene, u, positions)
        call_id = self.ledger.confirmed_fe
        request.update(meta=self.scene.meta(call_id), purpose=purpose)
        self.ledger.reserve(request, call_id=call_id)
        self.ledger.dispatch(call_id)
        receipt = self.evaluator.evaluate(
            request["u"],
            request["positions"],
            request["meta"],
            on_start=lambda: self.ledger.started(call_id),
        )
        self.ledger.publish_receipt(call_id, receipt)
        if receipt["status"] == "implementation_error":
            raise PendingWork("Evaluator returned an implementation error")
        self.ledger.commit(call_id, {"kind": "external_evaluation", "call_id": call_id, "purpose": purpose})
        return receipt


def make_internal_config(mode_key: str, seed: int, budget: int, population: int, *, use_cuda: bool):
    from uav_research.l1 import L1Config

    repair_enabled = mode_key != "off"
    if repair_enabled:
        cfg = L1Config(
            population=population,
            max_fe=budget,
            run_seed=seed,
            l2_enabled=True,
            checkpoint_initialization=False,
            round_end_snapshots_only=True,
            cuda_init_verified=use_cuda,
            protect_connected_reset=True,
            l2_axis_precheck=True,
            l2_axis_conflict_ranges=True,
            branch_exchange=True,
            l2_site_refinement=False,
            l2_rollback_preflight=False,
            l2_bridge_first=False,
            l2_gap_first=False,
            l2_coverage_first=False,
            l2_selective_repair=False,
            l2_joint_reconnection=True,
            l2_return_policy="first_legal",
            l2_fast_equivalent=True,
            l2_method="v3.1",
            l2_parent_followup=True,
            l2_uncovered_reconnection=True,
        )
    else:
        cfg = L1Config(
            population=population,
            max_fe=budget,
            run_seed=seed,
            l2_enabled=False,
            checkpoint_initialization=False,
            round_end_snapshots_only=True,
            cuda_init_verified=use_cuda,
            protect_connected_reset=True,
            l2_axis_precheck=False,
            l2_axis_conflict_ranges=False,
            branch_exchange=True,
            l2_joint_reconnection=False,
            l2_return_policy="original",
            l2_fast_equivalent=False,
        )
    cfg.validate()
    return cfg


def make_internal_host_type(base_cls, mode_key: str, clock: RunClock):
    class DispatchHost(base_cls):
        def _check(self, finalization=False, force=False):
            if not finalization:
                clock.check()
            return super()._check(finalization=finalization, force=force)

        def _begin_round(self):
            if mode_key != "repair-only":
                return super()._begin_round()
            original = self.config
            self.config = replace(original, l2_joint_reconnection=False)
            try:
                return super()._begin_round()
            finally:
                self.config = original

        def _drive_parent_followup(self):
            if mode_key == "repair-only":
                return True
            return super()._drive_parent_followup()

        def _drive_call(self):
            pending = self.state.get("pending_call")
            if mode_key != "augment-only" or pending is None or pending["kind"] != "raw":
                return super()._drive_call()
            original = self.config
            self.config = replace(original, l2_enabled=False)
            try:
                return super()._drive_call()
            finally:
                self.config = original

    return DispatchHost


def run_single(
    *,
    method: str,
    scene,
    seed: int,
    budget: int = 500,
    start: str = "native",
    wall_seconds: float | None = None,
    population: int | None = None,
    cuda_lib: Path | None = None,
    audit_ledger: bool = False,
    out_dir: Path | None = None,
) -> dict:
    configure_single_thread()
    from uav_research import l1, l1_initialization
    from uav_research.evaluator import Evaluator
    from uav_research.ledger import RunLedger

    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: {', '.join(ALL_METHODS)}")
    if start not in ("native", "common"):
        raise ValueError("start must be 'native' or 'common'")

    gpu = None
    if cuda_lib is not None:
        from uav_research.cuda_eligibility import CudaEligibility
        gpu = CudaEligibility(cuda_lib)

    run_root = (out_dir or Path("outputs") / f"{method}_{scene.scene_id}_s{seed}").resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    clock = RunClock(wall_seconds=wall_seconds)
    observer = TraceObserver(clock)

    class ObservedRunLedger(RunLedger):
        def __init__(self, directory, frozen_cfg, **kwargs):
            self._observer = kwargs.pop("observer", None)
            super().__init__(directory, frozen_cfg, **kwargs)
            if self._observer is not None:
                self._observer.ledger = self

        def commit(self, call_id, decision=None):
            changed = super().commit(call_id, decision)
            if changed and self._observer is not None:
                self._observer.committed(int(call_id))
            return changed

    if method in INTERNAL_METHODS:
        mode_key = INTERNAL_METHODS[method]
        pop_size = int(population or COMMON_POPULATIONS[method])
        cfg = make_internal_config(mode_key, seed, budget, pop_size, use_cuda=gpu is not None)
        host_cls = make_internal_host_type(l1.L1Runtime, mode_key, clock)
        if start == "common":
            from baselines.common_pool import CommonPoolInitializer

            class CommonHost(host_cls):
                def _restore_initializer(self):
                    with patch.object(l1_initialization, "Initializer", CommonPoolInitializer):
                        super()._restore_initializer()

            host_cls = CommonHost

        def make_ledger(directory, frozen_cfg, **kwargs):
            if audit_ledger:
                return ObservedRunLedger(directory, frozen_cfg, max_fe=budget, observer=observer, **kwargs)
            return InMemoryLedger(directory, frozen_cfg, max_fe=budget, observer=observer, **kwargs)

        try:
            with patch.object(l1, "RunLedger", make_ledger):
                host = host_cls(run_root / "run", scene, config=cfg, init_eligibility=gpu)
            with host:
                host.run()
        except WallClockCutoff:
            pass
    else:
        ext_run = (
            __import__("baselines.multiobjective", fromlist=["run"]).run
            if method in EXTERNAL_MO
            else __import__("baselines.pso_variants", fromlist=["run"]).run
        )
        evaluator = Evaluator(scene, check_budget=clock.check)
        frozen = {"B_max": budget, "run_seed": seed, "method": method}
        ledger_ctx = (
            ObservedRunLedger(run_root / "run", frozen, max_fe=budget, observer=observer)
            if audit_ledger
            else InMemoryLedger(run_root / "run", frozen, max_fe=budget, observer=observer)
        )
        with ledger_ctx as ledger:
            objective = ExternalObjective(scene, ledger, evaluator, clock)
            options: dict = {}
            init_end_s = 0.0
            try:
                if start == "common":
                    from baselines.common_pool import run_common_pool

                    records, _ = run_common_pool(
                        scene, evaluator.navigation, seed, objective,
                        objective.check, gpu, run_id=ledger.run_id,
                    )
                    init_end_s = clock.elapsed()
                    options["common_start"] = records[:COMMON_POPULATIONS[method]]
                if method in EXTERNAL_PSO and wall_seconds is not None:
                    denom = max(1.0, float(wall_seconds) - init_end_s)
                    options["progress_fn"] = lambda: min(1.0, max(0.0, (clock.elapsed() - init_end_s) / denom))
                ext_run(method, scene, seed, objective, objective.remaining, objective.check, **options)
            except WallClockCutoff:
                pass

    wall_s = clock.elapsed()
    cpu_s = clock.cpu_elapsed()
    feas_rows = [r for r in observer.rows if r["status"] == "feasible_G" and (r["K_call"] or 0) >= 1]
    k_final = max((r["K_call"] for r in feas_rows), default=0)
    top_pairs = [(r["E"], r["h_bar"]) for r in feas_rows if r["K_call"] == k_final]
    front = _pareto_front(top_pairs) if top_pairs else []
    summary = {
        "method": method,
        "scene_id": scene.scene_id,
        "seed": seed,
        "start_protocol": start,
        "budget_fe": budget,
        "fe_used": len(observer.rows),
        "feasible_evaluations": len(feas_rows),
        "K_init": observer.k_init,
        "K_final": k_final,
        "gain": k_final - observer.k_init,
        "E_min": min((e for e, _ in front), default=None),
        "h_min": min((h for _, h in front), default=None),
        "pareto_front_size": len(front),
        "pareto_front": [{"E": e, "h_bar": h} for e, h in front],
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "stop_reason": clock.cutoff or ("FE_exhausted" if len(observer.rows) >= budget else "completed"),
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_root / "trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in observer.rows) + ("\n" if observer.rows else ""),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    configure_single_thread()
    parser = argparse.ArgumentParser(
        description="Run LRJO-PSO, JO-PSO, ablation variants, or external baselines on 3-D UAV deployment maps."
    )
    parser.add_argument("--method", default="jo-pso", choices=ALL_METHODS, help="Algorithm to execute.")
    parser.add_argument("--map", type=Path, default=None, help="Path to benchmark scene JSON.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run on a fast compact 3-D demo scene.")
    parser.add_argument("--start", default="native", choices=("native", "common"), help="Initialization protocol.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--budget", type=int, default=500, help="Formal evaluation (FE) budget.")
    parser.add_argument("--population", type=int, default=None, help="Override swarm/population size.")
    parser.add_argument("--wall-seconds", type=float, default=None, help="Optional wall-clock cutoff in seconds.")
    parser.add_argument("--cuda-lib", type=Path, default=None, help="Optional compiled CUDA eligibility .so/.dll.")
    parser.add_argument("--audit-ledger", action="store_true", help="Enable full SQLite audit ledger on disk.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for summary.json & trace.jsonl.")
    args = parser.parse_args()

    if args.synthetic_demo:
        scene = build_synthetic_demo_scene()
    elif args.map is not None:
        scene = load_scene(args.map)
    else:
        default_map = ROOT / "data" / "benchmark_maps" / "S1-F01.json"
        scene = load_scene(default_map) if default_map.is_file() else build_synthetic_demo_scene()

    summary = run_single(
        method=args.method,
        scene=scene,
        seed=args.seed,
        budget=args.budget,
        start=args.start,
        wall_seconds=args.wall_seconds,
        population=args.population,
        cuda_lib=args.cuda_lib,
        audit_ledger=args.audit_ledger,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
