"""Reproducible small correctness checks, including controlled three-layer repair."""
from __future__ import annotations

import datetime
import io
import json
from pathlib import Path
import sys
import unittest

from .runtime import (configure_single_thread, environment_manifest,
                      fingerprint_sources, CorrectnessRuntime)


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False), encoding="utf-8")


def main():
    configure_single_thread()
    workspace = Path(__file__).resolve().parents[1]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = workspace / "outputs" / "correctness" / stamp
    output.mkdir(parents=True, exist_ok=False)
    environment = environment_manifest()
    sources_before = fingerprint_sources(workspace)
    _write_json(output / "environment.json", environment)
    _write_json(output / "source-manifest.json", sources_before)
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(workspace / "tests"), top_level_dir=str(workspace))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (output / "unittest.log").write_text(log.getvalue(), encoding="utf-8")
    summary = {"schema": "uav-correctness-report/20261115-v1", "purpose": "correctness_only",
               "tests_run": result.testsRun, "failures": len(result.failures),
               "errors": len(result.errors), "skipped": len(result.skipped),
               "versions": environment["versions"], "source_manifest_sha256": sources_before["sha256"],
               "formal_experiments_run": False, "parameter_tuning_run": False,
               "full_size_map_benchmark_run": False, "l1_without_l2_implemented": True,
               "full_three_layer_integration": True, "full_l2_implemented": True,
               "implementation_stage": "first_version_small_correctness_only", "examples": []}
    if not result.wasSuccessful():
        summary["status"] = "FAILED"
        _write_json(output / "report.json", summary)
        print(log.getvalue())
        print(f"FAILED: {output}")
        return 1
    from .model import Scene
    near = Scene(scene_id="analytic-direct-and-all-off", m=1,
                 bounds=(0.,100.,0.,100.), z_max=8.)
    near_dir = output / "direct-and-all-off"
    with CorrectnessRuntime(near_dir, near, max_fe=2) as run:
        direct = run.evaluate([1], [(0.,0.,7.)])
        off = run.evaluate([0], [(0.,0.,6.)])
        assert direct["status"] == "feasible_G" and direct["values"] == {"K":1,"E":9.4,"h_bar":2.}
        assert off["status"] == "violation" and off["values"] == {"K":0,"E":0.,"h_bar":None}
        assert run.ledger.confirmed_fe == 2
        summary["examples"] += [{"name":"direct", "expected":{"K":1,"E":9.4,"h_bar":2.}, "actual":direct["values"]},
                                 {"name":"all_off", "expected":{"K":0,"E":0.,"h_bar":None}, "actual":off["values"]}]
    with CorrectnessRuntime(near_dir, near, max_fe=2) as restored:
        old = restored.read_receipt(0)
        assert old == direct and restored.ledger.confirmed_fe == 2
        assert restored.evaluator.counters["logical_calls"] == 0
        summary["recovery"] = {"original_receipt_equal": True, "formal_FE":2,
                               "new_evaluations_during_recovery":0}
    far = Scene(scene_id="analytic-far-user", m=1,
                bounds=(0.,18000.,0.,10.), z_max=8., users=((18000.,0.,0.),))
    with CorrectnessRuntime(output / "far-user", far, max_fe=1) as run:
        record = run.evaluate([1], [(0.,0.,7.)])
        assert record["status"] == "violation" and record["values"] == {"K":0,"E":9.4,"h_bar":None}
        summary["examples"].append({"name":"far_user", "expected":{"K":0,"E":9.4,"h_bar":None}, "actual":record["values"]})
    from .l1 import L1Config, L1Runtime
    l1_scene = Scene(scene_id="l1-six-particle-small-check", m=1,
                     bounds=(0.,100.,0.,100.), z_max=8.)
    l1_config = L1Config(population=6, max_fe=8, run_seed=17)
    l1_directory = output / "l1-disabled-l2"
    with L1Runtime(l1_directory, l1_scene, config=l1_config) as run:
        l1_result = run.run()
        assert l1_result["C_init"] == 1 and l1_result["formal_FE"] == 8
        assert l1_result["completed_rounds"] == 1 and l1_result["update_count"] == 7
        assert l1_result["partial_round"]["completed"] == [1]
        assert run.state["publication_version"] == run.state["partition_version"] == 1
        assert all(item["l2_admitted"] is False for item in run.state["update_log"])
        summary["l1_check"] = {
            "population": 6, "UAV_slots": 1, "users": 1, "map": "100m_by_100m_thin_height_fixture",
            "initialization_FE": 1, "raw_FE": 7, "full_rounds": 1, "partial_round_commits": 1,
            "pool_size": (run.state["initialization"].get("pool_size")
                          if "pool_size" in run.state["initialization"]
                          else len(run.state["initialization"]["pool"])),
            "stage_switches": run.state["stage_log"],
            "outcomes": [update["outcome"] for update in run.state["update_log"]],
            "K_eval": l1_result["K_eval"], "l2_calls": 0,
            "result": str(l1_directory / "l1-result.json")}
    with L1Runtime(l1_directory, l1_scene, config=l1_config) as resumed:
        assert resumed.run() == l1_result
        assert resumed.evaluator.counters["logical_calls"] == 0
        summary["l1_check"]["recovery_new_evaluations"] = 0
    # Deliberately place two active UAVs too close together. Only the proposal
    # is controlled: initialization, SOCP, all L3 receipts and L1 acceptance
    # use the actual implementation. This is not natural-search evidence.
    from unittest.mock import patch
    from .evaluator import physical_ok
    repair_scene = Scene(scene_id="three-layer-controlled-separation", m=2,
                         bounds=(0.,300.,0.,300.), z_max=100., users=((50.,100.,0.),))
    raw_positions = [[60.,100.,50.],[70.,100.,50.]]
    def collision_proposal(scene, source, hist, group_archive, **options):
        return {"phase":"complete", "raw":{"u":[1,1], "positions":raw_positions,
                "velocity":[[0.,0.,0.],[0.,0.,0.]]},
                "trace":{"fixture":"controlled_collision_not_natural_search"}}
    repair_config = L1Config(population=3, max_fe=4, run_seed=17, l2_enabled=True)
    repair_directory = output / "three-layer-controlled-repair"
    with patch("uav_research.l1_proposal.generate_proposal", side_effect=collision_proposal):
        with L1Runtime(repair_directory, repair_scene, config=repair_config) as run:
            repaired_result = run.run()
            episode = run.state["repair_log"][0]
            update = run.state["update_log"][0]
            particle = run.state["particles"][0]
            assert repaired_result["formal_FE"] == 4 and repaired_result["C_init"] == 1
            assert repaired_result["l2_totals"]["formal_fe"] == 2
            assert update["outcome"] == "REPAIR_ACCEPT" and update["raw_status"] == "violation"
            assert particle["raw_started"] == particle["update_index"] == 1
            assert physical_ok(particle["receipt"])
            assert len(run.state["round"]["pending"]["0"]) == 2
            assert run.state["publication_version"] == 0
            _write_json(repair_directory / "repair-episode.json", episode)
            summary["three_layer_check"] = {
                "fixture":"controlled_collision_not_natural_search", "population":3,
                "UAV_slots":2,"users":1,"map":"300m_by_300m_height_7m_to_100m",
                "initialization_FE":1,"raw_FE":1,"repair_FE":2,"total_FE":4,
                "solver_backend":"real_Clarabel", "raw_positions":raw_positions,
                "accepted_positions":particle["positions"], "accepted_call_id":particle["call_id"],
                "accepted_physical_ok":True,"outcome":update["outcome"],
                "repair_counts":episode["counts"],"repair_elapsed_seconds":episode["elapsed_seconds"],
                "formal_candidates_retained":len(run.state["round"]["pending"]["0"]),
                "particle_updates":1,"complete_rounds_published":0,
                "result":str(repair_directory / "l1-result.json"),
                "episode":str(repair_directory / "repair-episode.json")}
        with L1Runtime(repair_directory, repair_scene, config=repair_config) as resumed:
            assert resumed.run() == repaired_result
            assert resumed.evaluator.counters["logical_calls"] == 0
            summary["three_layer_check"]["recovery_new_evaluations"] = 0
    sources_after = fingerprint_sources(workspace)
    if sources_before != sources_after:
        summary["status"] = "SOURCE_CHANGED_DURING_CHECK"
        _write_json(output / "report.json", summary)
        print(f"Source changed; rerun before claiming verification: {output}")
        return 2
    summary["status"] = "PASSED_WITH_DOCUMENTED_SCOPE"
    summary["limitations"] = ["Small fixtures only; no full-scale timing inference",
                              "Three-layer repair uses a controlled raw proposal, not natural-search efficacy evidence",
                              "Full JSON checkpoints and repeated identity verification remain expensive; no throughput claim",
                              "Linux cgroup/whole-process aggregate accounting not validated",
                              "Power-loss durability and cross-platform equality not established",
                              "Full specification acceptance checklist not exhausted"]
    _write_json(output / "report.json", summary)
    _write_json(workspace / "outputs" / "correctness" / "latest.json", {
        "report": str(output / "report.json"), "status":summary["status"],
        "tests_run":result.testsRun, "source_manifest_sha256":sources_before["sha256"]})
    print(f"PASS: {result.testsRun} checks; 3 analytical examples; L1/L2-off search; real controlled three-layer repair; recovery without reevaluation.")
    print(f"Report: {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
