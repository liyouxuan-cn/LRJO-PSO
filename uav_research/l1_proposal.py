"""Frozen L1 mixed proposal, with resumable generation and no formal evaluation.

The independent purpose streams, call shapes and arithmetic order follow
02 sections 6, 7 and 12.  Saving a generation checkpoint never certifies it.
Only the host may submit the sealed raw candidate to L3.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Callable

from .geometry import distance
from .model import canonical_json, digest, position_order, validate_candidate
from .network import communication


PROPOSAL_POLICY = "factor-scheduled-pso/20261104-v7"
PURPOSES = frozenset({
    "init_menu", "init_witness_menu", "factor_partition", "pbest_uniform",
    "leader_tournament", "pso_independent", "zero_step_kick", "mask_inherit",
    "anchor_object_reset",
})


class ProposalError(RuntimeError):
    """Invalid numerical/state provenance; never an ordinary search failure."""


def _content_hex(value):
    """All purpose content keys share the binary64-hex normalization rule."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite random content key")
        return (0.0 if value == 0.0 else value).hex()
    if isinstance(value, (list, tuple)):
        return [_content_hex(item) for item in value]
    if isinstance(value, dict):
        return {key: _content_hex(item) for key, item in value.items()}
    return value


def rng_identity(scene_hash, run_seed, t, pid, purpose, content_key, attempt):
    if type(scene_hash) is not str or not scene_hash:
        raise ValueError("A frozen full scene fingerprint is required")
    if type(run_seed) is not int:
        raise ValueError("run_seed must be an integer")
    if purpose not in PURPOSES:
        raise ValueError("Unknown frozen L1 random purpose")
    for value in (t, pid, attempt):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("Random stream ordinals must be nonnegative integers or null")
    identity = [scene_hash, run_seed, t, pid, purpose, _content_hex(content_key), attempt]
    canonical_json(identity)  # Reject nonfinite values before deriving a stream.
    return identity


def derive_rng(scene_hash, run_seed, t, pid, purpose, content_key, attempt):
    """02 §12.1: SHA-256 prefix interpreted big-endian, then NumPy PCG64."""
    import numpy as np
    identity = rng_identity(scene_hash, run_seed, t, pid, purpose, content_key, attempt)
    seed = int.from_bytes(hashlib.sha256(canonical_json(identity).encode("utf-8")).digest()[:16],
                          byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed))


def source_content_key(scene, source):
    """Readonly canonical rows; exact binary64 hex values normalize signed zero."""
    from .l1_math import row_key
    order = sorted(range(scene.m), key=lambda i: row_key(scene, source, i))
    result = []
    for i in order:
        pv = [float(x) for x in [*source["positions"][i], *source["velocity"][i]]]
        pv = [0.0 if x == 0.0 else x for x in pv]
        q = [x / scene.tau_key for x in pv]
        if not all(math.isfinite(x) for x in [*pv, *q]):
            raise ProposalError("Nonfinite canonical source content")
        result.append([source["u"][i], [round(x) for x in q], [x.hex() for x in pv]])
    return result


def velocity_limits(scene):
    lo, hi = scene.hover_lower, scene.hover_upper
    widths = [float(b - a) for a, b in zip(lo, hi)]
    vmax = [min(0.15 * width, 0.25 * scene.Rc) for width in widths]
    if any(not math.isfinite(width) or width <= 0 for width in widths):
        raise ProposalError("Invalid hover box widths")
    if any(limit + scene.tau_geom >= width for limit, width in zip(vmax, widths)):
        raise ProposalError("The frozen single-reflection precondition does not hold")
    return vmax


def _closed_box(scene, point):
    """Retain an in-box binary64 value, snapping only existing-tolerance residue."""
    out, snapped = [], []
    for axis, (value, lo, hi) in enumerate(zip(point, scene.hover_lower, scene.hover_upper)):
        value = float(value)
        if not math.isfinite(value):
            raise ProposalError("Nonfinite newly generated coordinate")
        if value < lo:
            if lo - value > scene.tau_geom:
                raise ProposalError("New coordinate below hover box beyond tolerance")
            value = float(lo)
            snapped.append(axis)
        elif value > hi:
            if value - hi > scene.tau_geom:
                raise ProposalError("New coordinate above hover box beyond tolerance")
            value = float(hi)
            snapped.append(axis)
        out.append(value)
    return out, snapped


def reflect_once(scene, point):
    reflected = []
    for value, lo, hi in zip(point, scene.hover_lower, scene.hover_upper):
        if not math.isfinite(value):
            raise ProposalError("Nonfinite PSO coordinate before reflection")
        reflected.append(2.0 * lo - value if value < lo
                         else 2.0 * hi - value if value > hi else float(value))
    final, snapped = _closed_box(scene, reflected)
    return {"reflected": reflected, "snapped_axes": snapped, "position": final}


def reflect_closed_form(scene, point):
    reflected, remainders = [], []
    for value, lo, hi in zip(point, scene.hover_lower, scene.hover_upper):
        if not math.isfinite(value):
            raise ProposalError("Nonfinite reset coordinate before reflection")
        width = hi - lo
        remainder = (value - lo) % (2.0 * width)
        # This is the prescribed binary64 form, not the equivalent branches.
        answer = (lo + width) - abs(remainder - width)
        remainders.append(remainder)
        reflected.append(answer)
    final, snapped = _closed_box(scene, reflected)
    return {"remainders": remainders, "reflected": reflected,
            "snapped_axes": snapped, "position": final}


def anchor_graph(scene, positions, slots, *, version=0):
    """Distance/BFS-only graph; it grants no geometry or service certification."""
    mask = [int(i in slots) for i in range(scene.m)]
    order = position_order(scene, mask, positions)
    report = communication(scene, positions, order)
    nodes, eligible = [], []
    for node, p in zip(report.node_order, report.node_positions):
        depth = report.depth[node]
        entry = {"slot": node, "position": list(p), "depth": depth,
                 "neighbors": list(report.adjacency[node])}
        nodes.append(entry)
        if depth is None or depth > scene.H - 1:
            continue
        center = [min(hi, max(lo, x))
                  for x, lo, hi in zip(p, scene.hover_lower, scene.hover_upper)]
        radius = scene.Rc - distance(center, p)
        if not all(math.isfinite(x) for x in [*center, radius]):
            raise ProposalError("Nonfinite eligible-anchor geometry")
        if radius >= 0.0:
            eligible.append({"slot": node, "position": list(p), "depth": depth,
                             "center": center, "radius": radius})
    return {"version": version, "nodes": nodes, "eligible": eligible,
            "pair_distances_computed": len(nodes) * (len(nodes) - 1) // 2}


def reset_point(scene, anchor, uniforms):
    """A single stored draw, including zero-radius and empty-anchor branches."""
    if len(uniforms) != 3 or any(not math.isfinite(float(x)) or not 0 <= x < 1
                                 for x in uniforms):
        raise ProposalError("Reset uniforms must be finite and in [0,1)")
    values = [float(x) for x in uniforms]
    if anchor is None:
        before = [lo + (hi - lo) * u for lo, hi, u in
                  zip(scene.hover_lower, scene.hover_upper, values)]
        final, snapped = _closed_box(scene, before)
        return {"mode": "no_eligible_anchor", "before_reflection": before,
                "reflected": list(before), "snapped_axes": snapped,
                "position": final, "actual_edge_length": None}
    radius, center = anchor["radius"], anchor["center"]
    if not math.isfinite(radius) or radius < 0:
        raise ProposalError("Invalid saved anchor radius")
    if radius == 0.0:
        before = list(center)
        final, snapped = _closed_box(scene, before)
        reflection = {"reflected": list(before), "snapped_axes": snapped, "position": final}
    else:
        u1, u2, u3 = values
        direction_z = 2.0 * u1 - 1.0
        phi = (2.0 * math.pi) * u2
        r = radius * (u3 ** (1.0 / 3.0))
        horizontal = math.sqrt(1.0 - direction_z * direction_z)
        direction = [horizontal * math.cos(phi), horizontal * math.sin(phi), direction_z]
        before = [c + r * d for c, d in zip(center, direction)]
        reflection = reflect_closed_form(scene, before)
    edge = distance(reflection["position"], anchor["position"])
    if not math.isfinite(edge) or edge > scene.Rc + scene.tau_dist:
        raise ProposalError("Reset point failed its actual-anchor distance check")
    return {"mode": "anchor_ball", "before_reflection": before,
            **reflection, "actual_edge_length": edge}


def _validate_source(scene, source):
    validate_candidate(scene, source["u"], source["positions"])
    v = source.get("velocity")
    if not isinstance(v, (tuple, list)) or len(v) != scene.m:
        raise ProposalError("Source requires every slot's stored velocity")
    vmax = velocity_limits(scene)
    for i, row in enumerate(v):
        if len(row) != 3 or any(not math.isfinite(float(x)) for x in row):
            raise ProposalError("Invalid source velocity")
        if not source["u"][i] and any(x != 0 for x in row):
            raise ProposalError("Inactive source velocity must be zero")
        if any(abs(x) > limit for x, limit in zip(row, vmax)):
            raise ProposalError("Source velocity exceeds the frozen limits")


def generate_proposal(scene, source, hist, group_archive, *, run_seed, t, pid,
                      episode_ordinal, scene_hash, omega=0.7, c_learn=1.5,
                      checkpoint=None, persist: Callable[[dict], None] | None = None,
                      persist_live=False, protect_connected_reset=False):
    """Generate/resume one raw without L3, L2, acceptance, or a formal FE.

    ``persist`` receives an independent JSON-compatible state at each completed
    draw/stage/slot/point boundary.  Pass that state back as ``checkpoint`` after
    interruption.  A completed checkpoint returns its original sealed result.
    The host must retain the original source and round-frozen reference lists.
    The single-writer round-end host may borrow the live state synchronously
    with ``persist_live``; it retains the complete sealed result at return.
    """
    import numpy as np
    from .l1_math import align_reference, crowding_distances, is_formal, record_key, row_key

    _validate_source(scene, source)
    if type(t) is not int or t < 0 or type(pid) is not int or pid < 0:
        raise ValueError("Invalid update coordinates")
    if type(episode_ordinal) is not int or episode_ordinal < 0:
        raise ValueError("Invalid original raw-start ordinal")
    if not math.isfinite(omega) or not math.isfinite(c_learn):
        raise ValueError("Nonfinite frozen PSO coefficients")
    if type(protect_connected_reset) is not bool:
        raise ValueError("protect_connected_reset must be a boolean")
    personal = sorted(hist, key=lambda x: record_key(scene, x))
    group = sorted(group_archive, key=lambda x: record_key(scene, x))
    if not personal or not group or not all(is_formal(x) for x in [*personal, *group]):
        raise ProposalError("Round-frozen personal and group references must be formally feasible")
    content = source_content_key(scene, source)
    frozen = {"policy": PROPOSAL_POLICY, "scene_hash": scene_hash, "run_seed": run_seed,
              "t": t, "pid": pid, "episode_ordinal": episode_ordinal,
              "omega": float(omega), "c_learn": float(c_learn),
              "source_digest": digest(source), "hist_digest": digest(personal),
              "group_digest": digest(group), "source_content_key": content}
    if protect_connected_reset:
        frozen["reset_connectivity_guard"] = "retain-connected-inherited/v1"
    if checkpoint is None:
        order = sorted(range(scene.m), key=lambda i: row_key(scene, source, i))
        state = {"schema": "l1-proposal-checkpoint/v1", "frozen": frozen,
                 "phase": "references", "source": deepcopy(source),
                 "trace": {"source_order": order,
                           "active_order": [i for i in order if source["u"][i]],
                           "streams": {}, "graph_updates": 0,
                           "graph_pair_distances": 0}, "raw": None}
    else:
        state = deepcopy(checkpoint)
        if state.get("schema") != "l1-proposal-checkpoint/v1" or state.get("frozen") != frozen:
            raise ProposalError("Generation checkpoint does not match original source/references/config")
        if digest(state.get("source")) != frozen["source_digest"]:
            raise ProposalError("Saved source was changed")
    trace = state["trace"]

    def save(next_phase):
        state["phase"] = next_phase
        if persist is not None:
            persist(state if persist_live else deepcopy(state))

    def stream(purpose):
        entries = trace["streams"]
        if purpose not in entries:
            rng = derive_rng(scene_hash, run_seed, t, pid, purpose, content, episode_ordinal)
            entries[purpose] = {
                "identity": rng_identity(scene_hash, run_seed, t, pid, purpose, content,
                                         episode_ordinal),
                "initial_state": deepcopy(rng.bit_generator.state),
                "final_state": deepcopy(rng.bit_generator.state)}
        else:
            rng = derive_rng(scene_hash, run_seed, t, pid, purpose, content, episode_ordinal)
            rng.bit_generator.state = deepcopy(entries[purpose]["final_state"])
        return rng

    def consumed(purpose, rng):
        trace["streams"][purpose]["final_state"] = deepcopy(rng.bit_generator.state)

    while state["phase"] != "complete":
        phase = state["phase"]
        if phase == "references":
            rng = stream("pbest_uniform")
            pi = int(rng.integers(0, len(personal), size=None, dtype=np.int64, endpoint=False))
            consumed("pbest_uniform", rng)
            rng = stream("leader_tournament")
            draws = rng.integers(0, len(group), size=2, dtype=np.int64, endpoint=False).tolist()
            consumed("leader_tournament", rng)
            crowds = crowding_distances(scene, group)
            a, b = draws
            winner = a if (crowds[a] > crowds[b] or
                           crowds[a] == crowds[b] and
                           record_key(scene, group[a]) <= record_key(scene, group[b])) else b
            trace["references"] = {
                "personal_index": pi, "leader_draws": draws, "leader_index": winner,
                "personal_call_id": personal[pi]["call_id"],
                "leader_call_id": group[winner]["call_id"],
                "crowding": ["infinity" if math.isinf(x) else x for x in crowds]}
            state["pbest"] = deepcopy(personal[pi])
            state["leader"] = deepcopy(group[winner])
            save("align")
        elif phase == "align":
            trace["personal_alignment"] = align_reference(scene, source, state["pbest"])
            trace["leader_alignment"] = align_reference(scene, source, state["leader"])
            save("pso_draw")
        elif phase == "pso_draw":
            rng = stream("pso_independent")
            trace["pso_uniforms"] = rng.random(size=(2, scene.m, 3), dtype=np.float64).tolist()
            consumed("pso_independent", rng)
            save("pso_apply")
        elif phase == "pso_apply":
            positions = deepcopy(source["positions"])
            prop_velocity = [[0.0, 0.0, 0.0] for _ in range(scene.m)]
            reflected_rows = []
            vmax = velocity_limits(scene)
            p_align, g_align = trace["personal_alignment"], trace["leader_alignment"]
            r = trace["pso_uniforms"]
            for row, slot in enumerate(trace["active_order"]):
                before = []
                for axis in range(3):
                    p = float(source["positions"][slot][axis])
                    dp = float(p_align["aligned_positions"][slot][axis]) - p if p_align["aligned_u"][slot] else 0.0
                    dg = float(g_align["aligned_positions"][slot][axis]) - p if g_align["aligned_u"][slot] else 0.0
                    movement = ((omega * float(source["velocity"][slot][axis])
                                 + (c_learn * r[0][row][axis]) * dp)
                                + (c_learn * r[1][row][axis]) * dg)
                    if not math.isfinite(movement):
                        raise ProposalError("Nonfinite proposed PSO velocity")
                    movement = min(vmax[axis], max(-vmax[axis], movement))
                    prop_velocity[slot][axis] = movement
                    before.append(p + movement)
                result = reflect_once(scene, before)
                positions[slot] = result["position"]
                reflected_rows.append({"slot": slot, "before_reflection": before, **result})
            trace["pso_velocity"] = prop_velocity
            trace["pso_reflections"] = reflected_rows
            trace["kick_pre_zero"] = bool(trace["active_order"]) and all(
                positions[i] == list(source["positions"][i])
                for i in trace["active_order"])
            state["working_positions"] = positions
            save("kick_draw")
        elif phase == "kick_draw":
            if not trace["kick_pre_zero"]:
                trace["kick"] = {"triggered": False, "complete": True}
                save("mask_draw")
                continue
            rng = stream("zero_step_kick")
            k = len(trace["active_order"])
            row = int(rng.integers(0, k, size=None, dtype=np.int64, endpoint=False))
            axis = int(rng.integers(0, 3, size=None, dtype=np.int64, endpoint=False))
            sign = int(rng.integers(0, 2, size=None, dtype=np.int64, endpoint=False))
            uniform = float(rng.random(size=None, dtype=np.float64))
            consumed("zero_step_kick", rng)
            trace["kick"] = {"triggered": True, "complete": False, "row": row,
                             "slot": trace["active_order"][row], "axis": axis,
                             "sign_draw": sign, "uniform": uniform}
            save("kick_apply")
        elif phase == "kick_apply":
            kick = trace["kick"]
            slot, axis = kick["slot"], kick["axis"]
            lo, hi = scene.hover_lower[axis], scene.hover_upper[axis]
            radius = min(0.05 * scene.Rc, (hi - lo) / 4.0)
            step = (radius * (1.0 + kick["uniform"])) / 2.0
            direction = -1 if kick["sign_draw"] == 0 else 1
            original = state["working_positions"][slot][axis]
            value = original + direction * step
            reversed_once = value < lo or value > hi
            if reversed_once:
                value = original - direction * step
            if not math.isfinite(value) or value < lo or value > hi or value == original:
                raise ProposalError("Single zero-displacement kick did not produce a valid movement")
            state["working_positions"][slot][axis] = value
            kick.update(radius=radius, step=step, reversed_once=reversed_once,
                        original=original, value=value, complete=True)
            save("mask_draw")
        elif phase == "mask_draw":
            rng = stream("mask_inherit")
            trace["inherit_source"] = int(rng.integers(0, 3, size=None, dtype=np.int64, endpoint=False))
            consumed("mask_inherit", rng)
            save("mask_apply")
        elif phase == "mask_apply":
            label = trace["inherit_source"]
            alignment = (None if label == 0 else trace["personal_alignment"]
                         if label == 1 else trace["leader_alignment"])
            inherited_u, positions = [], deepcopy(state["working_positions"])
            for i in range(scene.m):
                enabled = source["u"][i] or (alignment is not None and alignment["aligned_u"][i])
                inherited_u.append(int(bool(enabled)))
                if not source["u"][i]:
                    if enabled:
                        p = alignment["aligned_positions"][i]
                        if p is None:
                            raise ProposalError("An inherited birth lacks its matched reference position")
                        positions[i] = list(p)
                    else:
                        positions[i] = list(source["positions"][i])
            trace["inherited_u"] = list(inherited_u)
            trace["inherited_positions"] = deepcopy(positions)
            state["working_u"] = inherited_u
            state["working_positions"] = positions
            trace["selectors"] = []
            state["selection_cursor"] = 0
            save("reset_select")
        elif phase == "reset_select":
            cursor = state["selection_cursor"]
            if cursor == scene.m:
                trace["deleted_slots"] = [r["slot"] for r in trace["selectors"]
                                          if r["selected"] and not r["enabled"]]
                trace["pending_generation"] = [r["slot"] for r in trace["selectors"]
                                               if r["selected"] and r["enabled"]]
                trace["generated_points"] = []
                state["generation_cursor"] = 0
                save("graph_initial")
                continue
            slot = trace["source_order"][cursor]
            rng = stream("anchor_object_reset")
            selector = float(rng.random(size=None, dtype=np.float64))
            selected = selector < 1.0 / (scene.m + 1)
            on_off = float(rng.random(size=None, dtype=np.float64)) if selected else None
            enabled = on_off < 0.5 if selected else None
            consumed("anchor_object_reset", rng)
            trace["selectors"].append({"slot": slot, "selector": selector,
                                       "selected": selected, "on_off": on_off, "enabled": enabled})
            if selected:
                state["working_u"][slot] = int(enabled)
                if not enabled:
                    state["working_positions"][slot] = list(source["positions"][slot])
            state["selection_cursor"] += 1
            save("reset_select")
        elif phase == "graph_initial":
            selected = {r["slot"] for r in trace["selectors"] if r["selected"]}
            state["graph_slots"] = [i for i in range(scene.m)
                                    if state["working_u"][i] and i not in selected]
            state["graph"] = anchor_graph(scene, state["working_positions"], state["graph_slots"], version=0)
            trace["graph_updates"] += 1
            trace["graph_pair_distances"] += state["graph"]["pair_distances_computed"]
            trace["initial_graph"] = deepcopy(state["graph"])
            save("point_draw")
        elif phase == "point_draw":
            cursor = state["generation_cursor"]
            if cursor == len(trace["pending_generation"]):
                save("seal")
                continue
            slot = trace["pending_generation"][cursor]
            rng = stream("anchor_object_reset")
            eligible = state["graph"]["eligible"]
            index = int(rng.integers(0, len(eligible), size=None, dtype=np.int64, endpoint=False)) if eligible else None
            uniforms = rng.random(size=3, dtype=np.float64).tolist()
            consumed("anchor_object_reset", rng)
            state["point_pending"] = {"slot": slot, "graph_version": state["graph"]["version"],
                                      "eligible": deepcopy(eligible), "anchor_index": index,
                                      "anchor": deepcopy(eligible[index]) if eligible else None,
                                      "uniforms": uniforms, "generated": False, "inserted": False}
            save("point_apply")
        elif phase == "point_apply":
            current = state["point_pending"]
            outcome = reset_point(scene, current["anchor"], current["uniforms"])
            current.update(outcome)
            current["generated"] = True
            state["working_positions"][current["slot"]] = list(outcome["position"])
            save("point_insert")
        elif phase == "point_insert":
            current = state["point_pending"]
            slot = current["slot"]
            if slot not in state["graph_slots"]:
                state["graph_slots"].append(slot)
            state["graph"] = anchor_graph(scene, state["working_positions"], state["graph_slots"],
                                          version=state["graph"]["version"] + 1)
            trace["graph_updates"] += 1
            trace["graph_pair_distances"] += state["graph"]["pair_distances_computed"]
            current["inserted"] = True
            current["graph_after"] = deepcopy(state["graph"])
            trace["generated_points"].append(deepcopy(current))
            del state["point_pending"]
            state["generation_cursor"] += 1
            save("point_draw")
        elif phase == "seal":
            chosen_u, chosen_positions = state["working_u"], state["working_positions"]
            if protect_connected_reset:
                # The last anchor graph contains all active slots after the entire reset.
                # Keep it as the record of the draw even if we submit the inherited layout.
                post = sorted(node["slot"] for node in state["graph"]["nodes"] if node["depth"] is None)
                pre = None
                inherited = trace["inherited_u"]
                if post and any(inherited) and (trace["deleted_slots"] or trace["pending_generation"]):
                    before = trace["inherited_positions"]
                    pre = list(communication(scene, before, position_order(scene, inherited, before)).disconnected)
                    if not pre:
                        chosen_u, chosen_positions = inherited, before
                trace["reset_connectivity_guard"] = {
                    "post_reset_disconnected": post, "pre_reset_disconnected": pre,
                    "restored": pre == [],
                }
            u, positions = list(chosen_u), deepcopy(chosen_positions)
            for i in range(scene.m):
                if not u[i]:
                    positions[i] = list(source["positions"][i])
            validate_candidate(scene, u, positions)
            state["raw"] = {"u": u, "positions": positions,
                            "velocity": [[0.0, 0.0, 0.0] for _ in range(scene.m)]}
            trace["bit_flips"] = sum(a != b for a, b in zip(source["u"], u))
            trace["active_before"] = sum(source["u"])
            trace["active_after"] = sum(u)
            save("complete")
        else:
            raise ProposalError(f"Unknown generation stage: {phase!r}")
    # Enforce serialization here, before a host can start a paid request.
    canonical_json(state)
    return deepcopy(state)
