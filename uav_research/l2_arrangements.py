"""Fixed raw groups, finite joint arrangements and saved L2 tie orders.

This module creates local constraints; it never certifies a deployment. All
positions retain permanent slots, and trees are witnesses for the current
external layout rather than extra formal L3 outputs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import combinations
import math

from .auxiliary import exact_token
from .geometry import distance
from .model import canonical_json, position_order, validate_candidate
from .network import communication


TIE_POLICY = "l2-tie-order/20261115-v0"


class ArrangementError(RuntimeError):
    pass


def _layout(record):
    return {"u": list(record["u"]), "positions": deepcopy(record["positions"])}


def _hex(value):
    if type(value) is float:
        if not math.isfinite(value):
            raise ArrangementError("Non-finite random identity")
        return (0.0 if value == 0.0 else value).hex()
    if isinstance(value, (tuple, list)):
        return [_hex(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _hex(v) for k, v in value.items()}
    return value


def _finite(x):
    if not math.isfinite(x):
        raise ArrangementError("Non-finite arrangement calculation")
    return x


def _old_tree(source):
    cert = source["projection"]["bfs"] if "projection" in source else source["receipt"]["certificates"]["bfs_tree"]
    return {"depth": {str(i): cert["depth"].get(str(i)) for i, on in enumerate(source["u"]) if on},
            "parent": {str(i): cert["parent"].get(str(i)) for i, on in enumerate(source["u"]) if on}}


def modification_count(scene, raw, candidate, members, delta_move=0.001):
    changed = [i for i in members if distance(raw["positions"][i], candidate["positions"][i]) > delta_move]
    return {"count": len(changed), "slots": changed, "delta_move": delta_move}


def build_group_plan(scene, raw, source, k0=3, rho=0.8):
    """Build connected components only from raw's certified separation failures."""
    validate_candidate(scene, raw["u"], raw["positions"])
    projection=raw.get("projection")
    status=projection["formal_status"] if projection else raw["receipt"]["status"]
    if status == "implementation_error":
        raise ArrangementError("Error receipts cannot form physical groups")
    if type(k0) is not int or k0 < 1 or not 0 < rho <= 1:
        raise ValueError("Invalid modification policy")
    m, u = scene.m, raw["u"]
    pair_count = m*(m-1)//2
    enabled = [i for i in range(m) if u[i]]
    edges, adjacent = [], {i: set() for i in enabled}
    if projection:
        if (projection["sep_feedback_scope"] != "complete_all_permanent_pairs"
                or projection["active_slots"] != enabled):
            raise ArrangementError("Incomplete physical projection")
        positive_pairs=[item["pair"] for item in projection["sep_pairs"] if item["value"]>0]
        flags={str(i):[name for name, value in (
            ("hover",projection["hover_by_slot"][str(i)]["value"]),
            ("path",projection["path_by_slot"][str(i)]["value"]),
            ("network",projection["net_by_slot"][str(i)]["value"])) if value>0] for i in enabled}
    else:
        # Compatibility for direct mathematical tests. Production episode
        # inputs use the trusted caller's minimal projection, never this full
        # receipt path or its user/goal fields.
        values=raw["receipt"]["violation_feedback"]["values"]
        if len(values) != 3*m + pair_count+1:
            raise ArrangementError("Incomplete physical feedback")
        positive_pairs=[list(pair) for offset,pair in enumerate(combinations(range(m),2)) if values[m+offset]>0]
        flags={str(i):[name for name,value in (
            ("hover",values[i]),("path",values[m+pair_count+i]),
            ("network",values[2*m+pair_count+i])) if value>0] for i in enabled}
    for i,j in positive_pairs:
        if i<j:
            if not u[i] or not u[j]:
                raise ArrangementError("Closed slot in separation feedback")
            edges.append([i,j]); adjacent[i].add(j); adjacent[j].add(i)
        else:
            raise ArrangementError("Noncanonical physical separation pair")
    components, seen, fixed = [], set(), []
    for i in enabled:
        if i in seen:
            continue
        if not adjacent[i] and not flags[str(i)]:
            fixed.append(i); seen.add(i); continue
        todo, group = [i], []
        while todo:
            node = todo.pop()
            if node in seen: continue
            seen.add(node); group.append(node)
            todo.extend(sorted(adjacent[node]-seen, reverse=True))
        group.sort()
        depths = [_old_tree(source)["depth"].get(str(k))
                  for k in group if source["u"][k]]
        depths = [d for d in depths if d is not None]
        n = len(group)
        components.append({"members": group, "n": n,
            "max_modified": min(n,max(k0,math.ceil(rho*n))),
            "raw_conflict_edges": [edge for edge in edges if edge[0] in group],
            "raw_single_flags": {str(k):flags[str(k)] for k in group},
            "old_min_depth": min(depths) if depths else None,
            "nearest_root": min(distance(raw["positions"][k],scene.root) for k in group)})
    components.sort(key=lambda g:(g["old_min_depth"] is None,
        g["old_min_depth"] if g["old_min_depth"] is not None else 0,
        g["nearest_root"],g["members"][0]))
    for rank, group in enumerate(components):
        group.update(group_id=rank, order=rank)
    if sorted(fixed+[i for g in components for i in g["members"]]) != enabled:
        raise ArrangementError("Raw partition is not exhaustive and disjoint")
    return {"groups": components, "fixed_slots": fixed, "enabled_slots": enabled,
            "raw_identity": exact_token(_layout(raw)), "k0": k0, "rho": rho}


def build_groups(scene, source, raw, k0=3, rho=0.8):
    return build_group_plan(scene,raw,source,k0,rho)["groups"]


def _tie_context(visit):
    prefix = _hex([TIE_POLICY, visit["run_seed"], visit["scene_hash"], visit["episode_identity"],
                   [visit["group"]["group_id"], visit["group"]["members"]], visit["directory_environment"]])
    # The old identity is one JSON list followed by the label and the tied ids.
    # Cache exactly its immutable leading bytes, including the joining comma.
    hasher = hashlib.sha256((canonical_json(prefix)[:-1] + ",").encode("utf-8"))
    return prefix, hasher


def _tie_order(visit, label, candidates, tie_context, share_context):
    """Sort exact priorities; one PCG64 permutation per nontrivial tie block."""
    import numpy as np
    candidates = sorted(candidates,key=lambda c:(tuple(c["priority"]),tuple(c["id"])))
    result, begin = [], 0
    while begin < len(candidates):
        end = begin+1
        while end < len(candidates) and candidates[end]["priority"] == candidates[begin]["priority"]:
            end += 1
        block = candidates[begin:end]
        if len(block) > 1:
            prefix, hasher = tie_context
            suffix = _hex([label, [candidate["id"] for candidate in block]])
            identity = prefix + suffix
            stored = next((x for x in visit["random_orders"] if x["identity"] == identity),None)
            if stored is None:
                rng_hash = hasher.copy()
                rng_hash.update(canonical_json(suffix)[1:].encode("utf-8"))
                seed = int.from_bytes(rng_hash.digest()[:16],"big")
                rng = np.random.Generator(np.random.PCG64(seed))
                initial = deepcopy(rng.bit_generator.state)
                permutation = rng.permutation(len(block)).tolist()
                stored = {"identity":identity if share_context else deepcopy(identity),
                          "canonical_candidates":[x["id"] for x in block],
                          "permutation":permutation,"initial_state":initial,
                          "final_state":deepcopy(rng.bit_generator.state)}
                visit["random_orders"].append(stored)
            block = [block[i] for i in stored["permutation"]]
        result.extend(block); begin = end
    return result


def face_candidates(scene, point, box):
    result = []
    for axis in range(3):
        lo, hi = scene.hover_lower[axis]-scene.tau_geom,scene.hover_upper[axis]+scene.tau_geom
        for side in (-1,1):
            if side < 0:
                threshold = math.nextafter(box.lower[axis]-scene.tau_geom,-math.inf)
                usable = threshold >= lo
                gap = max(0.0,point[axis]-threshold)
            else:
                threshold = math.nextafter(box.upper[axis]+scene.tau_geom,math.inf)
                usable = threshold <= hi
                gap = max(0.0,threshold-point[axis])
            if usable:
                result.append({"id":[axis,side],"axis":axis,"side":side,
                               "threshold":_finite(threshold),"priority":[_finite(gap)]})
    return result


def separation_candidates(scene, p, q):
    difference = [_finite(float(p[a])-float(q[a])) for a in range(3)]
    length = distance(p,q)
    directions = []
    if length > 0:
        unit = [x/length for x in difference]
        directions.extend([unit,[-x for x in unit]])
    for axis in range(3):
        for sign in (-1.0,1.0):
            unit = [0.0]*3; unit[axis]=sign; directions.append(unit)
    unique, result = set(), []
    for direction in directions:
        direction = [0.0 if x == 0.0 else _finite(x) for x in direction]
        key=tuple(direction)
        if key in unique: continue
        unique.add(key)
        dot = (direction[0]*difference[0]+direction[1]*difference[1])+direction[2]*difference[2]
        gap = _finite(max(0.0,scene.d_safe-scene.tau_dist-dot))
        result.append({"id":direction,"direction":direction,"priority":[gap]})
    return result


def tree_identity(parents):
    return exact_token([[int(i),parents[i]] for i in sorted(parents,key=int)])


def validate_tree(scene, parents, group, protected, positions):
    """Return actual structure verdict; long edges involving variables are allowed."""
    parent_map={int(i):p for i,p in parents.items()}
    group=set(group); required=group | set(protected)
    nodes={-1,*parent_map}
    if not required <= nodes:
        return {"valid":False,"reason":"missing_required_node","depth":{}}
    if -1 in parent_map:
        return {"valid":False,"reason":"root_has_parent","depth":{}}
    depths={-1:0}
    for child in sorted(parent_map):
        trail, cursor=[],child
        while cursor not in depths:
            if cursor in trail:
                return {"valid":False,"reason":"cycle","depth":{}}
            if cursor not in parent_map or parent_map[cursor] not in nodes:
                return {"valid":False,"reason":"not_rooted","depth":{}}
            trail.append(cursor); cursor=parent_map[cursor]
        depth=depths[cursor]
        for item in reversed(trail):
            depth+=1; depths[item]=depth
    if any(depths[i]>scene.H for i in required):
        return {"valid":False,"reason":"hop_limit","depth":{str(k):v for k,v in depths.items()}}
    for child,parent in parent_map.items():
        if child in group or parent in group:
            continue
        a=scene.root if child==-1 else positions[child]
        b=scene.root if parent==-1 else positions[parent]
        if distance(a,b)>scene.Rc+scene.tau_dist:
            return {"valid":False,"reason":"fixed_edge_absent","depth":{str(k):v for k,v in depths.items()}}
    return {"valid":True,"reason":None,"depth":{str(k):v for k,v in depths.items()}}


def _reference(scene, raw, current, members, slot):
    return scene.root if slot == -1 else (raw["positions"][slot] if slot in members else current["positions"][slot])


def _parent_candidates(scene,raw,current,visit,child,nodes,tie_context,share_context):
    members=set(visit["group"]["members"])
    old=visit["old_tree"]["parent"].get(str(child),"not-enabled")
    if old is None: old=-1
    output=[]
    for parent in sorted(nodes):
        if parent==child: continue
        a,b=_reference(scene,raw,current,members,child),_reference(scene,raw,current,members,parent)
        length=distance(a,b)
        if child not in members and parent not in members and length>scene.Rc+scene.tau_dist:
            continue
        output.append({"id":[parent],"parent":parent,
                       "priority":[max(0.0,length-(scene.Rc+scene.tau_dist)),0 if parent==old else 1]})
    return _tie_order(visit,["parent",child],output,tie_context,share_context)


def copy_arrangement_progress(visit):
    """Snapshot mutable cursors for the episode, sharing its read-only catalogue data."""
    progress = visit.copy()
    progress["parents"] = visit["parents"].copy()
    # Construction appends these records; advancing never edits their contents.
    for key in ("growth", "random_orders", "tried", "advances"):
        if key in visit:
            progress[key] = visit[key].copy()
    progress["items"] = [
        {**item, "adopted": item["adopted"].copy(),
         "pending": [pending.copy() for pending in item["pending"]]}
        for item in visit["items"]
    ]
    return progress


def create_visit(scene,raw,source,current,group,*,run_seed,episode_identity,
                 scene_hash=None,checkpoint=None,persist=None,communication_report=None,
                 budget_check=None, _share_catalogs=False):
    """Freeze current external context and build each finite directory once."""
    members=sorted(group["members"])
    active=[i for i,on in enumerate(raw["u"]) if on]
    if current["u"] != raw["u"] or not set(members)<=set(active):
        raise ArrangementError("L2 visit changed raw activation or group membership")
    validate_candidate(scene,current["u"],current["positions"])
    # Never let call IDs, display names, progress cursors or source velocity
    # become random salt. The supplied episode identity has this small schema.
    allowed={"pid","episode_ordinal","raw_content_key","source_content_key"}
    if set(episode_identity)-allowed:
        raise ArrangementError("Episode random identity contains nonpermitted metadata")
    environment={"raw":_layout(raw),"entry":_layout(current),"members":members,
                 "old_tree":_old_tree(source),"scene_hash":scene_hash or scene.config_hash}
    identity=exact_token(environment)
    if checkpoint is not None:
        visit=deepcopy(checkpoint)
        if visit["environment_identity"]!=identity or visit["episode_identity"]!=episode_identity or visit["run_seed"]!=run_seed:
            raise ArrangementError("GroupVisit original environment changed")
    else:
        visit={"schema":"l2-group-visit/20261115-v1","group":deepcopy(group),
               "run_seed":run_seed,"scene_hash":scene_hash or scene.config_hash,
               "episode_identity":deepcopy(episode_identity),"directory_environment":environment,
               "environment_identity":identity,"old_tree":_old_tree(source),
               "phase":"communication","protected":None,"parents":{},"items":[],
               "random_orders":[],"growth":[],"tried":[],"advances":[],
               "tree_checks":0,"unavailable_reason":None}
    tie_context = _tie_context(visit)
    def save(phase=None):
        if phase is not None: visit["phase"]=phase
        if persist:
            persist(copy_arrangement_progress(visit) if _share_catalogs else deepcopy(visit))
    def check():
        if budget_check: budget_check()
    if visit["phase"]=="communication":
        check()
        if communication_report is None:
            report=communication(scene,current["positions"],position_order(scene,current["u"],current["positions"]))
            data=report.to_dict()
        else:
            data=communication_report.to_dict() if hasattr(communication_report,"to_dict") else deepcopy(communication_report)
            if "query_state" in data:
                if data["query_state"]!="complete": raise ArrangementError("Incomplete entry communication report")
                data=data["payload"]
        depth={int(k):v for k,v in data["depth"].items()}
        parent={int(k):v for k,v in data["parent"].items()}
        protected=sorted(i for i in active if i not in members and depth[i] is not None and depth[i]<=scene.H)
        parents={}
        for i in protected:
            child=i
            while child!=-1:
                if str(child) in parents: break
                p=parent[child]
                p=-1 if p is None else p
                parents[str(child)]=p; child=p
        visit.update(protected=protected,parents=parents,
                     entry_communication={"depth":{str(k):v for k,v in depth.items()},
                                          "parent":{str(k):v for k,v in parent.items()}})
        save("tree_growth")
    while visit["phase"]=="tree_growth":
        check()
        nodes={-1,*map(int,visit["parents"])}
        missing=[i for i in members if i not in nodes]
        if not missing:
            verdict=validate_tree(scene,visit["parents"],members,visit["protected"],current["positions"])
            if not verdict["valid"]: raise ArrangementError("Invalid assembled initial tree: "+verdict["reason"])
            save("directories"); break
        verdict=validate_tree(scene,visit["parents"],[i for i in members if i in nodes],visit["protected"],current["positions"])
        depths={int(k):v for k,v in verdict["depth"].items()}
        edges=[]
        for child in missing:
            old=visit["old_tree"]["parent"].get(str(child),"not-enabled")
            if old is None: old=-1
            for parent in sorted(nodes):
                if depths[parent]+1>scene.H: continue
                gap=max(0.0,distance(_reference(scene,raw,current,members,child),
                                    _reference(scene,raw,current,members,parent))-(scene.Rc+scene.tau_dist))
                edges.append({"id":[child,parent],"child":child,"parent":parent,
                              "priority":[gap,0 if parent==old else 1]})
        edges=_tie_order(visit,["initial_attach",len(visit["growth"])],edges,tie_context,_share_catalogs)
        if not edges:
            visit["unavailable_reason"]="no_structural_tree_attachment"; save("unavailable"); return visit
        chosen=edges[0]
        visit["parents"][str(chosen["child"])]=chosen["parent"]
        visit["growth"].append(chosen)
        save("tree_growth")
    if visit["phase"]=="directories":
        descriptions=[]
        for i in members:
            for b,box in enumerate(scene.obstacles):
                check()
                descriptions.append(("face",["face",i,b],face_candidates(scene,raw["positions"][i],box)))
        for i,j in combinations(active,2):
            check()
            if i in members or j in members:
                descriptions.append(("separation",["sep",i,j],separation_candidates(scene,
                    _reference(scene,raw,current,members,i),_reference(scene,raw,current,members,j))))
        for child in sorted(map(int,visit["parents"])):
            check()
            candidates=_parent_candidates(scene,raw,current,visit,child,{-1,*map(int,visit["parents"])},
                                          tie_context,_share_catalogs)
            descriptions.append(("communication",["parent",child],candidates))
        existing={tuple(item["label"]) for item in visit["items"]}
        for kind,label,candidates in descriptions:
            check()
            if tuple(label) in existing: continue
            candidates=_tie_order(visit,label,candidates,tie_context,_share_catalogs) if kind!="communication" else candidates
            if not candidates:
                visit["unavailable_reason"]="empty_choice_directory"; save("unavailable"); return visit
            selected=0
            if kind=="communication":
                selected=next(i for i,c in enumerate(candidates) if c["parent"]==visit["parents"][str(label[1])])
            visit["items"].append({"kind":kind,"label":label,"candidates":candidates,
                "selected":selected,"cursor":-1 if kind=="communication" else 0,
                "adopted":[selected],"pending":[]})
            save("directories")
        save("complete")
    return visit


def arrangement_identity(visit,fixed_points=()):
    selected=[]
    for item in visit["items"]:
        if item["kind"]!="communication":
            selected.append([item["label"],item["candidates"][item["selected"]]["id"]])
    return exact_token({"environment":visit["environment_identity"],"selected":selected,
                        "tree":visit["parents"],"fixed_points":fixed_points})


def mark_tried(visit,fixed_points=(), *, _identity=None):
    key=arrangement_identity(visit,fixed_points) if _identity is None else _identity
    if key not in visit["tried"]: visit["tried"].append(key)
    return key


def prune_axis_conflict_range(arrangement, witness):
    """Advance only catalogue entries which leave a validated contradiction intact.

    Ordinary failure advances one item at a time in catalogue order. Face and
    separation cursors never rewind. A domain bound has no cursor. If every
    contributing face is already at its last alternative, even a different
    admissible parent tree cannot resolve the two bounds in this visit.
    """
    items = arrangement["items"]
    bounds = {tuple(witness[name + "_label"]): (side, witness[name])
              for name, side in (("lower", 1), ("upper", -1))}
    if not witness["lower"] > witness["upper"]:
        raise ArrangementError("Range pruning requires a strict conflict")
    faces = {label for label in bounds if label[0] == "face"}
    mutable = []
    found = set()
    for index, item in enumerate(items):
        label = tuple(item["label"])
        if label not in faces:
            continue
        candidate = item["candidates"][item["selected"]]
        if (item["kind"] != "face" or label[1] != witness["slot"]
                or candidate["axis"] != witness["axis"]
                or (candidate["side"], candidate["threshold"]) != bounds[label]
                or item["selected"] != item["cursor"]):
            raise ArrangementError("Conflict evidence differs from the selected face")
        found.add(label)
        if item["cursor"] + 1 < len(item["candidates"]):
            mutable.append(index)
    if found != faces or not faces:
        raise ArrangementError("Missing selected face for a coordinate contradiction")
    # Only mutable ordinary cursors are needed to expand this certificate.
    # They refer to the immutable catalogue bound to environment_identity.
    start = {"parents": arrangement["parents"].copy(), "items": [
        [v["cursor"], v["selected"], v["adopted"].copy(), deepcopy(v["pending"])]
        if v["kind"] == "communication" else [v["cursor"], v["selected"]]
        for v in items]}
    proof = {"witness": deepcopy(witness), "ranges": [], "tail_exhausted": not mutable}
    if not mutable:
        return {**proof, "start": start}
    for item in items[:mutable[0]]:
        if item["kind"] == "communication":
            # Structural rechecks may change traversal order. Leave them to
            # the normal controller if a catalogue uses a different ordering.
            break
        first = item["cursor"] + 1
        last = len(item["candidates"]) - 1
        if first > last:
            continue
        proof["ranges"].append({"label": list(item["label"]), "first": first, "last": last})
        item["adopted"].extend(range(first, last + 1))
        arrangement["advances"].extend(
            {"label": list(item["label"]), "candidate": deepcopy(item["candidates"][i]["id"])}
            for i in range(first, last + 1))
        item["cursor"] = item["selected"] = last
    return {**proof, "start": start} if proof["ranges"] else None


def covered_arrangement_keys(scene, raw, current, arrangement, group, proof, budget_check):
    """Reconstruct exact terminal identities if a later same-entry visit hits its solve cap."""
    trial = copy_arrangement_progress(arrangement)
    trial.update(parents=proof["start"]["parents"].copy(), advances=[], tried=[])
    for item, record in zip(trial["items"], proof["start"]["items"], strict=True):
        item["cursor"], item["selected"] = record[:2]
        if item["kind"] == "communication":
            item["adopted"], item["pending"] = record[2].copy(), deepcopy(record[3])
        else:
            item["adopted"] = list(range(item["cursor"] + 1))
    remaining = sum(span["last"] - span["first"] + 1 for span in proof["ranges"])
    while remaining or proof["tail_exhausted"]:
        if not advance_arrangement(scene, raw, current, trial, budget_check=budget_check):
            if remaining:
                raise ArrangementError("Certified range outlived its catalogue")
            return
        yield exact_token({"entry": current, "group": group, "arrangement": arrangement_identity(trial)})
        if remaining:
            remaining -= 1


def _label_match(label,hint):
    return label==list(hint) or label[0]=="parent" and list(hint)[:2]==label


def _same_numeric_sequence(left, right):
    """The same typed equality as exact_token, without serializing numeric arrays."""
    if type(left) in (list, tuple) and type(right) in (list, tuple):
        return len(left) == len(right) and all(
            _same_numeric_sequence(a, b) for a, b in zip(left, right))
    if type(left) is type(right):
        if type(left) in (int, bool):
            return left == right
        if type(left) is float and math.isfinite(left) and math.isfinite(right):
            return left == right and (left != 0.0 or math.copysign(1, left) == math.copysign(1, right))
    return exact_token(left) == exact_token(right)


def _assert_binding(scene,raw,current,visit, *, _fast=False):
    environment=visit.get("directory_environment")
    if environment is None:
        raise ArrangementError("Missing original GroupVisit environment")
    if _fast and type(environment["raw"]) is dict and set(environment["raw"]) == {"u", "positions"}:
        raw_matches = (_same_numeric_sequence(raw["u"], environment["raw"]["u"])
                       and _same_numeric_sequence(raw["positions"], environment["raw"]["positions"]))
    else:
        raw_matches = exact_token(_layout(raw)) == exact_token(environment["raw"])
    if not raw_matches:
        raise ArrangementError("Frozen raw layout changed")
    if list(current["u"]) != list(raw["u"]):
        raise ArrangementError("Raw activation changed")
    members=visit["group"]["members"]
    for slot in range(scene.m):
        if slot not in members:
            a, b = current["positions"][slot], environment["entry"]["positions"][slot]
            matches = _same_numeric_sequence(a, b) if _fast else exact_token(a) == exact_token(b)
            if not matches:
                raise ArrangementError("Frozen external coordinates changed")


def advance_arrangement(scene,raw,current,visit,preferred_labels=(),*,fixed_points=(),persist=None,budget_check=None,only_preferred=False,
                        _share_catalogs=False, _fast_binding=False):
    """Advance one actual ordinary choice; retain structural skips for new trees."""
    if visit["phase"]!="complete": return False
    _assert_binding(scene,raw,current,visit,_fast=_fast_binding)
    hints=list(preferred_labels)
    preferred=[i for i,item in enumerate(visit["items"]) if any(_label_match(item["label"],h) for h in hints)]
    order=preferred if only_preferred else preferred+[i for i in range(len(visit["items"])) if i not in preferred]
    def save():
        if persist:
            persist(copy_arrangement_progress(visit) if _share_catalogs else deepcopy(visit))
    while True:
        progressed=False
        for item_index in order:
            if budget_check: budget_check()
            item=visit["items"][item_index]
            if item["kind"]!="communication":
                candidate_index=item["cursor"]+1
                if candidate_index>=len(item["candidates"]): continue
                item["cursor"]=item["selected"]=candidate_index
                item["adopted"].append(candidate_index)
                visit["advances"].append({"label":deepcopy(item["label"]),"candidate":deepcopy(item["candidates"][candidate_index]["id"])})
                progressed=True; save(); break
            child=item["label"][1]
            tree=tree_identity(visit["parents"])
            retry=sorted((p for p in item["pending"] if p["last_tree"]!=tree),key=lambda p:p["index"])
            candidates=[(p["index"],p) for p in retry]
            candidates.extend((i,None) for i in range(item["cursor"]+1,len(item["candidates"])))
            for candidate_index,pending in candidates:
                if budget_check: budget_check()
                if pending is None: item["cursor"]=candidate_index
                parent=item["candidates"][candidate_index]["parent"]
                if candidate_index in item["adopted"] or parent==visit["parents"][str(child)]:
                    if pending in item["pending"]: item["pending"].remove(pending)
                    save(); continue
                changed=deepcopy(visit["parents"]); changed[str(child)]=parent
                verdict=validate_tree(scene,changed,visit["group"]["members"],visit["protected"],current["positions"])
                visit["tree_checks"]+=1
                if not verdict["valid"]:
                    if verdict["reason"] in ("cycle","hop_limit"):
                        if pending is None:
                            pending={"index":candidate_index,"last_tree":tree,"reason":verdict["reason"]}
                            item["pending"].append(pending)
                        else: pending.update(last_tree=tree,reason=verdict["reason"])
                    save(); continue
                if pending in item["pending"]: item["pending"].remove(pending)
                item["adopted"].append(candidate_index); item["selected"]=candidate_index
                visit["parents"]=changed
                visit["advances"].append({"label":deepcopy(item["label"]),"candidate":[parent]})
                progressed=True; save(); break
            if progressed: break
        if not progressed: return False
        if arrangement_identity(visit,fixed_points) not in visit["tried"]:
            return True


def build_problem(scene,raw,current,visit,fixed_points=(), *, _fast_binding=False, _identity=None):
    if visit["phase"]!="complete":
        raise ArrangementError("Cannot assemble an unavailable/incomplete arrangement")
    _assert_binding(scene,raw,current,visit,_fast=_fast_binding)
    members=visit["group"]["members"]
    blocks=[]
    for item in visit["items"]:
        candidate=item["candidates"][item["selected"]]
        label=item["label"]
        if item["kind"]=="face":
            blocks.append({"kind":"face","label":deepcopy(label),"slot":label[1],"obstacle":label[2],
                **{k:candidate[k] for k in ("axis","side","threshold")}})
        elif item["kind"]=="separation":
            blocks.append({"kind":"separation","label":deepcopy(label),"i":label[1],"j":label[2],
                           "direction":deepcopy(candidate["direction"]),"minimum":scene.d_safe-scene.tau_dist})
    verdict=validate_tree(scene,visit["parents"],members,visit["protected"],current["positions"])
    if not verdict["valid"]: raise ArrangementError("Selected tree became invalid: "+verdict["reason"])
    for child in sorted(map(int,visit["parents"])):
        parent=visit["parents"][str(child)]
        if child in members or parent in members:
            blocks.append({"kind":"communication","label":["parent",child,parent],
                           "child":child,"parent":parent,"radius":scene.Rc+scene.tau_dist})
    # The temporary point table keeps append/backtrack order, but diagnostic
    # blocks have the specification's independent permanent-slot order.
    fixed_blocks=[]
    for item in fixed_points:
        if isinstance(item,dict):
            slot=item["slot"]; point=item.get("point",item.get("position")); identity=item.get("identity",exact_token(point))
        else:
            slot,point=item[:2]; identity=exact_token(point)
        if slot not in members: raise ArrangementError("Temporary fixed point outside group")
        fixed_blocks.append({"kind":"fixed","label":["fixed",slot,identity],"slot":slot,"point":deepcopy(point)})
    blocks.extend(sorted(fixed_blocks,key=lambda block:block["slot"]))
    return {"group":deepcopy(members),"raw_positions":deepcopy(raw["positions"]),
            "current_positions":deepcopy(current["positions"]),"u":list(raw["u"]),
            "protected":deepcopy(visit["protected"]),"bounds":[[a-scene.tau_geom,b+scene.tau_geom]
                for a,b in zip(scene.hover_lower,scene.hover_upper)],"blocks":blocks,
            "environment_identity":visit["environment_identity"],
            "arrangement_identity":arrangement_identity(visit,fixed_points) if _identity is None else _identity}
