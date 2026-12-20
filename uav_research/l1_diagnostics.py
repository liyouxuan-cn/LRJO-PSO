"""Read-only complete-population observations from original L3 certificates."""
from itertools import combinations

from .evaluator import physical_ok, kahan
from .l1_math import phys_key, geometry_g, is_formal
from .ledger import canonical_bytes, IntegrityError


def population_snapshot(scene, particles):
    ordered = sorted(particles, key=lambda p: p["pid"])
    if [p["pid"] for p in ordered] != list(range(len(ordered))):
        raise IntegrityError("Noncontiguous pid set in complete-population observation")
    physical = [physical_ok(p["receipt"]) for p in ordered]
    result = {"N": len(ordered), "N_phys_cur": sum(physical),
              "N_feas_cur": sum(is_formal(p) for p in ordered),
              "U_X": len({canonical_bytes(phys_key(scene, p)) for p in ordered}),
              "D_K": len({p["receipt"]["values"]["K"] for p in ordered}),
              "source_call_ids": [p["call_id"] for p in ordered]}
    result["unique_fraction"] = result["U_X"]/len(ordered) if ordered else None
    pair_count = len(ordered)*(len(ordered)-1)//2
    values = {"g": [], "b": [], "s": []}
    counts, depths, served = [], [], []
    if all(physical):
        for p in ordered:
            counts.append(sum(p["u"]))
            certificate = p["receipt"]["certificates"]
            ds = list(certificate["bfs_tree"]["depth"].values())
            histogram = [ds.count(depth) for depth in range(1, scene.H+1)]
            users = {user for user, slot in certificate["flow"]["y"]}
            if sum(histogram) != counts[-1] or len(users) != p["receipt"]["values"]["K"]:
                raise IntegrityError("Population diagnostic disagrees with original certificate")
            depths.append(histogram)
            served.append(users)
        for i, j in combinations(range(len(ordered)), 2):
            g = geometry_g(scene, ordered[i], ordered[j])
            if g is not None:
                values["g"].append(g)
            if counts[i] and counts[j]:
                values["b"].append(sum(abs(a*counts[j]-b*counts[i])
                    for a, b in zip(depths[i], depths[j]))/(2*counts[i]*counts[j]))
            union = served[i] | served[j]
            if union:
                values["s"].append(len(served[i] ^ served[j])/len(union))
    for name, samples in values.items():
        result[name] = kahan(samples)/pair_count if pair_count and len(samples) == pair_count else None
        result[name+"_valid_pairs"] = len(samples)
        result[name+"_reason"] = None if result[name] is not None else (
            "physical_or_certificate_unavailable" if not all(physical) else "empty_denominator_or_no_pairs")
    result["total_pairs"] = pair_count
    return result
