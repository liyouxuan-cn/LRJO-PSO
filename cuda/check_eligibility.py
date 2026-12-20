"""One-device coverage check before a timed development round."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uav_research.runtime import configure_single_thread


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    configure_single_thread()
    from uav_research.cuda_eligibility import CudaEligibility
    from uav_research.model import Scene
    from uav_research.network import snr, snr_eligibility

    scene = Scene.from_dict(json.loads(args.scene.read_bytes())["scene"])
    points = [[*scene.users[i][:2], 100.0] for i in range(3)]
    slots = [2, 0, 1]
    exact = snr(scene, points[2], scene.users[0])
    thresholds = [scene.gamma_min - scene.tau_snr, exact, math.nextafter(exact, math.inf)]
    backend = CudaEligibility(args.library)
    for threshold in thresholds:
        actual = backend(scene, points, slots, threshold)
        if actual != snr_eligibility(scene, points, slots, threshold):
            raise RuntimeError("Device equality check failed")
    empty = backend(scene, points, [], exact)
    counts = backend.stats()
    if (any(empty) or counts["kernel_calls"] != len(thresholds)
            or counts["verified_pairs"] != len(scene.users) * len(slots) * len(thresholds)
            or counts["scalar_boundary_pairs"] < 2):
        raise RuntimeError("CUDA coverage or boundary checks were not exercised")
    print(json.dumps(counts, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
