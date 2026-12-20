"""Optional CUDA backend for the initialization coverage mask with a full CPU oracle."""
from __future__ import annotations

import ctypes as ct
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .network import snr, snr_eligibility


class _DeviceInfo(ct.Structure):
    _fields_ = [("name", ct.c_char * 256), ("pci", ct.c_char * 32), ("uuid", ct.c_char * 33),
                ("major", ct.c_int), ("minor", ct.c_int), ("runtime", ct.c_int), ("driver", ct.c_int)]


class _Formula(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in
                ("los_a", "los_b", "eta_los", "eta_nlos", "frequency_scale", "light_speed",
                 "link_power", "link_noise", "threshold")]


class CudaEligibility:
    """Return GPU classifications after exact agreement with the CPU initialization path."""

    def __init__(self, library_path, device=0):
        if type(device) is not int or not 0 <= device < 2**31:
            raise ValueError("Expected a nonnegative CUDA device index")
        path = Path(library_path).resolve(strict=True)
        self._library_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self._lib = ct.CDLL(str(path))
        self._device = device
        self._lib.uav_cuda_error.argtypes = [ct.c_int]
        self._lib.uav_cuda_error.restype = ct.c_char_p
        self._lib.uav_cuda_info.argtypes = [ct.c_int, ct.POINTER(_DeviceInfo)]
        self._lib.uav_cuda_info.restype = ct.c_int
        double_matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
        byte_matrix = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE"))
        self._lib.uav_cuda_classify.argtypes = [
            ct.c_int, double_matrix, ct.c_int, double_matrix, ct.c_int,
            ct.POINTER(_Formula), byte_matrix, ct.POINTER(ct.c_float)]
        self._lib.uav_cuda_classify.restype = ct.c_int
        info = _DeviceInfo()
        self._check(self._lib.uav_cuda_info(device, ct.byref(info)))
        self._identity = {"visible_index": device, "name": info.name.decode(),
                          "uuid_hex": info.uuid.decode(), "pci_bus_id": info.pci.decode(),
                          "compute_capability": [info.major, info.minor],
                          "cuda_driver_version": info.driver, "cuda_runtime_version": info.runtime}
        self._counts = {"kernel_calls": 0, "verified_matrices": 0, "verified_pairs": 0,
                        "max_pairs": 0, "empty_matrices": 0, "scalar_boundary_pairs": 0,
                        "kernel_seconds": 0.0, "cuda_call_wall_seconds": 0.0,
                        "cpu_oracle_seconds": 0.0}

    def _check(self, status):
        if status:
            detail = self._lib.uav_cuda_error(status)
            raise RuntimeError(f"CUDA eligibility failed ({status}): {detail.decode() if detail else 'unknown'}")

    def stats(self):
        return {**self._counts, "device": dict(self._identity), "library_sha256": self._library_sha256}

    def __call__(self, scene, positions, slots, threshold):
        users = np.ascontiguousarray(scene.users, dtype=np.float64)
        if users.ndim != 2 or users.shape[1] != 3 or np.any(users[:, 2] != 0.0):
            raise ValueError("CUDA eligibility requires an Nx3 matrix of ground users")
        if type(scene.Q) is not int or scene.Q < 1 or not math.isfinite(threshold):
            raise ValueError("Invalid CUDA eligibility threshold or capacity")
        if len(slots) == 0 or len(users) == 0:
            self._counts["empty_matrices"] += 1
            return snr_eligibility(scene, positions, slots, threshold)
        selected = np.ascontiguousarray([positions[i] for i in slots], dtype=np.float64)
        if selected.shape != (len(slots), 3) or max(len(slots), len(users)) >= 2**31:
            raise ValueError("Invalid slot positions or CUDA matrix dimensions")
        formula = _Formula(
            scene.los_a, scene.los_b, scene.eta_los, scene.eta_nlos,
            4.0 * math.pi * scene.frequency, scene.light_speed,
            10.0 * math.log10(1000.0 * scene.access_power / scene.Q),
            scene.noise_density + 10.0 * math.log10(scene.access_bandwidth / scene.Q) + scene.noise_figure,
            threshold)
        classes = np.empty((len(slots), len(users)), dtype=np.uint8)
        kernel_ms = ct.c_float()
        start = perf_counter()
        self._check(self._lib.uav_cuda_classify(
            self._device, users, len(users), selected, len(slots), ct.byref(formula),
            classes, ct.byref(kernel_ms)))
        self._counts["cuda_call_wall_seconds"] += perf_counter() - start
        self._counts["kernel_seconds"] += kernel_ms.value / 1000.0
        self._counts["kernel_calls"] += 1
        if np.any(classes > 2):
            raise ArithmeticError("Nonfinite or invalid CUDA SNR classification")
        near_threshold = np.argwhere(classes == 2)
        for slot, user in near_threshold:
            classes[slot, user] = snr(scene, positions[slots[slot]], scene.users[user]) >= threshold
        self._counts["scalar_boundary_pairs"] += len(near_threshold)
        actual = classes.T.astype(np.bool_)
        start = perf_counter()
        expected = snr_eligibility(scene, positions, slots, threshold)
        different = np.argwhere(actual != np.asarray(expected, dtype=np.bool_))
        self._counts["cpu_oracle_seconds"] += perf_counter() - start
        if len(different):
            user, column = map(int, different[0])
            raise ArithmeticError(f"CUDA/CPU coverage mismatch for user {user}, slot {slots[column]}")
        self._counts["verified_matrices"] += 1
        self._counts["verified_pairs"] += classes.size
        self._counts["max_pairs"] = max(self._counts["max_pairs"], classes.size)
        return tuple(map(tuple, actual.tolist()))
