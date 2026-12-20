// Optional initialization-only SNR kernel, compiled with --fmad=false.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

struct DeviceInfo {
    char name[256], pci[32], uuid[33];
    int major, minor, runtime, driver;
};

struct AccessFormula {
    double los_a, los_b, eta_los, eta_nlos, frequency_scale, light_speed;
    double link_power, link_noise, threshold;
};

extern "C" const char *uav_cuda_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int uav_cuda_info(int device, DeviceInfo *info) {
    cudaError_t error = cudaSetDevice(device);
    if (error != cudaSuccess) return error;
    cudaDeviceProp prop{};
    error = cudaGetDeviceProperties(&prop, device);
    if (error != cudaSuccess) return error;
    std::snprintf(info->name, sizeof(info->name), "%s", prop.name);
    for (int i = 0; i < 16; ++i) {
        std::snprintf(info->uuid + 2 * i, 3, "%02x",
                      static_cast<unsigned int>(static_cast<unsigned char>(prop.uuid.bytes[i])));
    }
    info->major = prop.major;
    info->minor = prop.minor;
    error = cudaDeviceGetPCIBusId(info->pci, sizeof(info->pci), device);
    if (error != cudaSuccess) return error;
    error = cudaRuntimeGetVersion(&info->runtime);
    return error == cudaSuccess ? cudaDriverGetVersion(&info->driver) : error;
}

__global__ void classify(const double *users, int n_users, const double *positions,
                         size_t pairs, AccessFormula f, unsigned char *out) {
    const size_t stride = size_t(blockDim.x) * gridDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += stride) {
        const double *p = positions + (i / n_users) * 3;
        const double *u = users + (i % n_users) * 3;
        const double dx = p[0] - u[0], dy = p[1] - u[1], dz = p[2] - u[2];
        const double r = sqrt(dx * dx + dy * dy);
        const double s = sqrt(r * r + dz * dz);
        const double theta = atan2(dz, r) * 180.0 / 3.14159265358979323846;
        const double exponential = exp(-f.los_b * (theta - f.los_a));
        const double prob = 1.0 / (1.0 + f.los_a * exponential);
        const double loss = 20.0 * log10(f.frequency_scale * s / f.light_speed)
                          + prob * f.eta_los + (1.0 - prob) * f.eta_nlos;
        const double snr = f.link_power - loss - f.link_noise;
        if (!isfinite(snr)) out[i] = 3;
        else if (fabs(snr - f.threshold) <= 1e-6) out[i] = 2;
        else out[i] = static_cast<unsigned char>(snr >= f.threshold);
    }
}

struct Workspace {
    double *users = nullptr, *positions = nullptr;
    unsigned char *out = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    ~Workspace() {
        if (end) cudaEventDestroy(end);
        if (start) cudaEventDestroy(start);
        if (out) cudaFree(out);
        if (positions) cudaFree(positions);
        if (users) cudaFree(users);
    }
};

extern "C" int uav_cuda_classify(int device, const double *users, int n_users,
                                 const double *positions, int n_slots, const AccessFormula *config,
                                 unsigned char *out, float *kernel_ms) {
    if (n_users <= 0 || n_slots <= 0) return cudaErrorInvalidValue;
    const size_t pairs = size_t(n_users) * n_slots;
    const size_t user_bytes = size_t(n_users) * 3 * sizeof(double);
    const size_t slot_bytes = size_t(n_slots) * 3 * sizeof(double);
    Workspace w;
    #define CUDA_TRY(call) do { cudaError_t e = (call); if (e != cudaSuccess) return e; } while (0)
    CUDA_TRY(cudaSetDevice(device));
    CUDA_TRY(cudaMalloc(&w.users, user_bytes));
    CUDA_TRY(cudaMalloc(&w.positions, slot_bytes));
    CUDA_TRY(cudaMalloc(&w.out, pairs));
    CUDA_TRY(cudaMemcpy(w.users, users, user_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(w.positions, positions, slot_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaEventCreate(&w.start));
    CUDA_TRY(cudaEventCreate(&w.end));
    CUDA_TRY(cudaEventRecord(w.start));
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>(65535, (pairs + 255) / 256));
    classify<<<blocks, 256>>>(w.users, n_users, w.positions, pairs, *config, w.out);
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaEventRecord(w.end));
    CUDA_TRY(cudaEventSynchronize(w.end));
    CUDA_TRY(cudaEventElapsedTime(kernel_ms, w.start, w.end));
    CUDA_TRY(cudaMemcpy(out, w.out, pairs, cudaMemcpyDeviceToHost));
    #undef CUDA_TRY
    return cudaSuccess;
}
