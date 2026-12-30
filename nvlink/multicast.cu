// /usr/local/cuda-12.4/bin/nvcc -O3 -std=c++17 -arch=sm_90 multicast.cu -o multicast
// One process, visible ordinals [0,group). Only rank 0 accesses the multicast VA.
// The driver entry points are resolved through cudart so that even a missing
// driver or missing cuMulticast* symbols can be reported as a skip (exit 77).
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr size_t KiB = 1024, MiB = 1024 * KiB, capacity = 64 * MiB;
constexpr int threads = 256;
constexpr const char *store = "multicast_store", *reduce = "ld_reduce_add";
struct Skip : std::runtime_error { using std::runtime_error::runtime_error; };

void check(cudaError_t e, const char *what) {
    if (e == cudaSuccess) return;
    std::string msg = std::string(what) + ": " + cudaGetErrorString(e);
    switch (e) {
        case cudaErrorInitializationError: case cudaErrorStubLibrary:
        case cudaErrorInsufficientDriver: case cudaErrorCallRequiresNewerDriver:
        case cudaErrorNoDevice: case cudaErrorDevicesUnavailable:
        case cudaErrorSystemNotReady: case cudaErrorSystemDriverMismatch:
        case cudaErrorCompatNotSupportedOnDevice: case cudaErrorNotPermitted:
        case cudaErrorNotSupported: case cudaErrorNoKernelImageForDevice:
        case cudaErrorUnsupportedPtxVersion: throw Skip(msg);
        default: throw std::runtime_error(msg);
    }
}
#define RT(call) check((call), #call)

template<class T> T entry(const char *name) {
    void *p = nullptr;
    RT(cudaGetDriverEntryPoint(name, &p, cudaEnableDefault));
    if (!p) throw Skip(std::string("driver does not expose ") + name);
    return reinterpret_cast<T>(p);
}

struct Driver {
#define API(name) decltype(&::name) name = entry<decltype(&::name)>(#name)
    API(cuGetErrorString);
    API(cuDeviceGet);
    API(cuDeviceGetAttribute);
    API(cuMemGetAllocationGranularity);
    API(cuMemCreate);
    API(cuMemRelease);
    API(cuMemAddressReserve);
    API(cuMemAddressFree);
    API(cuMemMap);
    API(cuMemSetAccess);
    API(cuMemUnmap);
    API(cuMulticastGetGranularity);
    API(cuMulticastCreate);
    API(cuMulticastAddDevice);
    API(cuMulticastBindMem);
    API(cuMulticastUnbind);
#undef API

    void verify(CUresult e, const char *what) const {
        if (e == CUDA_SUCCESS) return;
        const char *text = nullptr;
        cuGetErrorString(e, &text);
        std::string msg = std::string(what) + ": " + (text ? text : "driver error")
                        + " (" + std::to_string(e) + ")";
        if (e == CUDA_ERROR_NOT_SUPPORTED || e == CUDA_ERROR_NOT_PERMITTED ||
            e == CUDA_ERROR_SYSTEM_NOT_READY || e == CUDA_ERROR_INVALID_DEVICE ||
            e == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH || e == CUDA_ERROR_DEVICE_UNAVAILABLE)
            throw Skip(msg);
        throw std::runtime_error(msg);
    }
};
#define CU(call) d.verify(d.call, #call)

// A different positive integer at each trial, plus one low bit per contributor.
// Even the 8-way sum is < 2^24, so FP32 must match exactly in any reduction order.
__device__ unsigned base(unsigned i, unsigned seed) {
    unsigned h = i * 0x9e3779b9u;
    return (((h ^ (h >> 16)) + seed) & 8191u) << 8;
}

__global__ void fill(float *p, unsigned n, unsigned seed, unsigned rank) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = float(base(i, seed) + (1u << rank));
}

// Both operations do one local and one multimem access per 16 bytes.
// No ordinary load/store may dereference mc, including during validation.
__global__ void broadcast(float4 *mc, const float4 *input, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 v = input[i];
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mc+i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__global__ void sum_read(const float4 *mc, float4 *output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(mc+i) : "memory");
    output[i] = v;
}

__global__ void validate(const float *p, unsigned n, unsigned seed,
                         unsigned count, unsigned mask, unsigned *bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && p[i] != float(count * base(i, seed) + mask)) atomicMin(bad, i);
}

struct Mapping {
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr va{};
    bool mapped = false, bound = false;
    float *local() const { return reinterpret_cast<float *>(va); }
};

struct Rank {
    CUdevice dev{};
    CUmemAllocationProp prop{};
    Mapping mem;
    unsigned *bad = nullptr;
};

struct Team {
    const Driver &d;
    const int group;
    Rank ranks[8]{};
    Mapping mc;
    size_t bytes = 0;
    int active = 0;
    float4 *scratch = nullptr;
    cudaEvent_t start{}, stop{};

    Team(const Driver &driver, int n) : d(driver), group(n) {}
    Team(const Team &) = delete;
    Team &operator=(const Team &) = delete;

    void map(Mapping &m, int r, size_t alignment) {
        CU(cuMemAddressReserve(&m.va, bytes, alignment, 0, 0));
        CU(cuMemMap(m.va, bytes, 0, m.handle, 0));
        m.mapped = true;
        CUmemAccessDesc access{};
        access.location = ranks[r].prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU(cuMemSetAccess(m.va, bytes, &access, 1));
    }

    void setup() {
        CUmulticastObjectProp prop{};
        prop.numDevices = group;
        prop.size = capacity;
        size_t alignment = 0;
        auto require = [&](size_t a) {
            // Reservations require power-of-two alignment. Limit backing to
            // 128 MiB/device, plus 64 MiB of local scratch on rank 0 only.
            if (!a || (a & (a - 1)) || a > 128 * MiB)
                throw Skip("unsupported VMM/multicast granularity");
            alignment = std::max(alignment, a);
        };
        size_t gran;
        CU(cuMulticastGetGranularity(&gran, &prop, CU_MULTICAST_GRANULARITY_MINIMUM));
        require(gran);
        for (int r = 0; r < group; ++r) {
            Rank &rank = ranks[r];
            CU(cuDeviceGet(&rank.dev, r));
            auto attr = [&](CUdevice_attribute key) {
                int v;
                CU(cuDeviceGetAttribute(&v, key, rank.dev));
                return v;
            };
            if (attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) != 9 ||
                !attr(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) ||
                !attr(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED))
                throw Skip("rank " + std::to_string(r) + " requires SM90, VMM and multicast");
            rank.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            rank.prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, rank.dev};
            CU(cuMemGetAllocationGranularity(&gran, &rank.prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
            require(gran);
        }
        bytes = prop.size = std::max(capacity, alignment);
        RT(cudaSetDevice(0));
        CU(cuMulticastCreate(&mc.handle, &prop));
        // Both bind and map can block until the entire team has joined.
        for (int r = 0; r < group; ++r) {
            RT(cudaSetDevice(r));
            ++active;
            CU(cuMulticastAddDevice(mc.handle, ranks[r].dev));
        }
        for (int r = 0; r < group; ++r) {
            RT(cudaSetDevice(r));
            Rank &rank = ranks[r];
            Mapping &m = rank.mem;
            CU(cuMemCreate(&m.handle, bytes, &rank.prop, 0));
            CU(cuMulticastBindMem(mc.handle, 0, m.handle, 0, bytes, 0));
            m.bound = true;
            map(m, r, alignment);
            RT(cudaMalloc(&rank.bad, sizeof(unsigned)));
        }
        RT(cudaSetDevice(0));
        map(mc, 0, alignment);
        RT(cudaMalloc(&scratch, capacity));
        RT(cudaEventCreate(&start));
        RT(cudaEventCreate(&stop));
    }

    // Drain even on a failed launch. Tear down partial setup in dependency
    // order and continue after errors; a cleanup failure also fails the run.
    bool close() noexcept {
        bool ok = true;
#define CLEAN(call) do { try { call; } catch (const std::exception &e) { \
    std::fprintf(stderr, "cleanup: %s\n", e.what()); ok = false; } } while (0)
        for (int r = active - 1; r >= 0; --r) {
            CLEAN(RT(cudaSetDevice(r)));
            CLEAN(RT(cudaStreamSynchronize(nullptr)));
        }
        if (stop) CLEAN(RT(cudaEventDestroy(stop)));
        if (start) CLEAN(RT(cudaEventDestroy(start)));
        if (scratch) CLEAN(RT(cudaFree(scratch)));
        auto unmap = [&](Mapping &m) {
            if (m.mapped) CLEAN(CU(cuMemUnmap(m.va, bytes)));
            if (m.va) CLEAN(CU(cuMemAddressFree(m.va, bytes)));
        };
        unmap(mc);
        for (int r = active - 1; r >= 0; --r) {
            CLEAN(RT(cudaSetDevice(r)));
            Rank &rank = ranks[r];
            Mapping &m = rank.mem;
            if (rank.bad) CLEAN(RT(cudaFree(rank.bad)));
            unmap(m);
            if (m.bound) CLEAN(CU(cuMulticastUnbind(mc.handle, rank.dev, 0, bytes)));
            if (m.handle) CLEAN(CU(cuMemRelease(m.handle)));
        }
        if (mc.handle) CLEAN(CU(cuMemRelease(mc.handle)));
#undef CLEAN
        active = 0;
        mc.handle = 0;
        return ok;
    }
    ~Team() { if (active || mc.handle) close(); }

    void run(const char *kind, size_t size, int warmups, int trials) {
        const bool writing = kind == store;
        const unsigned n = size / sizeof(float), vec = n / 4;
        const int blocks = (n + threads - 1) / threads;
        const int grid = (vec + threads - 1) / threads;
        auto *multi = reinterpret_cast<float4 *>(mc.va);
        auto *local = reinterpret_cast<float *>(scratch);
        for (int t = -warmups; t < trials; ++t) {
            const unsigned seed = unsigned(t + warmups);
            for (int r = 0; r < group; ++r) {
                RT(cudaSetDevice(r));
                float *p = ranks[r].mem.local();
                if (writing) RT(cudaMemsetAsync(p, 0xff, size));
                else fill<<<blocks, threads>>>(p, n, seed, r);
                if (r == 0) {
                    if (writing) fill<<<blocks, threads>>>(local, n, seed, 0);
                    else RT(cudaMemsetAsync(local, 0xff, size));
                }
                RT(cudaGetLastError());
                RT(cudaMemsetAsync(ranks[r].bad, 0xff, sizeof(unsigned)));
            }
            // Complete all unicast writes before using their multicast alias.
            for (int r = group - 1; r >= 0; --r) {
                RT(cudaSetDevice(r));
                RT(cudaStreamSynchronize(nullptr));
            }
            // Rank 0, one launch per event interval. No fill, check, logging,
            // inter-device host barrier or setup inside the timed interval.
            RT(cudaEventRecord(start));
            if (writing) broadcast<<<grid, threads>>>(multi, scratch, vec);
            else sum_read<<<grid, threads>>>(multi, scratch, vec);
            RT(cudaEventRecord(stop));
            RT(cudaGetLastError());
            RT(cudaEventSynchronize(stop));
            if (t < 0) continue;
            float ms;
            RT(cudaEventElapsedTime(&ms, start, stop));
            for (int r = 0; r < group; ++r) {
                RT(cudaSetDevice(r));
                unsigned *bad = ranks[r].bad;
                validate<<<blocks, threads>>>(ranks[r].mem.local(), n, seed, 1,
                                               writing ? 1u : 1u << r, bad);
                RT(cudaGetLastError());
                if (r == 0) {
                    validate<<<blocks, threads>>>(local, n, seed, writing ? 1 : group,
                                                   writing ? 1u : (1u << group) - 1, bad);
                    RT(cudaGetLastError());
                }
                unsigned first;
                RT(cudaMemcpy(&first, bad, sizeof(first), cudaMemcpyDeviceToHost));
                if (first != ~0u) {
                    std::fprintf(stderr, "%s group=%d bytes=%zu trial=%d rank=%d word=%u\n",
                                 kind, group, size, t, r, first);
                    throw std::runtime_error("validation failed");
                }
            }
            if (std::printf("%s,0,%d,%zu,%d,%.6f\n", kind, group, size, t, ms * 1000.0) < 0)
                throw std::runtime_error("CSV write failed");
        }
    }
};

struct Options {
    bool quick = false;
    int trials = 0, group = 0;
    std::string_view kind;
};

Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view key = argv[i];
        if (key == "--quick") { o.quick = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing option value");
        std::string_view value = argv[i];
        if (key == "--only-kind" && (value == store || value == reduce)) o.kind = value;
        else if (key == "--only-group" && (value == "2" || value == "4" || value == "8"))
            o.group = value.front() - '0';
        else if (key == "--trials") {
            const char *end = value.data() + value.size();
            auto result = std::from_chars(value.data(), end, o.trials);
            if (result.ec != std::errc{} || result.ptr != end || o.trials < 1 || o.trials > 10000)
                throw std::invalid_argument("expected 1..10000 trials");
        } else throw std::invalid_argument("invalid argument");
    }
    if (o.quick && o.group > 2) throw std::invalid_argument("--quick requires group 2");
    if (o.quick) o.group = 2;
    if (!o.trials) o.trials = o.quick ? 2 : 7;
    return o;
}

void mark(int group, const char *phase, const char *kind = "-") {
    using namespace std::chrono;
    auto us = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "epoch_us=%lld group=%d kind=%s phase=%s\n",
                 static_cast<long long>(us), group, kind, phase);
}
} // namespace

int main(int argc, char **argv) try {
    const auto o = parse(argc, argv);
    std::puts("kind,src,group,bytes,trial,us");
    int count;
    RT(cudaGetDeviceCount(&count));
    if (count < (o.group ? o.group : 8))
        throw Skip("insufficient visible GPUs; select --only-group 2/4/8 or --quick");
    const Driver driver;
    for (int group : {2, 4, 8}) {
        if (o.group && o.group != group) continue;
        mark(group, "setup.begin");
        Team team(driver, group);
        team.setup();
        mark(group, "setup.end");
        for (auto kind : {store, reduce}) {
            if (!o.kind.empty() && o.kind != kind) continue;
            // These wall-clock markers bracket the whole sweep (including
            // warmups, preparation and checks); CSV us is kernel-only.
            mark(group, "sweep.begin", kind);
            for (size_t kib : {4, 8, 16, 32, 64, 96, 128, 256, 384, 512, 1024, 1536,
                               2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576,
                               32768, 49152, 65536}) {
                if (o.quick && kib != 4 && kib != 1024 && kib != 12288 &&
                    kib != 49152 && kib != 65536) continue;
                team.run(kind, kib * KiB, o.quick ? 2 : 5, o.trials);
            }
            mark(group, "sweep.end", kind);
            if (std::fflush(stdout)) throw std::runtime_error("CSV flush failed");
        }
        if (!team.close()) return 1;
        mark(group, "teardown.end");
    }
    return 0;
} catch (const std::invalid_argument &e) {
    std::fprintf(stderr, "%s\nusage: %s [--quick] [--trials N] [--only-group 2|4|8] "
                 "[--only-kind multicast_store|ld_reduce_add]\n", e.what(), argv[0]);
    return 2;
} catch (const Skip &e) {
    std::fprintf(stderr, "SKIP: %s\n", e.what());
    return 77;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
