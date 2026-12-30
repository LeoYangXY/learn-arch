// One independent dependent-load chain per CTA. Only label and chase read
// the peer mapping; initial indices, results and all timing state are local.
#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using u32 = unsigned;
using u64 = unsigned long long;
constexpr size_t region = 2u << 20;
constexpr int chunks = region / 256, max_warps = 2048;
constexpr int label_units = 8192 / 256, label_warps = 31 * label_units;
constexpr u32 multiplier = 0x01000193u;

struct alignas(16) Sample {
    u32 x, y, hx, hy;
};
struct Result {
    Sample lane[32];
    u64 start, finish;
    u32 sm;
};
struct Window {
    int reader = -1, memory = -1, width = 0, warps = 0, steps = 0;
    CUdeviceptr va{};
    CUmemGenericAllocationHandle page{};
    bool mapped = false;
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    u32* initial{};
    Result* results{};
    std::vector<u32> image;
    std::vector<Result> observed;
    std::vector<Sample> expected;
} win;
std::mutex lock;
thread_local char error[512];

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
void check(CUresult e, const char* op) {
    if (e == CUDA_SUCCESS) return;
    const char* text = nullptr;
    cuGetErrorString(e, &text);
    throw std::runtime_error(std::string(op) + ": " + (text ? text : "CUDA driver error"));
}
void check(cudaError_t e, const char* op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}
#define GPU(call) check((call), #call)
template<class F> const char* guarded(F fn) {
    try {
        std::lock_guard<std::mutex> guard(lock);
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
        return error;
    } catch (...) { return "unknown window error"; }
}

__host__ __device__ u32 label_block(int w) {
    int group = w / label_units;
    return group < 1 ? 0 : group < 3 ? 4 : group < 7 ? 8 : group < 15 ? 16 : 64;
}
__device__ __forceinline__ void pair_load(const u32* p, u32& x, u32& y) {
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                 : "=r"(x), "=r"(y) : "l"(p) : "memory");
}
__global__ void label(const u32* remote, Result* out) {
    u32 x, y;
    pair_load(remote + 64 * label_block(blockIdx.x) + 2 * threadIdx.x, x, y);
    out[blockIdx.x].lane[threadIdx.x] = {x, y, 0, 0};
}

__device__ __forceinline__ u64 now_ns() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
template<bool Wide>
__global__ void chase(const u32* remote, const u32* initial, int steps, Result* out) {
    const int w = blockIdx.x, lane = threadIdx.x;
    const u32 offset = (Wide ? 2 : 1) * lane;
    u32 index = initial[w];
    // Consume the local load before reading the timer. A CTA barrier
    // alone can leave the register dependency pending on SM90.
    if (index >= chunks) {
        if (!lane) {
            out[w].start = ~0ULL;
            out[w].finish = 0;
        }
        return;
    }
    Sample s{};
    const u64 start = now_ns();
    #pragma unroll 1
    do {
        const u32* p = remote + (64 * (index & (chunks - 1)) + offset);
        if constexpr (Wide) {
            pair_load(p, s.x, s.y);
            // Lanes i and i^16 are in opposite 128 B halves. Neither
            // half alone, nor just one word of each pair, gives next.
            u32 share = s.x ^ s.y;
            index = share ^ __shfl_xor_sync(0xffffffffu, share, 16);
            s.hy = s.hy * multiplier + s.y;
        } else {
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(s.x) : "l"(p) : "memory");
            index = s.x;
        }
        s.hx = s.hx * multiplier + s.x;
    } while (--steps);
    __syncthreads();
    const u64 finish = now_ns();
    out[w].lane[lane] = s;
    if (!lane) {
        // Diagnostic only. Sample after the measured dependency chain.
        u32 sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        out[w].sm = sm;
        out[w].start = start;
        out[w].finish = finish;
    }
}

u32 pattern(u32 i) {
    u32 x = (i + 7u) * 0x9e3779b1u;
    return (x ^ (x >> 13)) * 0x85ebca6bu;
}
void encode(u32 block, u32 next, bool wide) {
    const u32 first = block * 64;
    for (u32 lane = 0; lane < 32; ++lane) {
        if (wide) {
            u32 i = first + 2 * lane;
            u32 share = pattern(first + (lane & 15) + 32) ^ (lane < 16 ? 0 : next);
            win.image[i] = pattern(i + region / 4);
            win.image[i + 1] = win.image[i] ^ share;
        } else {
            win.image[first + lane] = (pattern(first + lane) & ~(chunks - 1u)) | next;
        }
    }
}

// Reference follows the supplied order, never the encoded pointers. Slide
// the polynomial hashes by one block per warp in O(32*(steps+warps)).
void reference(const u32* order, int n, bool wide, int warps, int steps) {
    u32 power = 1;
    for (int j = 0; j < steps; ++j) power *= multiplier;
    Sample state[32]{};
    for (int j = 0; j < steps + warps - 1; ++j) {
        const u32* head = win.image.data() + 64 * order[j % n];
        const u32* drop = j < steps ? nullptr : win.image.data() + 64 * order[(j - steps) % n];
        for (int lane = 0; lane < 32; ++lane) {
            int i = (wide ? 2 : 1) * lane;
            auto& s = state[lane];
            s.x = head[i];
            s.hx = s.hx * multiplier + s.x - (drop ? power * drop[i] : 0);
            if (wide) {
                s.y = head[i + 1];
                s.hy = s.hy * multiplier + s.y - (drop ? power * drop[i + 1] : 0);
            }
            if (j >= steps - 1) win.expected[32 * (j - steps + 1) + lane] = s;
        }
    }
}

void upload() {
    GPU(cudaSetDevice(win.memory));
    GPU(cudaMemcpy(reinterpret_cast<void*>(win.va), win.image.data(), region, cudaMemcpyHostToDevice));
    GPU(cudaStreamSynchronize(nullptr));
    GPU(cudaSetDevice(win.reader));
}
void collect(int warps) {
    GPU(cudaMemcpyAsync(win.observed.data(), win.results, warps * sizeof(Result),
                        cudaMemcpyDeviceToHost, win.stream));
    GPU(cudaStreamSynchronize(win.stream));
}
void release() {
    // Also handles a partially completed open. Attempt every release, then
    // report the first failure; never disable process-wide peer access.
    std::exception_ptr first;
    auto attempt = [&](auto fn) {
        try { fn(); } catch (...) { if (!first) first = std::current_exception(); }
    };
    if (win.stream) {
        attempt([] { GPU(cudaSetDevice(win.reader)); });
        attempt([] { GPU(cudaStreamSynchronize(win.stream)); });
        if (win.begin) attempt([] { GPU(cudaEventDestroy(win.begin)); });
        if (win.end) attempt([] { GPU(cudaEventDestroy(win.end)); });
        if (win.initial) attempt([] { GPU(cudaFree(win.initial)); });
        if (win.results) attempt([] { GPU(cudaFree(win.results)); });
        attempt([] { GPU(cudaStreamDestroy(win.stream)); });
    }
    if (win.mapped) attempt([] { GPU(cuMemUnmap(win.va, region)); });
    if (win.page) attempt([] { GPU(cuMemRelease(win.page)); });
    if (win.va) attempt([] { GPU(cuMemAddressFree(win.va, region)); });
    win = Window{};
    if (first) std::rethrow_exception(first);
}
} // namespace

extern "C" const char* window_open(int reader, int memory) {
    return guarded([=] {
        require(win.reader < 0, "window already open");
        require(reader >= 0 && reader < 8 && memory >= 0 && memory < 8 && reader != memory,
                "invalid window GPU pair");
        try {
            win.reader = reader;
            win.memory = memory;
            GPU(cudaSetDevice(reader));
            int peer = 0;
            GPU(cudaDeviceCanAccessPeer(&peer, reader, memory));
            require(peer != 0, "peer reads unavailable");
            GPU(cudaSetDevice(memory));
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, memory};
            size_t granularity;
            GPU(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
            require(region % granularity == 0, "2 MiB mapping unavailable");
            GPU(cuMemAddressReserve(&win.va, region, region, 0, 0));
            GPU(cuMemCreate(&win.page, region, &prop, 0));
            GPU(cuMemMap(win.va, region, 0, win.page, 0));
            win.mapped = true;
            CUmemAccessDesc access[2]{};
            access[0].location = {CU_MEM_LOCATION_TYPE_DEVICE, memory};
            access[1].location = {CU_MEM_LOCATION_TYPE_DEVICE, reader};
            access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            GPU(cuMemSetAccess(win.va, region, access, 2));
            win.image.resize(region / 4);
            win.observed.resize(max_warps);
            win.expected.resize(32 * max_warps);
            // Ordinary label data, no ring until window_plan.
            for (u32 i = 0; i < region / 4; ++i) win.image[i] = pattern(i);
            upload();
            GPU(cudaStreamCreateWithFlags(&win.stream, cudaStreamNonBlocking));
            GPU(cudaEventCreate(&win.begin));
            GPU(cudaEventCreate(&win.end));
            GPU(cudaMalloc(&win.initial, max_warps * sizeof(u32)));
            GPU(cudaMalloc(&win.results, max_warps * sizeof(Result)));
        } catch (...) {
            auto cause = std::current_exception();
            try { release(); } catch (...) {}
            std::rethrow_exception(cause);
        }
    });
}

extern "C" const char* window_label() {
    return guarded([] {
        require(win.stream, "window not open");
        GPU(cudaSetDevice(win.reader));
        label<<<label_warps, 32, 0, win.stream>>>(reinterpret_cast<const u32*>(win.va), win.results);
        GPU(cudaGetLastError());
        collect(label_warps);
        for (int w = 0; w < label_warps; ++w) {
            for (int lane = 0; lane < 32; ++lane) {
                const auto& s = win.observed[w].lane[lane];
                int i = 64 * label_block(w) + 2 * lane;
                require(s.x == win.image[i] && s.y == win.image[i + 1], "window label mismatch");
            }
        }
    });
}

extern "C" const char* window_plan(const unsigned* order, int n, int width, int warps, int steps) {
    return guarded([=] {
        require(win.stream, "window not open");
        win.warps = 0;
        require(order && n >= 1 && n <= chunks && (width == 128 || width == 256) &&
                warps >= 1 && warps <= max_warps && steps >= 1 && steps <= 4096,
                "invalid window geometry");
        std::array<bool, chunks> seen{};
        for (int i = 0; i < n; ++i) {
            require(order[i] < chunks && !seen[order[i]], "invalid or duplicate window block");
            seen[order[i]] = true;
        }
        for (int i = 0; i < n; ++i) encode(order[i], order[(i + 1) % n], width == 256);
        reference(order, n, width == 256, warps, steps);
        upload();
        std::array<u32, max_warps> starts;
        for (int w = 0; w < warps; ++w) starts[w] = order[w % n];
        GPU(cudaMemcpyAsync(win.initial, starts.data(), warps * sizeof(u32),
                            cudaMemcpyHostToDevice, win.stream));
        GPU(cudaStreamSynchronize(win.stream));
        win.width = width;
        win.steps = steps;
        win.warps = warps;
    });
}

extern "C" const char* window_run(float* us, unsigned long long* start_ns,
                                   unsigned long long* finish_ns) {
    return guarded([=] {
        require(win.warps > 0 && us && start_ns && finish_ns, "missing window plan or outputs");
        GPU(cudaSetDevice(win.reader));
        const auto* remote = reinterpret_cast<const u32*>(win.va);
        GPU(cudaEventRecord(win.begin, win.stream));
        if (win.width == 256)
            chase<true><<<win.warps, 32, 0, win.stream>>>(remote, win.initial, win.steps, win.results);
        else
            chase<false><<<win.warps, 32, 0, win.stream>>>(remote, win.initial, win.steps, win.results);
        GPU(cudaEventRecord(win.end, win.stream));
        GPU(cudaGetLastError());
        GPU(cudaEventSynchronize(win.end));
        float ms;
        GPU(cudaEventElapsedTime(&ms, win.begin, win.end));
        collect(win.warps);
        for (int w = 0; w < win.warps; ++w) {
            const auto& r = win.observed[w];
            require(r.finish >= r.start, "window timer reversed");
            for (int lane = 0; lane < 32; ++lane) {
                const auto& a = r.lane[lane];
                const auto& b = win.expected[32 * w + lane];
                require(a.x == b.x && a.y == b.y && a.hx == b.hx && a.hy == b.hy,
                        "window last value or rolling hash mismatch");
            }
            start_ns[w] = r.start;
            finish_ns[w] = r.finish;
        }
        *us = ms * 1000;
    });
}

extern "C" const char* window_sms(unsigned* ids, int n) {
    return guarded([=] {
        require(win.warps>0 && n==win.warps && ids, "bad SM observation array");
        for (int w=0; w<n; ++w) ids[w]=win.observed[w].sm;
    });
}

extern "C" const char* window_close() {
    return guarded(release);
}
