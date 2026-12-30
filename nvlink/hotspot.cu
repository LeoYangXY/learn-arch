// nvcc -O3 -std=c++17 -arch=sm_90 hotspot.cu -o hotspot
// ./hotspot [--quick] [--trials N] > hotspot.csv
// One op = one lane increment, NOT a packet, a warp instruction or wire bytes.
// All sources share the exact same destination words. 128 B is an aligned
// address window for the experiment, not an assumption about lock granularity.
#include <cuda_runtime.h>
#include <cuda/atomic>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using u32 = unsigned;
using u64 = unsigned long long;
using Clock = std::chrono::steady_clock;
using Flag = cuda::atomic_ref<int, cuda::thread_scope_system>;
static_assert(sizeof(u32) == 4 && sizeof(u64) == 8);

constexpr int blocks = 256, threads = 256, workers = blocks * threads;
constexpr int line = 128 / sizeof(u32), capacity = workers * line;
// Both counts divide evenly across 1/2/4/7 sources. In full runs even the
// per-source count is divisible by four, so the unrolled loop has no tail.
constexpr int rounds = 112, shortRounds = 28;
static_assert(rounds % 112 == 0 && shortRounds % 28 == 0);

void check(cudaError_t err, const char* call, int at) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::to_string(at) + ": " + call + ": " +
                                 cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call, __LINE__)

struct Path { const char* name; int sources, dst; };  // sources [0, sources)
constexpr Path paths[] = {
    {"local", 1, 0}, {"peer", 1, 1}, {"fanin", 1, 7},
    {"fanin", 2, 7}, {"fanin", 4, 7}, {"fanin", 7, 7}
};
struct Layout { const char* name; int words, pitch, shift; };  // pitch in u32
constexpr Layout layouts[] = {
    {"hot",           1,       1,    0},
    {"sector8",       8,       1,    0},
    {"line32",        32,      1,    0},
    {"lines32",       32,      line, 0},
    // Same histogram as the preceding pair, but 32 lanes collide per warp.
    {"warp_line32",   32,      1,    5},
    {"warp_lines32",  32,      line, 5},
    {"dense",         workers, 1,    0},
    {"sparse",        workers, line, 0}
};
struct Job { Path path; Layout layout; bool fetch; };

// Only naturally aligned system-scope loads/stores on mapped host memory.
// Each state has a single device writer. No host/device read-modify-write.
struct alignas(64) Slot { int state; };
struct Gate { alignas(64) int go; Slot slots[7]; };
struct Readback { u32 counters[capacity]; u64 sums[7][workers]; };
struct Card {
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    Gate* gate{};
    u32* counters{};
    u64* sums{};
};
Card cards[8];
Gate* door;
Readback* host;

__device__ __forceinline__ u64 nowNs() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__global__ void awaitRelease(Gate* g, int src) {
    const u64 start = nowNs();
    Flag state(g->slots[src].state);
    state.store(1, cuda::memory_order_release);
    while (!Flag(g->go).load(cuda::memory_order_acquire)) {
        if (nowNs() - start > 1'000'000'000ull) {
            state.store(-1, cuda::memory_order_release);
            return;
        }
        __nanosleep(128);
    }
}

// Keep the address calculation dynamic even for a single word. Every thread
// repeats its own independent increments; the old value never feeds an address
// or addend. The only timed sink traffic is one local u64 per fetching thread.
template<bool Fetch>
__global__ void increment(u32* base, int mask, int pitch, int shift, int reps, u64* sums) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32* p = base + ((tid >> shift) & mask) * pitch;
    u64 sum = 0;
    #pragma unroll 4
    for (int i = 0; i < reps; ++i) {
        if constexpr (Fetch)
            sum += atomicAdd_system(p, 1u);
        else
            asm volatile("red.relaxed.sys.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
    }
    if constexpr (Fetch) sums[tid] = sum;
}

// No unbounded device-side barriers or host spin loops. A failure aborts the
// process; never recycle a gate, target or readback while a stream is active.
void waitFor(int n, int first = 0) {
    const auto limit = Clock::now() + std::chrono::seconds(5);
    for (int i = first; i < first + n; ++i) {
        CUDA(cudaSetDevice(i));
        for (;;) {
            const auto status = cudaStreamQuery(cards[i].stream);
            if (status != cudaErrorNotReady) {
                CUDA(status);
                break;
            }
            if (Clock::now() >= limit)
                throw std::runtime_error("stream timeout on GPU " + std::to_string(i));
        }
    }
}

void setup(int n) {
    CUDA(cudaHostAlloc(&door, sizeof(Gate), cudaHostAllocMapped | cudaHostAllocPortable));
    new (door) Gate{};
    CUDA(cudaHostAlloc(&host, sizeof(Readback), cudaHostAllocPortable));
    new (host) Readback;
    for (int i = 0; i < n; ++i) {
        CUDA(cudaSetDevice(i));
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, i));
        if (prop.major != 9 || prop.minor != 0 || !prop.unifiedAddressing || !prop.canMapHostMemory)
            throw std::runtime_error("need SM90, UVA and mapped host memory on GPU " + std::to_string(i));
        auto& c = cards[i];
        CUDA(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        if (i == 0 || i == 1 || i == 7)
            CUDA(cudaMalloc(&c.counters, sizeof(host->counters)));
        if (i == 7 || (n == 2 && i == 1)) continue;
        CUDA(cudaMalloc(&c.sums, sizeof(host->sums[i])));
        CUDA(cudaEventCreate(&c.begin));
        CUDA(cudaEventCreate(&c.end));
        CUDA(cudaHostGetDevicePointer(&c.gate, door, 0));
        // Force lazy loading before any stream can be waiting on the host.
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr, awaitRelease));
        CUDA(cudaFuncGetAttributes(&attr, increment<true>));
        CUDA(cudaFuncGetAttributes(&attr, increment<false>));
    }
    for (int src = 0; src < n - 1; ++src) {
        CUDA(cudaSetDevice(src));
        for (int dst : {1, 7}) {
            if (dst >= n || (dst == 1 && src != 0)) continue;
            int access = 0, native = 0;
            CUDA(cudaDeviceCanAccessPeer(&access, src, dst));
            CUDA(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, src, dst));
            if (!access || !native)
                throw std::runtime_error("need native peer atomics: " + std::to_string(src) +
                                         " -> " + std::to_string(dst));
            CUDA(cudaDeviceEnablePeerAccess(dst, 0));
        }
    }
}

void launch(const Job& job, int reps) {
    const auto& p = job.path;
    const auto& a = job.layout;
    auto* target = cards[p.dst].counters;
    Flag go(door->go);
    go.store(0, cuda::memory_order_relaxed);
    try {
        for (int i = 0; i < p.sources; ++i) {
            CUDA(cudaSetDevice(i));
            auto& c = cards[i];
            Flag(door->slots[i].state).store(0, cuda::memory_order_relaxed);
            awaitRelease<<<1, 1, 0, c.stream>>>(c.gate, i);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(c.begin, c.stream));
            if (job.fetch)
                increment<true><<<blocks, threads, 0, c.stream>>>(
                    target, a.words - 1, a.pitch, a.shift, reps, c.sums);
            else
                increment<false><<<blocks, threads, 0, c.stream>>>(
                    target, a.words - 1, a.pitch, a.shift, reps, nullptr);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(c.end, c.stream));
        }
        const auto limit = Clock::now() + std::chrono::milliseconds(750);
        for (int i = 0; i < p.sources; ++i) {
            while (Flag(door->slots[i].state).load(cuda::memory_order_acquire) != 1)
                if (Clock::now() >= limit) throw std::runtime_error("host gate timed out");
        }
    } catch (...) {
        go.store(1, cuda::memory_order_release);
        throw;
    }
    go.store(1, cuda::memory_order_release);
    waitFor(p.sources);
}

void measure(const Job& job, int trial, int totalRounds) {
    const auto& p = job.path;
    const auto& a = job.layout;
    const int reps = totalRounds / p.sources;
    const u64 ops = u64(workers) * totalRounds;
    const u32 hits = u32(ops / a.words);
    const int span = (a.words - 1) * a.pitch + 1;
    const int lines = (span + line - 1) / line;
    const size_t bytes = lines * 128;
    auto& dst = cards[p.dst];
    CUDA(cudaSetDevice(p.dst));
    CUDA(cudaMemsetAsync(dst.counters, 0, bytes, dst.stream));
    waitFor(1, p.dst);
    launch(job, reps);

    // All writers are finished before any readback. Event pairs are local;
    // longest duration approximates the common window, not a clock difference
    // between GPUs. Report the shortest too so imbalance remains visible.
    double minUs = 1e30, maxUs = 0;
    for (int i = 0; i < p.sources; ++i) {
        CUDA(cudaSetDevice(i));
        auto& c = cards[i];
        if (Flag(door->slots[i].state).load(cuda::memory_order_acquire) != 1)
            throw std::runtime_error("device gate expired on GPU " + std::to_string(i));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, c.begin, c.end));
        if (!(ms > 0)) throw std::runtime_error("invalid event duration");
        minUs = std::min(minUs, ms * 1000.0);
        maxUs = std::max(maxUs, ms * 1000.0);
        if (job.fetch)
            CUDA(cudaMemcpyAsync(host->sums[i], c.sums, sizeof(host->sums[i]),
                                 cudaMemcpyDeviceToHost, c.stream));
    }
    CUDA(cudaSetDevice(p.dst));
    CUDA(cudaMemcpyAsync(host->counters, dst.counters, bytes, cudaMemcpyDeviceToHost, dst.stream));
    waitFor(1, p.dst);
    for (int i = 0; i < lines * line; ++i) {
        const u32 expected = (i < span && i % a.pitch == 0) ? hits : 0;
        if (host->counters[i] != expected)
            throw std::runtime_error("counter mismatch at word " + std::to_string(i) +
                                     ": got " + std::to_string(host->counters[i]) +
                                     ", expected " + std::to_string(expected));
    }
    u64 sum = 0;
    if (job.fetch) {
        waitFor(p.sources);
        for (int i = 0; i < p.sources; ++i)
            for (u64 v : host->sums[i]) sum += v;
        // Each word independently returns a permutation of [0, hits).
        if (sum != ops * (hits - 1) / 2)
            throw std::runtime_error("global sum of old values failed: " + std::to_string(sum));
    }
    if (trial < 0) return;
    std::printf("%s,%d,%d,%d,%s,%s,%d,%zu,%d,%d,%d,%d,%d,%llu,%u,%d,%.3f,%.3f,%.6f,",
                p.name, (1 << p.sources) - 1, p.sources, p.dst, job.fetch ? "atom" : "red",
                a.name, a.words, a.pitch * sizeof(u32), a.shift, lines,
                blocks, threads, reps, ops, hits, trial, minUs, maxUs, ops / (1000.0 * maxUs));
    if (job.fetch) std::printf("%llu", sum);
    std::putchar('\n');
}

void run(bool quick, int trials) {
    int count = 0;
    CUDA(cudaGetDeviceCount(&count));
    if (count < (quick ? 2 : 8))
        throw std::runtime_error("need 8 visible GPUs (at least 2 with --quick)");
    const int n = count >= 8 ? 8 : 2;
    if (n == 2) std::fprintf(stderr, "GPU7 not visible: skipping fan-in in quick mode\n");
    setup(n);
    std::vector<Job> jobs;
    for (const auto& path : paths) if (path.dst < n)
        for (const auto& layout : layouts)
            for (bool fetch : {true, false}) jobs.push_back({path, layout, fetch});
    std::mt19937 rng(0x4820u);
    std::puts("path,src_mask,initiators,dst,op,layout,words,stride_bytes,thread_shift,lines_128b,"
              "blocks,threads,ops_per_thread,total_ops,ops_per_word,trial,min_us,max_us,gops,old_sum");
    for (int trial = -1; trial < trials; ++trial) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (const auto& job : jobs) {
            try {
                measure(job, trial, quick || trial < 0 ? shortRounds : rounds);
            } catch (const std::exception&) {
                std::fprintf(stderr, "%s n=%d dst=%d %s %s trial=%d: ", job.path.name,
                             job.path.sources, job.path.dst, job.layout.name,
                             job.fetch ? "atom" : "red", trial);
                throw;
            }
        }
        if (std::fflush(stdout) || std::ferror(stdout)) throw std::runtime_error("CSV write failed");
        std::fprintf(stderr, "%s %d/%d complete (%zu cases)\n",
                     trial < 0 ? "warmup" : "trial", trial + 1, trials, jobs.size());
    }
    for (int i = 0; i < n; ++i) {
        CUDA(cudaSetDevice(i));
        auto& c = cards[i];
        if (c.sums) {
            CUDA(cudaEventDestroy(c.begin));
            CUDA(cudaEventDestroy(c.end));
            CUDA(cudaFree(c.sums));
        }
        if (c.counters) CUDA(cudaFree(c.counters));
        CUDA(cudaStreamDestroy(c.stream));
    }
    CUDA(cudaFreeHost(host));
    CUDA(cudaFreeHost(door));
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool quick = false;
        int trials = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--quick") {
                quick = true;
            } else if (arg == "--trials" && i + 1 < argc) {
                const std::string value(argv[++i]);
                const char* end = value.data() + value.size();
                const auto parsed = std::from_chars(value.data(), end, trials);
                if (parsed.ec != std::errc{} || parsed.ptr != end || trials < 1)
                    throw std::runtime_error("--trials must be a positive integer");
            } else {
                throw std::runtime_error("usage: hotspot [--quick] [--trials N]");
            }
        }
        run(quick, trials ? trials : (quick ? 1 : 7));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
