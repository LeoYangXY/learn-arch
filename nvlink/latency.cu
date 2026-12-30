// nvcc -O3 -arch=sm_90 -std=c++17 latency.cu -o latency
// One outstanding dependent operation, one active thread; no inter-GPU clock
// subtraction. These are effective loop latencies, not bare link transit times.
#include <cuda_runtime.h>
#include <cuda/atomic>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Word = unsigned;
using Time = unsigned long long;
static_assert(sizeof(Word) == 4);

void check(cudaError_t err, const char* call, int line) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::to_string(line) + ": " + call + ": " +
                                 cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call, __LINE__)

struct alignas(128) Node { Word next; };
static_assert(sizeof(Node) == 128);
constexpr Word hotNodes = 1u << 10, largeNodes = 1u << 21;
constexpr Word hotWarm = 2048, hotSteps = 8192;
constexpr Word largeWarm = 4096, largeSteps = 32768;
constexpr Word atomWarm = 512, atomSteps = 4096;
constexpr Word pingWarm = 256, pingSteps = 2048;
constexpr Time timeoutNs = 2'000'000'000ull;

struct Reference {
    Word initial, afterWarm, last, sum;
};
struct Result {
    Time begin, end;
    Word last, sum;
};

// Predicate the timer read on completion of the last load / returned atomic.
// Zero is an invalid timestamp. Feed the start timestamp back into the first
// measured operand so neither end of the chain can cross a timing boundary.
__device__ __forceinline__ Time stamp(Word value, Word expected) {
    Time t;
    asm volatile("{ .reg .pred ok;\n\t"
                 "setp.eq.u32 ok, %1, %2;\n\t"
                 "mov.u64 %0, 0;\n\t"
                 "@ok mov.u64 %0, %%globaltimer; }"
                 : "=l"(t) : "r"(value), "r"(expected) : "memory");
    return t;
}

__device__ __forceinline__ Word follow(const Node* ring, Word index) {
    Word next;
    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(next) : "l"(&ring[index].next) : "memory");
    return next;
}

__global__ void chase(const Node* ring, Word warm, Word steps,
                      Reference ref, Result* out) {
    Word index = ref.initial;
    for (Word i = 0; i < warm; ++i) index = follow(ring, index);
    const Time begin = stamp(index, ref.afterWarm);
    index = begin ? index : 0;
    Word sum = 0;
    #pragma unroll 1
    for (Word i = 0; i < steps; ++i) {
        index = follow(ring, index);
        sum += index;
    }
    const Time end = stamp(index, ref.last);
    *out = {begin, end, index, sum};
}

__host__ __device__ Word addend(Word previous) {
    return (previous ^ 0xa5a5a5a5u) | 1u;
}

__global__ void atomicChain(Word* counter, Reference ref, Result* out) {
    Word previous = ref.initial;
    #pragma unroll 1
    for (Word i = 0; i < atomWarm; ++i)
        previous = atomicAdd_system(counter, addend(previous));
    const Time begin = stamp(previous, ref.afterWarm);
    previous = begin ? previous : 0;
    Word sum = 0;
    #pragma unroll 1
    for (Word i = 0; i < atomSteps; ++i) {
        previous = atomicAdd_system(counter, addend(previous));
        sum += previous;
    }
    const Time end = stamp(previous, ref.last);
    *out = {begin, end, previous, sum};
}

__device__ __forceinline__ Time nowNs() {
    Time t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

// Each GPU writes only its peer's bell and polls only its own. Both waits
// have independent device-local deadlines, even if the other launch fails.
__global__ void pingpong(Word* local, Word* peer, bool initiator, Result* out) {
    using Bell = cuda::atomic_ref<Word, cuda::thread_scope_system>;
    Bell inbox(*local), remote(*peer);
    const Time launched = nowNs();
    Time begin = 0;
    for (Word seq = 1; seq <= pingWarm + pingSteps; ++seq) {
        if (initiator) remote.store(seq, cuda::memory_order_release);
        Word polls = 0;
        for (;;) {
            const Word seen = inbox.load(cuda::memory_order_acquire);
            if (seen == seq) break;
            if (seen != seq - 1 ||
                (++polls % 32 == 0 && nowNs() - launched >= timeoutNs)) {
                *out = {0, 0, seq - 1, seen};
                return;
            }
        }
        if (!initiator) remote.store(seq, cuda::memory_order_release);
        if (seq == pingWarm) begin = nowNs();
    }
    const Time end = nowNs();
    *out = {begin, end, pingWarm + pingSteps, 0};
}

// The permutation defines one cycle, not a random mapping with short loops.
// Large samples walk distinct contiguous windows of that random order on
// each destination until the cycle wraps. They do not time a full sweep.
struct Ring {
    std::vector<Word> order;
    explicit Ring(Word count, std::mt19937& rng) : order(count) {
        for (Word i = 0; i < count; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
    }
    std::vector<Node> image() const {
        std::vector<Node> nodes(order.size());
        for (size_t i = 0; i < order.size(); ++i)
            nodes[order[i]].next = order[(i + 1) % order.size()];
        return nodes;
    }
    Reference reference(size_t offset, Word warm, Word steps) const {
        const auto at = [&](size_t i) { return order[i % order.size()]; };
        offset += warm;
        Word sum = 0;
        for (Word i = 1; i <= steps; ++i) sum += at(offset + i);
        return {at(offset - warm), at(offset), at(offset + steps), sum};
    }
};

Reference atomicReference(Word& counter) {
    Reference ref{0x31415926u, 0, 0, 0};
    Word previous = ref.initial;
    counter = 0;
    for (Word i = 1; i <= atomWarm + atomSteps; ++i) {
        const Word old = counter;
        counter += addend(previous);
        previous = old;
        if (i == atomWarm) ref.afterWarm = old;
        if (i > atomWarm) ref.sum += old;
    }
    ref.last = previous;
    return ref;
}

struct Device {
    int id;
    cudaStream_t stream;
    Node *hot, *large;
    Word *counter, *bell;
    Result* result;

    void select() const { CUDA(cudaSetDevice(id)); }
    void clear(Word* word) const {
        select();
        CUDA(cudaMemsetAsync(word, 0, sizeof(Word), stream));
        CUDA(cudaStreamSynchronize(stream));
    }
    Result collect() const {
        select();
        CUDA(cudaStreamSynchronize(stream));
        Result r{};
        CUDA(cudaMemcpy(&r, result, sizeof(r), cudaMemcpyDeviceToHost));
        return r;
    }
};

void setup(std::vector<Device>& devices, const Ring& hot, const Ring& large) {
    const int n = int(devices.size());
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, i));
        const std::string name(prop.name);
        if (name.find("NVIDIA H20") != 0 || prop.major != 9 || prop.minor != 0 ||
            !prop.unifiedAddressing)
            throw std::runtime_error("expected UVA sm_90 H20 at ordinal " +
                                     std::to_string(i) + ", got " + name);
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            int access = 0, native = 0;
            CUDA(cudaDeviceCanAccessPeer(&access, i, j));
            CUDA(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, i, j));
            if (!access || !native)
                throw std::runtime_error("need P2P access and native atomics: " +
                                         std::to_string(i) + " -> " + std::to_string(j));
        }
    }
    const auto small = hot.image();
    const auto big = large.image();
    for (int i = 0; i < n; ++i) {
        auto& d = devices[i];
        d.id = i;
        d.select();
        CUDA(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
        CUDA(cudaMalloc(&d.hot, small.size() * sizeof(Node)));
        CUDA(cudaMalloc(&d.large, big.size() * sizeof(Node)));
        CUDA(cudaMalloc(&d.counter, sizeof(Word)));
        CUDA(cudaMalloc(&d.bell, sizeof(Word)));
        CUDA(cudaMalloc(&d.result, sizeof(Result)));
        CUDA(cudaMemcpy(d.hot, small.data(), small.size() * sizeof(Node), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(d.large, big.data(), big.size() * sizeof(Node), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        // Force lazy module loading before any mutually waiting kernels.
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr, pingpong));
    }
    for (const auto& d : devices) {
        d.select();
        for (int j = 0; j < n; ++j)
            if (d.id != j) CUDA(cudaDeviceEnablePeerAccess(j, 0));
    }
}

enum Kind { Hot, Large, Atomic, Ping };
struct Job { Kind kind; int src, dst; };
struct Config { const char* name; size_t bytes; Word warm, steps; };
constexpr Config configs[] = {
    {"chase_hot", hotNodes * sizeof(Node), hotWarm, hotSteps},
    {"chase_large", largeNodes * sizeof(Node), largeWarm, largeSteps},
    {"atomic_add_system", sizeof(Word), atomWarm, atomSteps},
    {"pingpong_rtt", 2 * sizeof(Word), pingWarm, pingSteps},
};

Time measure(const Job& job, const std::vector<Device>& devices,
             const Ring& hot, const Ring& large, int trial) {
    const auto& src = devices[job.src];
    const auto& dst = devices[job.dst];
    const auto& cfg = configs[job.kind];
    Reference ref{};
    Word finalCounter = 0;
    if (job.kind == Ping) {
        src.clear(src.bell);
        dst.clear(dst.bell);
        pingpong<<<1, 1, 0, dst.stream>>>(dst.bell, src.bell, false, dst.result);
        CUDA(cudaGetLastError());
        src.select();
        pingpong<<<1, 1, 0, src.stream>>>(src.bell, dst.bell, true, src.result);
    } else if (job.kind == Atomic) {
        ref = atomicReference(finalCounter);
        dst.clear(dst.counter);
        src.select();
        atomicChain<<<1, 1, 0, src.stream>>>(dst.counter, ref, src.result);
    } else {
        const bool small = job.kind == Hot;
        const size_t window = size_t(trial) * devices.size() + job.src;
        const size_t offset = small ? window * 127 : window * (cfg.warm + cfg.steps);
        ref = (small ? hot : large).reference(offset, cfg.warm, cfg.steps);
        src.select();
        chase<<<1, 1, 0, src.stream>>>(small ? dst.hot : dst.large, cfg.warm,
                                       cfg.steps, ref, src.result);
    }
    CUDA(cudaGetLastError());
    const Result r = src.collect();
    if (job.kind == Ping) {
        const Result reply = dst.collect();
        if (r.last != pingWarm + pingSteps || reply.last != pingWarm + pingSteps)
            throw std::runtime_error("pingpong timeout or sequence error; completed src=" +
                                     std::to_string(r.last) + ", dst=" + std::to_string(reply.last));
    } else if (r.last != ref.last || r.sum != ref.sum) {
        throw std::runtime_error("wrong final value or checksum");
    }
    if (job.kind == Atomic) {
        Word actual = 0;
        dst.select();
        CUDA(cudaMemcpy(&actual, dst.counter, sizeof(actual), cudaMemcpyDeviceToHost));
        if (actual != finalCounter) throw std::runtime_error("wrong atomic counter");
    }
    if (!r.begin || r.end <= r.begin) throw std::runtime_error("invalid warmup result or timer");
    return r.end - r.begin;
}

void run(bool quick, int trials) {
    int count = 0;
    CUDA(cudaGetDeviceCount(&count));
    if (quick ? count < 2 : count != 8)
        throw std::runtime_error("need 8 visible GPUs (at least 2 with --quick)");
    const int n = quick ? 2 : 8;
    std::mt19937 rng(0x4820cafeu);
    const Ring hot(hotNodes, rng), large(largeNodes, rng);
    std::vector<Device> devices(n);
    setup(devices, hot, large);
    std::vector<Job> jobs;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (Kind k : {Hot, Large, Atomic, Ping})
                if (i != j || k != Ping) jobs.push_back({k, i, j});

    std::puts("kind,src,dst,bytes,steps,trial,ns_per_op,warmup_steps,elapsed_ns");
    // Untimed pass touches every local/peer path, without consuming any
    // large-ring windows. Each recorded kernel also has its own warmup.
    for (int trial = -1; trial < trials; ++trial) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (const auto& j : jobs) {
            if (trial < 0 && j.kind == Large) continue;
            const auto& cfg = configs[j.kind];
            try {
                const Time ns = measure(j, devices, hot, large, std::max(0, trial));
                if (trial >= 0)
                    std::printf("%s,%d,%d,%zu,%u,%d,%.6f,%u,%llu\n", cfg.name, j.src,
                                j.dst, cfg.bytes, cfg.steps, trial, double(ns) / cfg.steps,
                                cfg.warm, ns);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s %d -> %d trial %d: ", cfg.name, j.src, j.dst, trial);
                throw;
            }
        }
        if (std::fflush(stdout) || std::ferror(stdout))
            throw std::runtime_error("CSV write failed");
    }
    for (const auto& d : devices) {
        d.select();
        CUDA(cudaFree(d.hot));
        CUDA(cudaFree(d.large));
        CUDA(cudaFree(d.counter));
        CUDA(cudaFree(d.bell));
        CUDA(cudaFree(d.result));
        CUDA(cudaStreamDestroy(d.stream));
    }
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
                throw std::runtime_error("usage: latency [--quick] [--trials N]");
            }
        }
        run(quick, trials ? trials : (quick ? 1 : 5));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
