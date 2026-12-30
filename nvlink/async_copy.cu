// nvcc -std=c++17 -arch=sm_90 -O3 async_copy.cu -o async_copy
// Linear, descriptor-free Hopper TMA (cp.async.bulk), not cp.async.bulk.tensor
// or the older per-thread cp.async. Device numbers are CUDA-visible ordinals.
#include <cuda_runtime.h>

#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr unsigned MiB = 1u << 20;
constexpr unsigned capacity = 128 * MiB;

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

// One issuing thread, one private slot, one tile per CTA. There are no
// other readers/writers of this shared memory and no inter-CTA dependencies.
__global__ void bulk_copy(const unsigned* src, unsigned* dst, unsigned bytes, unsigned tile) {
    extern __shared__ __align__(128) unsigned char slot[];
    __shared__ __align__(8) unsigned long long barrier;
    const unsigned smem = __cvta_generic_to_shared(slot);
    const unsigned bar = __cvta_generic_to_shared(&barrier);
    const unsigned offset = blockIdx.x * tile;
    const unsigned n = min(tile, bytes - offset);
    src += offset / sizeof(unsigned);
    dst += offset / sizeof(unsigned);

    // Publish generic barrier initialization to the async proxy. Register
    // the exact byte count before issuing the load, including a short tail.
    unsigned long long token;
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%1], 1;\n\t"
        "fence.proxy.async.shared::cta;\n\t"
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;\n\t"
        : "=l"(token) : "r"(bar), "r"(n) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(smem), "l"(src), "r"(n), "r"(bar) : "memory");

    // try_wait may wake spuriously. Never consume an incomplete tile.
    unsigned long long first_miss = 0;
    for (;;) {
        unsigned ready;
        asm volatile(
            "{ .reg .pred p;\n\t"
            "mbarrier.try_wait.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(ready) : "r"(bar), "l"(token) : "memory");
        if (ready) break;
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (!first_miss) first_miss = now;
        if (now - first_miss > 250000000ull) __trap();  // fail closed, no slot reuse
    }

    // Load completion includes an async-to-generic proxy fence. Order the
    // acquired tile before the async store. Full wait, NOT wait_group.read:
    // both the shared read and global write must finish before CTA retirement.
    asm volatile(
        "fence.proxy.async.shared::cta;\n\t"
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n\t"
        "cp.async.bulk.commit_group;\n\t"
        "cp.async.bulk.wait_group 0;\n\t"
        "mbarrier.inval.shared::cta.b64 [%3];"
        :: "l"(dst), "r"(smem), "r"(n), "r"(bar) : "memory");
}

__device__ unsigned pattern(unsigned i, unsigned seed) {
    unsigned x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

__global__ void fill(unsigned* p, unsigned words, unsigned seed, unsigned mask) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) p[i] = pattern(i, seed) ^ mask;
}

__global__ void verify(const unsigned* p, unsigned words, unsigned seed, unsigned* bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words && p[i] != pattern(i, seed)) atomicMin(bad, i);
}

struct Card {
    int id = -1;
    unsigned *input = nullptr, *output = nullptr, *bad = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    void init(int ordinal, unsigned limit) {
        id = ordinal;
        CUDA(cudaSetDevice(id));
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, id));
        if (prop.major != 9 || prop.minor != 0 || !prop.unifiedAddressing)
            throw std::runtime_error("requires SM90 and unified addressing on every selected GPU");
        CUDA(cudaMalloc(&input, limit));
        CUDA(cudaMalloc(&output, limit));
        CUDA(cudaMalloc(&bad, sizeof(unsigned)));
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
    }

    ~Card() {
        if (id < 0 || cudaSetDevice(id) != cudaSuccess) return;
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (bad) cudaFree(bad);
        if (output) cudaFree(output);
        if (input) cudaFree(input);
    }
};

void enable_peer(int actor, int peer) {
    int supported = 0;
    CUDA(cudaDeviceCanAccessPeer(&supported, actor, peer));
    if (!supported) throw std::runtime_error("direct peer access unavailable; no fallback");
    CUDA(cudaSetDevice(actor));
    CUDA(cudaDeviceEnablePeerAccess(peer, 0));
}

// One synchronous batch per round: two local fills, one copy, one local
// full verification. No enqueue-ahead or device-side repetition loop.
void measure(Card& src, Card& dst, Card& actor, unsigned bytes, unsigned tile, int trials) {
    const char* mode = src.id == dst.id ? "tma_local" :
                       actor.id == src.id ? "tma_push" : "tma_pull";
    if (!bytes || bytes > capacity || !tile || (bytes | tile) % 16)
        throw std::runtime_error("invalid bulk size or alignment");
    const unsigned words = bytes / sizeof(unsigned);
    const unsigned blocks = (words + 255) / 256;
    const unsigned tiles = (bytes + tile - 1) / tile;
    using Clock = std::chrono::steady_clock;
    for (int trial = -1; trial < trials; ++trial) {
        const auto begin = Clock::now();
        const unsigned seed = (trial + 2u) * 0x9e3779b9u ^ bytes ^ tile;

        // Finish all generic global writes on the owning GPUs before the
        // launch boundary. Every destination byte starts deliberately wrong.
        CUDA(cudaSetDevice(src.id));
        fill<<<blocks, 256>>>(src.input, words, seed, 0u);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaSetDevice(dst.id));
        fill<<<blocks, 256>>>(dst.output, words, seed, ~0u);
        CUDA(cudaGetLastError());
        CUDA(cudaMemset(dst.bad, 0xff, sizeof(unsigned)));
        CUDA(cudaDeviceSynchronize());

        CUDA(cudaSetDevice(actor.id));
        CUDA(cudaEventRecord(actor.start));
        bulk_copy<<<tiles, 1, tile>>>(src.input, dst.output, bytes, tile);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(actor.stop));
        CUDA(cudaEventSynchronize(actor.stop));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, actor.start, actor.stop));

        // The only D2H transfer is a verification status, never the payload.
        CUDA(cudaSetDevice(dst.id));
        verify<<<blocks, 256>>>(dst.output, words, seed, dst.bad);
        CUDA(cudaGetLastError());
        unsigned bad;
        CUDA(cudaMemcpy(&bad, dst.bad, sizeof(bad), cudaMemcpyDeviceToHost));
        if (bad != ~0u || !(ms > 0)) {
            std::fprintf(stderr, "%s %d->%d bytes=%u tile=%u trial=%d ms=%g first_bad_word=%u\n",
                         mode, src.id, dst.id, bytes, tile, trial, ms, bad);
            throw std::runtime_error("verification or timing failed");
        }
        if (Clock::now() - begin >= std::chrono::seconds(2))
            throw std::runtime_error("batch exceeded 2 s; refusing further work");
        if (trial >= 0)
            std::printf("%s,%d,%d,%u,%u,%d,%.6f,%d,%d\n", mode, src.id, dst.id,
                        bytes, tile, trial, 1000.0 * ms, actor.id, int((bytes & (bytes - 1)) != 0));
    }
}

void run(bool quick, int trials) {
    int count = 0;
    CUDA(cudaGetDeviceCount(&count));
    if (count < (quick ? 2 : 5))
        throw std::runtime_error("need visible ordinals 0,1,4 (0,1 for --quick)");
    Card cards[3];
    const int used = quick ? 2 : 3;
    for (int i = 0; i < used; ++i)
        cards[i].init(i == 2 ? 4 : i, quick ? 3 * MiB : capacity);
    for (int i = 1; i < used; ++i) {
        enable_peer(0, cards[i].id);
        enable_peer(cards[i].id, 0);
    }
    std::puts("mode,src,dst,bytes,tile,trial,us,actor,holdout");
    for (unsigned bytes : {MiB, 2 * MiB, 3 * MiB, 4 * MiB, 8 * MiB, 11 * MiB + 128,
                           16 * MiB, 32 * MiB, 45 * MiB, 64 * MiB, 93 * MiB, capacity}) {
        if (quick && bytes != MiB && bytes != 3 * MiB) continue;
        for (unsigned tile : {4096u, 16384u, 32768u}) {
            if (quick && tile > 16384) continue;
            for (int i = 0; i < used; ++i)
                measure(cards[i], cards[i], cards[i], bytes, tile, trials);
            for (int i = 1; i < used; ++i) {
                for (int from : {0, i}) {
                    Card &src = cards[from], &dst = cards[i - from];
                    measure(src, dst, src, bytes, tile, trials);
                    measure(src, dst, dst, bytes, tile, trials);
                }
            }
            std::fflush(stdout);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        bool quick = false;
        int trials = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--quick") quick = true;
            else if (arg == "--trials" && i + 1 < argc) {
                const std::string_view text(argv[++i]);
                const auto end = text.data() + text.size();
                const auto result = std::from_chars(text.data(), end, trials);
                if (result.ec != std::errc{} || result.ptr != end || trials < 1 || trials > 10000)
                    throw std::runtime_error("--trials expects 1..10000");
            } else throw std::runtime_error("usage: async_copy [--quick] [--trials N]");
        }
        run(quick, trials ? trials : (quick ? 1 : 5));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "async_copy: %s\n", e.what());
        return 1;
    }
}
