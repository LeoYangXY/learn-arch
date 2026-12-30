// NVLink payload probes. All allocations are private to this process.
// The small C ABI lets the controller bracket GPU work with read-only NVML samples.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int N = 8, MAX_STREAMS = 16;
using u32 = unsigned;
using u64 = unsigned long long;
using Flag = cuda::atomic_ref<int, cuda::thread_scope_system>;
thread_local std::string failure;

void require(bool yes, const std::string& why) {
    if (!yes) throw std::runtime_error(why);
}
void check(cudaError_t e, const char* op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}
#define GPU(call) check((call), #call)
template<class F> const char* checked(F fn) {
    try { fn(); return nullptr; }
    catch (const std::exception& e) { failure = e.what(); return failure.c_str(); }
}

struct Device {
    int sm, l2, sm_major, sm_minor, engines, pci_domain, pci_bus, pci_device, peer_mask, atom_mask;
};
// src and dst always describe the direction of the useful bytes, never the initiator.
struct Transfer {
    int src, dst, op, bytes, delay_us, src_offset, dst_offset;
};
struct Access {
    int actor, peer, op, rows, lanes, pitch_words, stride_bytes, offset_bytes, blocks, ilp, iterations;
};
struct Door {
    alignas(64) int go;
    alignas(64) int ready[N];
    alignas(64) int expired[N];
};
struct Card {
    cudaStream_t control{}, streams[MAX_STREAMS]{};
    cudaEvent_t begin{}, ends[MAX_STREAMS]{};
    u32 *input{}, *output{}, *bad{};
    u64 *epoch{};
    int sms{}, active{};
};
struct Work {
    Transfer f;
    int owner, q;
    u32* src;
    u32* dst;
    u32 tag;
};
Card cards[N];
Door *door{};
size_t capacity;
std::vector<Work> plan;
u32 sequence;

__device__ __forceinline__ u64 now_ns() {
    u64 v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
    return v;
}
// One waiter per initiating GPU. Host release happens only AFTER all copies,
// events and kernels are enqueued. No timed device has to wait for a Python loop.
__global__ void gate(Door* d, int i, u64* epoch) {
    const u64 start = now_ns();
    Flag(d->ready[i]).store(1, cuda::memory_order_release);
    while (!Flag(d->go).load(cuda::memory_order_acquire)) {
        if (now_ns() - start > 1000000000ULL) {
            Flag(d->expired[i]).store(1, cuda::memory_order_release);
            break;
        }
    }
    *epoch = now_ns();
}
__global__ void stagger(const u64* epoch, int delay_us) {
    const u64 deadline = *epoch + 1000ULL * delay_us;
    while (now_ns() < deadline) { __nanosleep(64); }
}
__device__ __forceinline__ u32 pattern(u32 i, u32 seed) {
    u32 x = (i + seed) * 0x9e3779b1U;
    return (x ^ (x >> 13)) * 0x85ebca6bU;
}
__global__ void fill(u32* p, int words, u32 seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += blockDim.x * gridDim.x)
        p[i] = pattern(i, seed);
}
__global__ void verify(const u32* p, int words, u32 seed, u32* bad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += blockDim.x * gridDim.x)
        if (p[i] != pattern(i, seed)) { atomicExch(bad, 1u); break; }
}
__global__ void vector_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, int n) {
    const int step = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x + threadIdx.x; base < n; base += 4 * step) {
        uint4 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (base + j * step < n) v[j] = src[base + j * step];
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (base + j * step < n) dst[base + j * step] = v[j];
    }
}

void wait(Card& c) { GPU(cudaStreamSynchronize(c.control)); }
void finish_check(Card& c) {
    u32 wrong = 0;
    GPU(cudaMemcpyAsync(&wrong, c.bad, sizeof(wrong), cudaMemcpyDeviceToHost, c.control));
    wait(c);
    require(!wrong, "GPU data verification failed");
}

void open_cards(int mib, Device* info) {
    int count = 0;
    GPU(cudaGetDeviceCount(&count));
    require(count == N && !door, "expected one fresh eight-GPU process");
    require(mib > 0 && mib <= 512, "invalid per-direction allocation");
    capacity = size_t(mib) << 20;
    for (int i = 0; i < N; ++i) {
        GPU(cudaSetDevice(i));
        cudaDeviceProp p{};
        GPU(cudaGetDeviceProperties(&p,i));
        require(p.major == 9 && p.minor == 0 && p.canMapHostMemory, "requires SM90 and mapped host memory");
        info[i] = {p.multiProcessorCount, p.l2CacheSize, p.major, p.minor, p.asyncEngineCount,
                   p.pciDomainID, p.pciBusID, p.pciDeviceID, 0, 0};
        auto& c = cards[i];
        c.sms = p.multiProcessorCount;
        GPU(cudaStreamCreateWithFlags(&c.control, cudaStreamNonBlocking));
        GPU(cudaEventCreate(&c.begin));
        for (int q = 0; q < MAX_STREAMS; ++q) {
            GPU(cudaStreamCreateWithFlags(&c.streams[q], cudaStreamNonBlocking));
            GPU(cudaEventCreate(&c.ends[q]));
        }
        GPU(cudaMalloc(&c.input,capacity));
        GPU(cudaMalloc(&c.output,capacity));
        GPU(cudaMalloc(&c.bad,sizeof(u32)));
        GPU(cudaMalloc(&c.epoch,sizeof(u64)));
    }
    GPU(cudaHostAlloc(&door,sizeof(Door),cudaHostAllocPortable | cudaHostAllocMapped));
    *door = {};
    door->go = 1;
    for (int i = 0; i < N; ++i) {
        GPU(cudaSetDevice(i));
        for (int j = 0; j < N; ++j) if (i != j) {
            int peer = 0, atom = 0;
            GPU(cudaDeviceCanAccessPeer(&peer,i,j));
            require(peer != 0,"peer access unavailable; no staged fallback permitted");
            GPU(cudaDeviceGetP2PAttribute(&atom,cudaDevP2PAttrNativeAtomicSupported,i,j));
            info[i].peer_mask |= 1 << j;
            info[i].atom_mask |= atom << j;
            GPU(cudaDeviceEnablePeerAccess(j,0));
        }
        auto& c = cards[i];
        // Force loading before any host-gated launches.
        gate<<<1,1,0,c.control>>>(door,i,c.epoch);
        stagger<<<1,1,0,c.control>>>(c.epoch,0);
        fill<<<1,256,0,c.control>>>(c.input,256,0);
        vector_copy<<<1,256,0,c.control>>>((uint4*)c.input,(uint4*)c.output,64);
        GPU(cudaGetLastError());
        wait(c);
    }
}

void prepare(const Transfer* flows, int n) {
    require(door && n>0 && n<=N*MAX_STREAMS,"invalid number of transfers");
    plan.clear();
    size_t tx[N]{},rx[N]{};
    for (auto& c:cards) c.active = 0;
    for (int i = 0; i<n; ++i) {
        const auto f = flows[i];
        require(f.src>=0 && f.src<N && f.dst>=0 && f.dst<N && f.src!=f.dst,"invalid pair");
        require(f.op>=0 && f.op<4 && f.bytes>=0 && f.src_offset>=0 && f.dst_offset>=0 &&
                (f.bytes|f.src_offset|f.dst_offset)%16==0 && f.delay_us>=0 && f.delay_us<=100000,
                "invalid operation, alignment or delay");
        const int owner = (f.op&1) ? f.dst : f.src;
        const int slot = cards[owner].active++;
        require(slot<MAX_STREAMS,"too many streams on one GPU");
        size_t s = tx[f.src]+f.src_offset, d = rx[f.dst]+f.dst_offset;
        require(s+f.bytes<=capacity && d+f.bytes<=capacity, "overlapping batch exceeds buffer capacity");
        tx[f.src] = (s+f.bytes+255)&~size_t(255);
        rx[f.dst] = (d+f.bytes+255)&~size_t(255);
        plan.push_back({f,owner,slot,cards[f.src].input+s/4,cards[f.dst].output+d/4,++sequence});
    }
    for (const auto& w:plan) if (w.f.bytes) {
        GPU(cudaSetDevice(w.f.src));
        auto& c = cards[w.f.src];
        fill<<<4*c.sms,256,0,c.control>>>(w.src,w.f.bytes/4,w.tag);
        GPU(cudaGetLastError());
        GPU(cudaSetDevice(w.f.dst));
        GPU(cudaMemsetAsync(w.dst,0,w.f.bytes,cards[w.f.dst].control));
    }
    for (int i=0;i<N;++i) if (tx[i]||rx[i]) { GPU(cudaSetDevice(i)); wait(cards[i]); }
}

void submit(const Work& w) {
    auto& c=cards[w.owner];
    auto stream=c.streams[w.q];
    if (!w.f.bytes) return; // event-only baseline
    if (w.f.op<2) {
        GPU(cudaMemcpyPeerAsync(w.dst,w.f.dst,w.src,w.f.src,w.f.bytes,stream));
    } else {
        int n=w.f.bytes/16, blocks=std::min(4*c.sms,(n+255)/256);
        vector_copy<<<blocks,256,0,stream>>>((uint4*)w.src,(uint4*)w.dst,n);
        GPU(cudaGetLastError());
    }
}
void release_gate() {
    auto limit=std::chrono::steady_clock::now()+std::chrono::milliseconds(750);
    for (int i=0;i<N;++i) if (cards[i].active) {
        while (!Flag(door->ready[i]).load(cuda::memory_order_acquire))
            require(std::chrono::steady_clock::now()<limit,"host gate timed out");
    }
    Flag(door->go).store(1,cuda::memory_order_release);
}
void run(int repeats, float* total_us, bool ordered) {
    require(!plan.empty() && repeats>0 && repeats<=256,"bad trial");
    if (ordered)
        require(repeats==1 && std::none_of(plan.begin(),plan.end(),
                [](const Work& w){return w.f.delay_us!=0;}),"stream chain cannot be staggered or batched");
    *door = {};
    for (int i=0;i<N;++i) if (cards[i].active) {
        GPU(cudaSetDevice(i));
        auto& c=cards[i];
        gate<<<1,1,0,c.control>>>(door,i,c.epoch);
        GPU(cudaGetLastError());
        GPU(cudaEventRecord(c.begin,c.control));
        if (ordered) {
            // One stream per initiating GPU, with a local completion marker
            // after each operation. No inter-device barrier between steps.
            GPU(cudaStreamWaitEvent(c.streams[0],c.begin));
            for (auto w:plan) if (w.owner==i) {
                int event=w.q;
                w.q=0;
                submit(w);
                GPU(cudaEventRecord(c.ends[event],c.streams[0]));
            }
            continue;
        }
        for (int q=0;q<c.active;++q) GPU(cudaStreamWaitEvent(c.streams[q],c.begin));
        for (const auto& w:plan) if (w.owner==i && w.f.delay_us) {
            stagger<<<1,1,0,c.streams[w.q]>>>(c.epoch,w.f.delay_us);
            GPU(cudaGetLastError());
        }
        // Round-major enqueueing: two CE streams must not be confused with two CEs.
        for (int rep=0;rep<repeats;++rep)
            for (const auto& w:plan) if (w.owner==i) submit(w);
        for (int q=0;q<c.active;++q) GPU(cudaEventRecord(c.ends[q],c.streams[q]));
    }
    release_gate();
    for (size_t k=0;k<plan.size();k++) {
        const auto& w=plan[k];
        auto& c=cards[w.owner];
        GPU(cudaSetDevice(w.owner));
        GPU(cudaEventSynchronize(c.ends[w.q]));
        require(!Flag(door->expired[w.owner]).load(cuda::memory_order_acquire),"device gate expired");
        float ms=0;
        GPU(cudaEventElapsedTime(&ms,c.begin,c.ends[w.q]));
        total_us[k]=ms*1000;
    }
}
void check_output() {
    bool used[N]{};
    for (const auto& w:plan) if (w.f.bytes) {
        int g=w.f.dst;
        GPU(cudaSetDevice(g));
        auto& c=cards[g];
        if (!used[g]) GPU(cudaMemsetAsync(c.bad,0,sizeof(u32),c.control));
        used[g]=true;
        verify<<<4*c.sms,256,0,c.control>>>(w.dst,w.f.bytes/4,w.tag,c.bad);
        GPU(cudaGetLastError());
    }
    for (int g=0;g<N;++g) if (used[g]) { GPU(cudaSetDevice(g)); finish_check(cards[g]); }
}

// One logical row = one warp instruction. Each active lane addresses one word.
// pitch is in words; stride is the distance between starts of consecutive rows.
__device__ int index_of(const Access& a,int row,int lane) {
    return row*(a.stride_bytes/4)+lane*a.pitch_words;
}
__global__ void init_access(Access a,u32* p,bool validate,u32* bad) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<a.rows*a.lanes;i+=blockDim.x*gridDim.x) {
        int where=index_of(a,i/a.lanes,i%a.lanes);
        if (!validate) p[where]=a.op==1 ? pattern(where,7) : 0;
        else {
            u32 observed=a.op==1 ? p[i] : p[where];
            u32 wanted=a.op==0 ? pattern(where,7)+a.iterations-1 :
                       a.op==1 ? pattern(where,7) : u32(a.iterations);
            if (observed!=wanted) { atomicExch(bad,1u); break; }
        }
    }
}
template<int OP,int ILP>
__global__ void warp_access(Access a,u32* remote,u32* sink) {
    const int lane=threadIdx.x%32;
    if (lane>=a.lanes) return;
    int first=(blockIdx.x*blockDim.x+threadIdx.x)/32, step=gridDim.x*(blockDim.x/32);
    for (int rep=0;rep<a.iterations;++rep) {
        for (int base=first;base<a.rows;base+=step*ILP) {
            u32 v[ILP];
            #pragma unroll
            for (int j=0;j<ILP;++j) {
                const int r=base+j*step;
                if (r<a.rows) {
                    int idx=index_of(a,r,lane);
                    u32* p=remote+idx;
                    if constexpr (OP==0) {
                        u32 x=pattern(idx,7)+rep;
                        asm volatile("st.global.cg.u32 [%0],%1;" :: "l"(p),"r"(x) : "memory");
                    } else if constexpr (OP==1) {
                        asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v[j]) : "l"(p));
                    } else {
                        v[j]=atomicAdd_system(p,1u);
                    }
                }
            }
            if constexpr (OP!=0) {
                #pragma unroll
                for (int j=0;j<ILP;++j) if (base+j*step<a.rows)
                    ((volatile u32*)sink)[(base+j*step)*a.lanes+lane]=v[j];
            }
        }
    }
}
template<int OP> void issue_access(const Access& a,Card& c,u32* remote) {
    if (a.ilp==1) warp_access<OP,1><<<a.blocks,256,0,c.control>>>(a,remote,c.output);
    else if (a.ilp==4) warp_access<OP,4><<<a.blocks,256,0,c.control>>>(a,remote,c.output);
    else warp_access<OP,8><<<a.blocks,256,0,c.control>>>(a,remote,c.output);
    GPU(cudaGetLastError());
}
float access_trial(const Access& a) {
    require(door && a.actor>=0 && a.actor<N && a.peer>=0 && a.peer<N && a.actor!=a.peer,"invalid actor or peer");
    require(a.rows>0 && a.lanes>0 && a.lanes<=32 && a.pitch_words>=1 && a.pitch_words<=1024 &&
            a.stride_bytes>=4*((a.lanes-1)*a.pitch_words+1) && a.stride_bytes%4==0 &&
            a.offset_bytes>=0 && a.offset_bytes%4==0 && a.op>=0 && a.op<3 &&
            a.blocks>0 && a.blocks<=65535 && (a.ilp==1 || a.ilp==4 || a.ilp==8) &&
            a.iterations>0 && a.iterations<=65536 && size_t(a.rows)*a.stride_bytes+a.offset_bytes<=capacity,
            "invalid access geometry");
    auto& c=cards[a.actor];
    auto& p=cards[a.peer];
    u32* remote=p.input+a.offset_bytes/4;
    GPU(cudaSetDevice(a.peer));
    init_access<<<4*p.sms,256,0,p.control>>>(a,remote,false,p.bad);
    GPU(cudaGetLastError());
    wait(p);
    GPU(cudaSetDevice(a.actor));
    if (a.op != 0) {
        GPU(cudaMemsetAsync(c.output,0xff,size_t(a.rows)*a.lanes*sizeof(u32),c.control));
        wait(c);
    }
    GPU(cudaEventRecord(c.begin,c.control));
    if (a.op==0) issue_access<0>(a,c,remote);
    if (a.op==1) issue_access<1>(a,c,remote);
    if (a.op==2) issue_access<2>(a,c,remote);
    GPU(cudaEventRecord(c.ends[0],c.control));
    GPU(cudaEventSynchronize(c.ends[0]));
    float ms=0;
    GPU(cudaEventElapsedTime(&ms,c.begin,c.ends[0]));
    const int verifier=a.op==1 ? a.actor : a.peer;
    auto& v=cards[verifier];
    GPU(cudaSetDevice(verifier));
    GPU(cudaMemsetAsync(v.bad,0,sizeof(u32),v.control));
    init_access<<<4*v.sms,256,0,v.control>>>(a,a.op==1 ? c.output : remote,true,v.bad);
    GPU(cudaGetLastError());
    finish_check(v);
    if (a.op == 2) {
        // The old value returned by the final add must also have arrived.
        GPU(cudaSetDevice(a.actor));
        GPU(cudaMemsetAsync(c.bad,0,sizeof(u32),c.control));
        // Addressed words of the compact return vector are consecutive.
        auto previous=a;
        previous.pitch_words=1;
        previous.stride_bytes=4*a.lanes;
        previous.iterations--;
        init_access<<<4*c.sms,256,0,c.control>>>(previous,c.output,true,c.bad);
        GPU(cudaGetLastError());
        finish_check(c);
    }
    return ms*1000;
}

// A collision experiment: one interleaved gather grid per reader, possibly
// reading from multiple peer memories. The calibration and timed launches
// use the same physical allocations. The pointer table is on the reader.
struct Probe { int source,reader,chunk; };
struct Target { const u32* ptr; u32 first,seed; };
int probe_bytes=0;
__global__ void read_sectors(const Target* table,int n,int units,bool label,int warps,u32* bad) {
    int w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (w>=warps) return;
    int row=label ? 31-__clz(1+w/units) : w%n;
    Target x=table[row];
    int off=2*(threadIdx.x%32);
    u32 a,b;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                 : "=r"(a),"=r"(b) : "l"(x.ptr+off) : "memory");
    if (a!=pattern(x.first+off,x.seed) || b!=pattern(x.first+off+1,x.seed))
        atomicExch(bad,1u);
}
void init_probes(int mib,bool flip) {
    require(door && mib>=2 && mib<=int(capacity>>20),"invalid probe allocation");
    probe_bytes=mib<<20;
    for (int i=0;i<N;++i) {
        GPU(cudaSetDevice(i));
        auto& c=cards[i];
        if (flip) std::swap(c.input,c.output);
        require(!(reinterpret_cast<uintptr_t>(c.input)%size_t(2<<20)),
                "address study requires 2 MiB aligned buffers");
        fill<<<4*c.sms,256,0,c.control>>>(c.input,probe_bytes/4,i+1);
        GPU(cudaGetLastError());
        wait(c);
    }
}
void read_probes(const Probe* probes,int n,int units,bool label,float* us) {
    require(door && n>=1 && n<=(label ? 10 : 4096) && units>0 && units<=4096,"bad probe size");
    std::vector<Target> requests[N];
    for (int i=0;i<n;++i) {
        auto [src,dst,k]=probes[i];
        require(src>=0 && src<N && dst>=0 && dst<N && src!=dst &&
                k>=0 && k<probe_bytes/256, "invalid stripe request");
        u32 offset=k*64;
        requests[dst].push_back({cards[src].input+offset,offset,u32(src+1)});
    }
    *door={};
    for (int i=0;i<N;++i) {
        auto& c=cards[i];
        c.active=!requests[i].empty();
        if (!c.active) continue;
        GPU(cudaSetDevice(i));
        GPU(cudaMemcpyAsync(c.output,requests[i].data(),requests[i].size()*sizeof(Target),
                            cudaMemcpyHostToDevice,c.control));
        GPU(cudaMemsetAsync(c.bad,0,sizeof(u32),c.control));
        wait(c);
    }
    for (int i=0;i<N;++i) if (cards[i].active) {
        GPU(cudaSetDevice(i));
        auto& c=cards[i];
        int count=requests[i].size();
        int warps=(label ? (1<<count)-1 : count)*units;
        gate<<<1,1,0,c.control>>>(door,i,c.epoch);
        GPU(cudaEventRecord(c.begin,c.control));
        read_sectors<<<(warps+7)/8,256,0,c.control>>>(
            reinterpret_cast<const Target*>(c.output),count,units,label,warps,c.bad);
        GPU(cudaGetLastError());
        GPU(cudaEventRecord(c.ends[0],c.control));
    }
    release_gate();
    for (int i=0;i<N;++i) if (cards[i].active) {
        GPU(cudaSetDevice(i));
        auto& c=cards[i];
        finish_check(c);
        require(!Flag(door->expired[i]).load(cuda::memory_order_acquire),"probe gate expired");
        float ms;
        GPU(cudaEventElapsedTime(&ms,c.begin,c.ends[0]));
        us[i]=ms*1000;
    }
}
} // namespace

extern "C" const char* nvl_open(int mib,Device* info) {
    return checked([&]{ open_cards(mib,info); });
}
extern "C" const char* nvl_plan(const Transfer* flows,int n) {
    return checked([&]{ prepare(flows,n); });
}
extern "C" const char* nvl_run(int repeats,float* times,int ordered) {
    auto result=checked([&]{ run(repeats,times,ordered!=0); });
    if (result && door) Flag(door->go).store(1,cuda::memory_order_release);
    return result;
}
extern "C" const char* nvl_verify() { return checked(check_output); }
extern "C" const char* nvl_access(Access* a,float* us) {
    return checked([&]{ *us=access_trial(*a); });
}
extern "C" const char* nvl_probe_init(int mib,int flip) {
    return checked([&]{init_probes(mib,flip!=0);});
}
extern "C" const char* nvl_probe(const Probe* probes,int n,int units,int label,float* times) {
    auto result=checked([&]{ read_probes(probes,n,units,label!=0,times); });
    if (result && door) Flag(door->go).store(1,cuda::memory_order_release);
    return result;
}
extern "C" const char* nvl_close() {
    return checked([]{
        for (int i=0;i<N;++i) {
            GPU(cudaSetDevice(i));
            auto& c=cards[i];
            GPU(cudaStreamDestroy(c.control));
            GPU(cudaEventDestroy(c.begin));
            for (int q=0;q<MAX_STREAMS;++q) {
                GPU(cudaStreamDestroy(c.streams[q]));
                GPU(cudaEventDestroy(c.ends[q]));
            }
            for (int j=0;j<N;++j) if(i!=j) GPU(cudaDeviceDisablePeerAccess(j));
            GPU(cudaFree(c.input)); GPU(cudaFree(c.output));
            GPU(cudaFree(c.bad)); GPU(cudaFree(c.epoch));
            c=Card{};
        }
        GPU(cudaFreeHost(door));
        door=nullptr;
        plan.clear();
    });
}
