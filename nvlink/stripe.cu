// Observe the link selected by accesses to *our own* remote allocation.
// No physical address queries. Re-map an alias only with all requests drained.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace {
using u32 = unsigned;
constexpr size_t region = 2u << 20;
constexpr int chunks = region / 256, max_bins = 10;
constexpr int warps = 8;
constexpr size_t reserved = 32 * region;
constexpr size_t distance = 17 * region;
int actor, memory;
thread_local std::string error_msg;
CUdeviceptr va;
CUmemGenericAllocationHandle page[2]{};
u32 *ids, *bad;
cudaEvent_t t1, t2;
int backing;

void check(CUresult err, const char* name) {
    if (err == CUDA_SUCCESS) return;
    const char* text = nullptr;
    cuGetErrorString(err, &text);
    throw std::runtime_error(std::string(name)+": "+(text ? text : "CUDA driver error"));
}
void check(cudaError_t err, const char* name) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(name)+": "+cudaGetErrorString(err));
}
#define CUDA(x) check((x), #x)
template<typename F> const char* guarded(F f) {
    try { f(); return nullptr; }
    catch (const std::exception& e) { error_msg=e.what(); return error_msg.c_str(); }
}
__host__ __device__ u32 tag(u32 i, u32 which) {
    return (i * 0x85ebca6bu + (which + 1) * 17u) ^ (i >> 5);
}
__global__ void populate(u32* p, int which) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<region/4) p[i]=tag(i,which);
}

// One warp reads exactly 256 bytes. In label mode row j is visited 2^j
// times as often as row zero. Decoding is accepted only if the two sets
// of 18 observed NVML increments form a valid, volume-preserving partition.
template<bool LABEL>
__global__ void gather(const u32* remote, int which, const u32* index, int n,
                       int units, int total, u32* fail) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (warp>=total) return;
    int row=LABEL ? 31-__clz(1+warp/units) : warp%n;
    int i=64*index[row]+2*(threadIdx.x%32);
    u32 x,y;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                 : "=r"(x),"=r"(y) : "l"(remote+i) : "memory");
    if (x!=tag(i,which) || y!=tag(i+1,which)) atomicExch(fail, 1u);
}
void map(CUdeviceptr address, int k) {
    CUDA(cuMemMap(address, region, 0, page[k], 0));
    CUmemAccessDesc acc[2]{};
    for (int i=0;i<2;i++) {
        acc[i].location={CU_MEM_LOCATION_TYPE_DEVICE,i ? memory : actor};
        acc[i].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    CUDA(cuMemSetAccess(address,region,acc,2));
}
} // namespace

extern "C" const char* stripe_open(int reader, int source) {
    return guarded([reader,source]{
        if (reader==source || reader<0 || reader>=8 || source<0 || source>=8)
            throw std::runtime_error("invalid VMM pair");
        actor=reader;
        memory=source;
        CUDA(cudaSetDevice(memory));
        CUmemAllocationProp prop{};
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location={CU_MEM_LOCATION_TYPE_DEVICE,memory};
        size_t granularity;
        CUDA(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        if (region % granularity) throw std::runtime_error("2 MiB mapping unavailable");
        CUDA(cuMemAddressReserve(&va,reserved,region,0,0));
        for (int k=0;k<2;k++) {
            CUDA(cuMemCreate(&page[k],region,&prop,0));
            map(va+region*k,k);
            populate<<<region/(256*4),256>>>((u32*)(va+region*k),k);
            CUDA(cudaGetLastError());
        }
        CUDA(cudaDeviceSynchronize());
        backing=0;
        map(va+distance,0);
        CUDA(cudaSetDevice(actor));
        CUDA(cudaMalloc(&ids,chunks*sizeof(u32)));
        CUDA(cudaMalloc(&bad,sizeof(u32)));
        CUDA(cudaEventCreate(&t1));
        CUDA(cudaEventCreate(&t2));
    });
}
extern "C" const char* stripe_remap() {
    return guarded([]{
        CUDA(cudaSetDevice(actor));
        CUDA(cudaDeviceSynchronize());
        CUDA(cuMemUnmap(va+distance,region));
        backing=1;
        map(va+distance,1);
    });
}
extern "C" const char* stripe_run(int alias, int label, const u32* rows, int n,
                                  int units, float* us) {
    return guarded([&]{
        if (n<1 || n>(label ? max_bins : chunks) || units<1 || units>8192 ||
            std::any_of(rows,rows+n,[](u32 i){return i>=chunks;}))
            throw std::runtime_error("invalid gather indices");
        CUDA(cudaSetDevice(actor));
        CUDA(cudaMemcpy(ids,rows,n*sizeof(u32),cudaMemcpyHostToDevice));
        CUDA(cudaMemset(bad,0,sizeof(u32)));
        const auto* p=(const u32*)(va+(alias ? distance : 0));
        int total=(label ? ((1<<n)-1) : n)*units;
        int blocks=(total+warps-1)/warps;
        CUDA(cudaEventRecord(t1));
        if (label) gather<true><<<blocks,32*warps>>>(p,alias ? backing : 0,ids,n,units,total,bad);
        else gather<false><<<blocks,32*warps>>>(p,alias ? backing : 0,ids,n,units,total,bad);
        CUDA(cudaEventRecord(t2));
        CUDA(cudaGetLastError());
        CUDA(cudaEventSynchronize(t2));
        float ms;
        CUDA(cudaEventElapsedTime(&ms,t1,t2));
        *us=1000*ms;
        u32 wrong;
        CUDA(cudaMemcpy(&wrong,bad,sizeof(u32),cudaMemcpyDeviceToHost));
        if (wrong) throw std::runtime_error("remote data check failed");
    });
}
extern "C" const char* stripe_close() {
    return guarded([]{
        CUDA(cudaSetDevice(actor));
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaFree(ids)); CUDA(cudaFree(bad));
        CUDA(cudaEventDestroy(t1)); CUDA(cudaEventDestroy(t2));
        CUDA(cuMemUnmap(va+distance,region));
        for (int k=0;k<2;k++) {
            CUDA(cuMemUnmap(va+region*k,region));
            CUDA(cuMemRelease(page[k]));
        }
        CUDA(cuMemAddressFree(va,reserved));
    });
}
