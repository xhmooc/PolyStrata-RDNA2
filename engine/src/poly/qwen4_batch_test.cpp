// Device-level checks for the optional Windows Qwen4 batched decode path.
#include "qwen4_batch.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> struct DevBuf {
    T* p = nullptr;
    explicit DevBuf(size_t n) { void* mem = nullptr; check(cudaMalloc(&mem, n*sizeof(T))); p=static_cast<T*>(mem); }
    ~DevBuf() { cudaFree(p); }
    void put(const T* in, size_t n) { check(cudaMemcpy(p, in, n*sizeof(T), cudaMemcpyHostToDevice)); }
    void get(T* out, size_t n) { check(cudaMemcpy(out, p, n*sizeof(T), cudaMemcpyDeviceToHost)); }
};
template<class T> struct HostBuf {
    T* p = nullptr;
    explicit HostBuf(size_t n) { check(cudaHostAlloc(reinterpret_cast<void**>(&p), n*sizeof(T), cudaHostAllocMapped)); }
    ~HostBuf() { cudaFreeHost(p); }
};
static std::vector<int> best(const float* v, int n) {
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin()+20, ids.end(), [v](int a, int b) {
        return v[a] == v[b] ? a < b : v[a] > v[b];
    });
    return ids;
}
static void select_test(int rows, int vocab) {
    using C = Q4Candidates;
    std::vector<float> logits(size_t(vocab)*rows);
    std::mt19937 rng(9821);
    DevBuf<float> device(logits.size());
    DevBuf<C> dst(rows);
    std::vector<C> out(rows);
    for (int kind=0; kind<5; ++kind) {
        for (size_t i=0; i<logits.size(); ++i) {
            float& x=logits[i];
            x=float(int(rng()%601)-300)/16.f;
            if (kind==1) x=(i%2) ? -0.0f : 0.0f;
            if (kind==2) x=(i%vocab)<20 ? 4.f : -10.f;
            if (kind==3) x=(i%vocab)>=size_t(vocab-25) ? 4.f : -10.f;
            if (kind==4) x=std::bit_cast<float>(uint32_t(1u+rng()%0x7f7fffffu));
        }
        device.put(logits.data(), logits.size());
        q4_collect_candidates(device.p, vocab, rows, dst.p, nullptr);
        dst.get(out.data(), rows);
        for (int r=0; r<rows; ++r) {
            const C& c=out[r];
            for (int flag:c.invalid) require(!flag,"unexpected nonfinite flag");
            const float* p=logits.data()+size_t(r)*vocab;
            const auto dense=best(p,vocab), small=best(c.values,C::kSize);
            for (int i=0;i<20;++i) {
                require(c.ids[small[i]]==dense[i],"candidate id or tie order");
                require(std::memcmp(c.values+small[i],p+dense[i],sizeof(float))==0,"candidate bits");
            }
        }
    }
    logits[0]=std::numeric_limits<float>::quiet_NaN();
    logits.back()=-std::numeric_limits<float>::infinity();
    device.put(logits.data(),logits.size());
    q4_collect_candidates(device.p,vocab,rows,dst.p,nullptr);
    dst.get(out.data(),rows);
    require(out.front().invalid[0] && out.back().invalid[C::kRanges-1],"missing dense fallback");
    std::printf("top-k rows=%d vocab=%d passed\n",rows,vocab);
}
static void transport_test() {
    constexpr int width=2048, max_rows=kBellJobs/8, ne=kBellJobs;
    DevBuf<float> x(width*max_rows), y(width*max_rows), w(ne);
    DevBuf<int32_t> ids(ne);
    DevBuf<uint32_t> seq(4);
    DevBuf<const void*> slots(ne);
    HostBuf<ExpertBell> bell(1);
    HostBuf<float> hx(width*max_rows), hy(width*max_rows);
    std::vector<float> data(width*max_rows), acc(data.size()), weights(ne);
    std::vector<int32_t> picks(ne);
    std::vector<const void*> table(ne);
    std::iota(data.begin(),data.end(),1.f);
    std::iota(picks.begin(),picks.end(),0);
    for (int i=0;i<ne;++i) weights[i]=i*.125f;
    ids.put(picks.data(),ne);
    x.put(data.data(),data.size());
    w.put(weights.data(),ne);
    std::memset(bell.p,0,sizeof(ExpertBell));
    uint32_t words[4]={UINT32_MAX,0,0,0};
    seq.put(words,4);
    int cases=0;
    for (int rows=2;rows<=max_rows;++rows) {
        const unsigned full=(1u<<rows)-1;
        const unsigned tests=rows<=8 ? full+1 : 16;
        for (unsigned test=0;test<tests+2;++test) {
            const bool abort=test==tests+1;
            const unsigned active=test>=tests ? full : rows<=8 ? test : (test*0x8889u)&full;
            std::vector<int> expected;
            for (int i=0;i<ne;++i) {
                const bool missing=(active&(1u<<(i/8))) && (test==tests || i%8==0 || i%3==0);
                if (missing && !abort) expected.push_back(i);
                table[i]=missing ? nullptr : data.data();
            }
            slots.put(table.data(),ne);
            y.put(data.data(),data.size());
            bell.p->abort=abort ? 1u : 0u;
            const uint32_t prior=bell.p->ring;
            q4_send_rows(slots.p,ids.p,w.p,ne,5,x.p,hx.p,width,rows,bell.p,seq.p,nullptr);
            check(cudaDeviceSynchronize());
            if (expected.empty()) {
                require(prior==bell.p->ring,"unexpected CPU work");
            } else {
                require(bell.p->ring!=0 && bell.p->ring!=prior,"missing CPU notification");
                require(bell.p->layer==5 && bell.p->n==int(expected.size()),"job count");
                require(bell.p->rows==std::popcount(active),"row count");
                for (int j=0;j<int(expected.size());++j) {
                    const int id=expected[j], r=id/8, k=std::popcount(active&((1u<<r)-1));
                    require(bell.p->e[j]==id && bell.p->row[j]==k && bell.p->w[j]==weights[id],"expert order");
                    for (int col=0;col<width;++col) {
                        require(hx.p[k*width+col]==data[r*width+col],"packed CPU input");
                        hy.p[k*width+col]=float(r+1);
                    }
                }
                bell.p->ack=bell.p->ring;
            }
            q4_receive_rows(bell.p,seq.p,hy.p,y.p,width,rows,nullptr);
            y.get(acc.data(),acc.size());
            for (int r=0;r<max_rows;++r)
                for (int j=0;j<width;++j) {
                    const int i=r*width+j;
                    require(acc[i]==data[i]+float((!abort && (active&(1u<<r))) ? r+1 : 0),"CPU output scatter");
                }
            ++cases;
        }
    }
    std::printf("transport cases=%d passed\n",cases);
}
int main() {
    try {
        int count=0; check(cudaGetDeviceCount(&count));
        require(count==1,"select one GPU");
        cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0));
#ifdef STRATA_USE_HIP
        if (p.warpSize != 32) return 77;
#endif
        std::printf("device %s\n",p.name);
        transport_test();
        select_test(2,Q4Candidates::kSize);
        select_test(3,248319);
        select_test(4,248320);
        select_test(8,262144);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());return 1;
    }
}
