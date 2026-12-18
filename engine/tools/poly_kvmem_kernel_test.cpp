#include "strata/poly/kernels.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../src/poly/inkling2_kernels.hpp"
#include "../src/poly/kvmem_capture.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t code) { if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code)); }
template<class T> T* allocate(size_t n) { T* p = nullptr; check(cudaMalloc(&p, n * sizeof(T))); return p; }
uint16_t half_bits(__half h) { uint16_t u = 0; std::memcpy(&u, &h, sizeof(u)); return u; }
void close(float a, float b, float tolerance, const char* label) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a-b) > tolerance * std::max(1.f, std::abs(b)))
        throw std::runtime_error(label);
}
}
void feedback_reference_test(int dim=32,int count=128,int heads=8,int block_tokens=64,float scale=0,int q8_planes=1,bool max_stride=false) {
    const int kvheads=2,rows=3,kw=dim*kvheads,qw=dim*heads,pages=(count+block_tokens-1)/block_tokens;
    const int stride=max_stride ? int(strata::poly::kvmem_layer_mass_max_pages(dim,block_tokens)) : pages;
    if(stride<pages)throw std::runtime_error("insufficient page mass stride");
    if(max_stride)std::printf("Layerwise CUDA feedback block=%d dim=%d max_pages=%d\n",block_tokens,dim,stride);
    std::vector<float> queries(rows*qw),keys(count*kw);
    for(size_t i=0;i<queries.size();++i)queries[i]=float(int(i%29)-14)/20;
    for(size_t i=0;i<keys.size();++i)keys[i]=float(int(i%43)-21)/18;
    auto* dq=allocate<float>(queries.size());auto* dk=allocate<float>(keys.size());
    auto* hk=allocate<uint16_t>(keys.size());auto* codes=allocate<int8_t>(keys.size()*q8_planes);
    auto* scales=allocate<uint16_t>(keys.size()/32*q8_planes);auto* config=allocate<int64_t>(7);
    const size_t pitch=size_t(kw)*q8_planes, offset=q8_planes>1?pitch-2*kw:0;
    const size_t rs=q8_planes>1?pitch:0;
    if(rs) {
        check(cudaMemset(codes,0,keys.size()*q8_planes));
        check(cudaMemset(scales,0,keys.size()/32*q8_planes*sizeof(uint16_t)));
    }
    auto* samples=allocate<int32_t>(2);auto* mass=allocate<float>(2*stride);
    const size_t scratch_count=size_t(2)*heads*stride*2;
    auto* scratch=allocate<float>(scratch_count);
    check(cudaMemcpy(dq,queries.data(),queries.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(dk,keys.data(),keys.size()*4,cudaMemcpyHostToDevice));
    const int32_t sample_rows[2]={0,2};
    check(cudaMemcpy(samples,sample_rows,sizeof(sample_rows),cudaMemcpyHostToDevice));
    for(bool quantized:{false,true}) {
        std::vector<float> actual_keys(keys.size());
        if(quantized) {
            strata::poly::store_q8(dk,codes+offset,scales+offset/32,kw,0,count,nullptr,rs);
            std::vector<int8_t> hc(keys.size());std::vector<__half> hs(keys.size()/32);
            check(cudaMemcpy2D(hc.data(),kw,codes+offset,pitch,kw,count,cudaMemcpyDeviceToHost));
            check(cudaMemcpy2D(hs.data(),kw/16,scales+offset/32,pitch/16,kw/16,count,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<hc.size();++i)actual_keys[i]=float(hc[i])*__half2float(hs[i/32]);
        } else {
            strata::poly::store_f16(dk,hk,kw,0,count,nullptr);
            std::vector<__half> host(keys.size());
            check(cudaMemcpy(host.data(),hk,host.size()*2,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<host.size();++i)actual_keys[i]=__half2float(host[i]);
        }
        // QSA token IDs vary by row. Partition the call at row 1 so the
        // sparse feedback kernel has to translate both sample and chunk offsets.
        for(int compact:{1,count/2,count-3}) for(int path:{0,1,2}) {
            const bool fast=path==1, sparse=path==2;
            const int64_t cfg[7]={4096,compact,4096,rows,pages,0,2};
            strata::poly::kvmem_capture_config(config,cfg,nullptr);
            check(cudaMemset(mass,0,2*stride*sizeof(float)));
            if (sparse) {
                std::vector<int32_t> ids(rows*count,-1),counts(rows);
                for (int r=0;r<rows;++r)
                    for (int k=compact+r;k>=0;k-=3+r) ids[r*count+counts[r]++]=k;
                auto* di=allocate<int32_t>(ids.size());
                auto* dc=allocate<int32_t>(counts.size());
                check(cudaMemcpy(di,ids.data(),ids.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
                check(cudaMemcpy(dc,counts.data(),counts.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
                for (int off:{0,1})
                    strata::poly::kvmem_qsa_page_mass(dq,quantized?nullptr:hk,
                        quantized?strata::poly::Kvq8{codes+offset,scales+offset/32,rs}:strata::poly::Kvq8{},
                        dim,heads,kvheads,2,config,samples,mass,stride,block_tokens,nullptr,
                        di+off*count,dc+off,count,off,off?rows-1:1,scale);
                check(cudaFree(di));check(cudaFree(dc));
            } else strata::poly::kvmem_page_mass(dq,quantized?nullptr:hk,
                quantized?strata::poly::Kvq8{codes+offset,scales+offset/32,rs}:strata::poly::Kvq8{},
                dim,heads,kvheads,2,config,samples,mass,stride,1,block_tokens,nullptr,fast?scratch:nullptr,scratch_count,scale);
            std::vector<float> got(2*stride);check(cudaMemcpy(got.data(),mass,got.size()*4,cudaMemcpyDeviceToHost));
            for(int sample=0;sample<2;++sample) {
                std::vector<double> expected(pages,0.);const int row=sample_rows[sample],end=compact+row+1;
                for(int head=0;head<heads;++head) {
                    std::vector<double> weights(end);double top=-1e300,total=0;
                    for(int key=0;key<end;++key) {
                        if(sparse && (end-1-key)%(3+row)) { weights[key]=-1e300;continue; }
                        double dot=0;for(int d=0;d<dim;++d)
                            dot+=double(queries[(row*heads+head)*dim+d])*actual_keys[(key*kvheads+head/(heads/kvheads))*dim+d];
                        weights[key]=dot*(scale>0 ? double(scale) : 1/std::sqrt(double(dim)));top=std::max(top,weights[key]);
                    }
                    for(auto& value:weights){value=std::exp(value-top);total+=value;}
                    for(int key=0;key<end;++key)expected[key/block_tokens]+=weights[key]/total/heads;
                }
                for(int page=0;page<pages;++page)close(got[sample*stride+page],float(expected[page]),3e-5f,
                    "native sampled attention differs from independent causal softmax");
            }
        }
    }
    cudaFree(dq);cudaFree(dk);cudaFree(hk);cudaFree(codes);cudaFree(scales);cudaFree(config);cudaFree(samples);cudaFree(mass);cudaFree(scratch);
}

void feedback_benchmark(int block_tokens,int dim=256) {
    const int heads=16,kvheads=2,rows=16,count=34816,pages=count/block_tokens;
    auto* q=allocate<float>(rows*heads*dim);auto* k=allocate<int8_t>(count*kvheads*dim);
    auto* scales=allocate<uint16_t>(count*kvheads*dim/32);auto* cfg=allocate<int64_t>(7);
    auto* map=allocate<int32_t>(rows);auto* mass=allocate<float>(rows*pages);
    auto* scratch=allocate<float>(size_t(rows)*heads*pages*2);
    check(cudaMemset(q,0,rows*heads*dim*4));check(cudaMemset(k,0,count*kvheads*dim));
    check(cudaMemset(scales,0,count*kvheads*dim/32*2));check(cudaMemset(mass,0,rows*pages*4));
    int32_t host_map[rows];for(int i=0;i<rows;++i)host_map[i]=i;
    check(cudaMemcpy(map,host_map,sizeof(host_map),cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
    for(int context:{2048,8192,16384,32768})for(int samples:{1,16})for(bool fast:{false,true}) {
        const int64_t config[7]={context-samples,context-samples,context-samples,samples,(context+block_tokens-1)/block_tokens,0,samples};
        strata::poly::kvmem_capture_config(cfg,config,nullptr);
        auto run=[&] {strata::poly::kvmem_page_mass(q,nullptr,{k,scales},dim,heads,kvheads,samples,
            cfg,map,mass,pages,10,block_tokens,nullptr,fast?scratch:nullptr,size_t(rows)*heads*pages*2);};
        for(int i=0;i<3;++i)run();check(cudaEventRecord(start));
        for(int i=0;i<20;++i)run();check(cudaEventRecord(stop));check(cudaEventSynchronize(stop));
        float ms=0;check(cudaEventElapsedTime(&ms,start,stop));
        std::printf("feedback dim=%d block_tokens=%d context=%d samples=%d fast=%d ms=%.5f\n",dim,block_tokens,context,samples,int(fast),ms/20);
    }
    cudaEventDestroy(start);cudaEventDestroy(stop);cudaFree(q);cudaFree(k);cudaFree(scales);cudaFree(cfg);
    cudaFree(map);cudaFree(mass);cudaFree(scratch);
}

void feedback_graph_test(int block_tokens,int dim=256,int heads=4) {
    constexpr int kvheads=2,pages=4,rows=3;
    auto* q=allocate<float>(rows*heads*dim);auto* k=allocate<uint16_t>(pages*block_tokens*kvheads*dim);
    auto* config=allocate<int64_t>(7);auto* samples=allocate<int32_t>(4);
    auto* mass=allocate<float>(4*pages);auto* scratch=allocate<float>(2*heads*pages*2);
    check(cudaMemset(q,0,rows*heads*dim*4));check(cudaMemset(k,0,pages*block_tokens*kvheads*dim*2));
    const int32_t indices[4]={0,2,-1,99};check(cudaMemcpy(samples,indices,sizeof(indices),cudaMemcpyHostToDevice));
    cudaStream_t stream;check(cudaStreamCreate(&stream));cudaGraph_t graph;cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    strata::poly::kvmem_page_mass(q,k,{},dim,heads,kvheads,2,config,samples,mass,pages,2,block_tokens,stream,scratch,2*heads*pages*2);
    check(cudaStreamEndCapture(stream,&graph));check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    // Update device coordinates outside a reused graph, as split MTP windows
    // and interleaved sequences do. Zero/invalid samples must not publish mass.
    const int64_t cases[][7]={{40,2*block_tokens+6,40,3,pages,0,2},{42,4*block_tokens-2,40,3,pages,1,1},
        {42,4*block_tokens-2,40,3,pages,0,0},{40,2*block_tokens+6,40,3,pages,2,1},{40,2*block_tokens+6,40,3,pages,3,1}};
    for(const auto& cfg:cases) {
        strata::poly::kvmem_capture_config(config,cfg,stream);
        check(cudaMemsetAsync(mass,0,4*pages*sizeof(float),stream));check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));float got[4*pages];
        check(cudaMemcpy(got,mass,sizeof(got),cudaMemcpyDeviceToHost));
        for(int sample=0;sample<4;++sample)for(int page=0;page<pages;++page) {
            const int row=indices[sample]-int(cfg[0]-cfg[2]);
            const bool captured=sample>=cfg[5] && sample<cfg[5]+cfg[6] && indices[sample]>=0 && indices[sample]<cfg[3] && row>=0;
            const int end=int(cfg[1])+row+1;
            const float expected=captured?float(std::clamp(end-page*block_tokens,0,block_tokens))/float(end*2):0.f;
            close(got[sample*pages+page],expected,2e-6f,"replayed attention capture changed sample/causal/layer coordinates");
        }
    }
    cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(stream);
    cudaFree(q);cudaFree(k);cudaFree(config);cudaFree(samples);cudaFree(mass);cudaFree(scratch);
}

void attend_batch_page_starts_test() {
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasCreate failed for attend_batch_page_starts_test");
    try {
        constexpr int dim = 128, kvheads = 2, heads = 8, rel_dim = 16, extent = 192, pages = 4, rows = 36;
        const int per = heads / kvheads;
        const float scale = 1.f / std::sqrt(float(dim));
        // Non-linear post-eviction logical page starts: physical distance to page 0/1 is < extent,
        // while logical distance is >= 384 >= extent (must receive 0 bias); page 2 is logically shifted.
        const int64_t logical_pages[pages] = {0, 128, 384, 512};
        const size_t q8_row_bytes = strata::poly::ink_kvq8_row(kvheads, dim);
        const size_t q8_codes_bytes = size_t(kvheads) * dim;

        for (int page_tokens : {32, 24}) {  // power-of-2 shift/mask path and general division path
            const int total = pages * page_tokens;
            const int64_t pos = total - rows;  // spans page 2 -> page 3 boundary
            std::vector<float> q_host(size_t(rows) * heads * dim), rel_host(size_t(rows) * heads * rel_dim);
            std::vector<float> sink_host(size_t(rows) * heads), table_host(size_t(extent) * rel_dim);
            std::vector<float> k_f32(size_t(total) * kvheads * dim), v_f32(size_t(total) * kvheads * dim);
            for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = float(int(i % 29) - 14) / 18.f;
            for (size_t i = 0; i < rel_host.size(); ++i) rel_host[i] = float(int(i % 17) - 8) / 16.f;
            for (size_t i = 0; i < sink_host.size(); ++i) sink_host[i] = float(int(i % 11) - 5) / 8.f;
            for (size_t i = 0; i < table_host.size(); ++i) table_host[i] = float(int(i % 23) - 11) / 20.f;
            for (size_t i = 0; i < k_f32.size(); ++i) k_f32[i] = float(int(i % 37) - 18) / 22.f;
            for (size_t i = 0; i < v_f32.size(); ++i) v_f32[i] = float(int(i % 31) - 15) / 19.f;

            // FP16 caches
            std::vector<uint16_t> k_f16(k_f32.size()), v_f16(v_f32.size());
            std::vector<float> k_f16_ref(k_f32.size()), v_f16_ref(v_f32.size());
            for (size_t i = 0; i < k_f32.size(); ++i) {
                const __half hk = __float2half(k_f32[i]), hv = __float2half(v_f32[i]);
                k_f16[i] = half_bits(hk);
                v_f16[i] = half_bits(hv);
                k_f16_ref[i] = __half2float(hk);
                v_f16_ref[i] = __half2float(hv);
            }

            // Inkling Q8_0 strided row caches (contiguous int8 codes + per-32 half scales)
            std::vector<uint8_t> k_q8(size_t(total) * q8_row_bytes, 0), v_q8(size_t(total) * q8_row_bytes, 0);
            std::vector<float> k_q8_ref(k_f32.size()), v_q8_ref(v_f32.size());
            auto fill_q8 = [&](std::vector<uint8_t>& buf, std::vector<float>& ref, int salt) {
                for (int r = 0; r < total; ++r) {
                    uint8_t* dst = buf.data() + size_t(r) * q8_row_bytes;
                    auto* codes = reinterpret_cast<int8_t*>(dst);
                    auto* scales = reinterpret_cast<uint16_t*>(dst + q8_codes_bytes);
                    for (int blk = 0; blk < kvheads * dim / 32; ++blk) {
                        const float sc = 0.015f + 0.004f * float((r * 7 + blk * 3 + salt) % 11);
                        const __half hsc = __float2half(sc);
                        const float asc = __half2float(hsc);
                        scales[blk] = half_bits(hsc);
                        for (int j = 0; j < 32; ++j) {
                            const int idx = blk * 32 + j;
                            const int8_t c = int8_t(((r * 13 + idx * 5 + salt * 17) % 181) - 90);
                            codes[idx] = c;
                            ref[size_t(r) * kvheads * dim + idx] = __half2float(__float2half(float(c) * asc));
                        }
                    }
                }
            };
            fill_q8(k_q8, k_q8_ref, 1);
            fill_q8(v_q8, v_q8_ref, 5);

            auto* dq = allocate<float>(q_host.size());
            auto* dr = allocate<float>(rel_host.size());
            auto* dsink = allocate<float>(sink_host.size());
            auto* dtable = allocate<float>(table_host.size());
            auto* dp = allocate<int64_t>(pages);
            auto* dzeros = allocate<float>(heads);
            auto* dk16 = allocate<uint16_t>(k_f16.size());
            auto* dv16 = allocate<uint16_t>(v_f16.size());
            auto* dkq8 = allocate<uint8_t>(k_q8.size());
            auto* dvq8 = allocate<uint8_t>(v_q8.size());
            // Size score_floats so cells / (rows * heads) = 48, forcing multiple k0 softmax blocks.
            const size_t score_floats = size_t(rows) * heads * 48 * 3 / 2;
            const size_t work_floats = size_t(rows) * heads * dim * 2 + size_t(rows) * heads * 4;
            const size_t kvw_halves = size_t(32) * kvheads * dim;  // forces q8 dequant workspace splitting
            auto* dscore = allocate<float>(score_floats);
            auto* dwork = allocate<float>(work_floats);
            auto* dout = allocate<float>(q_host.size());
            auto* dkvw = allocate<uint16_t>(2 * kvw_halves);

            check(cudaMemcpy(dq, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dr, rel_host.data(), rel_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dsink, sink_host.data(), sink_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dtable, table_host.data(), table_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dp, logical_pages, sizeof(logical_pages), cudaMemcpyHostToDevice));
            check(cudaMemset(dzeros, 0, size_t(heads) * sizeof(float)));
            check(cudaMemcpy(dk16, k_f16.data(), k_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv16, v_f16.data(), v_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dkq8, k_q8.data(), k_q8.size(), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dvq8, v_q8.data(), v_q8.size(), cudaMemcpyHostToDevice));

            // Negative guard: page_starts set with page_tokens <= 0 must throw std::invalid_argument.
            if (page_tokens == 32) {
                strata::poly::AttnBias bad{dr, dsink, dtable, rel_dim, extent, dp, 0};
                bool threw = false;
                try {
                    strata::poly::attend_batch(blas, dq, dk16, dv16, pos, rows, dscore, score_floats, dwork, dout,
                                               dim, heads, kvheads, scale, nullptr, 0, 0, false, {}, {}, nullptr,
                                               nullptr, 0, dzeros, nullptr, &bad);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                if (!threw) throw std::runtime_error("attend_batch failed to reject page_starts with page_tokens <= 0");
            }

            strata::poly::AttnBias bias{dr, dsink, dtable, rel_dim, extent, dp, page_tokens};
            for (bool use_q8 : {false, true}) {
                strata::poly::Kvq8 kq{}, vq{};
                if (use_q8) {
                    kq = {reinterpret_cast<const int8_t*>(dkq8),
                          reinterpret_cast<const uint16_t*>(dkq8 + q8_codes_bytes), q8_row_bytes, q8_row_bytes / 2};
                    vq = {reinterpret_cast<const int8_t*>(dvq8),
                          reinterpret_cast<const uint16_t*>(dvq8 + q8_codes_bytes), q8_row_bytes, q8_row_bytes / 2};
                }
                check(cudaMemset(dout, 0, q_host.size() * sizeof(float)));
                strata::poly::attend_batch(blas, dq, use_q8 ? nullptr : dk16, use_q8 ? nullptr : dv16, pos, rows,
                                           dscore, score_floats, dwork, dout, dim, heads, kvheads, scale, nullptr,
                                           0, 0, false, kq, vq, use_q8 ? dkvw : nullptr,
                                           use_q8 ? dkvw + kvw_halves : nullptr, use_q8 ? kvw_halves : 0,
                                           dzeros, nullptr, &bias);
                check(cudaDeviceSynchronize());
                std::vector<float> got(q_host.size(), 0.f);
                check(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

                const auto& kref = use_q8 ? k_q8_ref : k_f16_ref;
                const auto& vref = use_q8 ? v_q8_ref : v_f16_ref;
                for (int t = 0; t < rows; ++t) {
                    const int64_t p = pos + t;
                    const int64_t lp = logical_pages[p / page_tokens] + (p % page_tokens);
                    const int end = int(p) + 1;
                    for (int h = 0; h < heads; ++h) {
                        const int kv = h / per;
                        const float sink = sink_host[size_t(t) * heads + h];
                        std::vector<double> sc(end, 0.0);
                        double mx = -1e300;
                        for (int k = 0; k < end; ++k) {
                            double dot = 0.0;
                            for (int d = 0; d < dim; ++d) {
                                const double qh = double(__half2float(__float2half(q_host[(size_t(t) * heads + h) * dim + d])));
                                dot += qh * double(kref[(size_t(k) * kvheads + kv) * dim + d]);
                            }
                            const int64_t lk = logical_pages[k / page_tokens] + (k % page_tokens);
                            const int64_t dist = lp - lk;
                            double add = 0.0;
                            if (dist >= 0 && dist < extent) {
                                for (int i = 0; i < rel_dim; ++i)
                                    add += double(table_host[size_t(dist) * rel_dim + i]) *
                                           double(rel_host[(size_t(t) * heads + h) * rel_dim + i]);
                            }
                            sc[k] = dot * double(scale) + add - double(sink);
                            mx = std::max(mx, sc[k]);
                        }
                        std::vector<double> w(end, 0.0);
                        double sum = std::exp(0.0 - mx);  // zeros_ sink contribution
                        for (int k = 0; k < end; ++k) {
                            w[k] = double(__half2float(__float2half(float(std::exp(sc[k] - mx)))));
                            sum += w[k];
                        }
                        for (int d = 0; d < dim; ++d) {
                            double acc = 0.0;
                            for (int k = 0; k < end; ++k)
                                acc += w[k] * double(vref[(size_t(k) * kvheads + kv) * dim + d]);
                            const float expected = float(acc / sum);
                            close(got[(size_t(t) * heads + h) * dim + d], expected, 3e-3f,
                                  use_q8 ? "attend_batch Q8_0 page_starts mismatch"
                                         : "attend_batch FP16 page_starts mismatch");
                        }
                    }
                }
            }

            cudaFree(dq); cudaFree(dr); cudaFree(dsink); cudaFree(dtable); cudaFree(dp); cudaFree(dzeros);
            cudaFree(dk16); cudaFree(dv16); cudaFree(dkq8); cudaFree(dvq8);
            cudaFree(dscore); cudaFree(dwork); cudaFree(dout); cudaFree(dkvw);
        }
    } catch (...) {
        cublasDestroy(blas);
        throw;
    }
    cublasDestroy(blas);
}

int main(int argc,char** argv) {
    try {
        const bool benchmark=argc==1;
        if(argc>2 || (argc==2 && std::strcmp(argv[1],"--no-benchmark")!=0))
            throw std::runtime_error("usage: poly_kvmem_kernel_test [--no-benchmark]");
        feedback_reference_test(512,128,16,32,1.f);
        feedback_reference_test(512,128,16,64,1.f);
        for(int block_tokens:{32,64}) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
            feedback_reference_test(256,2*block_tokens+1,16,block_tokens,0,1,true);
#endif
            for(int heads:{4,8,16})feedback_reference_test(512,2*block_tokens+1,heads,block_tokens,1.f);
            feedback_reference_test(512,8192,16,block_tokens,1.f);
            feedback_graph_test(block_tokens,512,16);
            if(benchmark)feedback_benchmark(block_tokens,512);
            for(int count:{block_tokens-1,block_tokens,block_tokens+1,2*block_tokens-1,2*block_tokens,2*block_tokens+1}) {
                feedback_reference_test(32,count,8,block_tokens);
                for(int heads:{4,8,16}) feedback_reference_test(256,count,heads,block_tokens);
            }
            // Last K column of ten interleaved layers, including a partial page.
            for(int heads:{8,16}) feedback_reference_test(256,131,heads,block_tokens,0,20);
            feedback_reference_test(256,32768,16,block_tokens);
            feedback_graph_test(block_tokens);
            if(benchmark)feedback_benchmark(block_tokens);
        }
        constexpr int dim = 256, heads = 2, width = dim * heads, max_rows = 129, groups = 6;
        std::vector<float> input(width * max_rows), weight(dim), native(input.size()), rotated(input.size()), raw(input.size());
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i % 67) - 33) / 64.f;
        for (int i = 0; i < dim; ++i) weight[i] = 1.f + float(i % 5 - 2) / 8.f;
        float *x = allocate<float>(input.size()), *w = allocate<float>(dim), *a = allocate<float>(input.size()),
              *b = allocate<float>(input.size()), *r = allocate<float>(input.size()),
              *s = allocate<float>(groups * width), *q = allocate<float>(width);
        check(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(w, weight.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
        // Independent positions, nontrivial layer stride and guard columns.
        // Compare each accepted row against a separate one-token capture.
        {
            constexpr int batch = 8, pitch = 3 * width;
            std::vector<long long> coords(2 * batch);
            for (int i = 0; i < batch; ++i) {
                coords[2 * i] = i * 7;
                coords[2 * i + 1] = 66001 - i * 3251;
            }
            auto* turns = allocate<long long>(coords.size());
            check(cudaMemcpy(turns, coords.data(), coords.size() * sizeof(long long), cudaMemcpyHostToDevice));
            check(cudaMemset(r, 0, batch * pitch * sizeof(float)));
            strata::poly::head_norm_rope_capture_rows(x, dim, w, a, r + width, pitch, dim, heads, 64,
                                                       0.9f, batch, 1e-6f, nullptr, 1, turns + 1);
            check(cudaMemcpy(native.data(), a, batch * width * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(raw.data(), r, batch * pitch * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < batch; ++i) {
                strata::poly::head_norm_rope_capture(x + i * width, dim, w, b, q, dim, heads, 64,
                                                      0.9f, coords[2 * i + 1], 1, 1e-6f, nullptr);
                check(cudaMemcpy(rotated.data(), b, width * sizeof(float), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(rotated.data() + width, q, width * sizeof(float), cudaMemcpyDeviceToHost));
                for (int j = 0; j < width; ++j) {
                    close(native[i * width + j], rotated[j], 0.f, "multi-slot RoPE turn differs");
                    close(raw[i * pitch + width + j], rotated[width + j], 0.f, "multi-slot K differs");
                    if (raw[i * pitch + j] != 0 || raw[i * pitch + 2 * width + j] != 0)
                        throw std::runtime_error("multi-slot K overwrote another layer");
                }
            }
            check(cudaFree(turns));
        }
        for (int rows : {1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129}) {
            strata::poly::head_norm_rope(x, dim, w, a, dim, heads, 64, 0.9f, 4097, rows, 1e-6f, nullptr);
            strata::poly::head_norm_rope_capture(x, dim, w, b, r, dim, heads, 64, 0.9f, 4097, rows, 1e-6f, nullptr);
            check(cudaMemcpy(native.data(), a, size_t(rows) * width * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(rotated.data(), b, size_t(rows) * width * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(raw.data(), r, size_t(rows) * width * sizeof(float), cudaMemcpyDeviceToHost));
            for (int h = 0; h < rows * heads; ++h) {
                float ss = 0.f;
                for (int d = 0; d < dim; ++d) ss += input[size_t(h) * dim + d] * input[size_t(h) * dim + d];
                const float scale = 1.f / std::sqrt(ss / dim + 1e-6f);
                for (int d = 0; d < dim; ++d) {
                    const size_t i = size_t(h) * dim + d;
                    close(rotated[i], native[i], 2e-6f, "capture changed rotated attention input");
                    close(raw[i], input[i] * scale * weight[d], 2e-6f, "pre-RoPE normalization differs");
                }
            }
            for (int block_tokens : {32,64}) for (long long first : {31LL,32LL,33LL,63LL,64LL,65LL,4097LL}) {
                check(cudaMemset(s, 0, groups * width * sizeof(float)));
                check(cudaMemset(q, 0, width * sizeof(float)));
                strata::poly::kvmem_key_sums(r, s, width, rows, first, first, groups, block_tokens, nullptr);
                strata::poly::kvmem_query_sum(r, q, width, std::min(7, rows), std::min(29, rows), nullptr);
                std::vector<float> sums(groups * width), query(width), expected(groups * width, 0.f);
                check(cudaMemcpy(sums.data(), s, sums.size() * sizeof(float), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(query.data(), q, width * sizeof(float), cudaMemcpyDeviceToHost));
                for (int t = 0; t < rows; ++t)
                    for (int d = 0; d < width; ++d) expected[size_t((first+t)/block_tokens-first/block_tokens) * width+d] += raw[size_t(t)*width+d];
                for (size_t i = 0; i < sums.size(); ++i) close(sums[i], expected[i], 2e-5f, "partial-block key sum differs");
                for (int d = 0; d < width; ++d) {
                    float value = 0.f;
                    for (int t = std::min(7, rows); t < std::min(29, rows); ++t) value += raw[size_t(t)*width+d];
                    close(query[d], value, 2e-5f, "query span sum differs");
                }
            }
        }
        // The original position and compact row change independently in a graph.
        long long *at = allocate<long long>(2);
        uint16_t *cache = allocate<uint16_t>(256 * width);
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream));
        for(int block_tokens:{32,64}) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        strata::poly::head_norm_rope_capture(x, dim, w, b, r, dim, heads, 64, 0.9f, 0, 1, 1e-6f, stream,
                                            nullptr, nullptr, 1, at+1);
        strata::poly::store_f16_at(b, cache, width, at, 1, 0, stream);
        strata::poly::kvmem_key_sums(r, s, width, 1, 0, 0, groups, block_tokens, stream, at+1);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (auto positions : {std::vector<long long>{0, 1000}, std::vector<long long>{128, 30000}}) {
            check(cudaMemsetAsync(s, 0, groups * width * sizeof(float), stream));
            check(cudaMemcpyAsync(at, positions.data(), 2 * sizeof(long long), cudaMemcpyHostToDevice, stream));
            check(cudaGraphLaunch(executable, stream));
            check(cudaStreamSynchronize(stream));
            strata::poly::head_norm_rope(x, dim, w, a, dim, heads, 64, 0.9f, positions[1], 1, 1e-6f, nullptr);
            check(cudaMemcpy(native.data(), a, width * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(rotated.data(), b, width * sizeof(float), cudaMemcpyDeviceToHost));
            for (int d = 0; d < width; ++d) close(rotated[d], native[d], 2e-6f, "graph used a compact RoPE position");
            std::vector<uint16_t> expected(width), actual(width);
            strata::poly::store_f16(a, cache, width, 255, 1, nullptr);
            check(cudaMemcpy(expected.data(), cache+255*width, width*sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual.data(), cache+positions[0]*width, width*sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (actual != expected) throw std::runtime_error("graph wrote KV to an original rather than compact row");
        }
        cudaGraphExecDestroy(executable); cudaGraphDestroy(graph);
        }
        cudaStreamDestroy(stream);
        for (auto p : {x,w,a,b,r,s,q}) cudaFree(p);
        cudaFree(at); cudaFree(cache);
        {
            // Packing must omit unused groups and preserve both layer and
            // partial-block coordinates, including a non-warp-aligned width.
            constexpr int width=37,groups=2,layers=3,source_groups=5;
            std::vector<float> source(width*source_groups*layers),packed(width*groups*layers);
            for(size_t i=0;i<source.size();++i)source[i]=float(i);
            float *device=nullptr,*compact=nullptr;
            check(cudaMalloc(&device,source.size()*sizeof(float)));
            check(cudaMalloc(&compact,packed.size()*sizeof(float)));
            check(cudaMemcpy(device,source.data(),source.size()*sizeof(float),cudaMemcpyHostToDevice));
            strata::poly::kvmem_pack_key_sums(device,compact,width,groups,layers,source_groups,nullptr);
            check(cudaMemcpy(packed.data(),compact,packed.size()*sizeof(float),cudaMemcpyDeviceToHost));
            for(int layer=0;layer<layers;++layer)for(int i=0;i<width*groups;++i)
                if(packed[layer*width*groups+i]!=source[layer*width*source_groups+i])
                    throw std::runtime_error("packed MeanK statistics changed layer/group layout");
            cudaFree(device);cudaFree(compact);
        }
        {
            // Inkling 2 Q8_0 row layout (contiguous int8 codes then per-32 half scales) with logical page distances.
            constexpr int dim = 128, kvheads = 2, heads = 6, rel_dim = 16, extent = 64, block_tokens = 32;
            constexpr int count = 96, pages = count / block_tokens, rows = 3;
            const size_t row_bytes = strata::poly::ink_kvq8_row(kvheads, dim);
            std::vector<float> q_host(size_t(rows) * heads * dim), rel_host(size_t(rows) * heads * rel_dim);
            std::vector<float> bias_host(size_t(extent) * rel_dim);
            std::vector<uint8_t> k_q8(size_t(count) * row_bytes, 0);
            std::vector<float> k_ref(size_t(count) * kvheads * dim);
            for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = float(int(i % 23) - 11) / 17.f;
            for (size_t i = 0; i < rel_host.size(); ++i) rel_host[i] = float(int(i % 13) - 6) / 19.f;
            for (size_t i = 0; i < bias_host.size(); ++i) bias_host[i] = float(int(i % 17) - 8) / 29.f;
            for (int r = 0; r < count; ++r) {
                uint8_t* dst = k_q8.data() + size_t(r) * row_bytes;
                auto* codes = reinterpret_cast<int8_t*>(dst);
                auto* scales = reinterpret_cast<uint16_t*>(dst + size_t(kvheads) * dim);
                for (int blk = 0; blk < kvheads * dim / 32; ++blk) {
                    const float sc = 0.02f + 0.005f * float((r * 7 + blk) % 11);
                    const __half hsc = __float2half(sc);
                    const float asc = __half2float(hsc);
                    scales[blk] = half_bits(hsc);
                    for (int j = 0; j < 32; ++j) {
                        const int idx = blk * 32 + j;
                        const int8_t c = int8_t(((r * 13 + idx * 5) % 181) - 90);
                        codes[idx] = c;
                        k_ref[size_t(r) * kvheads * dim + idx] = float(c) * asc;
                    }
                }
            }
            const int64_t logical_pages[pages] = {0, 128, 256};
            const int64_t call_logical = 256 + (count - rows);
            const int64_t call_physical = count - rows;
            const int64_t cfg_host[7] = {call_logical, call_physical, call_logical, rows, pages, 0, 2};
            const int32_t sample_host[2] = {0, 2};
            auto* dq = allocate<float>(q_host.size());
            auto* dr = allocate<float>(rel_host.size());
            auto* db = allocate<float>(bias_host.size());
            auto* dk = allocate<uint8_t>(k_q8.size());
            auto* dp = allocate<int64_t>(pages);
            auto* dcfg = allocate<int64_t>(7);
            auto* dsamp = allocate<int32_t>(2);
            auto* dmass = allocate<float>(2 * pages);
            const size_t scratch_floats = size_t(2) * heads * pages * 2;
            auto* dscratch = allocate<float>(scratch_floats);
            check(cudaMemcpy(dq, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dr, rel_host.data(), rel_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(db, bias_host.data(), bias_host.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, k_q8.data(), k_q8.size(), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dp, logical_pages, sizeof(logical_pages), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dcfg, cfg_host, sizeof(cfg_host), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dsamp, sample_host, sizeof(sample_host), cudaMemcpyHostToDevice));
            check(cudaMemset(dmass, 0, 2 * pages * sizeof(float)));
            strata::poly::kvmem_inkling_page_mass(
                dq, reinterpret_cast<const uint16_t*>(dk), dr, db, extent, dp, heads, kvheads, 2,
                dcfg, dsamp, dmass, pages, 1, block_tokens, nullptr, dscratch, scratch_floats,
                strata::poly::InklingKvMode::Q8_0);
            std::vector<float> got(2 * pages, 0.f);
            check(cudaMemcpy(got.data(), dmass, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const float scale = 1.f / std::sqrt(float(dim));
            for (int si = 0; si < 2; ++si) {
                const int row = sample_host[si];
                const int end = int(call_physical) + row + 1;
                std::vector<double> expected(pages, 0.0);
                for (int h = 0; h < heads; ++h) {
                    const int kv = h / (heads / kvheads);
                    std::vector<double> scores(end, 0.0);
                    double mx = -1e30;
                    for (int k = 0; k < end; ++k) {
                        double dot = 0.0;
                        for (int d = 0; d < dim; ++d)
                            dot += double(q_host[(size_t(row) * heads + h) * dim + d]) *
                                   double(k_ref[(size_t(k) * kvheads + kv) * dim + d]);
                        double sc = dot * scale;
                        const int64_t dist = call_logical + row - logical_pages[k / block_tokens] - (k % block_tokens);
                        if (dist >= 0 && dist < extent) {
                            for (int j = 0; j < rel_dim; ++j)
                                sc += double(rel_host[(size_t(row) * heads + h) * rel_dim + j]) *
                                      double(bias_host[size_t(dist) * rel_dim + j]);
                        }
                        scores[k] = sc;
                        mx = std::max(mx, sc);
                    }
                    double denom = 0.0;
                    for (int k = 0; k < end; ++k) denom += std::exp(scores[k] - mx);
                    for (int k = 0; k < end; ++k) expected[k / block_tokens] += std::exp(scores[k] - mx) / (denom * heads);
                }
                for (int p = 0; p < pages; ++p)
                    close(got[si * pages + p], float(expected[p]), 1e-4f, "Inkling Q8_0 page mass mismatch");
            }
            cudaFree(dq); cudaFree(dr); cudaFree(db); cudaFree(dk);
            cudaFree(dp); cudaFree(dcfg); cudaFree(dsamp); cudaFree(dmass); cudaFree(dscratch);
        }
        attend_batch_page_starts_test();
        {
            // Verify kvmem_compact_planes across 16-byte, 4-byte, 2-byte, and 1-byte aligned strides
            // with both tiny overlapping shifts (shift=32, rows=320) and scattered evicted holes.
            const std::vector<size_t> strides = {1088, 2048, 1056, 36, 34, 37};
            const int total_rows = 1024;
            const std::vector<bool> keep_block = {
                true,  true,  false, true,  true,  true,  true,  true,
                true,  true,  true,  true,  true,  false, false, true,
                true,  true,  false, false, false, false, true,  true,
                true,  true,  true,  false, true,  true,  true,  true,
            };
            const int blk = 32;
            std::vector<strata::poly::KvmemRowMove> moves;
            uint32_t dst_cursor = 0;
            for (size_t blk_i = 0; blk_i < keep_block.size(); ++blk_i) {
                if (!keep_block[blk_i]) continue;
                const uint32_t src = uint32_t(blk_i * blk);
                if (src != dst_cursor) {
                    if (!moves.empty() &&
                        moves.back().src_row + moves.back().rows == src &&
                        moves.back().dst_row + moves.back().rows == dst_cursor) {
                        moves.back().rows += blk;
                    } else {
                        moves.push_back({src, dst_cursor, uint32_t(blk)});
                    }
                }
                dst_cursor += blk;
            }
            const int n_planes = int(strides.size());
            std::vector<std::vector<uint8_t>> host_in(n_planes), host_ref(n_planes);
            std::vector<uint8_t*> dev_ptrs(n_planes, nullptr);
            for (int p = 0; p < n_planes; ++p) {
                const size_t bytes = size_t(total_rows) * strides[p];
                host_in[p].resize(bytes);
                for (size_t i = 0; i < bytes; ++i)
                    host_in[p][i] = uint8_t((i * 131 + size_t(p) * 37 + 17) & 0xffu);
                host_ref[p] = host_in[p];
                uint32_t d = 0;
                for (size_t blk_i = 0; blk_i < keep_block.size(); ++blk_i) {
                    if (!keep_block[blk_i]) continue;
                    std::memmove(host_ref[p].data() + size_t(d) * strides[p],
                                 host_in[p].data() + size_t(blk_i * blk) * strides[p],
                                 size_t(blk) * strides[p]);
                    d += blk;
                }
                check(cudaMalloc(&dev_ptrs[p], bytes));
                check(cudaMemcpy(dev_ptrs[p], host_in[p].data(), bytes, cudaMemcpyHostToDevice));
            }
            uint8_t** d_planes = nullptr;
            size_t* d_strides = nullptr;
            strata::poly::KvmemRowMove* d_moves = nullptr;
            check(cudaMalloc(&d_planes, size_t(n_planes) * sizeof(uint8_t*)));
            check(cudaMalloc(&d_strides, size_t(n_planes) * sizeof(size_t)));
            check(cudaMalloc(&d_moves, moves.size() * sizeof(strata::poly::KvmemRowMove)));
            check(cudaMemcpy(d_planes, dev_ptrs.data(), size_t(n_planes) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            check(cudaMemcpy(d_strides, strides.data(), size_t(n_planes) * sizeof(size_t), cudaMemcpyHostToDevice));
            check(cudaMemcpy(d_moves, moves.data(), moves.size() * sizeof(strata::poly::KvmemRowMove), cudaMemcpyHostToDevice));
            strata::poly::kvmem_compact_planes(d_planes, d_strides, n_planes, d_moves, int(moves.size()), nullptr);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            for (int p = 0; p < n_planes; ++p) {
                std::vector<uint8_t> got(size_t(dst_cursor) * strides[p]);
                check(cudaMemcpy(got.data(), dev_ptrs[p], got.size(), cudaMemcpyDeviceToHost));
                if (std::memcmp(got.data(), host_ref[p].data(), got.size()) != 0)
                    throw std::runtime_error("kvmem_compact_planes byte mismatch on plane " + std::to_string(p));
                (void)cudaFree(dev_ptrs[p]);
            }
            (void)cudaFree(d_planes); (void)cudaFree(d_strides); (void)cudaFree(d_moves);
        }
        std::puts("PASS: normalized capture, 32/64 partial blocks, query spans, independent graph positions, F16/Q8 dense and sparse QSA causal page-mass reference, Inkling Q8_0 page-mass reference, attend_batch FP16/Q8_0 page_starts reference, in-place GPU D2D compaction, packed MeanK layout");
        return 0;
    } catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
