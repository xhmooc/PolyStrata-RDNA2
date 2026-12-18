#include "../src/poly/engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cuda_fp16.h>

using namespace strata::poly;
namespace strata::poly {
struct ElasticTestAccess {
    static bool enabled(const Engine& e) { return e.elastic_enabled_; }
    static bool full(const Engine& e) { return e.elastic_full_; }
    static uint64_t ticks(const Engine& e) { return e.elastic_ticks_; }
    static int slots(const Engine& e) { return e.cached_; }
    static void freeze(Engine& e, bool value) { e.freeze_experts_=value; }
    static void comparison_room(Engine& e) { e.shrink_cache(256ULL<<20);e.held_is_budget(); }
    static void lending(Engine& e, bool value) {
        if(!value)e.elastic_workspace(true);
        e.elastic_enabled_=value;
    }
    static size_t released(const Engine& e) {
        size_t bytes=0;for(const auto& w:e.elastic_workspaces_)bytes+=w.full-w.mapped;return bytes;
    }
};
struct KvmemTestAccess {
    static size_t staging_bytes(const KvmemMemory& m) { return m.out_bytes_+m.in_bytes_; }
    static kvmem::AttentionFeedbackSnapshot feedback(const KvmemMemory& m) { return m.feedback_.snapshot(); }
    static void check_archive(KvmemMemory& m, bool current_only=false) {
        const auto native=kv(m);
        uint64_t at=0;
        for(auto id:m.resident_) {
            const auto b=m.block(uint32_t(id));
            if(current_only && m.host_versions_[size_t(id)]!=m.versions_[size_t(id)]) {
                at+=b.valid_tokens;
                continue;
            }
            if(m.host_versions_[size_t(id)]!=m.versions_[size_t(id)])
                throw std::runtime_error("archive retained a stale record");
            auto lease=m.archive_[size_t(id)].lease();
            size_t offset=0;
            for(const auto& plane:m.descriptor_.layout.planes) {
                std::vector<uint8_t> bytes(size_t(b.valid_tokens)*plane.token_stride);
                lease.read(size_t(plane.offset),bytes.data(),bytes.size());
                if(std::memcmp(bytes.data(),native.data()+offset+at*plane.token_stride,bytes.size()))
                    throw std::runtime_error("archived native KV bytes differ from the resident view");
                offset+=size_t(m.visible_)*plane.token_stride;
            }
            at+=b.valid_tokens;
        }
    }
    static void restore_cold_pages(KvmemMemory& m) {
        if (!m.staged_pages_ || !m.staged_batches_)
            throw std::runtime_error("prefill failed to run the async spill path");
        auto chosen = m.mandatory();
        const size_t required = chosen.size();
        for (uint64_t id = 0; id < m.versions_.size() && chosen.size() < m.options_.budget / m.block_tokens; ++id)
            if (!std::binary_search(m.resident_.begin(), m.resident_.end(), id) &&
                std::find(chosen.begin(), chosen.end(), id) == chosen.end())
                chosen.push_back(id);
        if (chosen.size() == required) throw std::runtime_error("no cold pages to restore");
        std::sort(chosen.begin(), chosen.end());
        const auto before = m.restored_bytes_;
        m.exchange(chosen);
        if (m.restored_bytes_ == before) throw std::runtime_error("restore did not upload KV");
        check_archive(m);
        std::cout << "PASS prefill_spill pages=" << m.staged_pages_ << " cold_pages=" << chosen.size() - required
                  << " restored_bytes=" << m.restored_bytes_ - before << '\n';
    }
    static std::vector<uint8_t> kv(KvmemMemory& m) {
        std::vector<uint8_t> bytes(m.visible_ * (m.descriptor_.layout.record_bytes/m.block_tokens));
        m.save_view(bytes.data());
        return bytes;
    }
    static std::vector<float> means(KvmemMemory& m) {
        m.drain_capture();
        std::vector<float> values(m.versions_.size() * m.planes_.size() * m.key_width_);
        for (uint32_t b = 0; b < m.versions_.size(); ++b)
            for (uint32_t il = 0; il < m.planes_.size(); ++il)
                m.statistics_->mean_k(b,il,values.data()+(b*m.planes_.size()+il)*m.key_width_);
        return values;
    }
    static void diagnose(KvmemMemory& m,const std::vector<uint8_t>& a,const std::vector<uint8_t>& b) {
        size_t offset=0;
        for(const auto& plane:m.descriptor_.layout.planes) {
            const size_t size=m.visible_*plane.token_stride;
            size_t different=0,first=0;float worst=0;
            for(size_t i=0;i<size;++i)if(a[offset+i]!=b[offset+i]) {if(!different)first=i;++different;}
            if(m.descriptor_.layout.format.find("f16")!=std::string::npos)
                for(size_t i=0;i+1<size;i+=2) {__half x,y;std::memcpy(&x,a.data()+offset+i,2);std::memcpy(&y,b.data()+offset+i,2);worst=std::max(worst,std::abs(__half2float(x)-__half2float(y)));}
            if(different)std::cerr<<"KV_DELTA layer="<<plane.layer<<" kind="<<int(plane.kind)<<" bytes="<<different<<" first_row="<<first/plane.token_stride<<" first_byte="<<first%plane.token_stride<<" f16_max_abs="<<worst<<'\n';
            offset+=size;
        }
    }
    static void make_cold(KvmemMemory& m) { m.storage_->trim(0); }
};
}
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void close(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    check(a.size() == b.size(),"float comparison shape changed");
    float worst = 0;
    for (size_t i=0; i<a.size(); ++i) {
        const float relative = std::abs(a[i]-b[i])/std::max({1.f,std::abs(a[i]),std::abs(b[i])});
        if (!std::isfinite(relative) || relative > 2e-5f)
            throw std::runtime_error(std::string(label)+" differs at "+std::to_string(i)+" by "+std::to_string(relative));
        worst = std::max(worst,relative);
    }
    std::cout << label << " max_relative=" << worst << '\n';
}
std::vector<float> floats(const std::vector<uint8_t>& bytes) {
    std::vector<float> result(bytes.size()/sizeof(float));
    std::memcpy(result.data(),bytes.data(),bytes.size());
    return result;
}
static std::vector<uint8_t> checkpoint_bytes(const strata::poly::KvmemCheckpoint& checkpoint) {
    const auto& root = checkpoint.state_root();
    if (!root.state_record) return root.state;
    std::vector<uint8_t> bytes(root.state_size());
    root.state_record.read(0,bytes.data(),bytes.size());
    return bytes;
}

int main(int argc,char** argv) {
    try {
        if (argc < 2) throw std::runtime_error(
            "usage: poly_kvmem_mtp_test MODEL.gguf [--window 2..8] [--archive-chunks|--prefill-spill] [--dmtp DIR] [--elastic-experts] [--elastic-headroom-test] [--no-graphs] [--disk-path DIR]");
        bool one_case=false,archive_chunks=false,prefill_spill=false;
        Options opt;
        opt.model=argv[1]; opt.max_context=1024; opt.threads=8; opt.stage_mib=512;
        opt.stage_ahead=0; opt.cpu_share=0;
        opt.prompt_batch=64; opt.window=4; opt.draft=true; opt.expert_swaps=0;
        opt.graphs=true; opt.vram_reserve_mib=256;
        opt.memory.budget=128; opt.memory.reserve=64; opt.memory.host_mib=1024;
        opt.memory.verify=true; opt.memory.mtp=true;
        for (int i=2;i<argc;++i) {
            const std::string arg=argv[i];
            if(arg=="--one-case")one_case=true;
            else if(arg=="--prefill-spill")prefill_spill=true;
            else if(arg=="--archive-chunks")archive_chunks=true;
            else if (arg == "--no-graphs") opt.graphs=false;
            else if (arg == "--elastic-experts") opt.elastic_experts=true;
            else if (arg == "--elastic-headroom-test") {
                opt.elastic_experts=true; opt.elastic_experts_headroom=true;
                opt.elastic_headroom_mib=512; opt.elastic_physical_reserve_mib=512;
            }
            else if(arg=="--block-tokens" && i+1<argc) opt.memory.block_tokens=std::atoi(argv[++i]);
            else if(arg=="--q8")opt.kv_format=KvFmt::kQ8_0;
            else if (arg == "--dmtp" && i+1 < argc) {
                opt.dmtp_dir=argv[++i];
            }
            else if (arg == "--window" && i+1 < argc) {
                opt.window=std::atoi(argv[++i]);
                if (opt.window < 2 || opt.window > 8) throw std::runtime_error("--window must be 2..8");
            }
            else if (arg == "--disk-path" && i+1 < argc) {
                opt.memory.disk_path=argv[++i]; opt.memory.disk_mib=64; opt.memory.host_mib=8;
                std::filesystem::create_directories(std::filesystem::u8path(opt.memory.disk_path));
            } else throw std::runtime_error("unknown or incomplete argument: "+arg);
        }
        if(archive_chunks) {
            opt.max_context=16384;opt.memory.budget=8192;opt.memory.reserve=512;
            opt.prompt_batch=512;opt.stage_ahead=2048;
        }
        if(prefill_spill) {
            opt.max_context=8192;opt.memory.budget=1024;opt.memory.reserve=256;
            opt.prompt_batch=256;opt.stage_ahead=2048;
        }
        auto engine=Engine::open(opt);
        check(KvmemTestAccess::staging_bytes(engine->memory())==0,"unused transfer buffers were pinned at load");
        check(engine->drafts(),"model has no usable MTP block");
        if (!opt.dmtp_dir.empty()) {
            check(engine->dmtp_active(), "--dmtp was requested but DMTP drafter is not active");
            check(engine->guesses_at_once(), "--dmtp requires block guessing");
        }
        if(opt.elastic_experts) {
            check(ElasticTestAccess::enabled(*engine),"MTP silently disabled elastic experts");
            // Leave room for lazily captured graphs while the headroom admission guard cannot evict experts.
            if(opt.elastic_experts_headroom)ElasticTestAccess::comparison_room(*engine);
        }
        // Both independent prefix evaluations need the same expert placement
        // and scheduling. Auto-tuned CPU/GPU routing can otherwise change even
        // old prefix KV bytes. Exercise actual elastic growth separately below.
        ElasticTestAccess::freeze(*engine,true);
        if(prefill_spill) {
            std::vector<int32_t> tokens(4096 + 17);
            for (size_t i=0;i<tokens.size();++i) tokens[i]=100+int(i*31%479);
            for (size_t at=0;at<tokens.size();) {
                const int n=std::min<int>(std::min(256,engine->max_read()),int(tokens.size()-at));
                check(engine->read(tokens.data()+at,n),"prefill spill read cancelled");
                at+=n;
                // Check each completed writeback before pressure can evict it.
                KvmemTestAccess::check_archive(engine->memory(), true);
            }
            engine->memory().checkpoint();
            KvmemTestAccess::check_archive(engine->memory());
            KvmemTestAccess::restore_cold_pages(engine->memory());
            return 0;
        }
        if(archive_chunks) {
            std::vector<int32_t> tokens(4161);
            for(size_t i=0;i<tokens.size();++i)tokens[i]=100+int(i%32);
            for(size_t at=0;at<tokens.size();) {
                const int n=std::min<int>(engine->max_read(),int(tokens.size()-at));
                check(engine->read(tokens.data()+at,n),"archive test read cancelled");at+=n;
            }
            engine->memory().checkpoint();
            KvmemTestAccess::check_archive(engine->memory());
            const auto bytes=KvmemTestAccess::staging_bytes(engine->memory());
            check(bytes==4096*(engine->memory().descriptor().layout.record_bytes/engine->memory().block_tokens),"archive staging grew beyond its slice");
            engine->eval(tokens.data(),1,true);
            engine->memory().checkpoint();
            KvmemTestAccess::check_archive(engine->memory());
            check(bytes==KvmemTestAccess::staging_bytes(engine->memory()),"dirty tail enlarged archive staging");
            std::cout<<"PASS chunked_archive full_native_bytes and dirty_partial_tail pinned_bytes="<<bytes<<'\n';
            return 0;
        }
        auto prefix=[&](int length) {
            engine->reset();
            std::vector<int32_t> tokens(length);
            for (int i=0;i<length;++i) tokens[i]=100+i%32;
            for (int at=0;at<length;at+=64) engine->eval(tokens.data()+at,std::min(64,length-at),false);
        };
        // Known token plus up to seven forced guesses. Acceptance is deliberately
        // independent of the model's guesses so every accepted-prefix branch runs.
        const int32_t w[8]={1000,1001,1002,1003,1004,1005,1006,1007};
        struct Case { int prefix, window, accepted; };
        const Case cases[]={{31,2,1},{159,4,2},{63,2,1},{191,2,2},{63,3,3},{191,3,1},{191,3,2},
                            {63,4,4},{191,4,1},{191,4,2},{191,4,3},{319,4,4},
                            {63,8,8},{191,8,1},{191,8,3},{191,8,5},{191,8,8},{319,8,8}};
        const auto draft=[&](int window) {
            for (int i=0;i<window-1;++i) { float p=0; engine->draft(w[i],i,&p); }
        };
        bool fault_seen=false;
        for (const auto test : cases) {
            if (test.window > opt.window) continue;
            const int length=test.prefix, accepted=test.accepted, window=test.window;
            prefix(length);
            const auto before=engine->memory().stamp().frontier;
            draft(window);
            if(opt.elastic_experts)check(!ElasticTestAccess::full(*engine) && ElasticTestAccess::released(*engine)>0,
                                        "draft did not retain a narrow mapped workspace");
            check(engine->memory().stamp().frontier == before,"draft advanced accepted frontier");
            engine->window(w,window);
            if(opt.elastic_experts)check(!ElasticTestAccess::full(*engine),"verification remapped prefill workspace");
            check(engine->memory().stamp().frontier == before,"window published provisional tokens");
            bool rejected=false;
            try { engine->memory().checkpoint(); } catch (const std::exception&) { rejected=true; }
            check(rejected,"checkpoint accepted a provisional recurrent state");
            try { engine->keep(accepted); }
            catch (const std::exception& e) {
                if (std::string(e.what()).find("accept") == std::string::npos) throw;
                fault_seen=true;
                check(!engine->memory().stamp().valid,"failed acceptance stayed valid");
                prefix(length); draft(window); engine->window(w,window); engine->keep(accepted);
            }
            check(engine->pos() == length+accepted && engine->memory().stamp().frontier == uint64_t(length+accepted),
                  "keep committed rejected tokens or omitted accepted ones");
            const auto speculative=engine->memory().checkpoint();
            KvmemTestAccess::check_archive(engine->memory());
            const auto kv=KvmemTestAccess::kv(engine->memory());
            const auto means=KvmemTestAccess::means(engine->memory());
            const auto selected=engine->memory().selected();
            prefix(length);
            engine->memory().before(opt.window); // same view as MTP's maximum-window reservation
            for (int i=0;i<accepted;++i) engine->eval(w+i,1,true);
            const auto serial=engine->memory().checkpoint();
            // Native state images have one quota owner; checkpoint handles
            // are shared by const reference rather than copying their bytes.
            auto wrong_layout=engine->memory().checkpoint();
            wrong_layout.identity.layout.block_tokens=opt.memory.block_tokens==32?64:32;
            bool wrong_layout_rejected=false;
            try { engine->memory().restore_prefix(wrong_layout); }
            catch(const std::exception&) { wrong_layout_rejected=true; }
            check(wrong_layout_rejected,"checkpoint accepted a different block size");
            check(selected == engine->memory().selected(),"comparison did not preserve the sparse view");
            const auto serial_kv=KvmemTestAccess::kv(engine->memory());
            if(kv!=serial_kv)KvmemTestAccess::diagnose(engine->memory(),kv,serial_kv);
            check(kv == serial_kv,"accepted native K/V differs from serial evaluation");
            close(floats(checkpoint_bytes(speculative)),floats(checkpoint_bytes(serial)),"recurrent_and_draft_hidden");
            close(means,KvmemTestAccess::means(engine->memory()),"accepted_mean_keys");
            if (opt.memory.disk_mib) {
                const auto before_io=engine->memory().io_stats();
                auto parked=engine->memory().park(serial);
                KvmemTestAccess::make_cold(engine->memory());
                check(engine->memory().host_bytes() == 0,"cold parked history retained RAM payload");
                check(engine->memory().disk_bytes() > 0,"cold parked history wrote no SSD payload");
                engine->memory().enter(std::move(parked),serial);
                const auto restored=engine->memory().checkpoint();
                check(checkpoint_bytes(restored) == checkpoint_bytes(serial),"cold restore changed recurrent checkpoint bytes");
                const auto after_io=engine->memory().io_stats();
                check(after_io.written_bytes > before_io.written_bytes,"cold transition performed no SSD write");
                check(after_io.read_bytes > before_io.read_bytes,"cold transition performed no SSD read");
            }
            std::cout << "PASS prefix=" << length << " window=" << window << " accepted=" << accepted
                      << " graphs=" << opt.graphs << '\n';
            if(one_case)break;
        }
        // Reuse sampled and unsampled graph variants across many output
        // windows. Partial acceptance must never advance the sample cadence
        // for rejected rows; compare every output page's mass with solo eval.
        std::vector<int32_t> output(32);
        for(size_t i=0;i<output.size();++i)output[i]=1000+int(i%4);
        prefix(63);engine->memory().finish_query();
        for(int i=0;i<int(output.size());++i)engine->eval(output.data()+i,1,true);
        const auto solo_feedback=KvmemTestAccess::feedback(engine->memory());
        prefix(63);engine->memory().finish_query();
        for(int at=0;at<int(output.size());) {
            const int accepted=std::min<int>(opt.window > 4 ? 5 : 3,int(output.size())-at),window=std::min(opt.window,8);
            int32_t proposed[8];
            for(int j=0;j<window;++j)proposed[j]=1000+(at+j)%4;
            const int take=std::min(accepted,window);
            engine->window(proposed,window);engine->keep(take);at+=take;
        }
        const auto window_feedback=KvmemTestAccess::feedback(engine->memory());
        check(solo_feedback.output_samples==2 && window_feedback.output_samples==2,"sampled graph lost or duplicated output feedback");
        check(solo_feedback.pending_output.size()==window_feedback.pending_output.size(),"sampled graph changed feedback page coverage");
        for(size_t i=0;i<solo_feedback.pending_output.size();++i) {
            check(solo_feedback.pending_output[i].first==window_feedback.pending_output[i].first,"sampled graph changed logical feedback pages");
            check(std::abs(solo_feedback.pending_output[i].second-window_feedback.pending_output[i].second)<2e-5,
                  "sampled MTP graph feedback differs from serial accepted tokens");
        }
        std::cout<<"PASS sampled_unsampled_graphs and rejected_output_sample_cadence\n";
        // Exercise lazy Query staging and both native transfer buffers with a
        // sparse prefix. These are synthetic token/state checks, not recall
        // quality or a document/question scoring experiment.
        prefix(319);
        const int32_t query[16]={100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115};
        engine->memory().begin_query(319,335);
        const auto query_cp=engine->memory().checkpoint();
        engine->eval(query,16,false);
        const bool replay=engine->memory().freeze_and_rewind(query_cp,335);
        check(replay,"bounded sparse Query did not exercise replay");
        engine->eval(query,16,false);
        engine->memory().finish_query();
        check(engine->memory().stamp().frontier==335,"bounded Query replay changed the accepted frontier");
        engine->memory().checkpoint();
        check(KvmemTestAccess::staging_bytes(engine->memory())>0,"native transfer buffers were never materialized");
        std::cout << "PASS lazy_staging bounded_query_replay and native_transfer_verification\n";
        // Cancellation discards an unaccepted verification window; reset/fresh
        // evaluation must not inherit its rows, recurrent state or statistics.
        prefix(191); draft(opt.window); engine->window(w,opt.window); prefix(63); engine->eval(w,1,true);
        check(engine->memory().stamp().frontier == 64,"reset retained a cancelled window");
        check(engine->memory().host_bytes() <= engine->memory().host_limit(),"MTP exceeded shared native payload quota");
        if (opt.memory.disk_mib) {
            const auto io=engine->memory().io_stats();
            check(engine->memory().disk_bytes() <= engine->memory().disk_limit(),"SSD payload exceeded configured quota");
            check(io.read_bytes && io.written_bytes,"SSD test completed without physical I/O");
            std::cout << "PASS ssd read_bytes=" << io.read_bytes << " written_bytes=" << io.written_bytes << '\n';
        }
        if (const char* fault=std::getenv("KVMEM_POLY_TEST_FAULT"); fault && std::string(fault) == "accept") {
            check(fault_seen,"requested acceptance fault never fired");
            std::cout << "PASS accept_fault_invalidated_and_rebuilt\n";
        }
        std::cout << "PASS cancellation_reset and accepted-state checks\n";
        if(opt.elastic_experts) {
            std::vector<float> reference_logits,reference_probs;
            std::vector<int32_t> reference_guesses;
            std::vector<uint8_t> reference_state,reference_kv;
            for(bool lending:{false,true}) {
                ElasticTestAccess::lending(*engine,lending);prefix(191);
                std::vector<float> probs(opt.window-1);
                std::vector<int32_t> guesses(opt.window-1);
                for(int i=0;i<opt.window-1;++i)guesses[i]=engine->draft(w[i],i,&probs[i]);
                engine->window(w,opt.window);
                std::vector<float> logits(engine->logits_of(0),engine->logits_of(0)+size_t(opt.window)*engine->n_vocab());
                engine->keep(opt.window-1);
                const auto cp=engine->memory().checkpoint();const auto kv=KvmemTestAccess::kv(engine->memory());
                if(!lending) {
                    reference_logits=logits;reference_probs=probs;reference_guesses=guesses;
                    reference_state=checkpoint_bytes(cp);reference_kv=kv;
                } else {
                    check(logits==reference_logits && probs==reference_probs && guesses==reference_guesses,
                          "full/narrow MTP logits or draft guesses/probabilities differ");
                    check(checkpoint_bytes(cp)==reference_state && kv==reference_kv,"full/narrow MTP accepted state differs");
                }
            }
            std::cout<<"PASS full_narrow_mtp_exact_logits_draft_probabilities_and_native_state\n";
            prefix(63);
            check(ElasticTestAccess::full(*engine),"ordinary prefill did not restore full workspace");
            ElasticTestAccess::freeze(*engine,false);
            const int before_slots=ElasticTestAccess::slots(*engine);
            const int cycles=opt.elastic_experts_headroom?288:48;
            for(int i=0;i<cycles;++i) {
                const auto frontier=engine->memory().stamp().frontier;
                draft(opt.window);
                const auto tick=ElasticTestAccess::ticks(*engine);
                const int slots=ElasticTestAccess::slots(*engine);
                engine->window(w,opt.window);
                check(ElasticTestAccess::ticks(*engine)==tick && ElasticTestAccess::slots(*engine)==slots,
                      "verification resized expert cache before acceptance");
                const int accepted=1+i%std::min(opt.window,3);
                engine->keep(accepted);
                check(!ElasticTestAccess::full(*engine) && ElasticTestAccess::ticks(*engine)==tick+1,
                      "partial acceptance restored prefill workspace or reset decode warmup");
                check(engine->memory().stamp().frontier==frontier+accepted,"growth changed accepted frontier");
            }
            check(ElasticTestAccess::slots(*engine)>before_slots,"MTP decode loaded no additional experts");
            engine->elastic_info();
            std::cout<<"PASS elastic_mtp_growth cycles="<<cycles<<" slots_before="<<before_slots
                     <<" slots_after="<<ElasticTestAccess::slots(*engine)
                     <<" released_bytes="<<ElasticTestAccess::released(*engine)<<'\n';
            const int32_t prompt[32]={100};engine->eval(prompt,32,false);
            check(ElasticTestAccess::full(*engine),"post-MTP prefill failed to restore workspace");
            engine->memory().checkpoint();KvmemTestAccess::check_archive(engine->memory());
            std::cout<<"PASS elastic_mtp_prefill_repayment and accepted_archive\n";
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
