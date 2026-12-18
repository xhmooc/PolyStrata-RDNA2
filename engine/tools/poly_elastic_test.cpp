#include "../src/poly/engine.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
static void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

namespace strata::poly {
struct KvmemTestAccess {
    static std::vector<uint8_t> kv(KvmemMemory& m) {
        std::vector<uint8_t> result(m.visible_ * (m.descriptor_.layout.record_bytes / m.block_tokens));
        m.save_view(result.data());
        return result;
    }
    static std::vector<float> means(KvmemMemory& m) {
        m.drain_capture();
        std::vector<float> result(m.versions_.size() * m.planes_.size() * m.key_width_);
        for (uint32_t b=0; b<m.versions_.size(); ++b)
            for (uint32_t il=0; il<m.planes_.size(); ++il)
                m.statistics_->mean_k(b, il, result.data() + (b*m.planes_.size()+il)*m.key_width_);
        return result;
    }
};
struct ElasticTestAccess {
    static void headroom_test(Engine& e) {
        const int32_t token=1000;std::vector<int32_t> prompt(128,token);
        e.eval(prompt.data(),128,false);
        for(int i=0;i<512;++i)e.eval(&token,1,true);
        check(!e.elastic_headroom_blocked_,"headroom telemetry unavailable or unexpectedly blocked");
        check(e.elastic_extra_>0,"no relaxed cache growth exercised");
        e.elastic_info();
        const auto backoffs=e.elastic_oom_backoffs_;
        for(int i=0;i<512;++i)e.elastic_tick();
        check(e.elastic_oom_backoffs_==backoffs,"learned allocation ceiling was retried");
        const auto cp=e.memory().checkpoint();const auto kv=KvmemTestAccess::kv(e.memory());
        const auto means=KvmemTestAccess::means(e.memory());
        const auto intact=[&]{verify(e);check(e.memory().checkpoint().state==cp.state,"budget transition changed state");
            check(KvmemTestAccess::kv(e.memory())==kv,"budget transition changed KV");
            check(KvmemTestAccess::means(e.memory())==means,"budget transition changed statistics");};
        const size_t expanded=e.arena_.mapped;
        e.elastic_workspace(true);intact();
        check(e.vram_free_mib()>=256,"prefill did not repay borrowed budget");
        check(e.arena_.mapped<expanded,"prefill did not reclaim experts");
        e.elastic_workspace(false);for(int i=0;i<512;++i)e.elastic_tick();
        e.cover(e.cache_capacity());intact();
        check(e.vram_free_mib()>=256,"KV expansion did not repay borrowed budget");
        e.trim_kv(e.memory().visible_tokens());
        for(int fault:{4,3,1,2}) {
            e.elastic_budget_fault_=0;e.elastic_headroom_blocked_=false;
            for(int i=0;i<512;++i)e.elastic_tick();
            if(fault==3){e.shrink_cache(256ULL<<20);e.held_is_budget();}
            const size_t before=e.arena_.mapped;
            const auto prior_backoffs=e.elastic_oom_backoffs_;
            const auto prior_limit=e.elastic_headroom_limit_mib_;
            e.elastic_budget_fault_=fault;e.elastic_ticks_=256;e.elastic_tick();
            if(fault==4)check(e.arena_.mapped<before,"physical pressure did not reclaim experts");
            else if(fault==3) {
                check(e.elastic_oom_backoffs_==prior_backoffs+1,"allocation fault did not record one backoff");
                check(e.arena_.mapped<before,"allocation failure did not reclaim experts");
                if(e.elastic_headroom_blocked_)
                    check(e.vram_free_mib()>=256,"disabled borrowing failed to restore conservative budget");
                else {
                    check(e.elastic_headroom_limit_mib_>=0 && e.elastic_headroom_limit_mib_<prior_limit,
                          "allocation failure did not lower the borrowing ceiling");
                    const auto learned=e.elastic_headroom_limit_mib_;
                    e.elastic_budget_fault_=0;
                    for(int i=0;i<512;++i)e.elastic_tick();
                    check(e.elastic_oom_backoffs_==prior_backoffs+1 && e.elastic_headroom_limit_mib_==learned,
                          "injected failed allocation ceiling was retried");
                    check(e.arena_.mapped<before,"decode regrew the failed allocation extent");
                }
                std::cout<<"PASS allocation_fault_backoff blocked="<<e.elastic_headroom_blocked_
                         <<" learned_mib="<<e.elastic_headroom_limit_mib_<<'\n';
            }
            else check(e.elastic_headroom_blocked_ && e.vram_free_mib()>=256,"fault failed to restore conservative budget");
            intact();
        }
        e.elastic_budget_fault_=0;e.eval(prompt.data(),128,false);e.eval(&token,1,true);verify(e);
        std::cout<<"PASS headroom_growth prefill_repayment KV_repayment physical_pressure allocation_failure telemetry_loss shared_growth accepted_state\n";
    }
    static void reclaim_test(Engine& e) {
        std::vector<int32_t> prompt(128,1000);
        for(int i=0;i<36;++i)e.eval(prompt.data(),128,false);
        const auto cp=e.memory().checkpoint();
        const auto kv=KvmemTestAccess::kv(e.memory());
        const auto means=KvmemTestAccess::means(e.memory());
        e.cover(e.cache_capacity());
        check(e.trim_kv(64)>0,"first short trim did not reclaim high water");
        check(e.kv_rows_>=e.memory().visible_tokens(),"trim unmapped accepted resident rows");
        check(KvmemTestAccess::kv(e.memory())==kv,"trim changed resident KV");
        check(KvmemTestAccess::means(e.memory())==means,"trim changed accepted statistics");
        check(e.memory().checkpoint().state==cp.state,"trim changed recurrent state");
        freeze(e,true);
        const int32_t token=1000;e.eval(&token,1,true);
        const std::vector<float> expected(e.logits(),e.logits()+e.n_vocab());
        e.memory().restore_prefix(cp);
        auto parked=e.memory().park(cp);e.reset();
        check(e.trim_kv(64)>0,"first new short session retained long KV");
        check(e.kv_rows_==4096,"short session failed to return to initial KV extent");
        e.memory().enter(std::move(parked),cp);
        check(KvmemTestAccess::kv(e.memory())==kv,"session restore lost trimmed KV");
        e.eval(&token,1,true);
        check(std::memcmp(expected.data(),e.logits(),expected.size()*sizeof(float))==0,"trim/park/restore changed logits");
        freeze(e,false);verify(e);
        std::cout<<"PASS first_request_KV_reclaim resident_KV statistics recurrent_state session_restore logits\n";
    }
    static void audit(Engine& e) {
        const auto report=[&](const char* label){
            size_t mapped=0,reserved=0;for(const auto& k:e.kv_){mapped+=k.mapped;reserved+=k.reserved;}
            std::cout<<"AUDIT phase="<<label<<" kv_rows="<<e.kv_rows_<<" kv_reach="<<e.kv_reach_
                <<" kv_mapped_mib="<<(mapped>>20)<<" kv_reserved_mib="<<(reserved>>20)
                <<" cache_mib="<<(e.arena_.mapped>>20)<<" experts="<<e.cached_<<" cuda_free_mib="<<e.vram_free_mib()<<'\n';
        };
        report("loaded");e.elastic_workspace(false);
        for(int i=0;i<512;++i)e.elastic_tick();report("short_decode");
        for(int rows:{4097,8193,16385,28673,32769}) {
            e.cover(rows);verify(e);report("kv_growth");
        }
        e.trim_kv(64);report("first_short_request");
        e.trim_kv(64);report("second_short_request");
        for(int i=0;i<512;++i)e.elastic_tick();verify(e);report("refilled");
    }
    static void workspace(Engine& e, bool full) { e.elastic_workspace(full); }
    static void freeze(Engine& e, bool frozen) { e.freeze_experts_ = frozen; }
    static void enabled(Engine& e, bool on) { e.elastic_enabled_ = on; }
    static void fail_after(Engine& e, int count) { e.elastic_fail_after_ = count; }
    static size_t mapped(Engine& e) {
        size_t total=0; for(const auto& w:e.elastic_workspaces_)total+=w.mapped; return total;
    }
    static void verify(Engine& e) {
        check(e.elastic_enabled_, "elastic feature did not activate");
        check(!e.elastic_workspaces_.empty(), "no elastic workspace");
        size_t cache=0; for(const auto& p:e.arena_.pieces)cache+=p.second;
        check(cache==e.arena_.mapped, "cache allocation ledger mismatch");
        int count=0;
        for(const auto& layer:e.layers_)for(const auto* slot:layer.slot)if(slot) {
            ++count;
            check(slot>=e.exp_ && size_t(slot-e.exp_)+layer.slot_bytes<=e.arena_.mapped,
                  "expert references unmapped cache pages");
        }
        check(count==e.cached_, "published expert count mismatch");
        for(const auto& w:e.elastic_workspaces_) {
            size_t physical=0;for(const auto& p:w.pieces)physical+=p.second;
            check(physical==w.mapped,"workspace allocation ledger mismatch");
            check(w.mapped==(e.elastic_full_?w.full:w.keep), "workspace lease incomplete");
        }
    }
};
}

int main(int argc, char** argv) {
    try {
        check(argc>=2,"usage: poly_elastic_test MODEL [--no-graphs]");
        Options o;
        o.model=argv[1];o.max_context=4096;o.prompt_batch=128;o.window=1;o.draft=false;
        o.elastic_experts=true;o.vram_reserve_mib=256;o.expert_swaps=0;
        o.memory.budget=512;o.memory.reserve=128;o.memory.host_mib=1024;
        o.memory.sink=64;o.memory.recent=64;o.memory.verify=true;
        o.kv_format=KvFmt::kQ8_0;
        o.graphs=!(argc>2 && std::string(argv[2])=="--no-graphs");
        const bool audit=argc>2 && std::string(argv[2])=="--memory-audit";
        const bool reclaim=argc>2 && std::string(argv[2])=="--kv-reclaim-test";
        const bool aggressive=argc>2 && std::string(argv[2])=="--aggressive-test";
        const bool headroom=aggressive || (argc>2 && std::string(argv[2])=="--headroom-test");
        if(aggressive){o.elastic_headroom_mib=512;o.elastic_physical_reserve_mib=256;}
        if(audit||reclaim||headroom){o.max_context=262144;o.prompt_batch=512;o.memory.budget=32768;o.memory.reserve=2048;}
        o.elastic_experts_headroom=headroom;
        for(int i=2;i+1<argc;++i)if(std::string(argv[i])=="--block-tokens")o.memory.block_tokens=std::stoul(argv[++i]);
        auto e=Engine::open(o);
        ElasticTestAccess::verify(*e);
        if(audit){ElasticTestAccess::audit(*e);return 0;}
        if(reclaim){ElasticTestAccess::reclaim_test(*e);return 0;}
        if(headroom){ElasticTestAccess::headroom_test(*e);return 0;}
        std::vector<int32_t> prompt(128);for(size_t i=0;i<prompt.size();++i)prompt[i]=100+int(i%32);
        e->eval(prompt.data(),64,false);
        const auto cp=e->memory().checkpoint();
        const auto kv=KvmemTestAccess::kv(e->memory());
        const auto means=KvmemTestAccess::means(e->memory());
        const size_t full=ElasticTestAccess::mapped(*e);
        for(int cycle=0;cycle<16;++cycle) {
            ElasticTestAccess::workspace(*e,false);
            check(ElasticTestAccess::mapped(*e)<full,"decode released no workspace");
            ElasticTestAccess::verify(*e);
            ElasticTestAccess::workspace(*e,true);
            ElasticTestAccess::verify(*e);
        }
        check(e->memory().checkpoint().state==cp.state,"workspace cycling changed recurrent state");
        check(KvmemTestAccess::kv(e->memory())==kv,"workspace cycling changed native KV");
        check(KvmemTestAccess::means(e->memory())==means,"workspace cycling changed persistent statistics");
        std::cout<<"PASS 16_workspace_cycles native_KV recurrent_state statistics byte_identical\n";

        // Independent oracle for workspace lifetime: same live engine/cache and accepted checkpoint,
        // full mappings versus narrow mappings. Hold expert placement still only for this comparison.
        const int32_t token=1000;
        ElasticTestAccess::freeze(*e,true);
        ElasticTestAccess::enabled(*e,false);
        e->eval(&token,1,true);
        std::vector<float> logits(e->logits(),e->logits()+e->n_vocab());
        const auto expected=e->memory().checkpoint();
        const auto expected_kv=KvmemTestAccess::kv(e->memory());
        e->memory().restore_prefix(cp);
        ElasticTestAccess::enabled(*e,true);
        e->eval(&token,1,true);
        check(std::memcmp(logits.data(),e->logits(),logits.size()*sizeof(float))==0,"narrow workspace changed logits");
        check(e->memory().checkpoint().state==expected.state,"narrow workspace changed accepted state");
        check(KvmemTestAccess::kv(e->memory())==expected_kv,"narrow workspace changed accepted native KV");
        ElasticTestAccess::freeze(*e,false);
        std::cout<<"PASS full_vs_narrow logits accepted_state native_KV byte_identical graphs="<<o.graphs<<'\n';

        const auto before_failure=e->memory().checkpoint();
        ElasticTestAccess::fail_after(*e,1);
        bool failed=false;
        try { ElasticTestAccess::workspace(*e,true); }
        catch(const std::exception& error) { failed=std::string(error.what()).find("injected")!=std::string::npos; }
        check(failed,"partial admission failure did not fire");
        ElasticTestAccess::verify(*e);
        check(e->memory().checkpoint().state==before_failure.state,"failed admission changed accepted state");
        ElasticTestAccess::fail_after(*e,-1);
        ElasticTestAccess::workspace(*e,true);
        ElasticTestAccess::verify(*e);
        std::cout<<"PASS partial_admission_rollback_and_retry\n";

        // Real cache growth and reclaim, then Pressure and bounded Query/replay through ordinary eval.
        for(int cycle=0;cycle<6;++cycle) {
            e->eval(prompt.data(),128,false);
            for(int i=0;i<64;++i)e->eval(&token,1,true);
            ElasticTestAccess::verify(*e);
            check(e->memory().stamp().frontier==uint64_t(e->pos()),"accepted frontier drifted");
            check(e->memory().visible_tokens()<=o.memory.budget+o.memory.reserve,"physical KV budget exceeded");
        }
        const auto first=e->pos();
        e->memory().begin_query(first,first+16);
        const auto query_cp=e->memory().checkpoint();
        e->eval(prompt.data(),16,false);
        const bool replay=e->memory().freeze_and_rewind(query_cp,first+16);
        check(replay,"sparse query did not exercise replay");
        e->eval(prompt.data(),16,false);
        e->memory().finish_query();
        check(e->memory().stamp().frontier==uint64_t(first+16),"replay changed accepted frontier");
        e->eval(&token,1,true);
        ElasticTestAccess::verify(*e);
        std::cout<<"PASS cache_growth_reclaim Pressure Query_replay\n";
        e->reset();
        e->eval(prompt.data(),64,false);
        check(e->memory().stamp().frontier==64,"reset retained old accepted tokens");
        std::cout<<"PASS reset_after_elastic_decode\n";
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
