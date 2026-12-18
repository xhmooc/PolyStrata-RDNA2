// Explicit CUDA qualification with a local qwen4exp GGUF. Use a fixed
// STRATA_GPU_EXPERTS count so all passes have the same routing/cache split.
#include "../src/poly/engine.hpp"
#include "../src/poly/kvmem_layerwise.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace strata::poly {
struct KvmemTestAccess {
    static std::vector<uint8_t> read_kv(KvmemMemory& m) {
        std::vector<uint8_t> bytes(m.visible_*m.descriptor_.layout.record_bytes/m.block_tokens);
        m.save_view(bytes.data());
        return bytes;
    }
};
}

namespace {
using namespace strata::poly;
constexpr int history=4096, reserve=1024, tile=512, query_rows=159;
using Tokens=std::vector<int32_t>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Sample {
    std::vector<float> logits;
    std::vector<uint8_t> state;
    void collect(Engine& engine) {
        auto* p=engine.logits();
        check(p && std::all_of(p,p+engine.n_vocab(),[](float x){return std::isfinite(x);}),"invalid logits");
        logits.insert(logits.end(),p,p+engine.n_vocab());
    }
    void capture(Engine& engine) {
        state.resize(engine.state_bytes());
        engine.save_state(state.data());
    }
    void compare(const Sample& other) const {
        check(logits.size()==other.logits.size() && !logits.empty(),"missing model output");
        check(!std::memcmp(logits.data(),other.logits.data(),logits.size()*sizeof(float)),
              "logit mismatch with identical rows and expert placement");
        check(!state.empty() && state==other.state,"GDN, PLE or QSA raw-ring state mismatch");
    }
};

void begin(Engine& engine, int end, int first=-1, int last=-1) {
    auto& memory=engine.memory();
    memory.start_request();
    std::optional<kvmem::QueryRange> user;
    if (first>=0) {
        memory.set_active_query(first,last);
        user=kvmem::QueryRange{uint64_t(first),uint64_t(last)};
    }
    memory.plan_layerwise(layerwise_prompt(engine.memory_options(),end,user,tile),first,last);
}
void prefix(Engine& engine, const Tokens& tokens) {
    for (int i=0;i<history;i+=tile) engine.eval(tokens.data()+i,tile,false);
}
Sample evaluate(Engine& engine, const Tokens& tokens, bool managed) {
    Sample out;
    engine.eval(tokens.data()+history,query_rows,true);
    out.collect(engine);
    if (managed) engine.memory().finish_query();
    for (int i=0;i<3;++i) {
        engine.eval(tokens.data()+history+query_rows+i,1,true);
        out.collect(engine);
    }
    out.capture(engine);
    return out;
}
Sample append(Engine& engine, const Tokens& tokens, int end) {
    auto& m=engine.memory();
    begin(engine,end);
    int at=int(m.stamp().frontier);
    Sample out;
    while (at<end) {
        const int rows=m.layerwise_rows(std::min(tile,end-at));
        check(rows>0 && rows<=tile,"bad append extent");
        engine.eval(tokens.data()+at,rows,at+rows==end);
        at+=rows;
    }
    m.finish_query();
    out.collect(engine);
    out.capture(engine);
    return out;
}
}

int main(int argc, char** argv) {
    try {
        check(argc==4,"usage: poly_kvmem_layerwise_model_test MODEL.gguf q8_0|f16 32|64");
        const auto* experts=std::getenv("STRATA_GPU_EXPERTS");
        check(experts && std::atoi(experts)>0,"set STRATA_GPU_EXPERTS to a fixed count that fits both engines");
        Options o;
        o.model=argv[1];
        check(!std::strcmp(argv[2],"q8_0") || !std::strcmp(argv[2],"f16"),"unsupported test KV");
        o.kv_format=!std::strcmp(argv[2],"q8_0") ? KvFmt::kQ8_0 : KvFmt::kFp16;
        const int block=std::atoi(argv[3]);
        check(block==32 || block==64,"unsupported test block");
        o.max_context=8192;
        o.prompt_batch=tile;
        o.draft=false; o.window=1; o.graphs=false;
        o.cpu_share=0; o.expert_swaps=0; o.freeze_experts=true;
        o.vram_reserve_mib=512;
        Tokens tokens(o.max_context);
        for (int i=0;i<o.max_context;++i) tokens[i]=100+(i*1777+i%7)%30000;

        Sample reference;
        int cached=0;
        {
            auto native=Engine::open(o);
            cached=native->cached_experts();
            prefix(*native,tokens);
            reference=evaluate(*native,tokens,false);
        }
        o.memory.strategy=kvmem::RecallStrategy::Layerwise;
        o.memory.block_tokens=block;
        o.memory.budget=history; o.memory.reserve=reserve; o.memory.host_mib=2048;
        o.memory.verify=true;
        auto e=Engine::open(o);
        check(e->cached_experts()==cached,"expert placement differs");
        auto& m=e->memory();
        const auto start=[&]{begin(*e,history+query_rows,history+20,history+150);};
        start();
        prefix(*e,tokens);
        const auto before=m.checkpoint();
        const auto result=evaluate(*e,tokens,true);
        reference.compare(result);
        const auto kv=KvmemTestAccess::read_kv(m);
        m.restore_prefix(before);
        start();
        result.compare(evaluate(*e,tokens,true));
        check(KvmemTestAccess::read_kv(m)==kv,"repeat after Query rewind changed native KV");

        // Force multiple independent, resident-only reorganizations. Rewind
        // a partly filled page after extending that very same native record.
        constexpr int tail=history+query_rows+3+2*reserve+13;
        const auto tool=append(*e,tokens,tail);
        const auto cp=m.checkpoint();
        check(cp.layers && cp.identity.stamp.frontier==tail && tail%block,"missing partial checkpoint");
        check(cp.layers->maps.front().pages.size()*block<tail,"Pressure was not exercised");
        const auto compact=KvmemTestAccess::read_kv(m);
        const auto continued=append(*e,tokens,tail+19);
        m.restore_prefix(cp);
        Sample restored;
        restored.capture(*e);
        check(!compact.empty() && compact==KvmemTestAccess::read_kv(m),"partial native KV changed");
        check(restored.state==tool.state,"partial recurrent or index state changed");
        continued.compare(append(*e,tokens,tail+19));
        std::cout<<"PASS kv="<<argv[2]<<" block="<<block<<" logits="<<result.logits.size()
                 <<" state_bytes="<<result.state.size()<<" kv_bytes="<<kv.size()
                 <<" partial_kv_bytes="<<compact.size()<<" tail="<<tail%block<<"\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
