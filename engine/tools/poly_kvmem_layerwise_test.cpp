// Host-only tests of the native PolyStrata layout, rolling view and history.
#include "../src/poly/kvmem_layerwise.hpp"
#include "../src/poly/kvmem_history.hpp"
#include <cstring>
#include <cstdio>
#include <stdexcept>
using namespace strata::poly;
using namespace kvmem;
namespace {
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
template<typename F> void rejected(F f) {
    try { f(); } catch (const MemoryError&) { return; }
    throw std::runtime_error("expected native rejection");
}
const std::vector<uint32_t> models{3,11};
using Pages = std::vector<uint64_t>;
MemoryDescriptor descriptor(uint32_t block, bool q8) {
    MemoryDescriptor d;
    d.identity={"polystrata","test","qwen4exp","qwen4-gdn-ple-f32-v1"};
    auto& layout=d.layout;
    layout={q8?"polystrata-qwen4-native-q8_0-v1":"polystrata-qwen4-native-f16-v1",1,block,0,4,{}};
    d.capabilities={block,65536,true,true,true,true,true,false};
    float pool=0;
    for (auto model : models) {
        KvmemPlane plane{model,nullptr,nullptr};
        plane.idx_pool=&pool;
        plane.idx_dim=128;
        plane.idx_block=model==3 ? 4 : 16;
        native_kv_planes(plane,512,block,q8,false,[&](uint32_t layer,PayloadPlaneKind kind,void*,uint64_t row,uint64_t align){
            layout.planes.push_back({layer,kind,layout.record_bytes,row*block,align,row});
            layout.record_bytes+=row*block;
        });
    }
    d.validate();
    return d;
}

void exercise(uint32_t block,bool q8) {
    const auto d=descriptor(block,q8);
    const uint64_t at=6*block, budget=3*block;
    const MemoryBudget limits{budget,budget,2*budget,12*d.layout.record_bytes};
    const LayerwiseQueryIdentity id{{true,{21,2},3,9,at,5},1,{at,at+7},{at+2,at+5}};
    auto revision=id.history;
    MemorySnapshot base;
    base.stamp=id.history;
    base.resident={0,4,5};
    KvMemStoreConfig cfg;
    cfg.block_tokens=block; cfg.select_budget=uint32_t(budget);
    cfg.sink_blocks=cfg.recent_blocks=1;
    KvMemStore policy(cfg);
    policy.register_append(uint32_t(at));
    RawKvStore keys({2,1,0,block});
    HostKvStorage storage(limits.host_payload_bytes);
    std::vector<HostKvRecord> archive;
    for (uint64_t i=0;i<6;++i) {
        base.blocks.push_back({{id.history.session,i,i*block,block,i+1,2},i+1});
        const float sum=i==1 ? float(block) : i==2 ? -float(block) : 0.f;
        for (uint32_t layer=0;layer<2;++layer) keys.write_layer_mean_sum(i*block,block,layer,&sum);
        std::vector<uint8_t> bytes(d.layout.record_bytes);
        for (size_t j=0;j<bytes.size();++j) bytes[j]=uint8_t(i*37+j*7+j/256);
        auto record=storage.allocate(bytes.size(),bytes.data()); record.seal();
        archive.push_back(std::move(record));
    }
    std::vector<LayerMemorySnapshot> states;
    std::vector<LayerwiseRequestLayer> specs;
    for (uint32_t i=0;i<2;++i) {
        states.push_back({models[i],base});
        states.back().memory.stamp.view_version+=i;
        specs.push_back({models[i],{i,1,1,1,1.f},limits,{}});
    }
    auto make_request=[&](){
        return std::make_unique<LayerwiseQueryRequest>(id,LayerwiseMemoryCatalog(d,states),
            policy,keys,specs,budget,[&](){return revision;});
    };
    auto request=make_request();
    std::vector<PolyLayerMap> views;
    auto accepted=states;
    for (uint32_t i=0;i<2;++i) {
        // A header/trailer with the wrong sign must not enter scoring.
        const float sign=i ? -1.f:1.f;
        const float q[]={-100*sign,-100*sign,sign,sign,sign,-100*sign,-100*sign};
        request->begin_layer(id,models[i]);
        request->projected(id,at,{q,i,7,1,1,1,1.f});
        const auto& plan=request->prepare_restore(id);
        PolyLayerMap old{models[i],states[i].memory.stamp.view_version,base.resident};
        const auto copy=layer_copy(old,plan);
        CHECK(copy.cold_slots==std::vector<uint32_t>{1} && copy.kept==2);
        CHECK(plan.plan.restore.at(0).id==1+i && plan.plan.next.visible_tokens==budget);
        CHECK(plan.payload.regions().size()==(q8?5:3));
        CHECK(plan.payload.regions().back().plane.kind==PayloadPlaneKind::RawKey);
        std::vector<uint8_t> packed(plan.payload.packed_bytes(),0xff);
        plan.payload.read(archive[1+i].source(),0,packed.data(),packed.size(),137);
        for (const auto& region:plan.payload.regions()) {
            const auto& p=region.plane;
            CHECK(p.layer==models[i]);
            CHECK(!std::memcmp(packed.data()+region.packed_offset,archive[1+i].data()+p.offset,p.bytes));
            if (p.kind==PayloadPlaneKind::KeyScale || p.kind==PayloadPlaneKind::ValueScale)
                CHECK(q8 && p.bytes==32*block);
            if (p.kind==PayloadPlaneKind::RawKey) CHECK(p.bytes==block*128*4/(i?16:4));
        }
        ++old.version;
        rejected([&]{(void)layer_copy(old,plan);});
        request->restored(id,plan.plan.next);
        request->attended(id,at,7);
        request->complete_layer(id);
        auto& mem=accepted[i].memory;
        mem.resident={0,1+i,5,6};
        mem.blocks.push_back({{id.history.session,6,at,7,1,1},1});
        mem.stamp.frontier+=7; ++mem.stamp.history_revision; ++mem.stamp.execution_history;
        mem.stamp.view_version+=2;
        views.push_back({models[i],mem.stamp.view_version,mem.resident});
        CHECK(views.back().extent(at+7,block)==budget+7);
    }
    request->accepted(id,accepted);
    CHECK(request->work().projected_rows==14 && request->work().attended_rows==14);
    CHECK(request->accepted_layers()[0].memory.resident!=request->accepted_layers()[1].memory.resident);
    auto broken=views.back(); broken.pages.pop_back();
    rejected([&]{(void)broken.extent(at+7,block);});

    auto stale=make_request();
    stale->begin_layer(id,3);
    ++revision.history_revision;
    float q[7]={};
    rejected([&]{stale->projected(id,at,{q,0,7,1,1,1,1.f});});
    CHECK(stale->phase()==LayerwiseRequestPhase::Aborted && states.front().memory.resident==base.resident);
    auto bad=states; bad[1].memory.blocks[2].host_version=0;
    rejected([&]{LayerwiseQueryRequest old(id,LayerwiseMemoryCatalog(d,bad),policy,keys,specs,budget,[&]{return id.history;});});

    const auto& stamp=accepted.front().memory.stamp;
    LayerwisePrefillOptions opts{block,budget,budget};
    LayerwisePrefillPressure pre(stamp.session,models,opts);
    LayerwiseOutputPressure out(stamp.session,models,opts,LayerwiseExternalOutputScope{});
    LayerwisePrefillAcceptance packet{stamp,7,7,budget,pre.rows(at,7,budget),{}};
    CHECK(packet.rows==std::vector<uint32_t>{6});
    for (uint32_t i=0;i<2;++i)
        packet.layers.push_back({models[i],{0,block,2*block,3*block},{0,(1+i)*block,5*block,6*block},{0.1,0.7,0.1,0.1}});
    auto incomplete=packet; incomplete.accepted=6;
    CHECK(!pre.accept(incomplete) && pre.snapshot().layers[0].samples==0);
    CHECK(pre.accept(packet));
    LayerwiseMemoryCatalog source(d,accepted);
    const auto choices=pre.select(source,{6},budget,1);
    for (uint32_t i=0;i<2;++i) {
        CHECK(choices[i].selected==Pages({0,1+i,6}));
        CHECK(choices[i].selected_tokens==2*block+7);
        CHECK(source.plan_layer({models[i],accepted[i].memory.stamp,choices[i].selected,{6},limits}).plan.restore.empty());
    }
    rejected([&]{pre.select(source,{1},budget,1);});
    auto saved=std::make_shared<PolyLayerwiseCheckpoint>();
    saved->maps=views; saved->stamp=stamp; saved->prefill=pre.snapshot(); saved->output=out.snapshot();
    saved->pins={5,6};
    auto cp=std::make_shared<KvmemCheckpoint>();
    cp->identity.stamp=stamp; cp->resident=views.front().pages; cp->layers=saved;
    cp->layer_bytes=saved->bytes();
    saved->validate(*cp,models,block,budget*2);
    KvmemHistory history;
    std::vector<int32_t> tokens(stamp.frontier,42);
    history.bind(stamp); history.append(tokens.data(),tokens.size()); history.remember(cp);
    auto other=stamp; ++other.session.incarnation;
    auto fork=history.fork(other);
    CHECK(fork.latest()->layers==saved && fork.latest()->layer_bytes==cp->layer_bytes);
    saved->validate(*fork.latest(),models,block,budget*2);
    saved->pins={1};  // resident on layer 0 only
    rejected([&]{saved->validate(*fork.latest(),models,block,budget*2);});
    saved->pins={5,6};
    LayerwisePrefillPressure restored(stamp.session,models,opts);
    restored.restore(saved->prefill,stamp.frontier);
    CHECK(restored.select(source,{6},budget,1)[1].selected==choices[1].selected);
    ++cp->identity.stamp.history_revision;
    rejected([&]{saved->validate(*cp,models,block,budget*2);});
}

void moves() {
    // Exhaust all small sorted transitions, including simultaneous shifts
    // in both directions and long, potentially overlapping in-place runs.
    const auto d=descriptor(32,true);
    LayerWorkingSetPlan plan{3,d,NativeKvLayerRegions(d.layout,3),{}};
    auto ids=[](int mask) {
        Pages p;
        for (int j=0;j<8;++j) if ((mask>>j)&1) p.push_back(j);
        return p;
    };
    for (int a=0;a<256;++a) for (int b=0;b<256;++b) {
        PolyLayerMap old{3,0,ids(a)};
        const auto expected=ids(b);
        auto slots=old.pages; slots.resize(8,UINT64_MAX);
        plan.plan.next.blocks.clear();plan.plan.restore.clear();
        for (auto id:expected) {
            BlockDescriptor page{{1,1},id,id*32,32,1,1};
            plan.plan.next.blocks.push_back({page,plan.plan.next.blocks.size()*32});
            if (!((a>>id)&1)) plan.plan.restore.push_back(page);
        }
        const auto recipe=layer_copy(old,plan);
        for (const auto& m:recipe.moves) {
            CHECK(m.to+m.count<=m.from || m.from+m.count<=m.to);
            std::memcpy(&slots[m.to],&slots[m.from],m.count*sizeof(uint64_t));
        }
        for (auto dst:recipe.cold_slots) slots[dst]=expected[dst];
        CHECK(std::equal(expected.begin(),expected.end(),slots.begin()));
    }
}

void boundaries() {
    KvmemOptions o;
    CHECK(!o.layerwise() && o.strategy == kvmem::RecallStrategy::Legacy);
    o.strategy = kvmem::RecallStrategy::Layerwise;
    CHECK(o.layerwise());
    o.budget=4096; o.reserve=1024; o.sink=512; o.block_tokens=32;
    const auto plan=layerwise_prompt(o,47199,QueryRange{47060,47190},512);
    CHECK(plan.query_evaluation()->begin==47040 && plan.query_evaluation()->end==47199);
    CHECK(plan.envelope().query->begin==47060 && plan.envelope().query->end==47190);
    CHECK(plan.admit({47008,4096},512)==32 && plan.admit({47040,4096},159)==159);
    KvmemHistory h;
    std::vector<int32_t> input(47199,13);
    MemoryStamp live{true,{2,3},9,7,47054,5};
    h.bind(live);
    h.append(input.data(),47008);
    auto cp=std::make_shared<KvmemCheckpoint>();
    cp->identity.stamp=live; cp->identity.stamp.frontier=47008;
    h.remember(cp,CheckpointPurpose::ReuseAnchor);
    h.append(input.data()+47008,46);
    CHECK(h.choose(input,47060,live).at==47054);
    const auto chosen=h.choose(input,plan.query_evaluation()->begin,live);
    CHECK(chosen.at==47008 && chosen.checkpoint==cp);
    rejected([&]{(void)layerwise_prompt(o,47199,QueryRange{47060,47190},158);});
    rejected([&]{(void)layerwise_prompt(o,49000,QueryRange{47060,48980},4096);});
    CHECK(layerwise_prompt(o,47700,QueryRange{47060,47699},1024).query_evaluation()->end==47700);
    CHECK(!layerwise_prompt(o,47199,QueryRange{8,47190},512).query_evaluation());
    CHECK(!layerwise_prompt(o,47199,{},512).query_evaluation());
}
}
int main() {
    try {
        boundaries(); moves();
        for (uint32_t b:{32u,64u}) for (bool q8:{false,true}) exercise(b,q8);
        std::puts("PolyStrata Layerwise host tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"PolyStrata Layerwise host failure: %s\n",e.what());
        return 1;
    }
}
