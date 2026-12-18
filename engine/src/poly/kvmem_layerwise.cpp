#include "kvmem_layerwise.hpp"
#include "kvmem_capture.hpp"
#include "engine.hpp"
#include "runtime.hpp"
#include "kvmem_prompt_timing.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strata::poly {
namespace {
using Timer = std::chrono::steady_clock;
double elapsed(Timer::time_point t) {
    return std::chrono::duration<double,std::milli>(Timer::now()-t).count();
}
uint64_t page_digest(const std::vector<uint64_t>& ids) {
    uint64_t h=14695981039346656037ull;
    for (auto id : ids) h=(h^id)*1099511628211ull;
    return h;
}
void log_map(const char* event, uint64_t frontier, const PolyLayerMap& map) {
    std::string ids;
    for (auto id : map.pages) {
        if (!ids.empty()) ids += ',';
        ids += std::to_string(id);
    }
    std::fprintf(stderr, "KVMEM_LAYER_MAP event=%s frontier=%llu layer=%u version=%llu ids=%s\n",
                 event, (unsigned long long)frontier, map.model, (unsigned long long)map.version, ids.c_str());
}
}

uint64_t PolyLayerwise::capacity_limit(const KvmemMemory& owner) {
    return owner.layers_ ? owner.layers_->max_capacity : uint64_t(owner.engine_.max_context());
}

PolyLayerwise::PolyLayerwise(KvmemMemory& owner) : m(owner) {
    const auto& o=m.options_;
    for (const auto& plane : m.planes_) models.push_back(plane.layer);
    layer_check(std::is_sorted(models.begin(),models.end()) &&
                std::adjacent_find(models.begin(),models.end())==models.end(), "invalid attention layer ordinals");
    const auto& limits=o.layer_limits;
    const uint64_t record=m.descriptor_.layout.record_bytes;
    layer_check(record && record<=limits.staging_bytes/2, "Layerwise staging needs two native records",
                kvmem::MemoryErrorCode::BudgetExceeded);
    // HostKvStorage charges reservations even without an allocated payload.
    // Admit the maximum active maps, feedback, catalog and temporary plans
    // once. Each retained checkpoint then owns its own immutable lease.
    const uint64_t blocks=m.pages(m.engine_.max_context());
    const uint64_t active=m.pages(m.capacity());
    const uint64_t base=(blocks*384 + 16384)*models.size(), per_page=512*models.size();
    const uint64_t bound=base+active*per_page;
    layer_check(bound<=limits.metadata_bytes, "Layerwise metadata budget cannot hold the live catalog and layer maps",
                kvmem::MemoryErrorCode::BudgetExceeded);
    const uint64_t samples=(uint64_t(o.reserve)+31)/32+1;
    const uint64_t packet_page=models.size()*(samples*sizeof(double)+64);
    const uint64_t packet=active*packet_page;
    layer_check(packet <= limits.activation_metadata_bytes &&
                (blocks*uint64_t(m.key_width_)*2 + blocks*16 + m.key_width_*4) <= limits.activation_ram_bytes,
                "Layerwise capture or Mean-K staging exceeds activation limits", kvmem::MemoryErrorCode::BudgetExceeded);
    const uint64_t max_stride=kvmem_layer_mass_max_pages(m.dim_,m.block_tokens);
    layer_check(active<=max_stride, "Layerwise feedback exceeds CUDA shared memory per block",
                kvmem::MemoryErrorCode::BudgetExceeded);
    // Bound the planning quote by the same resources as this request.
    max_capacity=std::min({max_stride,(limits.metadata_bytes-base)/per_page,
                           limits.activation_metadata_bytes/packet_page,
                           uint64_t(m.engine_.max_context())/m.block_tokens})*m.block_tokens;
    metadata=std::make_shared<kvmem::HostKvStorage>(limits.metadata_bytes);
    live_charge=std::make_shared<kvmem::HostKvReservation>(metadata->reserve(bound));
    report=std::getenv("KVMEM_POLY_LAYER_TRACE") != nullptr;
    std::fprintf(stderr,"KVMEM_LAYER_MEMORY active_metadata=%llu packet_bound=%llu staging_limit=%llu layers=%zu "
                 "max_capacity=%llu max_feedback_pages=%llu\n",
        (unsigned long long)bound,(unsigned long long)packet,(unsigned long long)limits.staging_bytes,models.size(),
        (unsigned long long)max_capacity,(unsigned long long)max_stride);
}

void PolyLayerwise::abort() noexcept {
    if (query) query->abort();
    query.reset();
    pending.clear();
    captured_mass=nullptr;
    window.reset();
}

void PolyLayerwise::reset() {
    abort();
    maps.clear();
    pins.clear();
    for (auto model : models) maps.push_back({model,m.stamp_.view_version,{}});
    kvmem::LayerwisePrefillOptions p{m.block_tokens,m.options_.budget,m.options_.reserve};
    prefill=std::make_unique<kvmem::LayerwisePrefillPressure>(m.stamp_.session,models,p);
    kvmem::LayerwiseOutputOptions o;
    o.scope=m.options_.sample_thinking ? kvmem::LayerwiseOutputScope::All : kvmem::LayerwiseOutputScope::NonThinking;
    output=std::make_unique<kvmem::LayerwiseOutputPressure>(m.stamp_.session,models,p,kvmem::LayerwiseExternalOutputScope{},o);
}
void PolyLayerwise::start() {
    layer_check(!query, "unfinished native Layerwise Query");
    // An idle session has a different owner and is about to replace the
    // entire state from its own checkpoint. Never finalize another session.
    const auto& prev=output->snapshot();
    if (prev.active && prev.session==m.stamp_.session && m.stamp_.valid)
        output->finish(prev.request,catalog());
    window.reset();
    // A cancelled partial prefill may have scheduled future user pages.
    pins.erase(std::lower_bound(pins.begin(),pins.end(),m.versions_.size()),pins.end());
}

std::vector<kvmem::LayerMemorySnapshot> PolyLayerwise::snapshots(const std::vector<PolyLayerMap>& views) const {
    std::vector<kvmem::LayerMemorySnapshot> result;
    result.reserve(views.size());
    const auto base=m.snapshot();
    for (const auto& v : views) {
        result.push_back({v.model,base});
        auto& state=result.back().memory;
        state.stamp.view_version=v.version;
        state.resident=v.pages;
    }
    return result;
}
kvmem::LayerwiseMemoryCatalog PolyLayerwise::catalog() const {
    return kvmem::LayerwiseMemoryCatalog(m.descriptor_,snapshots(maps));
}

void PolyLayerwise::check_dirty() const {
    // A divergent view is always based on a sealed prefix. All subsequent
    // writes are a common suffix in exactly the same slots on every layer.
    // Only that suffix may use the ordinary whole-record archive writer.
    layer_check(!query, "cannot archive an in-flight Layerwise projection");
    for (size_t id=0; id<m.versions_.size(); ++id) {
        if (m.host_versions_[id]==m.versions_[id]) continue;
        const auto it=std::lower_bound(m.resident_.begin(),m.resident_.end(),id);
        const auto slot=size_t(it-m.resident_.begin());
        for (const auto& map : maps)
            layer_check(slot<map.pages.size() && map.pages[slot]==id,
                        "dirty KV does not have common physical coverage", kvmem::MemoryErrorCode::Stale);
    }
}

void PolyLayerwise::publish(std::vector<PolyLayerMap> next, uint64_t tokens) {
    layer_check(tokens<=uint64_t(m.capacity()) && next.size()==models.size(), "Layerwise capacity mismatch");
    for (size_t l=0;l<next.size();++l)
        layer_check(next[l].model==models[l] && next[l].extent(m.stamp_.frontier,m.block_tokens)==tokens,
                    "Layerwise append boundary mismatch");
    // The compatibility mirror is only used for length, prefix detection
    // and archiving the common dirty suffix. It never drives a selection.
    m.resident_=next.front().pages;
    m.visible_=tokens;
    maps=std::move(next);
}

kvmem::ExecutionView PolyLayerwise::transfer(PolyLayerMap& v, const kvmem::LayerWorkingSetPlan& plan,
                                            const char* reason) {
    const auto started=Timer::now();
    auto expected=m.stamp_;
    expected.view_version=v.version;
    layer_check(expected==plan.plan.expected, "layer transfer uses an old source", kvmem::MemoryErrorCode::Stale);
    const auto recipe=layer_copy(v,plan);
    const auto& next=plan.plan.next;
    const auto& regions=plan.payload.regions();
    std::vector<uint8_t*> device;
    for (size_t p=0;p<m.payload_.size();++p)
        if (m.descriptor_.layout.planes[p].layer==v.model) device.push_back(m.payload_[p]);
    layer_check(!regions.empty() && regions.size()==device.size(), "missing native layer plane");
    const auto stream=cs(m.engine_.st_);
    const auto record=m.descriptor_.layout.record_bytes;
    const auto block=m.block_tokens;
    const auto& cold=recipe.cold_slots;
    const size_t slice=std::min<uint64_t>(m.pages(m.capacity()),m.options_.layer_limits.staging_bytes/2/record);
    const auto packed=plan.payload.plane_bytes();
    // One pinned slice reused after a stream fence. Only requested planes
    // leave the immutable RAM records. No all-layer device swap is involved.
    if (!cold.empty() || m.options_.verify)
        m.ensure_staging(0,slice*block);
    const auto per_slice=m.in_bytes_/packed;
    const auto source=[&](size_t slot) {
        const auto& b=next.blocks.at(slot).block;
        layer_check(b.id<m.archive_.size() && m.block(uint32_t(b.id))==b &&
                    m.host_versions_[b.id]==b.content_version && m.archive_[b.id].size()==record,
                    "stale or incomplete Layerwise KV record", kvmem::MemoryErrorCode::Stale);
        return m.archive_[b.id].data();
    };
    for (auto slot : cold) (void)source(slot);
    m.check_fault("layer_before_copy");
    uint64_t moved=0;
    for (const auto& move : recipe.moves) {
        for (size_t p=0;p<regions.size();++p) {
            const auto bytes=regions[p].plane.bytes;
            ck(cudaMemcpyAsync(device[p]+move.to*bytes,device[p]+move.from*bytes,move.count*bytes,
                               cudaMemcpyDeviceToDevice,stream),"Layerwise resident shift");
        }
        moved+=move.count*packed;
    }
    for (size_t first=0;first<cold.size();) {
        const auto count=std::min<size_t>(per_slice,cold.size()-first);
        auto* stage=m.in_;
        for (size_t p=0;p<regions.size();++p) {
            const auto& plane=regions[p].plane;
            for (size_t i=0;i<count;++i)
                std::memcpy(stage+i*plane.bytes,source(cold[first+i])+plane.offset,plane.bytes);
            for (size_t i=0;i<count;) {
                size_t end=i+1;
                while (end<count && cold[first+end]==cold[first+i]+end-i) ++end;
                ck(cudaMemcpyAsync(device[p]+cold[first+i]*plane.bytes,stage+i*plane.bytes,(end-i)*plane.bytes,
                                   cudaMemcpyHostToDevice,stream),"Layerwise cold stripe");
                i=end;
            }
            stage+=count*plane.bytes;
        }
        ck(cudaStreamSynchronize(stream),"Layerwise stripe visibility");
        first+=count;
    }
    if (cold.empty()) ck(cudaStreamSynchronize(stream),"Layerwise resident visibility");
    if (query && query->work().completed_layers==1) m.check_fault("layer_query_copy");
    m.check_fault("layer_after_copy");
    if (m.options_.verify) {
        for (size_t p=0;p<regions.size();++p) {
            const auto& plane=regions[p].plane;
            for (size_t first=0;first<next.blocks.size();) {
                const size_t count=std::min<size_t>(m.in_bytes_/plane.bytes,next.blocks.size()-first);
                ck(cudaMemcpyAsync(m.in_,device[p]+first*plane.bytes,count*plane.bytes,
                                   cudaMemcpyDeviceToHost,stream),"Layerwise native readback");
                ck(cudaStreamSynchronize(stream),"Layerwise readback fence");
                for (size_t i=0;i<count;++i) {
                    const auto bytes=next.blocks[first+i].block.valid_tokens*plane.token_stride;
                    layer_check(!std::memcmp(m.in_+i*plane.bytes,source(first+i)+plane.offset,bytes),
                                "Layerwise device KV, scale or QSA bytes differ", kvmem::MemoryErrorCode::TransferFailed);
                }
                first+=count;
            }
        }
    }
    v.pages.clear();
    for (const auto& b : next.blocks) v.pages.push_back(b.block.id);
    ++v.version;
    kvmem::ExecutionView actual;
    actual.stamp=m.stamp_;
    actual.stamp.view_version=v.version;
    for (auto id : v.pages) {
        auto b=m.block(uint32_t(id));
        actual.blocks.push_back({b,actual.visible_tokens});
        actual.visible_tokens+=b.valid_tokens;
    }
    layer_check(actual.stamp==next.stamp && actual.visible_tokens==next.visible_tokens, "invalid native post-fence view");
    const auto ms=elapsed(started);
    const bool selecting=query!=nullptr;
    if (selecting) metrics.restore_ms+=ms;
    metrics.h2d+=cold.size()*packed;
    metrics.d2d+=moved;
    account_upload(cold.size()*packed);
    ++m.transfers_;
    if (selecting || m.options_.verify)
        std::fprintf(stderr,"KVMEM_LAYER_TRANSFER event=%s layer=%u visible=%llu pages=%zu digest=%llx kept=%llu "
                     "d2d_bytes=%llu cold=%zu h2d_bytes=%llu planes=%zu verified=%d ms=%.3f\n",
                     reason,v.model,(unsigned long long)actual.visible_tokens,v.pages.size(),
                     (unsigned long long)page_digest(v.pages),(unsigned long long)recipe.kept,
                     (unsigned long long)moved,cold.size(),(unsigned long long)(cold.size()*packed),regions.size(),
                     int(m.options_.verify),ms);
    if ((report && selecting) || m.options_.verify) log_map(reason,m.stamp_.frontier,v);
    return actual;
}

void PolyLayerwise::checkpoint(KvmemCheckpoint& cp) const {
    auto saved=std::make_shared<PolyLayerwiseCheckpoint>();
    saved->stamp=m.stamp_;
    saved->maps=maps;
    saved->pins.assign(pins.begin(),std::lower_bound(pins.begin(),pins.end(),m.versions_.size()));
    saved->prefill=prefill->snapshot();
    saved->output=output->snapshot();
    cp.layer_bytes=saved->bytes();
    saved->charge=std::make_shared<kvmem::HostKvReservation>(metadata->reserve(cp.layer_bytes));
    cp.layers=std::move(saved);
}

void PolyLayerwise::restore(const KvmemCheckpoint& cp) {
    const auto t=Timer::now();
    const auto& saved=*cp.layers;
    saved.validate(cp,models,m.block_tokens,m.capacity());
    reset();
    pins=saved.pins;
    auto pre=saved.prefill;
    auto out=saved.output;
    pre.session=out.session=m.stamp_.session;
    prefill->restore(std::move(pre),m.stamp_.frontier);
    output->restore(std::move(out),m.stamp_.frontier);
    request=std::max(request,saved.output.request);
    const uint64_t capacity=m.capacity();
    // Recurrent state was already loaded at this exact logical frontier.
    // No old GPU slot survives cancellation, reset, a fork or a rewind.
    for (size_t l=0;l<maps.size();++l)
        maps[l].version=std::max(maps[l].version,saved.maps[l].version);
    const auto source=catalog();
    auto next=maps;
    for (size_t l=0;l<next.size();++l) {
        const auto model=next[l].model;
        const auto plan=source.plan_layer({model,source.snapshot(model).stamp,saved.maps[l].pages,{},
                                          {capacity,0,capacity,m.host_entitlement()}});
        transfer(next[l],plan,"checkpoint");
    }
    publish(std::move(next),saved.maps.front().extent(m.stamp_.frontier,m.block_tokens));
    m.clear_incomplete_idx_pool();
    ck(cudaStreamSynchronize(cs(m.engine_.st_)),"Layerwise restored checkpoint");
    metrics.checkpoint_restore_ms+=elapsed(t);
    metrics.state_h2d+=cp.state_size();
    std::fprintf(stderr,"KVMEM_LAYER_CHECKPOINT frontier=%llu visible=%llu layers=%zu state_bytes=%zu state_verified=%d\n",
                 (unsigned long long)m.stamp_.frontier,(unsigned long long)m.visible_,models.size(),
                 cp.state_size(),int(m.options_.verify));
}

void KvmemMemory::plan_layerwise(kvmem::LayerwiseWindowPlan plan, int64_t first, int64_t last) {
    auto& s=*layers_;
    const auto eval=plan.query_evaluation();
    layer_check(!s.query && (!eval || stamp_.frontier<=eval->begin), "Layerwise reuse crossed the aligned Query");
    s.window=std::move(plan);
    ++s.request;
    if (first>=0 && last>first) {
        s.pins.clear();
        const uint64_t start=uint64_t(first)/block_tokens, end=pages(uint64_t(last));
        // A long document is streamed as prefill. A genuine selectable user
        // question has already been admitted with enough rolling headroom.
        if (end-start+options_.sink/block_tokens < options_.budget/block_tokens)
            for (auto page=start;page<end;++page) s.pins.push_back(page);
    }
    std::fprintf(stderr,"KVMEM_LAYER_REQUEST request=%llu reuse=%llu query_begin=%lld query_end=%lld "
                 "evaluation_begin=%lld prompt_end=%llu mode=%s pins=%zu probe=0 replay=0\n",
                 (unsigned long long)s.request,(unsigned long long)stamp_.frontier,
                 (long long)first,(long long)last,eval?(long long)eval->begin:-1LL,
                 (unsigned long long)s.window->envelope().prompt_end,
                 eval?"current_q":last>first?"prefill":"append",s.pins.size());
}

int KvmemMemory::layerwise_rows(int desired) {
    auto& s=*layers_;
    const auto& window=*s.window;
    const auto at=stamp_.frontier, end=window.envelope().prompt_end;
    const auto action=window.action({at,visible_});
    if (action==kvmem::LayerwiseWindowAction::Query)
        return int(window.admit({at,window.selection_budget(at)},end-at));
    const auto used=action==kvmem::LayerwiseWindowAction::Pressure ? uint64_t(options_.budget) : visible_;
    // The ordinary last row supplies logits; the atomic Query instead
    // includes that row. Include it in the policy's final-tile calculation.
    const auto rows=uint64_t(desired);
    auto n=window.admit({at,used},rows+(at+rows==end-1));
    if (!n && rows && at+rows<end && rows<block_tokens)
        n=std::min(rows,uint64_t(capacity())-used);
    layer_check(n>0 && rows, "Layerwise prefill made no progress");
    return int(std::min(rows,n));
}

void PolyLayerwise::before(uint32_t n) {
    layer_check(window && !query, "missing Layerwise request envelope or unfinished Query");
    const auto at=m.stamp_.frontier;
    const auto& o=m.options_;
    const auto action=window->action({at,m.visible_});
    if (action==kvmem::LayerwiseWindowAction::Query) {
        const auto eval=*window->query_evaluation();
        layer_check(at==eval.begin && at+n==eval.end && at%m.block_tokens==0 && !m.output_phase_,
                    "Layerwise Query must be a complete aligned projection");
        m.archive_resident();
        selected_tokens=window->selection_budget(at);
        layer_check(selected_tokens==o.budget && at>=selected_tokens && n<=o.reserve-m.block_tokens,
                    "Layerwise Query has no admitted history or append headroom");
        std::vector<kvmem::LayerwiseRequestLayer> specs;
        for (size_t l=0;l<models.size();++l)
            specs.push_back({models[l],{uint32_t(l),m.heads_,m.kv_heads_,m.dim_,m.attention_scale},
                             {selected_tokens,o.reserve,uint64_t(m.capacity()),m.host_entitlement()},{}});
        const kvmem::LayerwiseQueryIdentity identity{m.stamp_,request,eval,*window->envelope().query};
        pending=maps;
        query=std::make_unique<kvmem::LayerwiseQueryRequest>(identity,catalog(),*m.selector_,*m.statistics_,
                std::move(specs),selected_tokens,[this] {return m.stamp_;});
    } else {
        const auto eval=window->query_evaluation();
        layer_check(!eval || at>=eval->end || at+n<=eval->begin, "unaligned append across Layerwise Query");
        if (action==kvmem::LayerwiseWindowAction::Pressure || m.visible_+n>uint64_t(m.capacity()))
            pressure();
    }
    layer_check(extent()+n<=uint64_t(m.capacity()), "Layerwise append exceeds allocation");
}

void PolyLayerwise::pressure() {
    const auto t=Timer::now();
    m.archive_resident();
    const auto source=catalog();
    const auto& o=m.options_;
    const auto block=m.block_tokens;
    std::vector<uint64_t> fixed;
    for (auto id : pins) if (id<m.versions_.size()) fixed.push_back(id);
    if (m.stamp_.frontier%block && (fixed.empty() || fixed.back()!=m.stamp_.frontier/block))
        fixed.push_back(m.stamp_.frontier/block);
    const auto choices=m.output_phase_
        ? output->select(source,*prefill,fixed,o.budget,o.sink/block,o.recent/block)
        : prefill->select(source,fixed,o.budget,o.sink/block,o.recent/block);
    auto next=maps;
    for (size_t l=0;l<next.size();++l) {
        const auto& choice=choices.at(l);
        layer_check(choice.model_layer==next[l].model && choice.candidates==maps[l].pages,
                    "Pressure candidate lineage mismatch",kvmem::MemoryErrorCode::Stale);
        const auto plan=source.plan_layer({choice.model_layer,source.snapshot(choice.model_layer).stamp,
                                         choice.selected,choice.fixed,
                                         {o.budget,o.reserve,uint64_t(m.capacity()),m.host_entitlement()}});
        layer_check(plan.plan.restore.empty(), "Layerwise Pressure attempted a cold restore");
        transfer(next[l],plan,m.output_phase_?"output":"prefill");
    }
    publish(std::move(next),choices.front().selected_tokens);
    ++m.stamp_.view_version;
    ++metrics.pressure;
    const auto ms=elapsed(t);
    metrics.pressure_ms+=ms;
    std::fprintf(stderr,"KVMEM_LAYER_PRESSURE stage=%s frontier=%llu visible=%llu layers=%zu cold=0 fixed=%zu "
                 "samples=%llu output_samples=%llu ms=%.3f\n",m.output_phase_?"output":"prefill",
                 (unsigned long long)m.stamp_.frontier,(unsigned long long)m.visible_,models.size(),fixed.size(),
                 (unsigned long long)choices.front().samples,(unsigned long long)choices.front().output_samples,ms);
}

bool KvmemMemory::current_layer_query() const noexcept { return layers_ && layers_->query; }

void KvmemMemory::project_layer(uint32_t model, uint32_t ordinal, int64_t pos, int n, const float* normalized) {
    auto& s=*layers_;
    auto& q=*s.query;
    const auto& id=q.identity();
    layer_check(ordinal<s.models.size() && s.models[ordinal]==model &&
                pos==int64_t(id.evaluation.begin) && pos+n==int64_t(id.evaluation.end),
                "native Layerwise model/statistics ordinal or projection span mismatch");
    // Attribute the model's Q projection to compute, not the scorer's
    // first synchronization on its producer stream.
    ck(cudaStreamSynchronize(cs(engine_.st_)),"Layerwise projected Q");
    const auto t=Timer::now();
    q.begin_layer(id,model);
    const size_t row=query_width_*sizeof(float);
    const kvmem::NativeCurrentLayerQuery tile{normalized,size_t(n)*row,ordinal,uint32_t(n),heads_,kv_heads_,dim_,
        attention_scale,kvmem::NativeQueryScalar::Float32,row,dim_*sizeof(float),sizeof(float)};
    q.projected_native(id,uint64_t(pos),tile,[&](const kvmem::RawKvStore& keys,kvmem::NativeCurrentLayerQuery rows,
                                                const kvmem::QueryScoreFrame& frame) {
        auto scores=cuda_recall_->score_current_layer(keys,rows,frame,engine_.st_);
        const auto pages=std::count_if(frame.score_mask.begin(),frame.score_mask.end(),[](auto v){return v!=0;});
        s.metrics.query_h2d+=pages*uint64_t(key_width_)*2;
        s.metrics.query_d2h+=pages*sizeof(float);
        s.metrics.q_rows+=rows.rows;
        return scores;
    });
    const auto& plan=q.prepare_restore(id);
    const auto ms=elapsed(t);
    s.metrics.score_ms+=ms;
    ++s.metrics.scored;
    const auto view=s.transfer(s.pending.at(ordinal),plan,"query");
    q.restored(id,view);
    ++s.metrics.restored;
    std::fprintf(stderr,"KVMEM_LAYER_Q layer=%u ordinal=%u projection_begin=%lld rows=%d user_rows=%llu "
                 "history=%llu source=pre_rope_gpu picks=1 score_ms=%.3f\n",
                 model,ordinal,(long long)pos,n,(unsigned long long)(id.query.end-id.query.begin),
                 (unsigned long long)view.visible_tokens,ms);
}

void KvmemMemory::complete_layer(uint32_t model, int64_t pos, int n) {
    auto& s=*layers_;
    auto& q=*s.query;
    layer_check(s.models.at(q.work().completed_layers)==model, "native Layerwise attention out of order");
    ck(cudaStreamSynchronize(cs(engine_.st_)),"Layerwise attention and FFN completion");
    q.attended(q.identity(),uint64_t(pos),uint64_t(n));
    q.complete_layer(q.identity());
}

void PolyLayerwise::prepare(uint32_t n) {
    local_begin=extent();
    captured_mass=nullptr;
    captured_stride=0;
    // All layers share the column count, never the logical identities.
    m.capture_pages_.resize(m.pages(local_begin+n));
    if (m.output_phase_) {
        layer_check(n==1, "Layerwise requires ordinary single-token decode");
        const auto token=m.capture_tokens_.front();
        const bool open=token==m.think_open_, close=token==m.think_close_;
        const bool thinking=open || (!close && output->snapshot().parser.thinking);
        if (output->prepare_scope(request,m.stamp_.frontier,{{thinking,false,!open && !close}}))
            m.capture_samples_.push_back(0);
    } else {
        m.capture_samples_=prefill->rows(m.stamp_.frontier,n,local_begin);
    }
    for (size_t i=0;i<m.capture_samples_.size();++i) m.capture_map_[m.capture_samples_[i]]=int32_t(i);
}

void PolyLayerwise::accept_feedback(uint64_t first, uint32_t n) {
    const auto& rows=m.capture_samples_;
    layer_check(m.capture_begin_==int64_t(first) && captured_stride==m.pages(local_begin+n) &&
                (rows.empty() || captured_mass), "missing accepted layer feedback");
    kvmem::LayerwisePrefillAcceptance p{m.stamp_,n,n,local_begin,rows,{}};
    kvmem::LayerwiseOutputAcceptance o{m.stamp_,request,n,rows,{}};
    const auto& views=query?pending:maps;
    if (!rows.empty()) {
        const size_t size=rows.size()*captured_stride;
        for (size_t l=0;l<views.size();++l) {
            const auto& v=views[l];
            layer_check(v.pages.size()==captured_stride, "layer capture column mismatch");
            std::vector<uint64_t> history;
            history.reserve(captured_stride);
            for (auto id : v.pages) history.push_back(id*m.block_tokens);
            const auto* values=captured_mass+l*size;
            std::vector<double> masses(values,values+size);
            if (m.output_phase_) o.layers.push_back({v.model,std::move(history),std::move(masses)});
            else {
                std::vector<uint64_t> starts;
                starts.reserve(captured_stride);
                for (uint64_t i=0;i<captured_stride;++i) starts.push_back(i*m.block_tokens);
                p.layers.push_back({v.model,std::move(starts),std::move(history),std::move(masses)});
            }
        }
        metrics.feedback+=size*sizeof(float)*models.size();
        if (m.output_phase_) metrics.output_rows+=rows.size();
    }
    // Both public acceptors validate per-layer probability mass and publish
    // atomically. No decoded prediction or unconsumed verifier row is input.
    if (m.output_phase_) {
        output->accept(o);
        m.output_samples_.thinking=output->snapshot().parser.thinking;
    } else {
        if (!rows.empty()) layer_check(prefill->accept(p), "Layerwise prefill packet was not accepted");
        for (auto token : m.capture_tokens_) {
            if (token==m.think_open_) m.output_samples_.thinking=true;
            if (token==m.think_close_) m.output_samples_.thinking=false;
        }
    }
    metrics.d2h+=uint64_t(m.pages(first%m.block_tokens+n))*models.size()*m.key_width_*sizeof(float);
    captured_mass=nullptr;
}

void PolyLayerwise::commit(uint64_t first, uint32_t n) {
    auto& views=query?pending:maps;
    for (auto& v : views) {
        for (auto id=m.pages(first);id<m.versions_.size();++id) v.pages.push_back(id);
        ++v.version;
    }
    if (query) {
        m.check_fault("layer_accept");
        query->accepted(query->identity(),snapshots(pending));
    }
    accept_feedback(first,n);
    if (query) {
        const auto work=query->work();
        publish(std::move(pending),local_begin+n);
        std::fprintf(stderr,"KVMEM_LAYER_ACCEPT layers=%u projected=%llu attended=%llu scored=%llu "
                     "probe=0 replay=0 frontier=%llu visible=%llu\n",work.completed_layers,
                     (unsigned long long)work.projected_rows,(unsigned long long)work.attended_rows,
                     (unsigned long long)metrics.q_rows,(unsigned long long)m.stamp_.frontier,(unsigned long long)m.visible_);
        query.reset();
    } else {
        for (auto id=m.pages(first);id<m.versions_.size();++id) m.resident_.push_back(id);
        m.visible_+=n;
        for (const auto& v : maps)
            layer_check(v.pages.size()==m.pages(m.visible_) && v.pages.back()==m.versions_.size()-1,
                        "inconsistent native append frontier");
    }
}
void PolyLayerwise::finish_prompt() {
    layer_check(!query && window && window->envelope().prompt_end==m.stamp_.frontier,
                "incomplete Layerwise prompt");
    output->begin_scope(m.stamp_,request,{m.output_samples_.thinking,false});
}

double KvmemMemory::layer_recall_ms() const noexcept {
    return layers_ ? layers_->metrics.score_ms+layers_->metrics.restore_ms : 0;
}
void KvmemMemory::begin_layer_metrics() {
    if (!layers_) return;
    layers_->metrics={};
    layers_->metrics.archive_start=captured_bytes_;
    layers_->metrics.state_start=state_capture_bytes_;
}
void KvmemMemory::layer_metrics() const {
    if (!layers_) return;
    const auto& s=layers_->metrics;
    std::fprintf(stderr,"KVMEM_LAYER_METRICS request=%llu score_ms=%.3f restore_ms=%.3f pressure_ms=%.3f "
                 "checkpoint_restore_ms=%.3f pressure=%llu scored_layers=%llu restored_layers=%llu "
                 "kv_h2d=%llu kv_d2d=%llu archive_d2h=%llu state_d2h=%llu state_h2d=%llu "
                 "mean_h2d=%llu scores_d2h=%llu sums_d2h=%llu feedback_d2h=%llu output_samples=%llu "
                 "host_bytes=%llu metadata_bytes=%llu probe=0 replay=0\n",
                 (unsigned long long)layers_->request,s.score_ms,s.restore_ms,s.pressure_ms,s.checkpoint_restore_ms,
                 (unsigned long long)s.pressure,(unsigned long long)s.scored,(unsigned long long)s.restored,
                 (unsigned long long)s.h2d,(unsigned long long)s.d2d,(unsigned long long)(captured_bytes_-s.archive_start),
                 (unsigned long long)(state_capture_bytes_-s.state_start),(unsigned long long)s.state_h2d,
                 (unsigned long long)s.query_h2d,(unsigned long long)s.query_d2h,(unsigned long long)s.d2h,
                 (unsigned long long)s.feedback,(unsigned long long)s.output_rows,(unsigned long long)host_bytes(),
                 (unsigned long long)layers_->metadata->charged_bytes());
}

// Optional diagnostic. Read the actual second-stage QSA IDs for user rows
// before the next chunk overwrites them. Report their union in original token
// coordinates, so membership in the first TopK and in QSA can be audited apart.
void KvmemMemory::trace_sparse(uint32_t ordinal, int64_t pos, int n, const int32_t* ids,
                               const int32_t* counts, int cap) {
    if (layers_ ? (!layers_->report || !current_layer_query()) :
        (!std::getenv("KVMEM_POLY_LAYER_TRACE") || (query_capture_ && !passive_query_capture()) || output_phase_ ||
         active_query_begin_<0 || active_query_end_-active_query_begin_>2048)) return;
    const auto first=std::max(pos,active_query_begin_), end=std::min(pos+n,active_query_end_);
    if (first>=end) return;
    const auto& pages=layers_ ? layers_->pending.at(ordinal).pages : resident_;
    const auto model=planes_.at(ordinal).layer;
    const uint64_t visible=layers_ ? layers_->selected_tokens : visible_;
    const auto stride=size_t(cap);
    std::vector<int32_t> sizes(size_t(end-first)), indices(sizes.size()*stride);
    ck(cudaMemcpyAsync(sizes.data(),counts+(first-pos),sizes.size()*sizeof(int32_t),cudaMemcpyDeviceToHost,
                       cs(engine_.st_)),"Layerwise QSA counts");
    ck(cudaMemcpyAsync(indices.data(),ids+(first-pos)*stride,indices.size()*sizeof(int32_t),cudaMemcpyDeviceToHost,
                       cs(engine_.st_)),"Layerwise QSA indices");
    ck(cudaStreamSynchronize(cs(engine_.st_)),"Layerwise QSA audit");
    std::vector<bool> cells(visible,false);
    for (size_t r=0;r<sizes.size();++r) {
        layer_check(sizes[r]>0 && sizes[r]<=cap,"invalid QSA selection count");
        for (int i=0;i<sizes[r];++i) {
            const auto cell=indices[r*stride+i];
            layer_check(cell>=0 && uint64_t(cell)<visible+first+r-stamp_.frontier+1,
                        "noncausal QSA index");
            if (uint64_t(cell)<cells.size()) cells[cell]=true;
        }
    }
    std::string ranges;
    for (size_t i=0;i<cells.size();) {
        if (!cells[i]) { ++i; continue; }
        const uint64_t start=pages.at(i/block_tokens)*block_tokens + i%block_tokens;
        size_t j=i+1;
        while (j<cells.size() && cells[j] && pages[j/block_tokens]*block_tokens+j%block_tokens==start+j-i) ++j;
        if (!ranges.empty()) ranges+=',';
        ranges+=std::to_string(start)+"-"+std::to_string(start+j-i);
        i=j;
    }
    std::fprintf(stderr,"KVMEM_LAYER_QSA layer=%u first=%lld end=%lld intervals=%s\n",
                 model,(long long)first,(long long)end,ranges.c_str());
}
} // namespace strata::poly
