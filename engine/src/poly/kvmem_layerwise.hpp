// CPU-side geometry and transfer recipe shared by the native adapter and host tests.
// KVMem's common selectors own every ranking and admission decision.
#pragma once
#include "kvmem.hpp"
#include "kvmem/layerwise_pressure.hpp"
#include "kvmem/layerwise_request.hpp"
#include <algorithm>
#include <optional>

namespace strata::poly {
// An admission error occurs before touching an existing GPU owner.
struct LayerwiseAdmissionError : std::runtime_error { using std::runtime_error::runtime_error; };
inline void layer_check(bool ok, const char* what, kvmem::MemoryErrorCode code = kvmem::MemoryErrorCode::InvalidPlan) {
    if (!ok) throw kvmem::MemoryError(code, what);
}

// Native planar F16/Q8 storage shared by the Qwen adapters. The same builder
// is used by host-only tests, including the QSA pool's fractional row stride.
template<class Add>
void native_kv_planes(const KvmemPlane& p, uint32_t width, uint32_t block,
                      bool q8, bool mixed, Add add) {
    using Kind = kvmem::PayloadPlaneKind;
    if (q8) {
        add(p.layer,Kind::Key,p.key_codes,width,1);
        add(p.layer,Kind::KeyScale,p.key_scales,width/32*2,2);
        if (mixed) add(p.layer,Kind::Value,p.values,uint64_t(width)*2,2);
        else {
            add(p.layer,Kind::Value,p.value_codes,width,1);
            add(p.layer,Kind::ValueScale,p.value_scales,width/32*2,2);
        }
    } else {
        add(p.layer,Kind::Key,p.keys,uint64_t(width)*2,2);
        add(p.layer,Kind::Value,p.values,uint64_t(width)*2,2);
    }
    if (p.idx_pool) {
        layer_check(p.idx_block && block%p.idx_block==0 && uint64_t(p.idx_dim)*sizeof(float)%p.idx_block==0,
                    "KVMem QSA indexer pool must divide block tokens cleanly");
        add(p.layer,Kind::RawKey,p.idx_pool,uint64_t(p.idx_dim)*sizeof(float)/p.idx_block,alignof(float));
    }
}

// Without enough history to select, e.g. the first long user document, use
// ordinary streaming prefill. A tool/continuation has no fresh user range.
inline kvmem::LayerwiseWindowPlan layerwise_prompt(const KvmemOptions& o, uint64_t end,
        std::optional<kvmem::QueryRange> user, uint32_t max_rows) {
    kvmem::LayerwiseRequestEnvelope e;
    e.prompt_end = end;
    e.block_tokens = o.block_tokens;
    e.generation_tokens = o.reserve;
    e.rolling_active_window = true;
    if (user) {
        layer_check(!user->empty() && user->end <= end, "invalid Layerwise user range");
        const auto start = user->begin / o.block_tokens * o.block_tokens;
        if (start >= o.budget) {
            // Native eval() holds one complete projection (including template
            // trailer) and returns the last row's logits. Never split the Q.
            layer_check(end-start <= max_rows, "Layerwise aligned Query exceeds one native prompt batch",
                        kvmem::MemoryErrorCode::Unsupported);
            layer_check((user->end-1)/o.block_tokens-start/o.block_tokens+1 + o.sink/o.block_tokens
                            < o.budget/o.block_tokens,
                        "Layerwise Query leaves no page for rolling generation", kvmem::MemoryErrorCode::BudgetExceeded);
            e.query = user;
            e.replay = kvmem::QueryRange{user->begin, end}; // public evaluation extent, no probe or replay
        }
    }
    return kvmem::LayerwiseWindowPlan(e, uint64_t(o.budget)+o.reserve);
}

// The sorted vector is the physical slot -> logical ID map. Inverse lookups
// use lower_bound. The shared append boundary is checked at every publication.
struct PolyLayerMap {
    uint32_t model = 0;
    uint64_t version = 0;
    std::vector<uint64_t> pages;
    uint64_t extent(uint64_t frontier, uint32_t block) const {
        layer_check(block && std::is_sorted(pages.begin(), pages.end()) &&
                    std::adjacent_find(pages.begin(), pages.end()) == pages.end() &&
                    (pages.empty() || pages.back() < (frontier+block-1)/block),
                    "invalid native layer slot map");
        const auto tail = frontier % block;
        layer_check(!tail || (!pages.empty() && pages.back() == frontier/block),
                    "native layer lost its live tail");
        return pages.size()*uint64_t(block) - (tail ? block-tail : 0);
    }
};

struct PolyLayerMove { uint32_t from, to, count; };
struct PolyLayerCopy {
    std::vector<PolyLayerMove> moves;
    std::vector<uint32_t> cold_slots;
    uint64_t kept = 0;
};

// Match two chronological maps. Left shifts in ascending order and right
// shifts in descending order cannot clobber an unread source. Split a run
// into non-overlapping copies for cudaMemcpyAsync. Fill cold slots last.
inline PolyLayerCopy layer_copy(const PolyLayerMap& old, const kvmem::LayerWorkingSetPlan& plan) {
    const auto& p = plan.plan;
    layer_check(old.model == plan.model_layer && old.version == p.expected.view_version &&
                std::is_sorted(old.pages.begin(), old.pages.end()) &&
                std::adjacent_find(old.pages.begin(), old.pages.end()) == old.pages.end(),
                "obsolete native layer transfer", kvmem::MemoryErrorCode::Stale);
    PolyLayerCopy out;
    std::vector<PolyLayerMove> right;
    const auto block = plan.descriptor.layout.block_tokens;
    size_t src = 0;
    for (size_t dst = 0; dst < p.next.blocks.size(); ++dst) {
        const auto& b = p.next.blocks[dst];
        layer_check(b.compact_start == dst*block && (!dst || b.block.id > p.next.blocks[dst-1].block.id),
                    "noncompact native layer selection");
        while (src < old.pages.size() && old.pages[src] < b.block.id) ++src;
        if (src == old.pages.size() || old.pages[src] != b.block.id) {
            const auto i = out.cold_slots.size();
            layer_check(i < p.restore.size() && p.restore[i] == b.block,
                        "missing current archive source", kvmem::MemoryErrorCode::Stale);
            out.cold_slots.push_back(uint32_t(dst));
        } else if (src == dst) {
            ++out.kept;
        } else {
            auto& moves = src > dst ? out.moves : right;
            const auto distance = src > dst ? src-dst : dst-src;
            if (!moves.empty() && moves.back().from+moves.back().count == src &&
                moves.back().to+moves.back().count == dst && moves.back().count < distance)
                ++moves.back().count;
            else moves.push_back({uint32_t(src),uint32_t(dst),1});
        }
    }
    layer_check(out.cold_slots.size() == p.restore.size() && p.spill.empty(),
                "unsealed or extraneous layer transfer");
    out.moves.insert(out.moves.end(), right.rbegin(), right.rend());
    return out;
}

// Immutable sidecar of an ordinary history mark. A fork shares the sidecar
// with the sealed record manifest; session rebinding happens on restore only.
struct PolyLayerwiseCheckpoint {
    kvmem::MemoryStamp stamp;
    std::vector<PolyLayerMap> maps;
    // Only already accepted question pages. A tool continuation inherits
    // these constraints, never Q or a new cold selection.
    std::vector<uint64_t> pins;
    kvmem::LayerwisePrefillSnapshot prefill;
    kvmem::LayerwiseOutputSnapshot output;
    std::shared_ptr<kvmem::HostKvReservation> charge;
    uint64_t bytes() const {
        uint64_t n = sizeof(*this) + maps.capacity()*sizeof(PolyLayerMap) + pins.capacity()*sizeof(uint64_t) +
            prefill.layers.capacity()*sizeof(kvmem::LayerwisePrefillState) +
            output.layers.capacity()*sizeof(kvmem::LayerwiseOutputState);
        for (const auto& v : maps) n += v.pages.capacity()*sizeof(uint64_t);
        for (const auto& v : prefill.layers) n += v.values.capacity()*sizeof(kvmem::LayerwisePrefillValue);
        for (const auto& v : output.layers) n += (v.scores.capacity()+v.pending.capacity())*sizeof(std::pair<uint64_t,double>);
        return n;
    }
    void validate(const KvmemCheckpoint& cp, const std::vector<uint32_t>& models,
                  uint32_t block, uint64_t capacity) const {
        auto owner = cp.identity.stamp;
        if (cp.shared_state) {
            layer_check(cp.shared_state->layers.get() == this && cp.shared_state->kv == cp.kv &&
                        cp.shared_state->kv_versions == cp.kv_versions, "foreign Layerwise fork manifest",
                        kvmem::MemoryErrorCode::Stale);
            owner.session = cp.shared_state->identity.stamp.session;
        }
        layer_check(stamp == owner && stamp.valid && maps.size() == models.size() && !maps.empty() &&
                    cp.resident == maps.front().pages && prefill.session == stamp.session &&
                    output.session == stamp.session && prefill.layers.size() == maps.size() &&
                    output.layers.size() == maps.size() && output.accepted_end <= stamp.frontier,
                    "stale Layerwise checkpoint", kvmem::MemoryErrorCode::Stale);
        const auto extent = maps.front().extent(stamp.frontier, block);
        layer_check(extent <= capacity, "Layerwise checkpoint exceeds native allocation");
        layer_check(std::is_sorted(pins.begin(),pins.end()) &&
                    std::adjacent_find(pins.begin(),pins.end())==pins.end(), "invalid Layerwise checkpoint pins");
        for (size_t l=0; l<maps.size(); ++l)
            layer_check(maps[l].model == models[l] && maps[l].extent(stamp.frontier,block) == extent &&
                        std::includes(maps[l].pages.begin(),maps[l].pages.end(),pins.begin(),pins.end()) &&
                        prefill.layers[l].model_layer == models[l] && prefill.layers[l].end <= stamp.frontier &&
                        output.layers[l].model_layer == models[l], "incompatible Layerwise checkpoint geometry");
    }
};

// State is local to one GPU owner. A pending Query holds the unchanged
// canonical stamp/index and private maps until the entire model has finished.
struct PolyLayerwise {
    explicit PolyLayerwise(KvmemMemory&);
    KvmemMemory& m;
    std::vector<uint32_t> models;
    std::vector<PolyLayerMap> maps, pending;
    std::unique_ptr<kvmem::LayerwisePrefillPressure> prefill;
    std::unique_ptr<kvmem::LayerwiseOutputPressure> output;
    std::optional<kvmem::LayerwiseWindowPlan> window;
    std::unique_ptr<kvmem::LayerwiseQueryRequest> query;
    std::shared_ptr<kvmem::HostKvStorage> metadata;
    std::shared_ptr<kvmem::HostKvReservation> live_charge;
    uint64_t max_capacity = 0;
    static uint64_t capacity_limit(const KvmemMemory& owner);
    uint64_t request = 0, local_begin = 0, selected_tokens = 0;
    const float* captured_mass = nullptr;
    uint32_t captured_stride = 0;
    std::vector<uint64_t> pins;
    bool report = false;
    struct Metrics {
        uint64_t archive_start = 0, state_start = 0, state_h2d = 0;
        uint64_t h2d = 0, d2h = 0, d2d = 0, query_h2d = 0, query_d2h = 0;
        uint64_t pressure = 0, scored = 0, restored = 0, q_rows = 0, feedback = 0, output_rows = 0;
        double score_ms = 0, restore_ms = 0, pressure_ms = 0, checkpoint_restore_ms = 0;
    } metrics;
    void reset();
    void abort() noexcept;
    void start();
    void before(uint32_t n);
    void prepare(uint32_t n);
    void commit(uint64_t first, uint32_t n);
    void finish_prompt();
    void pressure();
    void checkpoint(KvmemCheckpoint&) const;
    void restore(const KvmemCheckpoint&);
    void account_upload(uint64_t);
    void check_dirty() const;
    void accept_feedback(uint64_t first, uint32_t n);
    uint64_t extent() const { return query ? selected_tokens : m.visible_; }
    std::vector<kvmem::LayerMemorySnapshot> snapshots(const std::vector<PolyLayerMap>&) const;
    kvmem::LayerwiseMemoryCatalog catalog() const;
    kvmem::ExecutionView transfer(PolyLayerMap&, const kvmem::LayerWorkingSetPlan&, const char* reason);
    void publish(std::vector<PolyLayerMap>, uint64_t extent);
};
} // namespace strata::poly
