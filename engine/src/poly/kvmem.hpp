// Optional native F16 memory adapter. The portable core owns policy and Host
// records; Engine retains its device allocations, stream and recurrent state.
#pragma once

#include "kvmem/host_kv_storage.hpp"
#include "kvmem/keep_bands.hpp"
#include "kvmem/kv_snapshot.hpp"
#include "kvmem/kvmem_store.hpp"
#include "kvmem/memory_contract.hpp"
#include "kvmem/raw_kv_store.hpp"
#include "kvmem/mean_key_retrieval.hpp"
#include "kvmem/spill_io.hpp"
#include "kvmem/query_policy.hpp"
#include "kvmem/tool_refresh_policy.hpp"
#include "kvmem/retrieval_options.hpp"
#include "kvmem/graph_recall.hpp"
#include "kvmem/native_kv_payload.hpp"
#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/layerwise_options.hpp"
#include "kvmem/layerwise_window.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {
class Engine;
struct KvmemRowMove;
struct PolyLayerwise;
struct PolyLayerwiseCheckpoint;

struct KvmemCapturePool;

struct KvmemOptions {
    uint32_t block_tokens = 32; // startup-fixed token management granularity
    uint32_t budget = 0, reserve = 1024;
    uint32_t sink = 0, recent = 0; // 0 = unified auto
    kvmem::KvMemKeepSource sink_source = kvmem::KvMemKeepSource::Auto;
    kvmem::KvMemKeepSource recent_source = kvmem::KvMemKeepSource::Auto;
    uint32_t sessions = 1; // total retained histories, including the GPU owner
    uint32_t cache_min_tokens = 0; // complete restorable history; zero disables filtering
    uint64_t host_mib = 4096;
    uint64_t disk_mib = 0;
    std::string disk_path;
    bool verify = false, lrfu = false, history_reuse = false, mtp = false, sample_thinking = true;
    double lrfu_lambda = 0.5, lrfu_top_fraction = 0.9;
    kvmem::GqaScoreAggregation aggregation = kvmem::GqaScoreAggregation::Mean;
    kvmem::QueryScorer scorer = kvmem::QueryScorer::PageSoftmax;
    double graph_alpha = .2;
    uint32_t query_max_tokens = kvmem::default_query_tokens;
    uint32_t replay_max_tokens = kvmem::default_query_replay_tokens;
    int64_t query_begin = -1, query_end = -1;
    kvmem::RecallStrategy strategy = kvmem::RecallStrategy::Legacy;
    kvmem::LayerwiseOptions layer_limits;
    bool layerwise() const { return strategy == kvmem::RecallStrategy::Layerwise; }
    void normalize(int & batch);
    void validate(int context, int batch, int window, bool draft) const;
};

struct KvmemPlane {
    uint32_t layer;
    uint16_t* keys;
    uint16_t* values;
    int8_t* key_codes = nullptr;
    uint16_t* key_scales = nullptr;
    int8_t* value_codes = nullptr;
    uint16_t* value_scales = nullptr;
    float* idx_pool = nullptr;
    uint32_t idx_block = 0;
    uint32_t idx_dim = 0;
};

struct StoredQueryTensor {
    uint32_t layers = 0;
    uint32_t rows = 0;
    uint32_t width = 0;
    std::vector<float> data;
};

struct UserAnchorCandidate {
    std::shared_ptr<const StoredQueryTensor> query;
    kvmem::UserAnchorCandidateMeta meta;
};

struct UserAnchorState {
    std::shared_ptr<const StoredQueryTensor> primary;
    kvmem::UserAnchorPrimaryMeta primary_meta;
    std::vector<UserAnchorCandidate> candidates;
    uint64_t next_seq = 1;

    uint32_t primary_rows() const noexcept { return primary ? primary->rows : 0u; }
    bool has_primary() const noexcept { return primary_rows() > 0u; }
    void clear() noexcept {
        primary.reset();
        primary_meta = {};
        candidates.clear();
        next_seq = 1;
    }
};

struct KvmemCheckpoint {
    KvmemCheckpoint() = default;
    KvmemCheckpoint(const KvmemCheckpoint&) = delete;
    KvmemCheckpoint& operator=(const KvmemCheckpoint&) = delete;
    KvmemCheckpoint(KvmemCheckpoint&&) = default;
    KvmemCheckpoint& operator=(KvmemCheckpoint&&) = default;
    kvmem::CheckpointIdentity identity;
    std::shared_ptr<kvmem::HostKvReservation> metadata_reservation;
    std::shared_ptr<const kvmem::KvSnapshot> kv;
    std::shared_ptr<const std::vector<uint64_t>> kv_versions;
    // RAM-only captures own a reserved vector. Tiered captures write directly
    // into a private record and seal it after the engine stream has drained.
    std::shared_ptr<kvmem::HostKvReservation> state_reservation;
    std::vector<uint8_t> state;
    kvmem::HostKvRecord state_record;
    std::shared_ptr<const KvmemCheckpoint> shared_state;
    const KvmemCheckpoint& state_root() const { return shared_state ? *shared_state : *this; }
    size_t state_size() const {
        const auto& root = state_root();
        return root.state_record ? root.state_record.size() : root.state.size();
    }
    std::vector<float> mean_tail;
    kvmem::LrfuState retrieval;
    uint64_t transfers = 0;
    std::vector<uint64_t> resident;
    std::shared_ptr<const PolyLayerwiseCheckpoint> layers;
    uint64_t layer_bytes = 0;
    kvmem::GraphSnapshot graph;
    kvmem::AttentionFeedbackSnapshot feedback;
    kvmem::OutputSampleState output_samples;
    std::shared_ptr<const StoredQueryTensor> saved_user_query;
    UserAnchorState user_anchor_state;
    std::vector<std::shared_ptr<const std::vector<float>>> output_q_ring;
    uint32_t output_q_layers = 0;
    uint64_t last_recall_frontier = 0;
    uint32_t skipped_tool_turns = 0;
};

// An idle history owns opaque RAM records and its retrieval index, never GPU
// allocations. Moving this catalog retains the same global Host account.
struct KvmemParked {
    kvmem::CheckpointIdentity identity;
    std::unique_ptr<kvmem::RawKvStore> statistics;
    std::unique_ptr<kvmem::KvMemStore> selector;
    std::vector<kvmem::HostKvRecord> archive;
    std::vector<std::shared_ptr<kvmem::SealedKvBlock>> origins;
    std::vector<uint64_t> versions, host_versions;
    kvmem::GraphSnapshot graph;
    kvmem::AttentionFeedbackSnapshot feedback;
    kvmem::OutputSampleState output_samples;
    std::shared_ptr<const StoredQueryTensor> saved_user_query;
    UserAnchorState user_anchor_state;
    std::vector<std::shared_ptr<const std::vector<float>>> output_q_ring;
    uint32_t output_q_layers = 0;
    uint64_t last_recall_frontier = 0;
    uint32_t skipped_tool_turns = 0;
    uint64_t payload_bytes() const {
        uint64_t bytes = 0;
        for (const auto& record : archive) bytes += record.size();
        return bytes;
    }
};

class KvmemMemory final : public kvmem::MemoryBackend,
                          public std::enable_shared_from_this<KvmemMemory> {
public:
    const uint32_t block_tokens;
    const float attention_scale;
    KvmemMemory(Engine&, std::vector<KvmemPlane>, uint32_t heads, uint32_t kv_heads, uint32_t head_dim,
                float attention_scale = 0, size_t q8_pitch = 0);
    ~KvmemMemory() override;
    void rebind(std::vector<KvmemPlane>);
    kvmem::MemoryDescriptor descriptor() const override;
    kvmem::MemorySnapshot snapshot() const override;
    kvmem::MemoryStamp stamp() const noexcept override;
    std::unique_ptr<kvmem::MemoryTransfer> prepare(const kvmem::WorkingSetPlan&) override;
    void invalidate() noexcept override;
    // Native row writes and VMM releases bypass the managed view planner.
    void discard_parked_view() noexcept { parked_view_.reset(); }

    void reset();
    void before(int n);
    void stage_prefill(uint64_t end);
    void publish_archive();
    void admit(uint64_t tokens) const;
    uint64_t checkpoint_charge() const;
    uint64_t checkpoint_ram_required() const {
        return checkpoint_charge()+(disk_limit()?(uint64_t(pages(capacity()))+1)*descriptor_.layout.record_bytes:0);
    }
    uint64_t request_payload(uint64_t tokens) const;
    void commit(int n, const float* keys, size_t key_layer_stride, const float* query, const float* query_rows = nullptr, size_t query_stride = 0,
                uint32_t device_window = 0, bool index_tail_cleared = false);
    bool try_commit_window(int n, const float* device_keys, uint32_t window);
    void drain_capture() {
        if (publication_) publication_->drain();
        publish_archive();
    }
    int64_t compact_position(int64_t logical) const;
    int64_t visible_tokens() const noexcept { return visible_; }
    int capacity() const;
    int append_room() const;
    bool complete_prefix() const noexcept { return resident_.size() == versions_.size(); }
    bool layerwise() const noexcept { return bool(layers_); }
    bool current_layer_query() const noexcept;
    void plan_layerwise(kvmem::LayerwiseWindowPlan, int64_t first, int64_t last);
    int layerwise_rows(int desired);
    void project_layer(uint32_t model, uint32_t ordinal, int64_t pos, int n, const float* normalized);
    void complete_layer(uint32_t model, int64_t pos, int n);
    void trace_sparse(uint32_t ordinal, int64_t pos, int n, const int32_t* ids, const int32_t* counts, int cap);
    double layer_recall_ms() const noexcept;
    void begin_layer_metrics();
    void layer_metrics() const;
    int query_first(int64_t first, int n) const;
    int query_last(int64_t first, int n) const;
    using PassiveCaptureKind = kvmem::PassiveCaptureRole;
    struct ToolRefreshReport {
        bool refreshed = false;
        const char* reason = "disabled";
        uint32_t tool_rows = 0, user_rows = 0, asst_rows = 0;
        uint32_t swapped_in = 0, swapped_out = 0;
        double eff_tool = 0.0, eff_user = 0.0, eff_asst = 0.0;
        double ms = 0.0;
    };
    const kvmem::ToolRefreshConfig& tool_refresh_config() const noexcept { return tool_refresh_; }
    bool capture_query() const noexcept { return query_capture_; }
    bool passive_query_capture() const noexcept { return passive_capture_kind_ != PassiveCaptureKind::None; }
    bool capture_output_q() const noexcept {
        return tool_refresh_.captures_output_q() && output_phase_ && !replaying_ && !query_capture_;
    }
    void begin_query(int64_t first, int64_t last);
    void begin_passive_query_capture(int64_t first, int64_t last, PassiveCaptureKind kind);
    void record_output_q(int accepted, const float* data, int window_stride, int active_layers);
    kvmem::ToolRefreshTriggerDecision plan_tool_refresh(uint64_t projected_frontier,
                                                        uint64_t new_input_tokens,
                                                        bool will_be_complete_prefix) const noexcept;
    void note_tool_turn_skipped() noexcept { ++skipped_tool_turns_; }
    uint64_t last_recall_frontier() const noexcept { return last_recall_frontier_; }
    uint32_t skipped_tool_turns() const noexcept { return skipped_tool_turns_; }
    void set_user_anchor_allowed(bool allow) noexcept { allow_user_anchor_ = allow; }
    uint32_t saved_user_query_rows() const noexcept { return user_anchor_state_.primary_rows(); }
    size_t user_anchor_candidate_count() const noexcept { return user_anchor_state_.candidates.size(); }
    bool has_saved_user_query() const noexcept { return user_anchor_state_.has_primary(); }
    ToolRefreshReport refresh_for_tool_turn(uint64_t new_input_tokens);
    void log_resident_intervals() const;
    void set_active_query(int64_t first, int64_t last);
    void clear_active_query() noexcept { active_query_begin_ = active_query_end_ = -1; }
    KvmemCheckpoint checkpoint();
    void start_request(bool preserve_output = false);
    void restore_prefix(const KvmemCheckpoint&);
    void recover_checkpoint(const KvmemCheckpoint&);
    KvmemParked park(const KvmemCheckpoint&);
    void enter(KvmemParked&&, const KvmemCheckpoint&);
    KvmemParked fork(const KvmemParked&);
    uint64_t archive_pending_bytes() const;
    uint64_t active_host_bytes() const;
    uint64_t host_limit() const { return storage_->capacity_bytes(); }
    std::shared_ptr<kvmem::HostKvReservation> reserve_metadata(uint64_t bytes) {
        return std::make_shared<kvmem::HostKvReservation>(storage_->reserve(bytes));
    }
    uint64_t payload_limit() const {
        if (!disk_limit()) return host_limit();
        const auto record=descriptor_.layout.record_bytes;
        return (host_limit()/record+disk_limit()/record)*record; // do not promise unusable per-tier fragments
    }
    uint64_t payload_bytes() const { return host_bytes()+storage_->disk_bytes(); }
    uint64_t disk_bytes() const { return storage_->disk_bytes(); }
    uint64_t disk_limit() const { return storage_->disk_capacity_bytes(); }
    kvmem::SpillIoStats io_stats() const { return storage_->io_stats(); }
    void storage_metrics() const;
    bool freeze_and_rewind(const KvmemCheckpoint&, uint64_t prompt_end = 0);
    void freeze_full_query();
    void finish_query();
    void archive_resident();
    void trace(const char* event) const;
    const std::vector<uint64_t>& selected() const noexcept { return resident_; }
    uint64_t host_bytes() const { return storage_->charged_bytes(); }
    uint64_t transfers() const noexcept { return transfers_; }
    uint64_t restored_bytes() const noexcept { return restored_bytes_; }
    int query_tokens() const noexcept { return query_tokens_; }
    int query_rows() const noexcept { return int(std::max<int64_t>(0,query_end_-query_begin_)); }
    int query_offset(int64_t first) const noexcept { return int(first-query_begin_); }
    bool replaying() const noexcept { return replaying_; }
    void prepare_capture(const int32_t* tokens,int n);
    void accept_capture(int accepted,const float* mass,uint32_t stride);
    const std::vector<int32_t>& capture_map() const noexcept { return capture_map_; }
    const std::vector<KvmemPlane>& capture_planes() const noexcept { return planes_; }
    const std::vector<uint32_t>& capture_samples() const noexcept { return capture_samples_; }
    const std::vector<uint64_t>& capture_pages() const noexcept { return capture_pages_; }
    int64_t capture_begin() const noexcept { return capture_begin_; }

private:
    friend class KvmemTransfer;
    friend class KvmemSessions;
    // A non-owning hint about bytes left in a fixed VMM mapping. The
    // immutable catalog and checkpoint remain authoritative.
    std::weak_ptr<const kvmem::KvSnapshot> parked_view_;
    int parked_slot_ = -1;
    const std::vector<uint64_t>* restoring_same_view_ = nullptr;
    bool matches_parked_rows(const kvmem::ExecutionView&) const;
    friend struct PolyLayerwise;
    friend struct KvmemTestAccess;
    kvmem::BlockDescriptor block(uint32_t id) const;
    std::vector<double> score_query_tensor(const StoredQueryTensor& qt, const kvmem::QueryScoreFrame& frame) const;
    void save_user_query_from_current();
    void save_fallback_user_anchor_single();
    void save_fallback_user_anchor_head();
    void save_fallback_user_anchor_tail();
    void save_tool_tail_from_current();
    std::vector<uint64_t> select(bool retrieval) const;
    std::vector<uint64_t> mandatory() const;
    void exchange(const std::vector<uint64_t>&);
    void download_plane(size_t p, size_t first, size_t rows, uint8_t* dst, void* stream) const;
    void save_view(uint8_t* dst);
    void clear_incomplete_idx_pool();
    void restore_view(const uint8_t* src, uint64_t first, uint64_t rows);
    void compact_view(const std::vector<KvmemRowMove>& moves);
    void copy_to_record(uint32_t id, kvmem::HostKvRecord&, const uint8_t* src, uint64_t rows, uint64_t first = 0);
    void check_fault(const char* stage);
    void rewind_state(const KvmemCheckpoint&, bool archive_current = true);
    void truncate_catalog(const KvmemCheckpoint&);
    uint64_t host_entitlement() const;

    uint32_t pages(uint64_t tokens) const { return uint32_t(tokens / block_tokens + (tokens % block_tokens != 0)); }
    Engine& engine_;
    KvmemOptions options_;
    std::vector<KvmemPlane> planes_;
    std::vector<uint8_t*> payload_;
    // Optional device-only pitch for native Q8. The archive descriptor
    // remains per layer, with dense token rows in each logical plane.
    struct Q8Row { size_t pitch, preceding, column; };
    std::vector<Q8Row> q8_rows_;
    uint32_t heads_, kv_heads_, dim_, key_width_, query_width_;
    kvmem::MemoryDescriptor descriptor_;
    kvmem::MemoryStamp stamp_;
    kvmem::MemoryStamp query_base_stamp_;
    std::shared_ptr<kvmem::HostKvStorage> storage_;
    std::unique_ptr<kvmem::StorageIoQueue> io_queue_;
    std::unique_ptr<kvmem::RawKvStore> statistics_;
    std::unique_ptr<kvmem::KvMemStore> selector_;
    std::vector<kvmem::HostKvRecord> archive_;
    std::vector<std::shared_ptr<kvmem::SealedKvBlock>> origins_;
    std::vector<uint64_t> versions_, host_versions_, resident_;
    std::unique_ptr<PolyLayerwise> layers_;
    uint64_t visible_ = 0, transfers_ = 0, restored_bytes_ = 0;
    uint64_t captured_bytes_ = 0, checkpoint_view_bytes_ = 0, state_capture_bytes_ = 0;
    uint8_t *out_ = nullptr, *in_ = nullptr;
    struct PinnedDelete { void operator()(uint8_t*) const noexcept; };
    struct DeviceDelete { void operator()(void*) const noexcept; };
    std::unique_ptr<uint8_t,PinnedDelete> out_owner_,in_owner_;
    size_t out_bytes_=0,in_bytes_=0;
    std::unique_ptr<void,DeviceDelete> compact_planes_dev_, compact_strides_dev_, compact_moves_dev_;
    size_t compact_planes_cap_ = 0, compact_moves_cap_ = 0, compact_plane_count_ = 0;
    bool compact_planes_dirty_ = true;
    bool tiered_state() const {
        return disk_limit() && (descriptor_.identity.state_schema == "qwen35-gdn-f32-v1" ||
                                descriptor_.identity.state_schema == "qwen4-gdn-ple-f32-v1");
    }
    size_t restore_slice_bytes_=8u << 20;
    void ensure_staging(uint64_t out_rows,uint64_t in_rows);
    int64_t query_begin_ = -1, query_end_ = -1;
    int64_t active_query_begin_ = -1, active_query_end_ = -1;
    bool query_capture_ = false, query_frozen_ = false, transaction_ = false;
    int query_tokens_ = 0;
    std::vector<float> query_sum_;
    std::vector<float> query_rows_;
    kvmem::QueryScoreFrame query_frame_;
    kvmem::GraphSnapshot graph_;
    std::shared_ptr<KvmemCapturePool> capture_pool_;
    std::unique_ptr<kvmem::MemorySession::Capture> publication_;
    uint64_t captures_ = 0, window_downloads_ = 0, archive_slices_ = 0;
    std::unique_ptr<kvmem::NativeKvArchive::Writer> download_;
    uint32_t capture_alignment_ = 1;
    uint64_t staged_pages_ = 0, staged_batches_ = 0, early_batches_ = 0, decode_batches_ = 0;
    uint64_t archive_waits_ = 0, archive_restores_ = 0, archive_skips_ = 0;
    void capture_prefix(uint64_t first, uint64_t end, bool provisional, bool flush);
    void commit_statistics(int, const float*, size_t stride, uint32_t device_window);
    kvmem::AttentionFeedback feedback_;
    kvmem::OutputSampleState output_samples_;
    std::shared_ptr<kvmem::PageSoftmaxCuda> cuda_recall_;
    bool replaying_ = false;
    bool restoring_view_ = false;
    bool output_phase_ = false;
    int32_t think_open_=-1,think_close_=-1;
    int64_t capture_begin_=0;
    std::vector<int32_t> capture_tokens_,capture_map_;
    std::vector<uint32_t> capture_samples_;
    std::vector<uint64_t> capture_pages_;
    std::vector<kvmem::AcceptedAttentionRow> accepted_attention_;
    kvmem::ToolRefreshConfig tool_refresh_;
    PassiveCaptureKind passive_capture_kind_ = PassiveCaptureKind::None;
    UserAnchorState user_anchor_state_;
    std::shared_ptr<const StoredQueryTensor> fallback_user_anchor_head_;
    int64_t fallback_anchor_head_begin_ = -1, fallback_anchor_head_end_ = -1;
    bool fallback_head_for_primary_ = true;
    std::shared_ptr<const StoredQueryTensor> tool_tail_query_;
    std::vector<std::shared_ptr<const std::vector<float>>> output_q_ring_;
    uint32_t output_q_layers_ = 0;
    uint64_t last_recall_frontier_ = 0;
    uint32_t skipped_tool_turns_ = 0;
    bool allow_user_anchor_ = true;
    std::string fault_;
    bool fault_used_ = false;
};
} // namespace strata::poly
