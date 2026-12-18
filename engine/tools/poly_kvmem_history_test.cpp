#include "../src/poly/kvmem_history.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace strata::poly;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::shared_ptr<KvmemCheckpoint> mark(kvmem::MemoryStamp stamp, uint64_t frontier) {
    auto cp = std::make_shared<KvmemCheckpoint>();
    cp->identity.stamp = stamp;
    cp->identity.stamp.frontier = frontier;
    return cp;
}
int main() {
    try {
        KvmemHistory history;
        kvmem::MemoryStamp stamp{true, {77, 1}, 1, 0, 0, 1};
        history.bind(stamp);
        std::vector<int32_t> ids(512);
        std::iota(ids.begin(), ids.end(), 100);
        history.append(ids.data(), 256);
        history.remember(mark(stamp, 256));
        history.append(ids.data()+256, 255);
        history.remember(mark(stamp, 511));
        history.append(ids.data()+511, 1);
        stamp.frontier = 512;
        auto next = ids;
        next.push_back(999);
        auto live = history.choose(next, 512, stamp);
        check(live.at == 512 && !live.checkpoint, "evaluated live prefix was not reused");
        check(history.extends_live_prefix(next, stamp, 350), "thinking wrap lost the complete live prefix");
        check(!history.extends_live_prefix(ids, stamp, 350), "identical prompt bypassed Query recapture");
        auto edited_answer = next;
        edited_answer[400] = 42;
        // The old follow-up predicate matched the 350-token original prompt,
        // then choose() restored frontier 256, before Query [300,350).
        check(history.observed_prefix(edited_answer) >= 350 &&
              history.choose(edited_answer, int64_t(edited_answer.size()), stamp).at == 256,
              "edited-answer regression fixture no longer restores the pre-Query checkpoint");
        check(!history.extends_live_prefix(edited_answer, stamp, 350),
              "edited answer skipped Query after restoring a pre-Query checkpoint");
        auto shortened = ids; shortened.resize(450);
        check(!history.extends_live_prefix(shortened, stamp, 350), "shortened answer reused the live suffix");
        check(!history.extends_live_prefix(next, stamp, 513), "incomplete prompt was eligible for continuation");
        check(!history.extends_live_prefix(next, stamp, 0), "request without a completed Query was eligible");
        auto stale_frontier = stamp; --stale_frontier.frontier;
        check(!history.extends_live_prefix(next, stale_frontier, 350), "stale native frontier was reused");
        check(history.choose(ids, 512, stamp).at == 511, "last token's logits must be recomputed");
        check(history.choose(ids, 300, stamp).at == 256, "query capture was skipped by reuse");
        check(history.choose(ids, 0, stamp).at == 0, "whole-input query must be recaptured");
        auto fork = ids;
        fork[100] = 999;
        check(history.choose(fork, 300, stamp).at == 0, "changed document used a stale mark");
        fork = ids;
        fork[400] = 999;
        check(history.choose(fork, 450, stamp).at == 256, "fork did not choose a safe earlier mark");
        auto invalid = stamp;
        invalid.valid = false;
        check(!history.extends_live_prefix(next, invalid, 350), "invalid continuation state was reused");
        check(history.choose(next, 512, invalid).at == 0, "invalid native state was reused");
        invalid = stamp;
        ++invalid.session.incarnation;
        check(!history.extends_live_prefix(next, invalid, 350), "continuation crossed a session incarnation");
        check(history.choose(next, 512, invalid).at == 0, "different incarnation was reused");
        history.truncate(256);
        check(history.marks() == 1, "fork retained a suffix checkpoint");
        fork[300] = 999;
        history.append(fork.data()+256, 144);
        stamp.frontier = 400;
        check(history.choose(ids, 512, stamp).at == 256, "discarded suffix mark became reusable");
        history.remember(mark(stamp, 400));
        history.append(ids.data()+400, 50);
        history.remember(mark(stamp, 450));
        check(history.marks() == 3, "checkpoint count was not bounded");
        history.truncate(256);
        history.remember(mark(stamp, 256), kvmem::CheckpointPurpose::ReuseAnchor);
        for (uint64_t end = 257; end <= 264; ++end) {
            history.append(ids.data() + end - 1, 1);
            history.remember(mark(stamp, end));
        }
        check(history.marks() == 5, "checkpoint count was not bounded to 5 slots");
        stamp.frontier = history.size();
        auto changed = ids;
        changed[256] = 42;
        check(history.choose(changed, 400, stamp).at == 256,
              "endpoint churn evicted the stable prefix anchor");
        bool refused = false;
        try { history.remember(mark(stamp, 263)); } catch (const std::logic_error&) { refused = true; }
        check(refused, "incomplete checkpoint was admitted");
        {
            kvmem::HostKvStorage quota(64);
            KvmemHistory parent;
            kvmem::MemoryStamp at{true,{900,1},1,1,32,1};
            parent.bind(at);std::vector<int32_t> ids(32,7);parent.append(ids.data(),ids.size());
            auto cp=mark(at,32);cp->state_reservation=std::make_shared<kvmem::HostKvReservation>(quota.reserve(16));
            cp->state.assign(16,7);parent.remember(cp);cp.reset();
            auto fork_stamp=at;fork_stamp.session={901,1};auto child=parent.fork(fork_stamp);
            check(!child.reclaim_state(16),"reclamation consumed a published parent's state");
            parent.clear();
            check(child.reclaim_state(16),"private fork state could not be reclaimed after parent eviction");
            check(quota.charged_bytes()==0,"private fork state reservation leaked");
        }
        {
            // Thinking-budget hold=K:ID wrap-up live continuation (K = 1, 2, 3, 4, 16):
            // Engine emits K tokens and commits K - 1 (last token unconsumed), so
            // managed_history.size() == prompt_len + K - 1. Both wrap-up (prompt + seg + extra)
            // and unclean-boundary continuation (prompt + seg, hold=1) must satisfy
            // extends_live_prefix() and resume live without checkpoint rollback.
            const size_t prompt_len = 256;
            std::vector<int32_t> base_prompt(prompt_len);
            std::iota(base_prompt.begin(), base_prompt.end(), 100);
            const std::vector<int32_t> extra = {9001, 9002, 9003, 9004};
            for (size_t k : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(16)}) {
                KvmemHistory h;
                kvmem::MemoryStamp st{true, {900 + k, 1}, 1, 1, prompt_len + k - 1, 1};
                h.bind(st);
                h.append(base_prompt.data(), prompt_len);
                auto cp = mark(st, prompt_len - 1);
                cp->identity.stamp.frontier = prompt_len - 1;
                // Record checkpoint at prompt_len - 1 (as Session::generate does before decoding).
                {
                    KvmemHistory tmp;
                    kvmem::MemoryStamp cp_st = st;
                    cp_st.frontier = prompt_len - 1;
                    tmp.bind(cp_st);
                    tmp.append(base_prompt.data(), prompt_len - 1);
                    tmp.remember(cp);
                    h = std::move(tmp);
                    h.append(&base_prompt[prompt_len - 1], 1);
                }
                std::vector<int32_t> seg(k);
                for (size_t i = 0; i < k; ++i) seg[i] = int32_t(5000 + i);
                if (k > 1) h.append(seg.data(), k - 1);
                check(h.size() == prompt_len + k - 1, "hold committed frontier mismatch");

                // Pass 2a: wrap-up (prompt + seg + extra)
                auto wrap_ids = base_prompt;
                wrap_ids.insert(wrap_ids.end(), seg.begin(), seg.end());
                wrap_ids.insert(wrap_ids.end(), extra.begin(), extra.end());
                check(h.extends_live_prefix(wrap_ids, st, prompt_len),
                      "hold wrap-up failed extends_live_prefix (follow_up)");
                const auto wrap_resume = h.choose(wrap_ids, int64_t(h.size()), st);
                check(wrap_resume.at == int64_t(prompt_len + k - 1) && !wrap_resume.checkpoint,
                      "hold wrap-up did not hit zero-rollback live continuation");

                // Pass 2b: unclean boundary continuation (prompt + seg, length prompt_len + k, hold=1)
                auto boundary_ids = base_prompt;
                boundary_ids.insert(boundary_ids.end(), seg.begin(), seg.end());
                check(h.extends_live_prefix(boundary_ids, st, prompt_len),
                      "hold unclean-boundary pass failed extends_live_prefix");
                const auto boundary_resume = h.choose(boundary_ids, int64_t(h.size()), st);
                check(boundary_resume.at == int64_t(prompt_len + k - 1) && !boundary_resume.checkpoint,
                      "hold unclean-boundary pass did not hit zero-rollback live continuation");

                // Overshoot regression: committing +2 extra tokens past budget breaks both
                // extends_live_prefix and live continuation (falls back to prompt_len - 1 checkpoint).
                std::vector<int32_t> overshoot = {7001, 7002};
                h.append(overshoot.data(), overshoot.size());
                st.frontier = h.size();
                check(!h.extends_live_prefix(wrap_ids, st, prompt_len),
                      "overshot history unexpectedly satisfied extends_live_prefix");
                const auto fallback = h.choose(wrap_ids, int64_t(prompt_len), st);
                check(fallback.at == int64_t(prompt_len - 1) && fallback.checkpoint != nullptr,
                      "overshot history did not exhibit checkpoint rollback");
            }
        }
        {
            // Regression: fork from a parent holding a stale QueryReplay, then record
            // ReuseAnchor + new QueryReplay + multiple consecutive Endpoint turns.
            // Endpoints must advance latest() and choose() without rolling back to QueryReplay.
            std::vector<int32_t> long_ids(600);
            std::iota(long_ids.begin(), long_ids.end(), 1000);
            kvmem::MemoryStamp parent_stamp{true, {800, 1}, 1, 1, 0, 1};
            KvmemHistory parent;
            parent.bind(parent_stamp);
            parent.append(long_ids.data(), 200);
            parent_stamp.frontier = 200;
            parent.remember(mark(parent_stamp, 200), kvmem::CheckpointPurpose::QueryReplay);
            parent.append(long_ids.data() + 200, 100);
            parent_stamp.frontier = 300;
            parent.remember(mark(parent_stamp, 300), kvmem::CheckpointPurpose::Endpoint);

            kvmem::MemoryStamp child_stamp = parent_stamp;
            child_stamp.session = {801, 1};
            KvmemHistory child = parent.fork(child_stamp);
            check(child.marks() == 2 && child.latest()->identity.stamp.frontier == 300,
                  "fork dropped parent checkpoints");
            // Simulate Turn 14: ReuseAnchor at 300, new QueryReplay at 350 with in-flight lease.
            child.remember(mark(child_stamp, 300), kvmem::CheckpointPurpose::ReuseAnchor);
            child.append(long_ids.data() + 300, 50);
            child_stamp.frontier = 350;
            auto query_lease = mark(child_stamp, 350);
            child.remember(query_lease, kvmem::CheckpointPurpose::QueryReplay);
            // Release in-flight lease and demote QueryReplay after replay finishes.
            query_lease.reset();
            child.clear_purpose(kvmem::CheckpointPurpose::QueryReplay);
            // Simulate Turns 15-19: continuous Endpoint progression.
            uint64_t cursor = 350;
            for (uint64_t next_end : {380ULL, 410ULL, 440ULL, 470ULL, 500ULL}) {
                child.append(long_ids.data() + cursor, size_t(next_end - cursor));
                cursor = next_end;
                child_stamp.frontier = cursor;
                check(child.would_retain(cursor, kvmem::CheckpointPurpose::Endpoint),
                      "Endpoint was predicted to be dropped under 5-slot history");
                child.remember(mark(child_stamp, cursor), kvmem::CheckpointPurpose::Endpoint);
                check(child.latest()->identity.stamp.frontier == cursor,
                      "Endpoint was evicted by stale QueryReplay marks");
            }
            check(child.marks() == 5, "history mark bound was not preserved");
            check(!child.would_retain(0, kvmem::CheckpointPurpose::Endpoint),
                  "frontier-0 optional checkpoint should not be retained");
            // Turn 20 diverges after 500 -> must restore to latest Endpoint (500), not 350.
            auto diverged = long_ids;
            diverged[505] = -77;
            check(child.choose(diverged, 510, child_stamp, {}, true).at == 500,
                  "fork rolled back to stale QueryReplay instead of latest Endpoint");
            // Fork diverging between 470 and 500 restores to 470 (previous Endpoint).
            auto diverged_mid = long_ids;
            diverged_mid[480] = -88;
            check(child.choose(diverged_mid, 510, child_stamp, {}, true).at == 470,
                  "fork missed retained penultimate Endpoint");
            // Fork diverging 3 turns back (between 410 and 440) still hits retained 410 Endpoint.
            auto diverged_earlier = long_ids;
            diverged_earlier[425] = -89;
            check(child.choose(diverged_earlier, 510, child_stamp, {}, true).at == 410,
                  "5-slot history did not retain 4 recent Endpoints alongside ReuseAnchor");
            // Deep fork diverging after 300 still hits ReuseAnchor at 300.
            auto diverged_deep = long_ids;
            diverged_deep[320] = -99;
            check(child.choose(diverged_deep, 510, child_stamp, {}, true).at == 300,
                  "Endpoint churn evicted ReuseAnchor");

            // RAM reclamation: demoted QueryReplay can be reclaimed for a newer Endpoint,
            // while ReuseAnchor, MediaBoundary, and an in-flight leased QueryReplay cannot.
            kvmem::HostKvStorage quota(64);
            KvmemHistory pressure;
            kvmem::MemoryStamp ps{true, {802, 1}, 1, 1, 0, 1};
            pressure.bind(ps);
            pressure.append(long_ids.data(), 100); ps.frontier = 100;
            auto ra = mark(ps, 100);
            ra->state_reservation = std::make_shared<kvmem::HostKvReservation>(quota.reserve(16));
            ra->state.assign(16, 1);
            pressure.remember(std::move(ra), kvmem::CheckpointPurpose::ReuseAnchor);
            pressure.append(long_ids.data() + 100, 100); ps.frontier = 200;
            auto mb = mark(ps, 200);
            mb->state_reservation = std::make_shared<kvmem::HostKvReservation>(quota.reserve(16));
            mb->state.assign(16, 2);
            pressure.remember(std::move(mb), kvmem::CheckpointPurpose::MediaBoundary);
            pressure.append(long_ids.data() + 200, 100); ps.frontier = 300;
            auto qr = mark(ps, 300);
            qr->state_reservation = std::make_shared<kvmem::HostKvReservation>(quota.reserve(16));
            qr->state.assign(16, 3);
            pressure.remember(qr, kvmem::CheckpointPurpose::QueryReplay);
            // Advance past query_begin toward a later Endpoint frontier (350).
            pressure.append(long_ids.data() + 300, 50);
            // In-flight lease blocks reclamation.
            check(!pressure.reclaim_state(16, kvmem::CheckpointPurpose::Endpoint),
                  "reclaim_state evicted in-flight QueryReplay or protected anchor/media");
            qr.reset();
            // Still pinned as QueryReplay until demoted.
            check(!pressure.reclaim_state(16, kvmem::CheckpointPurpose::Endpoint),
                  "reclaim_state evicted active QueryReplay for optional Endpoint");
            pressure.clear_purpose(kvmem::CheckpointPurpose::QueryReplay);
            // Once demoted and unleased, Endpoint can reclaim the old QueryReplay slot
            // while still leaving ReuseAnchor and MediaBoundary protected.
            check(pressure.reclaim_state(16, kvmem::CheckpointPurpose::Endpoint),
                  "reclaim_state could not reclaim demoted QueryReplay");
            check(!pressure.reclaim_state(16, kvmem::CheckpointPurpose::Endpoint),
                  "reclaim_state displaced ReuseAnchor or MediaBoundary for optional Endpoint");
            check(quota.charged_bytes() == 32, "unexpected RAM charge after reclaiming demoted QueryReplay");
            pressure.clear();
            check(quota.charged_bytes() == 0, "pressure test leaked HostKvStorage quota");
        }
        {
            // Regression: rolling PrefillProgress checkpoints during a long cold
            // prefill keep only one rolling state image, survive mid-chunk cancel
            // after truncate/recovery, prioritize PrefillProgress reclamation over
            // Endpoints, and self-clean once superseded by QueryReplay / Endpoint.
            kvmem::HostKvStorage quota(64);
            KvmemHistory progress;
            kvmem::MemoryStamp ps{true, {803, 1}, 1, 1, 0, 1};
            progress.bind(ps);
            std::vector<int32_t> long_ids(512);
            std::iota(long_ids.begin(), long_ids.end(), 2000);

            auto alloc_mark = [&](uint64_t frontier, uint8_t tag) {
                auto cp = mark(ps, frontier);
                cp->state_reservation = std::make_shared<kvmem::HostKvReservation>(quota.reserve(16));
                cp->state.assign(16, tag);
                return cp;
            };

            // Existing turn Endpoint at 64, then long prefill rolling progress 128 -> 256 -> 384.
            progress.append(long_ids.data(), 64); ps.frontier = 64;
            progress.remember(alloc_mark(64, 1), kvmem::CheckpointPurpose::Endpoint);
            check(quota.charged_bytes() == 16, "unexpected quota after Endpoint");

            progress.append(long_ids.data() + 64, 64); ps.frontier = 128;
            progress.remember(alloc_mark(128, 2), kvmem::CheckpointPurpose::PrefillProgress);
            check(progress.marks() == 2 && quota.charged_bytes() == 32, "first PrefillProgress not stored");

            progress.append(long_ids.data() + 128, 128); ps.frontier = 256;
            progress.remember(alloc_mark(256, 3), kvmem::CheckpointPurpose::PrefillProgress);
            check(progress.marks() == 2 && quota.charged_bytes() == 32 &&
                  progress.latest()->identity.stamp.frontier == 256,
                  "rolling PrefillProgress did not replace previous progress state");

            // Under tight RAM, reclaim_state reclaims PrefillProgress before touching Endpoint.
            check(progress.reclaim_state(16, kvmem::CheckpointPurpose::Endpoint),
                  "reclaim_state failed to reclaim PrefillProgress");
            check(progress.marks() == 1 && progress.latest()->identity.stamp.frontier == 64 &&
                  quota.charged_bytes() == 16,
                  "reclaim_state evicted Endpoint before PrefillProgress");
            // Newer PrefillProgress can reclaim an older Endpoint when RAM is tight,
            // while still leaving ReuseAnchor and MediaBoundary protected.
            progress.remember(alloc_mark(256, 9), kvmem::CheckpointPurpose::ReuseAnchor);
            progress.append(long_ids.data() + 256, 32); ps.frontier = 288;
            progress.remember(alloc_mark(288, 10), kvmem::CheckpointPurpose::Endpoint);
            check(progress.marks() == 3 && quota.charged_bytes() == 48,
                  "failed to set up Endpoint + ReuseAnchor + Endpoint fixture");
            progress.append(long_ids.data() + 288, 32); ps.frontier = 320;
            check(progress.reclaim_state(32, kvmem::CheckpointPurpose::PrefillProgress),
                  "PrefillProgress could not reclaim older Endpoints under tight RAM");
            check(!progress.reclaim_state(16, kvmem::CheckpointPurpose::PrefillProgress),
                  "PrefillProgress displaced protected ReuseAnchor");
            check(progress.marks() == 1 && progress.latest()->identity.stamp.frontier == 256 &&
                  quota.charged_bytes() == 16,
                  "unexpected state after tight-RAM PrefillProgress reclaim");

            // Re-capture rolling PrefillProgress at 384, advance to 416, then simulate
            // mid-chunk cancel (stamp invalidated) and recovery to latest() == 384.
            progress.append(long_ids.data() + 320, 64); ps.frontier = 384;
            progress.remember(alloc_mark(384, 4), kvmem::CheckpointPurpose::PrefillProgress);
            progress.append(long_ids.data() + 384, 32); ps.frontier = 416;
            auto invalid_stamp = ps; invalid_stamp.valid = false;
            check(progress.choose(long_ids, 480, invalid_stamp).at == 0,
                  "invalidated stamp was reused before recovery");
            auto recover_cp = progress.latest();
            check(recover_cp && recover_cp->identity.stamp.frontier == 384,
                  "cancel recovery lost rolling PrefillProgress checkpoint");
            progress.truncate(int64_t(recover_cp->identity.stamp.frontier));
            ps.frontier = recover_cp->identity.stamp.frontier;
            ps.valid = true;
            recover_cp.reset();
            const auto retry_hit = progress.choose(long_ids, 480, ps);
            check(retry_hit.at == 384 && !retry_hit.checkpoint,
                  "retry after cancel recovery did not hit recovered live prefix");

            // Completing prefill at QueryReplay/Endpoint automatically frees PrefillProgress@384.
            progress.append(long_ids.data() + 384, 96); ps.frontier = 480;
            progress.remember(alloc_mark(480, 5), kvmem::CheckpointPurpose::Endpoint);
            check(progress.marks() == 2 && progress.latest()->identity.stamp.frontier == 480 &&
                  quota.charged_bytes() == 32,
                  "Endpoint did not clean up superseded PrefillProgress");
            progress.clear();
            check(quota.charged_bytes() == 0, "PrefillProgress test leaked HostKvStorage quota");
        }
        {
            // Regression: KvmemHistory::fork() must preserve all 5 ToolRefresh
            // checkpoint fields (saved_user_query, output_q_ring, output_q_layers,
            // last_recall_frontier, skipped_tool_turns) across single and chained
            // forks so KvmemSessions::resume() (source=shared -> enter -> restore_prefix
            // -> truncate_catalog) does not wipe user_task_Q or assistant output Q.
            std::vector<int32_t> tr_ids(320);
            std::iota(tr_ids.begin(), tr_ids.end(), 5000);
            KvmemHistory parent;
            kvmem::MemoryStamp parent_stamp{true, {804, 1}, 1, 1, 0, 1};
            parent.bind(parent_stamp);

            auto make_qt = [](uint32_t layers, uint32_t rows, uint32_t width, float base) {
                auto qt = std::make_shared<StoredQueryTensor>();
                qt->layers = layers;
                qt->rows = rows;
                qt->width = width;
                qt->data.resize(size_t(layers) * size_t(rows) * size_t(width));
                for (size_t i = 0; i < qt->data.size(); ++i) qt->data[i] = base + float(i) * 0.25f;
                return qt;
            };
            auto make_ring_row = [](size_t n, float base) {
                auto row = std::make_shared<std::vector<float>>(n);
                for (size_t i = 0; i < n; ++i) (*row)[i] = base + float(i) * 0.5f;
                return std::shared_ptr<const std::vector<float>>(std::move(row));
            };

            const auto anchor_user_q = make_qt(2, 2, 4, 1.0f);
            const auto anchor_ring_0 = make_ring_row(8, 2.0f);
            parent.append(tr_ids.data(), 128);
            parent_stamp.frontier = 128;
            auto anchor_cp = mark(parent_stamp, 128);
            anchor_cp->saved_user_query = anchor_user_q;
            anchor_cp->output_q_ring = {anchor_ring_0};
            anchor_cp->output_q_layers = 2;
            anchor_cp->last_recall_frontier = 96;
            anchor_cp->skipped_tool_turns = 1;
            parent.remember(std::move(anchor_cp), kvmem::CheckpointPurpose::ReuseAnchor);

            const auto endpoint_user_q = make_qt(4, 3, 8, 10.0f);
            const auto endpoint_cand_q = make_qt(4, 2, 8, 50.0f);
            const auto endpoint_ring_0 = make_ring_row(32, 20.0f);
            const auto endpoint_ring_1 = make_ring_row(32, 40.0f);
            parent.append(tr_ids.data() + 128, 128);
            parent_stamp.frontier = 256;
            auto endpoint_cp = mark(parent_stamp, 256);
            endpoint_cp->saved_user_query = endpoint_user_q;
            endpoint_cp->user_anchor_state.primary = endpoint_user_q;
            endpoint_cp->user_anchor_state.primary_meta = {120, 3, 2, 128, false};
            endpoint_cp->user_anchor_state.candidates.push_back(
                {endpoint_cand_q, {80, 2, 2, 0, 2, 220, 7}});
            endpoint_cp->user_anchor_state.next_seq = 8;
            endpoint_cp->output_q_ring = {endpoint_ring_0, endpoint_ring_1};
            endpoint_cp->output_q_layers = 4;
            endpoint_cp->last_recall_frontier = 37000;
            endpoint_cp->skipped_tool_turns = 2;
            parent.remember(std::move(endpoint_cp), kvmem::CheckpointPurpose::Endpoint);

            kvmem::MemoryStamp child_stamp = parent_stamp;
            child_stamp.session = {805, 1};
            KvmemHistory child = parent.fork(child_stamp);

            kvmem::MemoryStamp grandchild_stamp = child_stamp;
            grandchild_stamp.session = {806, 1};
            KvmemHistory grandchild = child.fork(grandchild_stamp);

            // Clearing parent proves forked checkpoints hold independent shared_ptr ownership.
            parent.clear();

            const auto verify_endpoint = [&](const std::shared_ptr<const KvmemCheckpoint>& cp,
                                             kvmem::SessionIdentity expected_session,
                                             const char* label) {
                check(cp != nullptr, label);
                check(cp->identity.stamp.session == expected_session, "forked checkpoint session mismatch");
                check(cp->identity.stamp.frontier == 256, "forked checkpoint frontier mismatch");
                check(cp->saved_user_query != nullptr, "fork lost saved_user_query");
                check(cp->saved_user_query->layers == 4 && cp->saved_user_query->rows == 3 &&
                      cp->saved_user_query->width == 8 && cp->saved_user_query->data == endpoint_user_q->data,
                      "fork corrupted saved_user_query payload");
                check(cp->user_anchor_state.primary != nullptr &&
                      cp->user_anchor_state.primary->data == endpoint_user_q->data &&
                      cp->user_anchor_state.primary_meta.eval_count == 2 &&
                      cp->user_anchor_state.candidates.size() == 1 &&
                      cp->user_anchor_state.candidates[0].query != nullptr &&
                      cp->user_anchor_state.candidates[0].query->data == endpoint_cand_q->data &&
                      cp->user_anchor_state.candidates[0].meta.win_streak == 2 &&
                      cp->user_anchor_state.next_seq == 8,
                      "fork lost or corrupted user_anchor_state candidates");
                check(cp->output_q_ring.size() == 2 && cp->output_q_ring[0] != nullptr &&
                      cp->output_q_ring[1] != nullptr && *cp->output_q_ring[0] == *endpoint_ring_0 &&
                      *cp->output_q_ring[1] == *endpoint_ring_1,
                      "fork lost or corrupted output_q_ring");
                check(cp->output_q_layers == 4, "fork lost output_q_layers");
                check(cp->last_recall_frontier == 37000, "fork lost last_recall_frontier");
                check(cp->skipped_tool_turns == 2, "fork lost skipped_tool_turns");
            };

            // Simulate KvmemSessions::resume() (checkpoint_only = true) on child and grandchild.
            const auto child_resume = child.choose(tr_ids, int64_t(tr_ids.size()), child_stamp, {}, true);
            check(child_resume.at == 256, "child checkpoint_only resume frontier mismatch");
            verify_endpoint(child_resume.checkpoint, child_stamp.session, "child resume checkpoint missing");
            verify_endpoint(child.latest(), child_stamp.session, "child latest checkpoint missing");

            const auto grandchild_resume = grandchild.choose(tr_ids, int64_t(tr_ids.size()), grandchild_stamp, {}, true);
            check(grandchild_resume.at == 256, "grandchild checkpoint_only resume frontier mismatch");
            verify_endpoint(grandchild_resume.checkpoint, grandchild_stamp.session, "grandchild resume checkpoint missing");

            // Earlier ReuseAnchor mark must also preserve its own 5 ToolRefresh fields after fork.
            auto diverged = tr_ids;
            diverged[150] = -777;
            const auto anchor_resume = child.choose(diverged, int64_t(diverged.size()), child_stamp, {}, true);
            check(anchor_resume.at == 128 && anchor_resume.checkpoint != nullptr,
                  "forked ReuseAnchor resume missing");
            const auto& acp = *anchor_resume.checkpoint;
            check(acp.identity.stamp.session == child_stamp.session, "forked ReuseAnchor session mismatch");
            check(acp.saved_user_query != nullptr && acp.saved_user_query->layers == 2 &&
                  acp.saved_user_query->rows == 2 && acp.saved_user_query->width == 4 &&
                  acp.saved_user_query->data == anchor_user_q->data,
                  "fork lost ReuseAnchor saved_user_query");
            check(acp.output_q_ring.size() == 1 && acp.output_q_ring[0] != nullptr &&
                  *acp.output_q_ring[0] == *anchor_ring_0,
                  "fork lost ReuseAnchor output_q_ring");
            check(acp.output_q_layers == 2, "fork lost ReuseAnchor output_q_layers");
            check(acp.last_recall_frontier == 96, "fork lost ReuseAnchor last_recall_frontier");
            check(acp.skipped_tool_turns == 1, "fork lost ReuseAnchor skipped_tool_turns");
        }
        history.clear();
        check(history.size() == 0 && history.marks() == 0, "failed request retained history");
        std::cout << "KVMem history planner PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
