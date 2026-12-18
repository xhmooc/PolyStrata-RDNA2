// Compare the native and HIP solo paths with one set of frozen expert slots.
// The timing covers draft + window + sampling + keep, excluding state inspection.
#include "qwen4.hpp"
#include "sampler.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(KVMEM_Q4_HIP_PROFILE) && defined(KVMEM_Q4_HAS_TOPK)
namespace strata::poly {
struct Q4SoloTestAccess {
    static void select(Qwen4& q, bool fast) {
        q.reset();
        q.freeze_experts_ = true;
        // A replay must not retain an earlier variant's kernel arguments.
        ++q.rec_call_;
        q.drop_recordings();
        q.fast_solo_ = fast;
    }
    static int slots(const Qwen4& q) { return q.cached_; }
    static bool ready(const Qwen4& q) {
        return q.fast_solo_ && q.features_.topk && q.h_top_ && q.d_hip_top_ && !q.features_.defer_refill;
    }
};

struct KvmemTestAccess {
    static std::vector<uint8_t> view(KvmemMemory& m) {
        std::vector<uint8_t> bytes(m.visible_ * (m.descriptor_.layout.record_bytes / m.block_tokens));
        m.save_view(bytes.data());
        return bytes;
    }
};
}  // namespace strata::poly

using namespace strata::poly;
namespace {
using Clock = std::chrono::steady_clock;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Result {
    std::vector<int32_t> guesses, samples;
    std::vector<std::pair<int32_t, uint32_t>> best;
    std::vector<uint8_t> kv, state;
    std::array<double, 9> time{};
    int kept = 0, windows = 0;
};

void inspect(Result& r, const float* p, const int32_t* ids, int count) {
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 20, order.end(), [p](int a, int b) {
        return p[a] == p[b] ? a < b : p[a] > p[b];
    });
    for (int i = 0; i < 20; ++i) {
        const int j = order[i];
        r.best.emplace_back(ids ? ids[j] : j, std::bit_cast<uint32_t>(p[j]));
    }
}

using Window = std::array<int32_t, 8>;
Result run(Qwen4& q, bool fast, int width, std::vector<Window>& script) {
    Q4SoloTestAccess::select(q, fast);
    Result r;
    std::vector<int32_t> prefix(96);
    for (int j = 0; j < int(prefix.size()); ++j) prefix[j] = 100 + j % 32;
    q.eval(prefix.data(), int(prefix.size()), false);
    q.memory().finish_query();
    Sampling s;
    s.temperature = 1.f;
    s.top_p = 0.95f;
    s.top_k = 20;
    std::mt19937_64 rng(1031);
    Sampler sampler;
    const bool dmtp = static_cast<Engine&>(q).dmtp_active();
    const int shapes = width - 1;
    const int warm = shapes * 2;
    const int count = shapes * 10;
    for (int i = 0; i < warm + count; ++i) {
        const int n = 2 + i % shapes;
        // Include full acceptance, rejecting every draft, and partial acceptance.
        const int take = 1 + (i / shapes) % n;
        Window w{};
        for (int j = 0; j < n; ++j) w[j] = 1000 + (i * 11 + j * 103) % 512;
        const auto frontier = q.memory().stamp().frontier;
        const auto begin = Clock::now();
        float prob = 0;
        const auto guess = q.draft(w[0], 0, &prob);
        r.guesses.push_back(guess);
        if (!fast) {
            // Exercise both PLE reuse and a deliberately changed second token.
            if (i % 2 == 0) w[1] = guess;
            script.push_back(w);
        } else {
            w = script.at(i);
        }
        if (!dmtp)
            for (int t = 1; t < n - 1; ++t) r.guesses.push_back(q.draft(w[t], t, &prob));
        const auto* compact = q4_window_for_sampling(q, w.data(), n);
        require(bool(compact) == fast, "unexpected sampling path");
        require(q.memory().stamp().frontier == frontier, "provisional KV was committed");
        for (int j = 0; j < take; ++j) {
            const int token = compact ? compact[j].ids[sampler.pick(compact[j].values, Q4Candidates::kSize, s, {}, rng)]
                                      : sampler.pick(q.logits_of(j), q.n_vocab(), s, {}, rng);
            r.samples.push_back(token);
        }
        q.keep(take);
        const auto end = Clock::now();
        require(q.memory().stamp().frontier == frontier + take, "accepted frontier differs");
        if (i >= warm) {
            r.time[n] += std::chrono::duration<double, std::milli>(end - begin).count();
            ++r.windows;
            r.kept += take;
        } else {
            // Inspect the whole vocabulary on the reference path outside the timed section.
            for (int j = 0; j < n; ++j) {
                if (compact) inspect(r, compact[j].values, compact[j].ids, Q4Candidates::kSize);
                else inspect(r, q.logits_of(j), nullptr, q.n_vocab());
            }
        }
    }
    const auto cp = q.memory().checkpoint();
    const auto& root = cp.state_root();
    if (root.state_record) {
        r.state.resize(root.state_size());
        root.state_record.read(0, r.state.data(), r.state.size());
    } else {
        r.state = root.state;
    }
    r.kv = KvmemTestAccess::view(q.memory());
    const double ms = std::accumulate(r.time.begin(), r.time.end(), 0.);
    std::printf("fast=%d slots=%d windows=%d kept=%d total_ms=%.3f ms_per_window=%.3f\n",
                int(fast), Q4SoloTestAccess::slots(q), r.windows, r.kept, ms, ms / r.windows);
    std::fflush(stdout);
    return r;
}
}  // namespace

int main(int argc, char** argv) try {
    require(argc == 2 || argc == 3, "usage: poly_qwen4_solo_replay_test MODEL.gguf [DMTP_DIR]");
    Options opt;
    opt.model = argv[1];
    if (argc == 3) opt.dmtp_dir = argv[2];
    opt.draft = true;
    opt.window = argc == 3 ? 8 : 4;
    opt.max_context = 262144;
    opt.prompt_batch = 2048;
    opt.threads = 9;
    opt.expert_swaps = 0;
    opt.graphs = true;
    opt.ple_direct = true;
    opt.vram_reserve_mib = 256;
    opt.ram_experts_mib = -1;
    opt.memory.budget = 32768;
    opt.memory.reserve = 4096;
    opt.memory.host_mib = 12288;
    opt.memory.mtp = true;
    opt.memory.sink = opt.memory.recent = 8192;
    opt.memory.sink_source = opt.memory.recent_source = kvmem::KvMemKeepSource::Tokens;
    opt.kv_format = KvFmt::kQ8_0;
    auto model = Engine::open(opt);
    auto* q = dynamic_cast<Qwen4*>(model.get());
    require(q && Q4SoloTestAccess::ready(*q), "select a supported device and enable HIP solo with Top-K");
    require(q->drafts() && model->dmtp_active() == (argc == 3), "wrong draft method");
    const int slots = Q4SoloTestAccess::slots(*q);
    std::vector<Window> script;
    const auto ref = run(*q, false, opt.window, script);
    const auto actual = run(*q, true, opt.window, script);
    require(slots == Q4SoloTestAccess::slots(*q), "expert placement changed");
    require(ref.guesses == actual.guesses, "draft token mismatch");
    require(ref.best == actual.best, "top-20 IDs or logits differ");
    require(ref.samples == actual.samples, "seeded samples differ");
    require(!ref.kv.empty() && ref.kv == actual.kv, "accepted native KV bytes differ");
    require(!ref.state.empty() && ref.state == actual.state, "checkpoint bytes differ");
    std::printf("PASS fixed proposals=%zu top20_rows=%zu samples=%zu kv_bytes=%zu state_bytes=%zu\n",
                script.size(), ref.best.size() / 20, ref.samples.size(), ref.kv.size(), ref.state.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
#else
int main() { return 77; }
#endif
