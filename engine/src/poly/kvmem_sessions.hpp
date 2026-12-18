// Idle histories share KvmemMemory's RAM account. Only resume() knows Engine;
// prefix choice, slot limits, ownership and LRU eviction are model-free.
#pragma once
#include "kvmem_history.hpp"
#include "kvmem/content_cache.hpp"
#include <limits>
#include <map>

namespace strata::poly {
class KvmemSessions {
public:
    struct Entry {
        KvmemHistory history;
        KvmemParked memory;
        uint64_t used = 0;
    };
    struct Choice {
        size_t slot = SIZE_MAX;
        KvmemHistory::Resume resume;
        bool fork = false;
    };
    struct ReuseObservation {
        int64_t planned = 0, actual = 0;
        const char* source = "miss";
    };
    static bool prefer_live(const KvmemHistory::Resume& live, bool continuation,
                            const Choice& idle, bool new_user_query) {
        return live.at>0 && (new_user_query || continuation) && live.at>=idle.resume.at;
    }
    ReuseObservation last_reuse;
    void configure(size_t idle_slots, uint32_t minimum_tokens = 0) {
        if (idle_slots > 15) throw std::logic_error("KVMem supports at most 16 retained histories");
        slots_ = idle_slots;
        minimum_tokens_ = minimum_tokens;
        entries_.reserve(15);
        if(!slots_)entries_.clear();
        else if(groups()>slots_) {
            std::vector<kvmem::ContentCacheSlot> slots;
            for(const auto& value:entries_)slots.push_back({true,false,value.used,value.value.get(),value.group});
            const auto plan=kvmem::plan_content_group_publication(slots,16,slots_,entries_.back().group);
            if(plan) {
                auto retired=plan.retired_slots;std::sort(retired.rbegin(),retired.rend());
                for(auto i:retired){entries_.erase(entries_.begin()+std::ptrdiff_t(i));++evictions_;}
            }
        }
    }
    Choice choose(const std::vector<int32_t>& ids, int64_t query_begin, const std::string& owner = {}, bool new_user_query = true, const std::vector<KvmemCanonicalImage>& images = {}) const {
        (void)owner; // Accepted protocol metadata, never a cache owner.
        std::vector<kvmem::ContentCacheCandidate> candidates;
        std::vector<KvmemHistory::Resume> proofs(entries_.size());
        for (size_t i=0;i<entries_.size();++i) {
            const auto& source=*entries_[i].value;
            auto candidate=source.history.choose(ids,query_begin,source.memory.identity.stamp,images,true);
            if(candidate.at<=0 || !candidate.checkpoint)continue;
            const bool continuation=(source.history.size()>0 && ids.size()>source.history.size() &&
                source.history.observed_prefix(ids,images)==source.history.size()) || source.history.continues_input(ids,images);
            proofs[i]=std::move(candidate);
            candidates.push_back({i,uint64_t(proofs[i].at),0,entries_[i].used,continuation});
        }
        const auto ranked=kvmem::rank_content_candidates(std::move(candidates),new_user_query);
        if(ranked.empty())return {};
        return {ranked.front().slot,proofs[ranked.front().slot],true};
    }
    size_t observed_prefix(const std::vector<int32_t>& ids,const std::vector<KvmemCanonicalImage>& images = {}) const {
        size_t common = 0;
        for (const auto& entry : entries_) common = std::max(common, entry.value->history.observed_prefix(ids,images));
        return common;
    }
    std::shared_ptr<const Entry> lease(size_t slot) const {
        if(slot>=entries_.size())throw std::logic_error("KVMem idle slot disappeared");
        return entries_[slot].value;
    }
    // Explicit directory removal is retained for maintenance/tests. Restores
    // always lease(), so entering a branch never consumes its source.
    std::shared_ptr<const Entry> take(size_t slot) {
        auto entry=lease(slot);
        entries_.erase(entries_.begin()+std::ptrdiff_t(slot));
        return entry;
    }
    void save(std::unique_ptr<Entry> entry) {save(std::shared_ptr<const Entry>(std::move(entry)));}
    void save(std::shared_ptr<const Entry> entry) {
        for(auto& slot:entries_)if(slot.value.get()==entry.get()){slot.used=++clock_;return;}
        if(!slots_)return;
        const auto cp=entry->history.latest();
        const auto frontier=std::min<uint64_t>(entry->memory.identity.stamp.frontier,
            std::min<uint64_t>(entry->history.size(),cp ? cp->identity.stamp.frontier : 0));
        if(!admit_history(frontier))return;
        const auto incoming_group=publication_group(*entry);
        std::vector<kvmem::ContentCacheSlot> slots;
        for(const auto& value:entries_)slots.push_back({true,false,value.used,value.value.get(),value.group});
        const auto plan=kvmem::plan_content_group_publication(slots,15,slots_,incoming_group);
        if(!plan)return;
        // Remove in descending order: the selected native source may still be
        // held by another reader, independently of its directory membership.
        auto retired=plan.retired_slots;std::sort(retired.rbegin(),retired.rend());
        for(auto i:retired){entries_.erase(entries_.begin()+std::ptrdiff_t(i));++evictions_;++retention_evictions_;}
        entries_.push_back({std::move(entry),++clock_,incoming_group});
    }
    bool evict_one() {
        if(entries_.empty())return false;
        std::vector<kvmem::ContentCacheSlot> slots;
        for(const auto& value:entries_)slots.push_back({true,false,value.used,value.value.get(),value.group});
        const auto victim=kvmem::select_content_eviction(slots);
        if(!victim)return false;
        entries_.erase(entries_.begin()+std::ptrdiff_t(*victim));++evictions_;return true;
    }
    uint64_t payload_bytes() const {
        uint64_t bytes = 0;
        for (const auto& entry : entries_) bytes += entry.value->memory.payload_bytes();
        return bytes;
    }
    size_t parked() const noexcept { return entries_.size(); }
    uint64_t resource_group(size_t slot) const {return entries_.at(slot).group;}
    size_t groups() const {
        std::vector<uint64_t> origins;
        for(const auto& slot:entries_)if(std::find(origins.begin(),origins.end(),slot.group)==origins.end())origins.push_back(slot.group);
        return origins.size();
    }
    size_t evictions() const noexcept { return evictions_; }
    size_t restores() const noexcept { return restores_; }
    size_t skipped() const noexcept { return skipped_; }
    bool admit_history(uint64_t frontier) {
        candidate_tokens_=frontier;
        if(kvmem::admit_content_history(frontier,minimum_tokens_))return true;
        ++below_minimum_;return false;
    }
    uint64_t below_minimum() const noexcept {return below_minimum_;}
    void complete(KvmemMemory&, KvmemHistory&);
    int64_t resume(Engine&, KvmemHistory&, const std::vector<int32_t>&, int64_t query_begin, uint64_t total_tokens, const std::string& owner = {}, bool shared = true,
                   const std::vector<KvmemCanonicalImage>& images = {});
    void metrics(const KvmemMemory&, const KvmemHistory* active = nullptr,
                 const std::vector<const KvmemHistory*>& others = {}, uint64_t logical_active = UINT64_MAX) const;
    bool make_archive_room(const KvmemMemory&);
    bool make_state_room(const KvmemMemory&, KvmemHistory&, uint64_t total_tokens,
                         kvmem::CheckpointPurpose purpose = kvmem::CheckpointPurpose::None);
    std::shared_ptr<KvmemCheckpoint> checkpoint(KvmemMemory&, KvmemHistory&, uint64_t total_tokens, bool required,
                         kvmem::CheckpointPurpose purpose = kvmem::CheckpointPurpose::Endpoint);
private:
    void admit_active(const KvmemMemory&, uint64_t total_tokens);
    size_t slots_ = 0, evictions_ = 0, restores_ = 0, skipped_ = 0;
    uint64_t clock_ = 0, forks_ = 0, next_group_=1;
    uint32_t minimum_tokens_ = 0;
    uint64_t candidate_tokens_ = 0, below_minimum_ = 0, retention_evictions_ = 0;
    uint64_t publication_group(const Entry& incoming) {
        const auto fresh=[&]{if(next_group_==UINT64_MAX)throw std::overflow_error("cache group identity exhausted");return next_group_++;};
        const auto input=incoming.history.canonical_input();if(!input)return fresh();
        struct Group {bool valid=true,exact=false;size_t depth=0;};std::map<uint64_t,Group> groups;
        for(const auto& slot:entries_) {
            auto& group=groups[slot.group];const auto prior=slot.value->history.canonical_input();
            if(!prior || !input->comparable(*prior)){group.valid=false;continue;}
            group.exact|=input->tokens.size()==prior->tokens.size();
            group.depth=std::max(group.depth,std::min(input->tokens.size(),prior->tokens.size()));
        }
        uint64_t chosen=0;Group best;
        for(const auto& item:groups)if(item.second.valid && (!chosen || (item.second.exact && !best.exact) ||
                (item.second.exact==best.exact && item.second.depth>best.depth))){chosen=item.first;best=item.second;}
        return chosen ? chosen : fresh();
    }
    uint64_t published_group(const std::shared_ptr<const Entry>& source) const {
        for(const auto& slot:entries_)if(slot.value==source)return slot.group;
        return source->history.cache_group;
    }
    struct Slot {std::shared_ptr<const Entry> value;uint64_t used=0,group=0;};
    std::vector<Slot> entries_;
};
} // namespace strata::poly

