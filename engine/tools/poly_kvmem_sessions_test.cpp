#include "../src/poly/kvmem_sessions.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include "kvmem/spill_io.hpp"

using namespace strata::poly;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::vector<int32_t> prompt(int base) {
    std::vector<int32_t> ids(128);
    std::iota(ids.begin(),ids.end(),base);
    ids.push_back(99999);
    return ids;
}
std::unique_ptr<KvmemSessions::Entry> entry(kvmem::HostKvStorage& storage, uint64_t id, int base,int edit=-1,int value=0) {
    auto saved = std::make_unique<KvmemSessions::Entry>();
    kvmem::MemoryStamp stamp{true,{id,1},1,1,128,1};
    saved->history.bind(stamp);
    auto ids = prompt(base);
    if(edit>=0)ids[size_t(edit)]=value;
    saved->history.append(ids.data(),128);
    auto canonical=std::make_shared<KvmemCanonicalInput>();canonical->tokens.assign(ids.begin(),ids.begin()+128);
    saved->history.canonical_input(std::move(canonical));
    auto cp = std::make_shared<KvmemCheckpoint>();
    cp->state.assign(16, 7);
    cp->identity.stamp = stamp;
    saved->history.remember(cp);
    saved->memory.identity.stamp = stamp;
    saved->memory.archive.push_back(storage.allocate(64));
    saved->memory.archive.back().seal();
    return saved;
}
int main() {
    try {
        {
            kvmem::HostKvStorage account(8192);
            const std::vector<KvmemCanonicalImage> media{{16,4,2,6941615630762764031ULL},{96,4,2,7}};
            const auto reserve=[&](uint64_t bytes){return std::make_shared<kvmem::HostKvReservation>(account.reserve(bytes));};
            auto proof=capture_media_input(media,reserve);
            check(bool(proof),"complete media restore proof not captured");
            auto ids=prompt(60000);for(int i=16;i<20;++i)ids[size_t(i)]=-17;
            for(int i=96;i<100;++i)ids[size_t(i)]=-97;
            KvmemHistory history;kvmem::MemoryStamp stamp{true,{600,1},1,1,128,1};history.bind(stamp);
            history.media_input(proof);
            size_t previous=0;
            for(const size_t end:{size_t(16),size_t(18),size_t(128)}) {
                history.append(ids.data()+previous,end-previous);previous=end;
                auto cp=std::make_shared<KvmemCheckpoint>();cp->identity.stamp=stamp;cp->identity.stamp.frontier=end;
                history.remember(cp);
            }
            KvmemHistory partial;partial.bind(stamp);partial.media_input(proof);
            size_t partial_previous=0;
            for(const size_t end:{size_t(16),size_t(18)}) {
                partial.append(ids.data()+partial_previous,end-partial_previous);partial_previous=end;
                auto cp=std::make_shared<KvmemCheckpoint>();cp->identity.stamp=stamp;cp->identity.stamp.frontier=end;partial.remember(cp);
            }
            partial.append(ids.data()+18,110);
            check(partial.choose(ids,128,stamp,media,true).at==16,"materialized-only selection fell back inside an image group");
            partial.clear();
            auto different=media;different[0].hash=6941615631825780666ULL;
            check(history.choose(ids,128,stamp,media).at==128,"same media lost checkpoint reuse");
            check(history.choose(ids,128,stamp,different).at==16,"different full media reused an image-dependent checkpoint");
            check(history.choose(ids,18,stamp,media).at==16,"restore split an indivisible image group");
            check(history.media_prefix_limit(64,media)==64,"valid text/image prefix was rejected");
            auto later=media;later[1].hash++;
            check(history.media_prefix_limit(64,later)==64,"a later image invalidated an earlier checkpoint");
            check(!history.extends_live_prefix(ids,stamp,128,different),"live continuation ignored media mismatch");
            auto childstamp=stamp;childstamp.session.id++;
            auto forked=history.fork(childstamp);
            check(forked.choose(ids,128,childstamp,media).at==128,"media proof lost during history fork");
            forked.media_input({});
            check(forked.choose(ids,128,childstamp,media).at==16,"unknown proof authorized image reuse");
            auto relocated=media;relocated[0].at++;
            check(history.choose(ids,128,stamp,relocated).at==16,"media original-position mismatch was ignored");
            auto grid=media;grid[0].width++;
            check(history.choose(ids,128,stamp,grid).at==16,"media grid mismatch was ignored");
            bool invalid_escaped=false;
            try {capture_media_input(media,[](uint64_t)->std::shared_ptr<kvmem::HostKvReservation>{throw std::invalid_argument("validation");});}
            catch(const std::invalid_argument&){invalid_escaped=true;}
            check(invalid_escaped,"optional media proof swallowed a logic/validation error");
            check(!capture_media_input(media,[](uint64_t)->std::shared_ptr<kvmem::HostKvReservation>{throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,"injected");}),"media metadata budget failure did not decline proof");
            history.clear();proof.reset();
            check(account.charged_bytes()==0,"media proof quota did not release after final reference");
        }
        kvmem::HostKvStorage shared(192);
        for(uint32_t minimum:{0u,127u,128u,129u}) {
            kvmem::HostKvStorage account(512);KvmemSessions filtered;
            filtered.configure(1);
            filtered.save(entry(account,1,1000));
            const auto source=filtered.lease(0);
            filtered.configure(1,minimum);
            filtered.save(entry(account,2,2000));
            if(minimum>128) {
                check(filtered.evictions()==0 && filtered.lease(0)==source,"short publication evicted its existing source");
                check(filtered.choose(prompt(1000),128).resume.at==128,"admission filter blocked existing prefix reads");
                check(filtered.below_minimum()==1,"missing below-minimum decision");
            } else check(filtered.choose(prompt(2000),128).resume.at==128,"inclusive minimum rejected a complete history");
            check(source->history.size()==128,"publishing a branch consumed its leased source");
        }
        KvmemSessions cache;
        {
            KvmemSessions owners;
            owners.configure(2);
            auto own=entry(shared,90,1000);own->history.owner="A";
            owners.save(std::move(own));
            const auto idle=owners.choose(prompt(1000),128,"A",true);
            check(idle.resume.at==128 && idle.fork,"immutable idle fixture must fork even for the original key");
            for(const std::string key:{std::string{},std::string("A"),std::string("B")}) {
                const auto choice=owners.choose(prompt(1000),128,key,true);
                check(choice.resume.at==idle.resume.at && choice.slot==idle.slot && choice.fork,"client key changed content selection");
                check(owners.choose(prompt(1000),128,key,false).resume.at==128,"proven tool continuation was blocked by client key");
            }
            check(!KvmemSessions::prefer_live({64,nullptr},true,idle,true),"shorter live state displaced a deeper legal snapshot");
            check(KvmemSessions::prefer_live({128,nullptr},true,idle,false),"native continuation lost resident tie priority");
            check(!KvmemSessions::prefer_live({256,nullptr},false,idle,false),"tool continuation admitted unproved live state");
            check(KvmemSessions::prefer_live({256,nullptr},false,idle,true),"new Query could not discover deeper live checkpoint");
            auto changed=prompt(1000);changed[100]=-9;
            check(owners.choose(changed,128,"A",false).resume.at==0,"same key bypassed tool content proof");
        }
        cache.configure(2);
        cache.save(entry(shared,1,1000));
        cache.save(entry(shared,2,2000));
        auto pick = cache.choose(prompt(1000),128);
        check(pick.resume.at == 128 && bool(pick.resume.checkpoint), "idle continuation forgot recurrent restore");
        auto protected_source = cache.take(pick.slot);
        check(shared.charged_bytes() == 128, "taking the source lost its RAM charge");
        cache.save(entry(shared,3,3000));
        check(shared.charged_bytes() == 192 && cache.payload_bytes() == 128, "active and idle RAM accounts were split");
        check(cache.evict_one(), "LRU could not reclaim an idle source");
        check(shared.charged_bytes() == 128, "LRU did not release shared native payload");
        check(cache.choose(prompt(2000),128).resume.at == 0, "LRU evicted the wrong conversation");
        check(cache.choose(prompt(3000),128).resume.at == 128, "LRU evicted the newer source");
        cache.save(std::move(protected_source));
        cache.save(entry(shared,4,4000));
        check(cache.parked() == 2 && cache.evictions() == 2, "retained slot limit was not enforced");
        check(cache.choose(prompt(3000),128).resume.at == 0, "slot pressure did not evict the least recently used source");
        check(cache.choose(prompt(1000),0).resume.at == 0, "query scope was bypassed by an idle hit");
        // A same-turn append must not jump to a longer parked branch merely
        // because it shares the live turn's tokens. The live frontier bounds
        // every candidate, and resume() prefers the active owner on ties.
        KvmemHistory active;
        kvmem::MemoryStamp live_stamp{true,{77,1},1,1,64,1};
        active.bind(live_stamp);
        auto continued = prompt(4000);
        active.append(continued.data(),64);
        check(active.extends_live_prefix(continued, live_stamp, 32), "live continuation fixture is invalid");
        check(cache.choose(continued, int64_t(continued.size())).resume.at == 128,
              "parked-branch regression fixture lost its longer candidate");
        const auto bounded_idle = cache.choose(continued, int64_t(active.size()));
        const auto live = active.choose(continued, int64_t(active.size()), live_stamp);
        check(live.at == 64 && !live.checkpoint && live.at >= bounded_idle.resume.at,
              "a continuation changed owners to a longer parked branch");
        auto invalid = entry(shared,5,5000);
        ++invalid->memory.identity.stamp.session.incarnation;
        cache.save(std::move(invalid));
        check(cache.choose(prompt(5000),128).resume.at == 0, "incompatible idle incarnation was selected");
        auto owned = entry(shared,9,9000);
        owned->history.owner = "parent";
        owned->history.latest();
        auto stamp = owned->memory.identity.stamp; stamp.session.id = 19;
        auto forked = owned->history.fork(stamp);
        check(forked.latest()->state_root().state.data()==owned->history.latest()->state_root().state.data(), "fork duplicated sealed recurrent state");
        check(forked.choose(prompt(9000),128,stamp).at == 128, "fork lost its rebound native checkpoint");
        owned->history.truncate(0);
        check(forked.size()==128 && forked.latest()->identity.stamp.session.id==19, "parent edit changed child history");
        check(forked.latest()->state_root().state.size()==16 && forked.latest()->state_root().state[0]==7, "parent edit released child state");
        owned->history = forked.fork(owned->memory.identity.stamp);
        cache.save(std::move(owned));
        auto foreign=cache.choose(prompt(9000),128,"different",true);
        check(foreign.resume.at>0 && foreign.fork, "foreign lookup transferred the source owner");
        check(cache.choose(prompt(9000),128,"different",false).resume.at==128, "proven tool continuation depended on owner metadata");
        cache.configure(0);
        check(shared.charged_bytes() == 0 && cache.parked() == 0, "clearing idle sessions leaked RAM records");
        {
            kvmem::HostKvStorage account(128);
            KvmemSessions snapshots;snapshots.configure(1);
            snapshots.save(entry(account,101,12000));
            auto reader=snapshots.lease(0);
            snapshots.save(entry(account,102,13000));
            check(reader->history.size()==128 && account.charged_bytes()==128,"directory replacement consumed a leased snapshot");
            check(reader->history.latest()->state_root().state[0]==7,"leased native checkpoint changed after publication");
            reader.reset();check(account.charged_bytes()==64,"last reader did not release its physical charge");
            snapshots.configure(0);check(account.charged_bytes()==0,"snapshot directory cleanup leaked payload");
        }
        {
            kvmem::HostKvStorage account(1024);
            KvmemSessions versions;versions.configure(3);
            auto root=entry(account,201,21000);root->history.cache_group=1;versions.save(std::move(root));
            for(uint64_t i=0;i<40;++i) {
                auto next=entry(account,202+i,22000+int(i%2)*1000);
                next->history.cache_group=2+i%2;versions.save(std::move(next));
            }
            check(versions.parked()<=15 && versions.choose(prompt(21000),128).resume.at==128,"version churn evicted the only idle root snapshot");
            versions.configure(0);check(account.charged_bytes()==0,"group directory exceeded or leaked physical quota");
        }
        {
            auto source=entry(shared,301,31000);source->history.input_frontier=120;
            auto changed=prompt(31000);changed[125]=-7;
            check(source->history.continues_input(changed),"re-templated output lost native tool candidate classification");
            check(!source->history.continues_group_input(changed,{}),"64-token native tail hint became canonical group proof");
            check(source->history.choose(changed,128,source->memory.identity.stamp).at==0,"resource group hint bypassed the exact native checkpoint");
            changed[20]=-8;check(!source->history.continues_input(changed),"deep input edit inherited resource fairness group");
        }
        {
            kvmem::HostKvStorage account(1024);KvmemSessions directory;directory.configure(8);
            auto root=entry(account,501,51000);
            auto canonical=std::make_shared<KvmemCanonicalInput>();canonical->tokens.assign(root->history.tokens().begin(),root->history.tokens().begin()+96);
            root->history.canonical_input(canonical);directory.save(std::move(root));
            auto a=entry(account,502,51000,112,71);a->history.cache_group=1;directory.save(std::move(a));
            auto b=entry(account,503,51000,112,72);b->history.cache_group=1;directory.save(std::move(b));
            auto c=entry(account,504,51000,112,73);c->history.cache_group=1;directory.save(std::move(c));
            check(directory.groups()==3,"concurrent short-question siblings inherited one ancestor resource group");
            const auto group_a=directory.resource_group(1);
            auto again=entry(account,505,51000,112,71);again->history.cache_group=directory.resource_group(0);
            directory.save(std::move(again));
            check(directory.resource_group(4)==group_a && directory.groups()==3,"ancestor-restored branch did not reconnect to its complete canonical group");
            auto unknown=entry(account,506,51000);unknown->history.canonical_input({});directory.save(std::move(unknown));
            check(directory.groups()==4,"unknown canonical metadata shared a resource group");
        }
        {
            kvmem::HostKvStorage account(2048);
            auto input=std::make_shared<KvmemCanonicalInput>();
            input->charge=std::make_shared<kvmem::HostKvReservation>(account.reserve(1024));input->tokens=std::vector<int32_t>(64,7);
            KvmemHistory partial;partial.canonical_input(input);partial.append(input->tokens.data(),32);
            check(!partial.canonical_input(),"partial native input became complete canonical proof");
            partial.append(input->tokens.data()+32,32);check(bool(partial.canonical_input()),"fully accepted canonical input remained unknown");
            auto other=input;input.reset();check(account.charged_bytes()==1024,"shared canonical metadata lost its quota reservation");
            partial.clear();other.reset();check(account.charged_bytes()==0,"last canonical metadata reference leaked quota");
        }
        {
            kvmem::HostKvStorage account(2048);const uint8_t bytes[4]={1,2,3,4};
            auto source=account.allocate(4,bytes);source.seal();kvmem::StorageIoQueue queue(1,1);
            const auto ids=prompt(1000);
            const auto metadata=capture_canonical_input(ids,128,{},[&](uint64_t size) {
                queue.submit(2,[]{});return std::make_shared<kvmem::HostKvReservation>(account.reserve(size));
            });
            uint8_t actual[4]={};source.read(0,actual,4);
            check(!metadata && !queue.pending_jobs() && !queue.pinned_bytes() && account.charged_bytes()==4 && std::equal(actual,actual+4,bytes),
                "optional canonical queue refusal damaged the source or leaked quota");
            bool escaped=false;
            try {capture_canonical_input(ids,128,{},[](uint64_t)->std::shared_ptr<kvmem::HostKvReservation>{throw std::invalid_argument("validation");});}
            catch(const std::invalid_argument&){escaped=true;}
            check(escaped,"optional metadata boundary swallowed a validation failure");
        }
        {
            // The admitted 128-token history must keep its shorter 96-token
            // internal restore point for an edited/re-templated output tail.
            KvmemSessions tools;tools.configure(1,128);
            auto source=entry(shared,401,41000);auto endpoint=source->history.latest();
            source->history.truncate(96);
            auto anchor=std::make_shared<KvmemCheckpoint>();anchor->state.assign(16,9);anchor->identity=endpoint->identity;anchor->identity.stamp.frontier=96;
            source->history.remember(anchor,kvmem::CheckpointPurpose::ReuseAnchor);
            const auto ids=prompt(41000);source->history.append(ids.data()+96,32);source->history.remember(endpoint);
            source->history.input_frontier=120;tools.save(std::move(source));
            auto render_tail=ids;render_tail[125]=-7;
            for(const std::string key:{std::string{},std::string("parent"),std::string("other")}) {
                auto resumed=tools.choose(render_tail,128,key,false);
                check(resumed.resume.at==96 && resumed.resume.checkpoint,"render-tail tool continuation lost its complete native anchor");
            }
            render_tail[20]=-8;check(tools.choose(render_tail,128,"parent",false).resume.at==0,"tool path discovered an arbitrary deep branch");
            tools.configure(0);
        }
        {
            // Regression: full multi-session fork -> QueryReplay -> consecutive
            // Endpoint continuations -> park -> re-fork chain. Parking must keep the
            // full latest Endpoint frontier instead of rolling back to an old QueryReplay.
            kvmem::HostKvStorage account(1024);
            KvmemSessions pool;
            pool.configure(4);
            std::vector<int32_t> conv(400);
            std::iota(conv.begin(), conv.end(), 70000);

            auto make_cp = [](kvmem::MemoryStamp s, uint64_t frontier, uint8_t tag) {
                auto cp = std::make_shared<KvmemCheckpoint>();
                cp->state.assign(16, tag);
                cp->identity.stamp = s;
                cp->identity.stamp.frontier = frontier;
                return cp;
            };

            // Parent session has QueryReplay@96 and Endpoint@128, then gets parked.
            auto parent = std::make_unique<KvmemSessions::Entry>();
            kvmem::MemoryStamp parent_stamp{true, {701, 1}, 1, 1, 0, 1};
            parent->history.bind(parent_stamp);
            parent->history.append(conv.data(), 96);
            parent_stamp.frontier = 96;
            parent->history.remember(make_cp(parent_stamp, 96, 1), kvmem::CheckpointPurpose::QueryReplay);
            parent->history.append(conv.data() + 96, 32);
            parent_stamp.frontier = 128;
            parent->history.remember(make_cp(parent_stamp, 128, 2), kvmem::CheckpointPurpose::Endpoint);
            parent->memory.identity.stamp = parent_stamp;
            parent->memory.archive.push_back(account.allocate(64));
            parent->memory.archive.back().seal();
            pool.save(std::move(parent));

            // Child forks from parked parent (source=shared).
            auto leased = pool.lease(0);
            kvmem::MemoryStamp child_stamp = leased->memory.identity.stamp;
            child_stamp.session = {702, 1};
            KvmemHistory child = leased->history.fork(child_stamp);
            leased.reset();
            // Turn 14: ReuseAnchor@128 + new QueryReplay@160 (even without explicit
            // clear_purpose, old QueryReplay must not lock out Endpoints).
            child.remember(make_cp(child_stamp, 128, 3), kvmem::CheckpointPurpose::ReuseAnchor);
            child.append(conv.data() + 128, 32);
            child_stamp.frontier = 160;
            child.remember(make_cp(child_stamp, 160, 4), kvmem::CheckpointPurpose::QueryReplay);
            // Turns 15-19: continuous Endpoint progression up to 320.
            uint64_t pos = 160;
            for (uint64_t end : {192ULL, 224ULL, 256ULL, 288ULL, 320ULL}) {
                child.append(conv.data() + pos, size_t(end - pos));
                pos = end;
                child_stamp.frontier = pos;
                child.remember(make_cp(child_stamp, pos, uint8_t(pos / 32)), kvmem::CheckpointPurpose::Endpoint);
            }
            // Append post-endpoint generated tokens (simulating Turn 19 hitting max_tokens).
            child.append(conv.data() + 320, 16);
            child_stamp.frontier = 336;

            // Park child using latest() (mirrors KvmemSessions::resume() park path).
            const auto park_cp = child.latest();
            check(park_cp && park_cp->identity.stamp.frontier == 320,
                  "forked child latest() stalled at old QueryReplay before parking");
            auto parked = std::make_unique<KvmemSessions::Entry>();
            parked->memory.identity.stamp = child_stamp;
            parked->memory.identity.stamp.frontier = park_cp->identity.stamp.frontier;
            parked->memory.archive.push_back(account.allocate(64));
            parked->memory.archive.back().seal();
            child.truncate(int64_t(park_cp->identity.stamp.frontier));
            parked->history = std::move(child);
            pool.save(std::move(parked));

            // Turn 20 diverges after 320 (LCP 330 > 320, query_begin 325):
            // must restore from latest Endpoint (320), never old QueryReplay (160).
            std::vector<int32_t> turn20(conv.begin(), conv.begin() + 350);
            turn20[330] = -12345;
            const auto resumed = pool.choose(turn20, 325, {}, true);
            check(resumed.resume.at == 320 && resumed.resume.checkpoint &&
                  resumed.resume.checkpoint->identity.stamp.frontier == 320,
                  "re-fork after continuations rolled back to old QueryReplay instead of latest Endpoint");
            pool.configure(0);
            check(account.charged_bytes() == 0, "fork/continuation regression leaked storage");
        }
        {
            // Regression: cancelled long prefill recovered to a PrefillProgress
            // checkpoint can be parked when another client intervenes, then forked
            // on retry (source=shared) and self-cleaned when Endpoint completes.
            kvmem::HostKvStorage account(1024);
            KvmemSessions pool;
            pool.configure(2);
            std::vector<int32_t> long_prompt(256);
            std::iota(long_prompt.begin(), long_prompt.end(), 90000);

            auto make_cp = [](kvmem::MemoryStamp s, uint64_t frontier, uint8_t tag) {
                auto cp = std::make_shared<KvmemCheckpoint>();
                cp->state.assign(16, tag);
                cp->identity.stamp = s;
                cp->identity.stamp.frontier = frontier;
                return cp;
            };

            // Client A cancels mid-prefill, recovers to PrefillProgress@128, then gets parked.
            auto partial = std::make_unique<KvmemSessions::Entry>();
            kvmem::MemoryStamp stamp_a{true, {910, 1}, 1, 1, 128, 1};
            partial->history.bind(stamp_a);
            partial->history.input_frontier = 256;
            partial->history.append(long_prompt.data(), 128);
            partial->history.remember(make_cp(stamp_a, 128, 1), kvmem::CheckpointPurpose::PrefillProgress);
            partial->memory.identity.stamp = stamp_a;
            partial->memory.archive.push_back(account.allocate(64));
            partial->memory.archive.back().seal();
            pool.save(std::move(partial));

            // Client A retries after Client B ran -> hits parked PrefillProgress@128.
            const auto hit = pool.choose(long_prompt, 220, {}, true);
            check(hit.resume.at == 128 && hit.resume.checkpoint && hit.fork,
                  "interleaved retry lost parked PrefillProgress history");
            auto leased = pool.lease(hit.slot);
            kvmem::MemoryStamp stamp_retry = leased->memory.identity.stamp;
            stamp_retry.session = {911, 1};
            KvmemHistory retry = leased->history.fork(stamp_retry);
            check(retry.marks() == 1 && retry.latest()->identity.stamp.frontier == 128,
                  "fork dropped PrefillProgress checkpoint");
            // Advance to 192 (replaces 128 in child, leaves parked parent at 128).
            retry.append(long_prompt.data() + 128, 64);
            stamp_retry.frontier = 192;
            retry.remember(make_cp(stamp_retry, 192, 2), kvmem::CheckpointPurpose::PrefillProgress);
            check(retry.marks() == 1 && retry.latest()->identity.stamp.frontier == 192 &&
                  leased->history.latest()->identity.stamp.frontier == 128,
                  "child PrefillProgress did not replace in place or mutated parent");
            // Complete at Endpoint@255 -> removes PrefillProgress@192.
            retry.append(long_prompt.data() + 192, 63);
            stamp_retry.frontier = 255;
            retry.remember(make_cp(stamp_retry, 255, 3), kvmem::CheckpointPurpose::Endpoint);
            check(retry.marks() == 1 && retry.latest()->identity.stamp.frontier == 255,
                  "Endpoint did not clean up forked PrefillProgress");
            leased.reset();
            pool.configure(0);
            check(account.charged_bytes() == 0, "PrefillProgress session test leaked storage");
        }
        {
            // Regression: Turn 1 (full_prefix=true) captures UserTask saved_user_query and
            // ToolRefresh state in its Endpoint checkpoint, gets parked when a short title
            // request arrives, and Turn 2 resumes via source=shared (lease -> fork ->
            // checkpoint_only choose). The forked checkpoint passed to enter()/restore_prefix()
            // must preserve all 5 ToolRefresh fields instead of zeroing user_rows/asst_rows.
            kvmem::HostKvStorage account(1024);
            KvmemSessions pool;
            pool.configure(2);

            std::vector<int32_t> main_turn1(192);
            std::iota(main_turn1.begin(), main_turn1.end(), 120000);
            auto user_q = std::make_shared<StoredQueryTensor>();
            user_q->layers = 3;
            user_q->rows = 4;
            user_q->width = 4;
            user_q->data.assign(size_t(3 * 4 * 4), 1.25f);
            user_q->data.back() = 9.75f;
            auto ring_row = std::make_shared<std::vector<float>>(size_t(3 * 4), 0.75f);
            std::shared_ptr<const std::vector<float>> ring_entry = ring_row;

            auto parked_main = std::make_unique<KvmemSessions::Entry>();
            kvmem::MemoryStamp stamp_main{true, {920, 1}, 1, 1, 192, 1};
            parked_main->history.bind(stamp_main);
            parked_main->history.input_frontier = 192;
            parked_main->history.append(main_turn1.data(), main_turn1.size());
            auto cp_main = std::make_shared<KvmemCheckpoint>();
            cp_main->state.assign(16, 5);
            cp_main->identity.stamp = stamp_main;
            cp_main->saved_user_query = user_q;
            cp_main->user_anchor_state.primary = user_q;
            cp_main->user_anchor_state.primary_meta = {192, 4, 1, 192, false};
            cp_main->user_anchor_state.candidates.push_back({user_q, {64, 4, 1, 0, 1, 192, 3}});
            cp_main->output_q_ring = {ring_entry};
            cp_main->output_q_layers = 3;
            cp_main->last_recall_frontier = 192;
            cp_main->skipped_tool_turns = 1;
            parked_main->history.remember(cp_main, kvmem::CheckpointPurpose::Endpoint);
            parked_main->memory.identity.stamp = stamp_main;
            parked_main->memory.saved_user_query = user_q;
            parked_main->memory.user_anchor_state = cp_main->user_anchor_state;
            parked_main->memory.output_q_ring = {ring_entry};
            parked_main->memory.output_q_layers = 3;
            parked_main->memory.last_recall_frontier = 192;
            parked_main->memory.skipped_tool_turns = 1;
            parked_main->memory.archive.push_back(account.allocate(64));
            parked_main->memory.archive.back().seal();
            pool.save(std::move(parked_main));

            // Short unrelated auto-title request parks alongside main session.
            pool.save(entry(account, 921, 220000));

            // Turn 2 tool continuation extends main_turn1 and hits source=shared.
            std::vector<int32_t> main_turn2 = main_turn1;
            for (int32_t t = 0; t < 64; ++t) main_turn2.push_back(300000 + t);
            const auto hit = pool.choose(main_turn2, int64_t(main_turn2.size()), {}, false);
            check(hit.slot != SIZE_MAX && hit.fork && hit.resume.at == 192 && hit.resume.checkpoint != nullptr,
                  "Turn 2 tool continuation did not match parked Turn 1 session");

            auto leased = pool.lease(hit.slot);
            kvmem::MemoryStamp forked_stamp = leased->memory.identity.stamp;
            forked_stamp.session = {922, 1};
            KvmemHistory forked_history = leased->history.fork(forked_stamp);
            const auto forked_cp = forked_history.choose(main_turn2, int64_t(main_turn2.size()), forked_stamp, {}, true);
            check(forked_cp.at == 192 && forked_cp.checkpoint != nullptr,
                  "forked session history lost Turn 1 checkpoint");
            const auto& cp = *forked_cp.checkpoint;
            check(cp.identity.stamp.session == forked_stamp.session,
                  "forked session checkpoint session mismatch");
            check(cp.saved_user_query != nullptr && cp.saved_user_query->layers == 3 &&
                  cp.saved_user_query->rows == 4 && cp.saved_user_query->width == 4 &&
                  cp.saved_user_query->data == user_q->data,
                  "session resume fork lost saved_user_query (user_rows=0 regression)");
            check(cp.user_anchor_state.primary != nullptr &&
                  cp.user_anchor_state.candidates.size() == 1 &&
                  cp.user_anchor_state.candidates[0].meta.win_streak == 1,
                  "session resume fork lost user_anchor_state candidates");
            check(cp.output_q_ring.size() == 1 && cp.output_q_ring[0] != nullptr &&
                  *cp.output_q_ring[0] == *ring_entry,
                  "session resume fork lost output_q_ring");
            check(cp.output_q_layers == 3, "session resume fork lost output_q_layers");
            check(cp.last_recall_frontier == 192, "session resume fork lost last_recall_frontier");
            check(cp.skipped_tool_turns == 1, "session resume fork lost skipped_tool_turns");

            leased.reset();
            pool.configure(0);
            check(account.charged_bytes() == 0, "ToolRefresh session fork test leaked storage");
        }
        std::cout << "KVMem retained-session planner and shared quota PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
