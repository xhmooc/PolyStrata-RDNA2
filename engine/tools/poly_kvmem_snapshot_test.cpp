#include "../src/poly/engine.hpp"
#include <iostream>
#include <stdexcept>
#include <cstring>
using namespace strata::poly;
namespace strata::poly { struct KvmemTestAccess {
 static std::vector<uint8_t> kv(KvmemMemory& m){std::vector<uint8_t> b(m.visible_*m.descriptor_.layout.record_bytes/m.block_tokens);m.save_view(b.data());return b;}
 static void sparse(KvmemMemory& m){m.exchange({0,3});}
 static bool cancel_partial_restore(KvmemMemory& m) {
    // Force a slice edge inside a native block as well as a boundary between blocks.
    m.restore_slice_bytes_ = (m.block_tokens-1)*m.descriptor_.layout.record_bytes/m.block_tokens;
    const auto before = m.restored_bytes_;
    kvmem::MemorySession session(m.shared_from_this());
    session.prepare(m.stamp_,m.resident_,m.mandatory(),
                    {m.options_.budget,m.options_.reserve,uint64_t(m.capacity()),m.host_entitlement()});
    while (m.restored_bytes_ == before) {
        if (session.advance() == kvmem::MemoryPhase::Ready) return false;
    }
    return session.abort() == kvmem::AbortResult::SessionInvalidated && !m.stamp_.valid;
 }
 static void cancel(KvmemMemory& m){kvmem::MemorySession s(m.shared_from_this());s.prepare(m.stamp_,{0,2,3},m.mandatory(),{m.options_.budget,m.options_.reserve,uint64_t(m.capacity()),m.host_entitlement()});s.advance();s.advance();s.abort();}
 static bool stale(KvmemMemory& m){
  kvmem::MemorySession s(m.shared_from_this());
  s.prepare(m.stamp_,m.resident_,m.mandatory(),{m.options_.budget,m.options_.reserve,uint64_t(m.capacity()),m.host_entitlement()});
  s.advance();s.advance();m.invalidate();
  try {while(s.advance()!=kvmem::MemoryPhase::Ready){}s.publish();}catch(const kvmem::MemoryError&){s.abort();return true;}
  return false;
 }
 static void fail(KvmemMemory& m,const char* stage="history_restore"){m.fault_=stage;m.fault_used_=false;}
 static auto account(KvmemMemory& m){return m.storage_;}
 static void cold(KvmemMemory& m){m.storage_->trim(0);}
}; }
void check(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
int main(int argc,char** argv){try{
 check(argc==2 || (argc==3 && std::strcmp(argv[2],"--q8")==0),"MODEL [--q8] required"); Options o;if(argc==3)o.kv_format=KvFmt::kQ8_0;o.model=argv[1];o.max_context=1024;o.threads=8;o.stage_mib=512;o.prompt_batch=64;o.draft=false;o.window=1;o.graphs=false;o.vram_reserve_mib=512;o.freeze_experts=true;
 o.memory.sink=32;o.memory.recent=32;o.memory.budget=256;o.memory.reserve=64;o.memory.host_mib=1024;o.memory.verify=true;o.memory.disk_mib=1024;o.memory.disk_path="snapshot-test-ssd";
 std::shared_ptr<kvmem::HostKvStorage> account;std::weak_ptr<kvmem::SealedKvBlock> weak; {
 auto e=Engine::open(o);auto& m=e->memory();account=KvmemTestAccess::account(m);std::vector<int32_t> tokens(97,100);
 check(e->read(tokens.data(),64),"read 64");auto a=m.checkpoint();auto bytes_a=KvmemTestAccess::kv(m);auto saved=a.kv->read();weak=a.kv->blocks()[0];
 check(e->read(tokens.data()+64,17),"read 17");auto b=m.checkpoint();
 {
    const auto lhs = a.state_record.lease();
    const auto rhs = b.state_record.lease();
    check(lhs.data() && rhs.data(), "expected resident native state before trim");
    size_t unchanged = 0;
    for (size_t offset = 0; offset < a.state_size(); offset += 4096) {
        const auto bytes = std::min<size_t>(4096, a.state_size() - offset);
        if (std::memcmp(lhs.data()+offset,rhs.data()+offset,bytes)==0) unchanged += bytes;
    }
    std::cout << "STATE_APPEND_PROBE bytes=" << a.state_size() << " identical_4k_bytes=" << unchanged << "\n";
 }
 check(a.kv->blocks()[0]==b.kv->blocks()[0] && a.kv->blocks()[1]==b.kv->blocks()[1],"complete origins not shared");
 check(e->read(tokens.data()+81,16),"read 16");auto c=m.checkpoint();
 check(b.kv->blocks()[2]!=c.kv->blocks()[2],"growing tail shared");check(a.kv->read()==saved,"old source mutated");
 KvmemTestAccess::sparse(m);auto sparse=m.checkpoint();auto sparse_bytes=KvmemTestAccess::kv(m);
 KvmemTestAccess::cancel(m);check(a.kv->read()==saved,"cancel changed source");
 m.restore_prefix(sparse);check(KvmemTestAccess::kv(m)==sparse_bytes,"sparse restore differs");
 bool full=false;try{auto impossible=m.reserve_metadata(m.host_limit()+1);}catch(const kvmem::MemoryError&){full=true;}check(full,"capacity overflow admitted");
 m.restore_prefix(a);check(KvmemTestAccess::kv(m)==bytes_a,"old parent native KV differs");
 auto parked=m.park(a);auto branch=m.fork(parked);KvmemCheckpoint cp;cp.identity=a.identity;cp.identity.stamp.session=branch.identity.stamp.session;
 cp.kv=a.kv;cp.kv_versions=a.kv_versions;cp.mean_tail=a.mean_tail;cp.retrieval=a.retrieval;cp.resident=a.resident;cp.graph=a.graph;cp.feedback=a.feedback;cp.output_samples=a.output_samples;cp.saved_user_query=a.saved_user_query;cp.user_anchor_state=a.user_anchor_state;cp.output_q_ring=a.output_q_ring;cp.output_q_layers=a.output_q_layers;cp.last_recall_frontier=a.last_recall_frontier;cp.skipped_tool_turns=a.skipped_tool_turns;cp.shared_state=std::make_shared<KvmemCheckpoint>(std::move(a));
 KvmemTestAccess::cold(m);
 check(cp.state_size() && cp.state_root().state_record.resident_bytes()==0, "native state failed to migrate to SSD");
 m.enter(std::move(branch),cp);check(KvmemTestAccess::kv(m)==bytes_a,"cold fork native bytes differ");
 check(e->read(tokens.data(),17),"branch append");auto changed=m.checkpoint();check(cp.kv->read()==saved,"branch changed source");
 auto leaving=m.park(changed);auto again=m.fork(parked);cp.identity.stamp.session=again.identity.stamp.session;m.enter(std::move(again),cp);check(KvmemTestAccess::kv(m)==bytes_a,"old parent after edit differs");
 KvmemTestAccess::fail(m);bool failed=false;try{m.restore_prefix(cp);}catch(const kvmem::MemoryError&){failed=true;}check(failed,"fault not injected");check(cp.kv->read()==saved,"failed restore changed source");
 e->reset();auto retry=m.fork(parked);cp.identity.stamp.session=retry.identity.stamp.session;m.enter(std::move(retry),cp);check(KvmemTestAccess::kv(m)==bytes_a,"restore retry differs");
 for (bool pressure : {false,true}) {
    KvmemTestAccess::cold(m);
    check(cp.state_root().state_record.resident_bytes()==0,"expected cold state for failure test");
    bool rejected = false;
    {
        auto remaining = account->capacity_bytes()-account->charged_bytes();
        auto reservation = account->reserve(pressure ? remaining : 0);
        if (!pressure) KvmemTestAccess::fail(m,"state_read");
        try { m.restore_prefix(cp); }
        catch (const kvmem::MemoryError& error) {
            rejected = pressure ? error.code()==kvmem::MemoryErrorCode::BudgetExceeded :
                                  std::string(error.what()).find("state_read")!=std::string::npos;
        }
    }
    check(rejected && !m.stamp().valid,"cold restore failure was not isolated");
    check(cp.kv->read()==saved,"cold restore failure changed the published source");
    e->reset();
    auto next=m.fork(parked);
    cp.identity.stamp.session=next.identity.stamp.session;
    m.enter(std::move(next),cp);
    check(KvmemTestAccess::kv(m)==bytes_a,"cold state retry differs");
 }
 check(KvmemTestAccess::cancel_partial_restore(m),"partial restore cancellation did not invalidate the view");
 check(cp.kv->read()==saved,"partial restore cancellation changed the published source");
 e->reset();
 auto after_cancel=m.fork(parked);
 cp.identity.stamp.session=after_cancel.identity.stamp.session;
 m.enter(std::move(after_cancel),cp);
 check(KvmemTestAccess::kv(m)==bytes_a,"retry after partial restore cancellation differs");
 check(KvmemTestAccess::stale(m),"stale completion published");check(cp.kv->read()==saved,"stale completion changed source");
 e->reset();auto fresh=m.fork(parked);cp.identity.stamp.session=fresh.identity.stamp.session;m.enter(std::move(fresh),cp);check(KvmemTestAccess::kv(m)==bytes_a,"stale completion lost recovery source");
 {
    // Cancel recovery after invalidation: advance GPU KV and recurrent/SWA state
    // past the checkpoint, invalidate the session (as an interrupted Engine::read()
    // does), verify restore_prefix refuses the invalid stamp, and verify
    // recover_checkpoint() rebuilds exclusively from the immutable checkpoint
    // (including cold SSD state) with byte-exact continuation and host cleanup.
    auto clean_cp = m.checkpoint();
    const auto bytes_at_64 = m.active_host_bytes();
    check(e->read(tokens.data()+64, 17), "reference continuation before cancel");
    const auto expected_after_17 = KvmemTestAccess::kv(m);
    m.restore_prefix(clean_cp);
    check(KvmemTestAccess::kv(m) == bytes_a, "pre-cancel restore differs");
    check(e->read(tokens.data()+64, 17), "chunk beyond checkpoint");
    check(e->read(tokens.data()+81, 16), "dirty suffix before invalidate");
    m.invalidate();
    check(!m.stamp().valid, "invalidation did not clear valid stamp");
    bool rejected_restore = false;
    try { m.restore_prefix(clean_cp); } catch (const kvmem::MemoryError&) { rejected_restore = true; }
    check(rejected_restore, "restore_prefix accepted an invalidated session");
    KvmemTestAccess::cold(m);
    m.recover_checkpoint(clean_cp);
    check(m.stamp().valid && m.stamp().frontier == 64 && e->pos() == 64, "recover_checkpoint did not restore frontier");
    check(m.active_host_bytes() == bytes_at_64, "recover_checkpoint leaked post-checkpoint host payload");
    check(KvmemTestAccess::kv(m) == bytes_a, "recover_checkpoint KV view differs");
    check(e->read(tokens.data()+64, 17), "post-recovery continuation failed");
    check(KvmemTestAccess::kv(m) == expected_after_17, "post-recovery continuation differs from clean run");
    m.invalidate();
    KvmemTestAccess::fail(m, "cancel_recover");
    bool recover_failed = false;
    try { m.recover_checkpoint(clean_cp); } catch (const kvmem::MemoryError&) { recover_failed = true; }
    check(recover_failed && !m.stamp().valid, "cancel_recover fault was not isolated");
    check(clean_cp.kv->read() == saved, "cancel_recover fault mutated checkpoint source");
    e->reset();
    check(m.stamp().valid && m.stamp().frontier == 0 && m.active_host_bytes() == 0,
          "reset fallback after failed cancel recovery did not release active host payload");
 }
 std::cout<<"PASS complete origins, private tail, exact old-parent native KV, cold fork, branch edit, cancel recovery; disk_reads="<<m.io_stats().read_bytes<<"\n";}check(weak.expired(),"origin remained alive");check(account->charged_bytes()==0 && account->disk_bytes()==0,"snapshot resources leaked");std::cout<<"PASS final resource release\n";return 0;
}catch(const std::exception& x){std::cerr<<x.what()<<'\n';return 1;}}
