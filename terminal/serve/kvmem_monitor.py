"""Read-only KVMem monitor schema; no prompts, answers or reasoning are exposed."""
import math
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager


@contextmanager
def media_preparation(service, has_media):
    """Expose slow image preparation without changing native execution or timing."""
    service.embeddings.kvmem_monitor_id = None
    if not has_media or not getattr(service, 'kvmem_monitor_gpu_uuid', None):
        yield
        return
    key = uuid.uuid4().hex[:12]
    service.embeddings.kvmem_monitor_id = key
    row = {'kvmem_monitor_id': key, 'started': time.time(), 'has_media': True, 'preparing_media': True}
    with service.status_lock:
        if not hasattr(service, 'kvmem_media_preparing'):
            service.kvmem_media_preparing = {}
        service.kvmem_media_preparing[key] = row
    try:
        yield
    finally:
        with service.status_lock:
            service.kvmem_media_preparing.pop(key, None)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def execution(service):
    device = getattr(service, 'kvmem_monitor_gpu_uuid', None)
    return {'mode': 'single', 'monitor_devices': [{'uuid': device}]} if device else {}


class StorageLog:
    """Bounded incremental reads of native counters, including partial log lines."""
    def __init__(self):
        self.lock = threading.Lock()
        self.key = None
        self.pos = 0
        self.values = {}
        self.sampled_at_ms = None

    def poll(self, engine):
        path, start = getattr(engine, 'log_path', None), getattr(engine, 'log_start', 0) or 0
        if not path:
            return {}
        with self.lock:
            if self.key != (path, start):
                self.key, self.pos, self.values = (path, start), start, {}
                self.sampled_at_ms = None
            try:
                size = os.path.getsize(path)
                if size < self.pos:
                    self.pos, self.values = 0, {}
                    self.sampled_at_ms = None
                skipped = size - self.pos > 262144
                self.pos = max(self.pos, size - 262144)
                with open(path, 'rb') as stream:
                    stream.seek(self.pos)
                    data = stream.read(min(262144, size - self.pos))
            except OSError:
                return dict(self.values)
            end = data.rfind(b'\n') + 1
            self.pos += end
            lines = data[:end].decode('utf-8', 'replace').splitlines()
            for line in lines[1:] if skipped else lines:
                if line.startswith(('KVMEM_STORAGE ', 'KVMEM_SESSIONS ', 'KVMEM_SHARED ')):
                    self.values.update({k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)})
                    self.sampled_at_ms = time.time() * 1000
            return dict(self.values)


def snapshot(service):
    now = time.time()
    with service.status_lock:
        live = [(dict(st), list(rate)) for st, rate in service.live_reqs.values()]
        if not live and service.status.get('busy'):
            live = [(dict(service.status), list(service.rate))]
        live.extend((dict(st), []) for st in getattr(service, 'kvmem_media_preparing', {}).values())
        history = list(service.history)
        totals = dict(service.totals)
        queued = service.status.get('queued', 0)
        reuse=(dict(service.kvmem_reuse_totals)
               if getattr(service,'kvmem_reuse_generation',None)==(id(service.engine),getattr(service.engine,'gen',0)) else {})
    active = []
    solo = not getattr(service.engine, 'batch', 0)
    for st, rate in live:
        started = st.get('started', now)
        generating = st.get('first_token') is not None
        count = st.get('generated', 0)
        preparing = bool(st.get('preparing_media'))
        tracked = bool(st.get('_kvmem_prefill_tracked'))
        fallback_solo = solo and not preparing and not tracked
        progress = getattr(service.engine, 'progress', None) if fallback_solo else None
        prompt_processed = (
            None if preparing
            else st['prompt_processed_tokens'] if number(st.get('prompt_processed_tokens'))
            else progress[0] if isinstance(progress, tuple) and len(progress) >= 2 and number(progress[0])
            else None
        )
        prefill_elapsed_ms = (
            None if preparing
            else st['prefill_elapsed_ms'] if number(st.get('prefill_elapsed_ms'))
            else getattr(service.engine, 'progress_ms', None) if fallback_solo and prompt_processed is not None
            else None
        )
        cached_tokens = st.get('actual_cached_tokens')
        if cached_tokens is None and not preparing:
            if number(st.get('prefill_reused_tokens')):
                cached_tokens = st['prefill_reused_tokens']
            elif fallback_solo and (generating or prompt_processed is not None):
                cached_tokens = getattr(service.engine, 'reused', None)
        prefill_ms = (
            None if preparing
            else st['prefill_elapsed_ms'] if number(st.get('prefill_elapsed_ms'))
            else getattr(service.engine, 'progress_ms', None) if fallback_solo
            else None
        )
        prefill_tps = (
            None if preparing
            else st['prefill_tps'] if number(st.get('prefill_tps'))
            else getattr(service.engine, 'prefill_tok_s_mean', None) if fallback_solo
            else None
        )
        prefill_compute_ms = (
            None if preparing
            else st['prefill_compute_ms'] if number(st.get('prefill_compute_ms'))
            else getattr(service.engine, 'progress_compute_ms', None) if fallback_solo and prompt_processed is not None
            else None
        )
        kvmem_ms = (
            None if preparing
            else st['kvmem_ms'] if number(st.get('kvmem_ms'))
            else getattr(service.engine, 'progress_kvmem_ms', None) if fallback_solo and prompt_processed is not None
            else None
        )
        active.append({'id': st.get('kvmem_monitor_id', str(started)),
                       'client_request_id': st.get('kvmem_client_request_id'),
                       'started_at_ms': started * 1000, 'elapsed_ms': max(0, (now-started)*1000),
                       'status': 'generating' if generating else 'reading', 'phase': st.get('phase'),
                       'has_media': bool(st.get('has_media')),
                       'endpoint': 'generation', 'prompt_tokens': st.get('prompt_tokens'),
                       'prompt_processed_tokens': prompt_processed,
                       'prefill_elapsed_ms': prefill_elapsed_ms,
                       'prefill_compute_ms': prefill_compute_ms,
                       'kvmem_ms': kvmem_ms,
                       'generated_tokens': count,
                       'cached_tokens': cached_tokens,
                       'planned_cached_tokens': st.get('planned_cached_tokens'),
                       'actual_cached_tokens': st.get('actual_cached_tokens'),
                       'cache_source': st.get('cache_source'),
                       'cache_semantics_revision': st.get('cache_semantics_revision'),
                       'restore_path': st.get('restore_path'),
                       'limit': st.get('max_tokens'),
                       'ttft_ms': (st['first_token']-started)*1000 if generating else None,
                       'ttft_scope': 'execution',
                       'prefill_ms': prefill_ms,
                       'decode_tps': service._rate_of(st, rate) if generating and count > 1 else None,
                       'decode_tps_mean': count / max(1e-6, now-st['first_token']) if generating and count > 1 else None,
                       'prefill_tps': prefill_tps})
    recent = []
    for row in reversed(history):
        started = row['time']
        generated = row.get('output_tokens')
        read, ms = row.get('prompt_read'), row.get('prompt_ms')
        compute_ms = row.get('prefill_compute_ms')
        finish = row.get('finish')
        recent.append({'id': row.get('kvmem_monitor_id') or str(started),
                       'client_request_id': row.get('kvmem_client_request_id'),
                       'started_at_ms': started*1000, 'elapsed_ms': row.get('duration_s', 0)*1000,
                       'status': 'error' if finish == 'error' else 'disconnected' if finish in ('disconnect', 'cancelled', 'cancel') else 'completed',
                       'finish_reason': finish, 'finish_phase': row.get('finish_phase'),
                       'ttft_ms': row.get('ttft_ms'), 'ttft_scope': 'execution',
                       'prefill_ms': ms, 'prompt_new_tokens': read,
                       'prefill_compute_ms': compute_ms if number(compute_ms) else None,
                       'prefill_compute_tps': read*1000/compute_ms if number(read) and number(compute_ms) and compute_ms > 0 else None,
                       'kvmem_ms': row.get('kvmem_ms') if number(row.get('kvmem_ms')) else None,
                       'kvmem_restore_ms': row.get('kvmem_restore_ms') if number(row.get('kvmem_restore_ms')) else None,
                       'kvmem_paging_ms': row.get('kvmem_paging_ms') if number(row.get('kvmem_paging_ms')) else None,
                       'kvmem_checkpoint_ms': row.get('kvmem_checkpoint_ms') if number(row.get('kvmem_checkpoint_ms')) else None,
                       'kvmem_recall_ms': row.get('kvmem_recall_ms') if number(row.get('kvmem_recall_ms')) else None,
                       'drafts_offered': row.get('drafts_offered'), 'drafts_accepted': row.get('drafts_accepted'),
                       'expert_hit_rate': row.get('hit_rate'),
                       'endpoint': 'generation', 'limit': row.get('kvmem_monitor_limit'),
                       'prompt_tokens': row.get('prompt_tokens'),
                       'cached_tokens': row.get('actual_cached_tokens') if number(row.get('actual_cached_tokens')) else row.get('reused'),
                       'planned_cached_tokens': row.get('planned_cached_tokens'),
                       'actual_cached_tokens': row.get('actual_cached_tokens'),
                       'cache_source': row.get('cache_source'),
                       'cache_semantics_revision': row.get('cache_semantics_revision'),
                       'restore_path': row.get('restore_path'),
                       'generated_tokens': generated,
                       'decode_tps': 0 if number(generated) and generated <= 1 else row.get('decode_tok_s'),
                       'decode_tps_mean': 0 if number(generated) and generated <= 1 else row.get('decode_tok_s'),
                       'prefill_tps': read*1000/ms if number(read) and number(ms) and ms > 0 else None})
    telemetry = getattr(service, 'telemetry', None)
    tel = telemetry.snapshot() if telemetry else {}
    raw, static = tel.get('now', {}), tel.get('static', {})
    device = getattr(service, 'kvmem_monitor_gpu_uuid', None)
    gpu = {'uuid': device, 'name': static.get('gpu_name')}
    for target, source in {'utilization_percent':'gpu_util', 'used_bytes':'gpu_mem_used',
                           'total_bytes':'gpu_mem_total', 'temperature_c':'gpu_temp', 'power_w':'gpu_power',
                           'pcie_generation':'gpu_pcie_gen', 'pcie_width':'gpu_pcie_width'}.items():
        gpu[target] = raw.get(source)
    rx = raw.get('gpu_pcie_rx_mb')
    gpu['pcie_rx_bytes_per_second'] = rx*1048576 if number(rx) else None
    hardware = {'sampled_at_ms': tel.get('sampled_at_ms'), 'cpu_percent': raw.get('cpu'),
                'ram_used_bytes': raw.get('ram_used'), 'ram_total_bytes': raw.get('ram_total'),
                'ram_available_bytes': raw['ram_total']-raw['ram_used'] if number(raw.get('ram_total')) and number(raw.get('ram_used')) else None,
                'system_disk_read_bytes_per_second': raw['disk_read_mb']*1048576 if number(raw.get('disk_read_mb')) else None,
                'gpus': [gpu] if device else []}
    counters = service.kvmem_monitor_log.poll(service.engine)
    info = getattr(service.engine, 'info', {}) or {}
    usage = {target: counters.get(source) for target, source in {
        'host_payload_bytes':'host_bytes', 'disk_payload_bytes':'disk_bytes',
        'disk_read_bytes':'read_bytes', 'disk_written_bytes':'written_bytes',
        'logical_payload_bytes':'logical_payload_bytes', 'physical_payload_bytes':'physical_payload_bytes',
        'sharing_credit_bytes':'sharing_credit_bytes', 'shared_forks':'shared_forks',
        'logical_state_bytes':'logical_state_bytes', 'physical_state_bytes':'physical_state_bytes',
        'state_sharing_credit_bytes':'state_sharing_credit_bytes', 'state_references':'state_references'}.items()}
    usage.update(sampled_at_ms=service.kvmem_monitor_log.sampled_at_ms,
                 sampling_scope='request_end_all_native_sequences' if counters.get('scope_version')==2 else 'request_end',
                 host_payload_budget_bytes=int(info.get('kvmem_host_mib', 0))*1048576,
                 disk_payload_budget_bytes=int(info.get('kvmem_disk_mib', 0))*1048576,
                 retained_sessions=counters.get('parked_groups',counters.get('parked')) if solo or counters.get('scope_version')==2 else None,
                 retained_records=counters.get('parked') if solo or counters.get('scope_version')==2 else None,
                 history_evictions=counters.get('evictions') if solo or counters.get('scope_version')==2 else None,
                 history_hits=reuse['own']+reuse['shared'] if reuse else counters.get('restores') if solo else None,
                 own_history_hits=reuse.get('own'),shared_history_hits=reuse.get('shared'),history_misses=reuse.get('miss'))
    if info.get('ssd') in (0, '0'):
        usage.update(disk_payload_bytes=0, disk_read_bytes=0, disk_written_bytes=0)
    return {'schema_version': 1, 'backend': 'polystrata', 'server_instance': str(service.started_at),
            'sampled_at_ms': now*1000, 'active': active, 'recent': recent, 'queued_count': queued,
            'dropped_records': max(0, totals.get('requests', 0)-len(history)),
            'hardware': hardware, 'kvmem': usage}
