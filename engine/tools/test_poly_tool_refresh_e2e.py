#!/usr/bin/env python3
"""End-to-end GPU test for PolyStrata KVMem ToolRefresh + fork persistence + user-anchor protection.

Reproduces and verifies the full engine lifecycle on a real strata-poly --serve process:
  1. Turn 1 (full_prefix=true, PassiveCaptureKind::UserTask, 512-token user span through Engine::read())
     saves saved_user_query_ (64 subsampled rows) and records Endpoint checkpoint.
  2. Turn 1.5 (short unrelated 128-token title request) forces Turn 1 to park.
  3. Turn 2 (tool continuation) resumes Turn 1 via source=shared (KvmemHistory::fork + enter +
     restore_prefix + truncate_catalog) and preserves saved_user_query_ (user_rows=64).
  4. Turn 3 (tool continuation crossing capacity) triggers ToolRefresh with
     user_rows=64 and w=0.67/0.33/0.00 (no user_rows=0 regression).
  5. Turn 4 (synthetic role=user notification with user_anchor=0, e.g. <task-notification>)
     still runs turn-level recall (replay=1) while keeping the original 64-row saved_user_query_.
  6. Turn 6 (4-token ultra-short user confirmation) keeps the 64-row anchor untouched;
     Turn 7 (16-token short follow-up) merges 48 old + 16 new = 64 rows;
     Turn 8 (48-token new user turn against established primary) stages a 32-row candidate
     without wiping the 64-row primary, preserved across Turn 9 ToolRefresh and Turn 10 forks=2.
  7. Invalid user_anchor=2 is rejected with ERR bad request.

Usage:
    python engine/tools/test_poly_tool_refresh_e2e.py --exe PATH/strata-poly.exe --model PATH/model.gguf
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time


class PolyClient:
    """Minimal line-protocol driver for strata-poly --serve."""

    def __init__(self, exe: str, args: list[str], ready_timeout: float = 180.0, env_extra: dict[str, str] | None = None):
        cmd = [exe, "--serve", *args]
        self.cmd = cmd
        env = dict(os.environ)
        env["STRATA_FREEZE_EXPERTS"] = "1"
        env["KVMEM_POLY_SESSION_METRICS"] = "1"
        env["KVMEM_POLY_TOOL_REFRESH"] = "prefill"
        env["KVMEM_POLY_TOOL_REFRESH_MIN_SWAP"] = "0"
        env["KVMEM_POLY_TOOL_REFRESH_TRACE"] = "1"
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.out_q: queue.Queue[str | None] = queue.Queue()
        self.stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._t_out = threading.Thread(target=self._pump_stdout, daemon=True)
        self._t_err = threading.Thread(target=self._pump_stderr, daemon=True)
        self._t_out.start()
        self._t_err.start()
        deadline = time.monotonic() + ready_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise TimeoutError(f"Engine did not emit READY within {ready_timeout}s\n{self.stderr_tail()}")
            line = self.out_q.get(timeout=rem)
            if line is None:
                self.close()
                raise RuntimeError(f"Engine exited before READY (rc={self.proc.returncode})\n{self.stderr_tail()}")
            if line.startswith("READY "):
                break

    def _pump_stdout(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.out_q.put(line.rstrip("\r\n"))
        self.out_q.put(None)

    def _pump_stderr(self):
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            with self._stderr_lock:
                self.stderr_lines.append(line.rstrip("\r\n"))

    def stderr_mark(self) -> int:
        with self._stderr_lock:
            return len(self.stderr_lines)

    def stderr_since(self, mark: int) -> list[str]:
        with self._stderr_lock:
            return list(self.stderr_lines[mark:])

    def stderr_tail(self, n: int = 50) -> str:
        with self._stderr_lock:
            return "\n".join(self.stderr_lines[-n:])

    def gen(self, ids: list[int], max_new: int, keys: str = "", timeout: float = 180.0) -> dict:
        mark = self.stderr_mark()
        csv = ",".join(str(x) for x in ids)
        cmd = f"GEN {max_new} {keys} {csv}" if keys else f"GEN {max_new} {csv}"
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        tokens: list[int] = []
        cache_reuse: dict[str, str] = {}
        err: str | None = None
        done: dict | None = None
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"GEN timed out after {timeout}s\n{self.stderr_tail()}")
            line = self.out_q.get(timeout=rem)
            if line is None:
                raise RuntimeError(f"Engine exited during GEN\n{self.stderr_tail()}")
            if line.startswith("ERR "):
                err = line[4:]
                break
            if line.startswith("CACHE_REUSE "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    cache_reuse[k] = v
            elif line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                parts = line.split()
                done = {"generated": int(parts[1]), "prompt": int(parts[2]), "finish": parts[5], "reused": int(parts[8])}
                break
        time.sleep(0.05)
        return {"err": err, "done": done, "tokens": tokens, "cache_reuse": cache_reuse, "stderr": self.stderr_since(mark)}

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()


def require_match(lines: list[str], pattern: str, label: str) -> str:
    for line in lines:
        if re.search(pattern, line):
            return line
    raise AssertionError(f"Missing expected log for {label}: /{pattern}/\nCaptured stderr:\n" + "\n".join(lines))


def make_tokens(length: int, seed: int) -> list[int]:
    # Safe printable-ish token IDs well inside Qwen3.5 / Qwen4 / Gemma vocabularies.
    return [1000 + ((seed * 131 + i * 17) % 15000) for i in range(length)]


def run_suite(exe: str, model: str, extra_args: list[str]) -> None:
    args = [
        "--model", model,
        "--max-context", "4096",
        "--prompt-batch", "512",
        "--window", "1",
        "--no-draft",
        "--lookup", "0",
        "--prompt-cache", "0",
        "--conversation-cache-mib", "0",
        "--conversation-cache-slots", "0",
        "--kvmem-budget", "512",
        "--kvmem-gen-reserve", "128",
        "--kvmem-block-tokens", "32",
        "--kvmem-sink-tokens", "64",
        "--kvmem-host-mib", "2048",
        "--kvmem-query-max-tokens", "512",
        "--kvmem-query-replay-max-tokens", "1024",
        "--kvmem-history-reuse",
        "--kvmem-sessions", "2",
        *extra_args,
    ]
    client = PolyClient(exe, args)
    try:
        # Build a realistic growing conversation that preserves generated assistant tokens across
        # source=own turns, with intentional parked-session fork (Turn 2, forks=1) and live prefix
        # rollback fork (Turn 10, forks=2).
        conv = make_tokens(580, seed=7)
        title_ids = make_tokens(128, seed=99)

        # Turn 1: full_prefix=true (580 <= 640), 512-token UserTask passive capture via Engine::read().
        r1 = client.gen(conv, 4, "temperature=0 query_begin=60 query_end=572")
        assert r1["err"] is None, f"Turn 1 error: {r1['err']}"
        require_match(r1["stderr"], r"KVMEM_QUERY source=resident recall=0 query_begin=60 query_end=572\b", "Turn 1 resident")
        line = require_match(
            r1["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=initial_anchor source=passive_user_task query_begin=60 query_end=572 total_rows=512 kept_rows=0 new_rows=64 saved_rows=64\b",
            "Turn 1 passive UserTask capture",
        )
        print(f"[PASS] Turn 1 passive capture: {line}")
        turn1_endpoint = len(conv) - 1

        # Turn 1.5: short unrelated auto-title request triggers parking Turn 1.
        r_title = client.gen(title_ids, 2, "temperature=0 query_begin=32 query_end=120")
        assert r_title["err"] is None, f"Turn 1.5 error: {r_title['err']}"
        require_match(r_title["stderr"], r"KVMEM_SESSIONS parked=1\b", "Turn 1 parked by title request")
        print("[PASS] Turn 1.5 parked Turn 1 session")

        # Turn 2: tool continuation extending Turn 1 -> source=shared forks=1 + enter.
        conv = conv + r1["tokens"] + make_tokens(16, seed=11)
        r2 = client.gen(conv, 2, "temperature=0 query_begin=0 query_end=0")
        assert r2["err"] is None, f"Turn 2 error: {r2['err']}"
        require_match(r2["stderr"], rf"KVMEM_HISTORY source=shared restored_tokens={turn1_endpoint} forks=1\b", "Turn 2 shared fork")
        restore_line = require_match(
            r2["stderr"],
            rf"KVMEM_TOOL_REFRESH_RESTORE stage=enter frontier={turn1_endpoint} user_rows=64\b",
            "Turn 2 enter retained user_rows=64",
        )
        print(f"[PASS] Turn 2 source=shared fork+enter: {restore_line}")

        # Turn 3: source=own tool continuation crosses capacity (> 640) -> ToolRefresh MUST see user_rows=64!
        conv = conv + r2["tokens"] + make_tokens(160, seed=13)
        r3 = client.gen(conv, 2, "temperature=0 query_begin=0 query_end=0")
        assert r3["err"] is None, f"Turn 3 error: {r3['err']}"
        require_match(r3["stderr"], r"KVMEM_REUSE .* source=own\b", "Turn 3 continues as source=own")
        tr3 = require_match(
            r3["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*tool_rows=96 user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b",
            "Turn 3 ToolRefresh preserves user_rows=64 after fork",
        )
        print(f"[PASS] Turn 3 ToolRefresh post-fork: {tr3}")

        # Turn 4: synthetic role=user notification (user_anchor=0, e.g. <task-notification>, 96 tokens <= gen_reserve 128)
        # still runs turn-level recall (replay=1) but MUST NOT overwrite saved_user_query_!
        conv = conv + r3["tokens"] + make_tokens(8, seed=17)
        q4_begin = len(conv)
        conv = conv + make_tokens(96, seed=19)
        q4_end = len(conv)
        conv = conv + make_tokens(4, seed=23)
        r4 = client.gen(conv, 2, f"temperature=0 query_begin={q4_begin} query_end={q4_end} user_anchor=0")
        assert r4["err"] is None, f"Turn 4 error: {r4['err']}"
        require_match(r4["stderr"], r"KVMEM_QUERY replay=1\b", "Turn 4 synthetic notification turn-level replay")
        ua4 = require_match(
            r4["stderr"],
            rf"KVMEM_USER_ANCHOR action=keep reason=synthetic_user_message source=query_probe query_begin={q4_begin} query_end={q4_end} total_rows=96 kept_rows=64 new_rows=0 saved_rows=64\b",
            "Turn 4 synthetic notification keeps original anchor",
        )
        print(f"[PASS] Turn 4 synthetic user_anchor=0: {ua4}")

        # Turn 5: tool continuation verifies original 64-row anchor still active.
        conv = conv + r4["tokens"] + make_tokens(140, seed=29)
        r5 = client.gen(conv, 2, "temperature=0 query_begin=0 query_end=0")
        assert r5["err"] is None, f"Turn 5 error: {r5['err']}"
        tr5 = require_match(
            r5["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b",
            "Turn 5 ToolRefresh still has 64 user_rows after synthetic notification",
        )
        print(f"[PASS] Turn 5 post-synthetic ToolRefresh: {tr5}")

        # Turn 6: ultra-short 4-token real user confirmation ("继续"/"ok") keeps existing 64-row anchor.
        conv = conv + r5["tokens"] + make_tokens(6, seed=31)
        q6_begin = len(conv)
        conv = conv + make_tokens(4, seed=37)
        q6_end = len(conv)
        conv = conv + make_tokens(4, seed=41)
        r6 = client.gen(conv, 2, f"temperature=0 query_begin={q6_begin} query_end={q6_end}")
        assert r6["err"] is None, f"Turn 6 error: {r6['err']}"
        require_match(r6["stderr"], r"KVMEM_QUERY replay=1\b", "Turn 6 replay")
        ua6 = require_match(
            r6["stderr"],
            rf"KVMEM_USER_ANCHOR action=keep reason=short_user_turn source=query_probe query_begin={q6_begin} query_end={q6_end} total_rows=4 kept_rows=64 new_rows=0 saved_rows=64\b",
            "Turn 6 short confirmation keeps anchor",
        )
        print(f"[PASS] Turn 6 ultra-short confirmation: {ua6}")

        # Turn 7: short 16-token follow-up merges 48 old + 16 new = 64 rows.
        conv = conv + r6["tokens"] + make_tokens(6, seed=43)
        q7_begin = len(conv)
        conv = conv + make_tokens(16, seed=47)
        q7_end = len(conv)
        conv = conv + make_tokens(4, seed=53)
        r7 = client.gen(conv, 2, f"temperature=0 query_begin={q7_begin} query_end={q7_end}")
        assert r7["err"] is None, f"Turn 7 error: {r7['err']}"
        require_match(r7["stderr"], r"KVMEM_QUERY replay=1\b", "Turn 7 replay")
        ua7 = require_match(
            r7["stderr"],
            rf"KVMEM_USER_ANCHOR action=merge reason=short_followup_merge source=query_probe query_begin={q7_begin} query_end={q7_end} total_rows=16 kept_rows=48 new_rows=16 saved_rows=64\b",
            "Turn 7 short follow-up merges anchor",
        )
        print(f"[PASS] Turn 7 short follow-up merge: {ua7}")

        # Turn 8: substantial 48-token new user turn against an established 64-row primary
        # stages as a 32-row candidate instead of wiping primary (user_max_candidates=3 default).
        conv = conv + r7["tokens"] + make_tokens(6, seed=59)
        q8_begin = len(conv)
        conv = conv + make_tokens(48, seed=61)
        q8_end = len(conv)
        conv = conv + make_tokens(4, seed=67)
        r8 = client.gen(conv, 2, f"temperature=0 query_begin={q8_begin} query_end={q8_end}")
        assert r8["err"] is None, f"Turn 8 error: {r8['err']}"
        require_match(r8["stderr"], r"KVMEM_QUERY replay=1\b", "Turn 8 replay")
        ua8 = require_match(
            r8["stderr"],
            rf"KVMEM_USER_ANCHOR action=stage_candidate reason=stage_candidate source=query_probe query_begin={q8_begin} query_end={q8_end} total_rows=48 kept_rows=64 new_rows=32 saved_rows=64 layers=\d+ candidates=1\b",
            "Turn 8 stages candidate while preserving primary",
        )
        print(f"[PASS] Turn 8 stage candidate: {ua8}")

        # Turn 9: subsequent ToolRefresh keeps primary 64-row anchor and evaluates candidate[0].
        conv = conv + r8["tokens"] + make_tokens(160, seed=71)
        r9 = client.gen(conv, 2, "temperature=0 query_begin=0 query_end=0")
        assert r9["err"] is None, f"Turn 9 error: {r9['err']}"
        require_match(r9["stderr"], r"KVMEM_REUSE .* source=own\b", "Turn 9 continues as source=own")
        tr9 = require_match(
            r9["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b.*user_cands=1\b",
            "Turn 9 ToolRefresh preserves primary 64 rows with 1 active candidate",
        )
        print(f"[PASS] Turn 9 ToolRefresh with primary+candidate: {tr9}")
        turn9_endpoint = len(conv) - 1
        turn9_prefix = list(conv[:turn9_endpoint])

        # Turn 10: live prefix rollback to Turn 9's Endpoint (discarding Turn 9's generated tokens ->
        # from_live source=shared forks=2), reproducing the 125K->132K rollback scenario and proving
        # primary (user_rows=64) + candidate (user_cands=1) survive forks=2!
        alt_branch = turn9_prefix + make_tokens(161, seed=211)
        r10 = client.gen(alt_branch, 2, "temperature=0 query_begin=0 query_end=0")
        assert r10["err"] is None, f"Turn 10 error: {r10['err']}"
        require_match(r10["stderr"], rf"KVMEM_HISTORY source=shared restored_tokens={turn9_endpoint} forks=2\b", "Turn 10 live rollback shared fork")
        require_match(
            r10["stderr"],
            rf"KVMEM_TOOL_REFRESH_RESTORE stage=enter frontier={turn9_endpoint} user_rows=64 .*user_cands=1\b",
            "Turn 10 enter retained user_rows=64 and user_cands=1 on forks=2",
        )
        tr10 = require_match(
            r10["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b.*user_cands=1\b",
            "Turn 10 ToolRefresh preserves primary+candidate after forks=2",
        )
        print(f"[PASS] Turn 10 forks=2 live rollback ToolRefresh: {tr10}")

        # Turn 11 (P0-1): Cold compaction / cache-eviction rebuild (source=miss -> reset()) with
        # messages[-1].role == "tool" (query_begin=0 query_end=0) and a long >1000-token compressed
        # summary user_anchor_begin=80 user_anchor_end=1380 (1300 tokens > query_max_tokens=512).
        # Single cold prefill must capture Head(256)->Tail(256)->ToolTail(96) in order, merge 32+32=64
        # rows into saved_user_query_, and immediately run ToolRefresh with user_rows=64 on Turn 1!
        compact_conv = make_tokens(1800, seed=907)
        r11 = client.gen(
            compact_conv,
            2,
            "temperature=0 query_begin=0 query_end=0 user_anchor_begin=80 user_anchor_end=1380",
        )
        assert r11["err"] is None, f"Turn 11 error: {r11['err']}"
        require_match(r11["stderr"], r"KVMEM_REUSE .* source=miss\b", "Turn 11 cold miss rebuild")
        ua11_head = require_match(
            r11["stderr"],
            r"KVMEM_USER_ANCHOR action=stage reason=fallback_head source=passive_fallback_user_anchor "
            r"head_begin=80 head_end=336 total_rows=256 head_rows=32 tail_rows=0 saved_rows=32\b",
            "Turn 11 fallback head stage",
        )
        ua11_merge = require_match(
            r11["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=fallback_head_tail source=passive_fallback_user_anchor "
            r"head_begin=80 head_end=336 tail_begin=1124 tail_end=1380 head_rows=32 tail_rows=32 saved_rows=64\b",
            "Turn 11 fallback head+tail merge",
        )
        tr11 = require_match(
            r11["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*tool_rows=96 user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b",
            "Turn 11 immediate ToolRefresh with user_rows=64",
        )
        print(f"[PASS] Turn 11 cold compaction head stage: {ua11_head}")
        print(f"[PASS] Turn 11 cold compaction head+tail merge: {ua11_merge}")
        print(f"[PASS] Turn 11 cold compaction immediate ToolRefresh: {tr11}")

        # Turn 12: Subsequent source=own tool continuation carrying the same user_anchor_begin/end
        # must ignore fallback (already has saved_user_query_, zero overwrite / zero extra capture).
        compact_conv = compact_conv + r11["tokens"] + make_tokens(160, seed=911)
        r12 = client.gen(
            compact_conv,
            2,
            "temperature=0 query_begin=0 query_end=0 user_anchor_begin=80 user_anchor_end=1380",
        )
        assert r12["err"] is None, f"Turn 12 error: {r12['err']}"
        require_match(r12["stderr"], r"KVMEM_REUSE .* source=own\b", "Turn 12 continues compacted session as source=own")
        assert not any("KVMEM_USER_ANCHOR" in ln for ln in r12["stderr"]), (
            "Turn 12 should ignore user_anchor_begin/end when saved_user_query_ already exists:\n"
            + "\n".join(r12["stderr"])
        )
        tr12 = require_match(
            r12["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*tool_rows=96 user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b",
            "Turn 12 post-compaction source=own ToolRefresh retains user_rows=64",
        )
        print(f"[PASS] Turn 12 post-compaction source=own ignores fallback: {tr12}")

        # Turn 13: Cold rebuild with medium user_anchor (<= query_max_tokens=512) uses single fallback window.
        medium_conv = make_tokens(1000, seed=953)
        r13 = client.gen(
            medium_conv,
            2,
            "temperature=0 query_begin=0 query_end=0 user_anchor_begin=60 user_anchor_end=360",
        )
        assert r13["err"] is None, f"Turn 13 error: {r13['err']}"
        require_match(r13["stderr"], r"KVMEM_REUSE .* source=miss\b", "Turn 13 cold miss")
        ua13 = require_match(
            r13["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=fallback_single source=passive_fallback_user_anchor "
            r"query_begin=60 query_end=360 total_rows=300 head_rows=64 tail_rows=0 saved_rows=64\b",
            "Turn 13 single fallback window",
        )
        tr13 = require_match(
            r13["stderr"],
            r"KVMEM_QUERY source=tool_refresh mode=prefill recall=1 .*tool_rows=96 user_rows=64 asst_rows=0 w=0\.67/0\.33/0\.00\b",
            "Turn 13 single fallback ToolRefresh",
        )
        print(f"[PASS] Turn 13 single fallback anchor: {ua13}")
        print(f"[PASS] Turn 13 single fallback ToolRefresh: {tr13}")

        # Turn 14: Cold rebuild (source=miss) with trailing user_anchor=0 + query_begin/end AND user_anchors=
        # must still seed primary=64 from user_anchors= (instead of saved_rows=0) and keep 64 rows on query_probe!
        notif_cold = make_tokens(1800, seed=971)
        r14 = client.gen(
            notif_cold,
            2,
            "temperature=0 query_begin=1720 query_end=1792 user_anchor=0 user_anchors=80:1380",
        )
        assert r14["err"] is None, f"Turn 14 error: {r14['err']}"
        require_match(r14["stderr"], r"KVMEM_REUSE .* source=miss\b", "Turn 14 cold miss")
        require_match(
            r14["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=fallback_head_tail source=passive_fallback_user_anchor "
            r"head_begin=80 head_end=336 tail_begin=1124 tail_end=1380 head_rows=32 tail_rows=32 saved_rows=64\b",
            "Turn 14 cold rebuild with synthetic query still seeds 64-row primary",
        )
        ua14_keep = require_match(
            r14["stderr"],
            r"KVMEM_USER_ANCHOR action=keep reason=synthetic_user_message source=query_probe "
            r"query_begin=1720 query_end=1792 total_rows=72 kept_rows=64 new_rows=0 saved_rows=64\b",
            "Turn 14 synthetic query keeps seeded 64-row primary",
        )
        print(f"[PASS] Turn 14 cold synthetic user_anchors fallback: {ua14_keep}")

        # Turn 15: Cold rebuild (source=miss) with trailing 8-token short user message (e.g. ViewImage wrapper)
        # AND user_anchors=80:1380 must seed 64-row primary and keep it (never locking at 8 rows!).
        short_cold = make_tokens(1800, seed=977)
        r15 = client.gen(
            short_cold,
            2,
            "temperature=0 query_begin=1784 query_end=1792 user_anchors=80:1380",
        )
        assert r15["err"] is None, f"Turn 15 error: {r15['err']}"
        require_match(r15["stderr"], r"KVMEM_REUSE .* source=miss\b", "Turn 15 cold miss")
        require_match(
            r15["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=fallback_head_tail source=passive_fallback_user_anchor .*saved_rows=64\b",
            "Turn 15 cold rebuild seeds 64-row primary before 8-token query",
        )
        ua15_keep = require_match(
            r15["stderr"],
            r"KVMEM_USER_ANCHOR action=keep reason=short_user_turn source=query_probe "
            r"query_begin=1784 query_end=1792 total_rows=8 kept_rows=64 new_rows=0 saved_rows=64\b",
            "Turn 15 8-token wrapper keeps 64-row primary instead of locking at 8",
        )
        print(f"[PASS] Turn 15 cold 8-token wrapper user_anchors fallback: {ua15_keep}")

        # Turn 16: Cold rebuild (source=miss) with multi-candidate user_anchors= (2 prior spans + trailing 48-token
        # unknown user message without user_anchor=0) must populate primary=64 + 2 candidates (total 3 active slots).
        multi_cold = make_tokens(1800, seed=983)
        r16 = client.gen(
            multi_cold,
            2,
            "temperature=0 query_begin=1740 query_end=1788 user_anchors=60:360,420:620",
        )
        assert r16["err"] is None, f"Turn 16 error: {r16['err']}"
        require_match(r16["stderr"], r"KVMEM_REUSE .* source=miss\b", "Turn 16 cold miss")
        require_match(
            r16["stderr"],
            r"KVMEM_USER_ANCHOR action=replace reason=fallback_single source=passive_fallback_user_anchor "
            r"query_begin=60 query_end=360 total_rows=300 head_rows=64 tail_rows=0 saved_rows=64\b",
            "Turn 16 first span seeds primary=64",
        )
        require_match(
            r16["stderr"],
            r"KVMEM_USER_ANCHOR action=stage_candidate reason=fallback_candidate_single source=passive_fallback_user_anchor "
            r"query_begin=420 query_end=620 total_rows=200 head_rows=32 tail_rows=0 new_rows=32 saved_rows=64 layers=\d+ candidates=1\b",
            "Turn 16 second span seeds candidate[0]=32",
        )
        ua16_q = require_match(
            r16["stderr"],
            r"KVMEM_USER_ANCHOR action=stage_candidate reason=stage_candidate source=query_probe "
            r"query_begin=1740 query_end=1788 total_rows=48 kept_rows=64 new_rows=32 saved_rows=64 layers=\d+ candidates=2\b",
            "Turn 16 trailing unknown user turn stages as candidate[1]=32",
        )
        print(f"[PASS] Turn 16 multi-candidate cold rebuild: {ua16_q}")

        # Negative protocol checks: malformed user_anchor=2, user_anchor_begin=-2, and user_anchors= must be rejected cleanly.
        r_bad = client.gen(conv[:64], 2, "temperature=0 query_begin=0 query_end=32 user_anchor=2")
        assert r_bad["err"] is not None, "Expected ERR bad request for invalid user_anchor=2"
        print(f"[PASS] Invalid user_anchor=2 rejected: ERR {r_bad['err']}")
        r_bad2 = client.gen(conv[:64], 2, "temperature=0 query_begin=0 query_end=0 user_anchor_begin=-2 user_anchor_end=10")
        assert r_bad2["err"] is not None, "Expected ERR bad request for invalid user_anchor_begin=-2"
        print(f"[PASS] Invalid user_anchor_begin=-2 rejected: ERR {r_bad2['err']}")
        r_bad3 = client.gen(conv[:64], 2, "temperature=0 query_begin=0 query_end=0 user_anchors=20:30,25:40")
        assert r_bad3["err"] is not None, "Expected ERR bad request for overlapping user_anchors"
        print(f"[PASS] Invalid overlapping user_anchors rejected: ERR {r_bad3['err']}")

        print("ALL ToolRefresh E2E checks PASSED!")
    finally:
        client.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True, help="Path to strata-poly executable")
    ap.add_argument("--model", required=True, help="Path to GGUF model file")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra argument forwarded to strata-poly")
    ns = ap.parse_args()
    run_suite(ns.exe, ns.model, ns.extra_arg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
