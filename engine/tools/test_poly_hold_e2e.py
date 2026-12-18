#!/usr/bin/env python3
"""End-to-end test for strata-poly GEN/BGEN hold=N:ID thinking-budget stop control.

Verifies exact stop, zero-rollback live continuation, KVMEM_QUERY follow_up=1,
natural hold_end closure, max_new/EOS/STOP priorities, invalid hold= rejection,
and --batch slot holdb across KVMem+MTP, KVMem+serial, and non-KVMem+MTP modes.

Usage:
    python engine/tools/test_poly_hold_e2e.py --exe PATH/strata-poly.exe --model PATH/model.gguf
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
from pathlib import Path


class PolyClient:
    """Thin line-protocol driver for strata-poly --serve."""

    def __init__(self, exe: str, args: list[str], ready_timeout: float = 180.0, env_extra: dict[str, str] | None = None):
        cmd = [exe, "--serve", *args]
        self.cmd = cmd
        env = dict(os.environ)
        env["STRATA_FREEZE_EXPERTS"] = "1"
        env["KVMEM_POLY_DECODE_METRICS"] = "1"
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
        self.ready_tokens: list[str] = []
        self.info_lines: list[str] = []
        deadline = time.monotonic() + ready_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise TimeoutError(f"Engine did not emit READY within {ready_timeout}s\nstderr:\n{self.stderr_tail()}")
            line = self.out_q.get(timeout=rem)
            if line is None:
                self.close()
                raise RuntimeError(f"Engine exited before READY (rc={self.proc.returncode})\nstderr:\n{self.stderr_tail()}")
            if line.startswith("INFO "):
                self.info_lines.append(line)
            elif line.startswith("READY "):
                self.ready_tokens = line.split()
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

    def stderr_tail(self, n: int = 40) -> str:
        with self._stderr_lock:
            return "\n".join(self.stderr_lines[-n:])

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def gen(
        self,
        ids: list[int],
        max_new: int,
        keys: str = "",
        *,
        stop_after: int | None = None,
        timeout: float = 120.0,
    ) -> dict:
        mark = self.stderr_mark()
        csv = ",".join(str(x) for x in ids)
        cmd = f"GEN {max_new} {keys} {csv}" if keys else f"GEN {max_new} {csv}"
        self.send(cmd)
        tokens: list[int] = []
        cache_reuse: dict[str, str] = {}
        resume: int | None = None
        done: dict | None = None
        err: str | None = None
        stopped = False
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"GEN timed out after {timeout}s\nstderr:\n{self.stderr_tail()}")
            line = self.out_q.get(timeout=rem)
            if line is None:
                raise RuntimeError(f"Engine died during GEN\nstderr:\n{self.stderr_tail()}")
            if line.startswith("ERR "):
                err = line[4:]
                break
            if line.startswith("CACHE_REUSE "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    cache_reuse[k] = v
            elif line.startswith("RESUME "):
                resume = int(line.split()[1])
            elif line.startswith("T "):
                tokens.append(int(line.split()[1]))
                if stop_after is not None and not stopped and len(tokens) >= stop_after:
                    self.send("STOP")
                    stopped = True
            elif line.startswith("DONE "):
                f = line.split()
                done = {
                    "generated": int(f[1]),
                    "prompt": int(f[2]),
                    "prompt_ms": float(f[3]),
                    "decode_ms": float(f[4]),
                    "finish": f[5],
                    "drafts_accepted": int(f[6]),
                    "drafts_offered": int(f[7]),
                    "reused": int(f[8]),
                    "read": int(f[14]),
                }
                for kv in f[16:]:
                    k, _, v = kv.partition("=")
                    done[k] = v
                break
        # Let stderr reader catch up briefly.
        time.sleep(0.05)
        return {
            "tokens": tokens,
            "resume": resume,
            "cache_reuse": cache_reuse,
            "done": done,
            "err": err,
            "stderr": self.stderr_since(mark),
        }

    def bgen(
        self,
        slot: int,
        ids: list[int],
        max_new: int,
        keys: str = "",
        *,
        timeout: float = 120.0,
    ) -> dict:
        mark = self.stderr_mark()
        csv = ",".join(str(x) for x in ids)
        cmd = f"BGEN {slot} {max_new} {keys} {csv}" if keys else f"BGEN {slot} {max_new} {csv}"
        self.send(cmd)
        tokens: list[int] = []
        done: dict | None = None
        badm: tuple[int, int] | None = None
        bdone: dict | None = None
        err: str | None = None
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"BGEN timed out\nstderr:\n{self.stderr_tail()}")
            line = self.out_q.get(timeout=rem)
            if line is None:
                raise RuntimeError(f"Engine died during BGEN\nstderr:\n{self.stderr_tail()}")
            if line.startswith("ERR "):
                err = line[4:]
                break
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                f = line.split()
                done = {"generated": int(f[1]), "finish": f[5], "reused": int(f[8]), "read": int(f[14])}
            elif line.startswith("BADM "):
                f = line.split()
                badm = (int(f[1]), int(f[2]))
                if badm[1] == 0:
                    break
            elif line.startswith("BT "):
                f = line.split()
                if int(f[1]) == slot:
                    tokens.append(int(f[2]))
            elif line.startswith("BDONE "):
                f = line.split()
                if int(f[1]) == slot:
                    bdone = {"slot": int(f[1]), "produced": int(f[2]), "finish": f[3], "ms": float(f[4])}
                    break
        time.sleep(0.05)
        return {
            "tokens": tokens,
            "done": done,
            "badm": badm,
            "bdone": bdone,
            "err": err,
            "stderr": self.stderr_since(mark),
        }

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass


def build_prompt(length: int, seed_offset: int = 0, tok=None) -> tuple[list[int], tuple[int, int]]:
    if tok is not None:
        # Build a coherent high-margin counting prompt padded with distinct prose before the user turn
        # so greedy tokens ("21, 22, 23, ...") and MTP drafts are deterministic (>0.999 prob) across window sizes.
        user_prefix = "<|im_start|>user\n"
        user_body = (
            f"Case {seed_offset}: continue counting up by one without commentary: "
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,"
        )
        asst_tail = (
            "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, "
        )
        u_pre_ids = tok.encode(user_prefix, parse_special=True)
        u_body_ids = tok.encode(user_body, parse_special=False)
        a_tail_ids = tok.encode(asst_tail, parse_special=True)
        tail = u_pre_ids + u_body_ids + a_tail_ids
        if len(tail) >= length:
            ids = tail[-length:]
            q_end = max(2, len(ids) - len(a_tail_ids))
            q_begin = max(0, q_end - min(len(u_body_ids), q_end - 1))
            return ids, (q_begin, q_end)
        pad_unit = tok.encode(
            f"Background note {seed_offset}: each integer increases strictly by one in decimal notation. ",
            parse_special=False,
        )
        prefix: list[int] = []
        while len(prefix) + len(tail) < length:
            prefix.extend(pad_unit)
        prefix = prefix[: length - len(tail)]
        ids = prefix + tail
        q_begin = len(prefix) + len(u_pre_ids)
        q_end = q_begin + len(u_body_ids)
        return ids, (q_begin, q_end)
    # Fallback: deterministic valid low-range token IDs
    ids = [100 + ((i * 37 + seed_offset * 13) % 800) for i in range(length)]
    return ids, (max(0, length - 48), max(1, length - 8))


def load_tokenizer(model_path: str):
    terminal_dir = Path(__file__).resolve().parents[2] / "terminal"
    if terminal_dir.is_dir() and str(terminal_dir) not in sys.path:
        sys.path.insert(0, str(terminal_dir))
    try:
        from tools.strata_tokenizer import Tokenizer
        return Tokenizer.from_gguf(model_path)
    except Exception:
        return None


def assert_eq(actual, expected, msg: str) -> None:
    if actual != expected:
        raise AssertionError(f"{msg}: expected {expected!r}, got {actual!r}")


def verify_mode(
    exe: str,
    model: str,
    *,
    mode_name: str,
    extra_args: list[str],
    kvmem: bool,
    prompt_len: int,
    query_span: tuple[int, int] | None,
    tok=None,
) -> None:
    print(f"\n=== E2E mode: {mode_name} ===", flush=True)
    eng = PolyClient(exe, ["--model", model, *extra_args])
    try:
        assert "stop" in eng.ready_tokens[2:], f"READY missing stop: {eng.ready_tokens}"
        assert "hold" in eng.ready_tokens[2:], f"READY missing hold: {eng.ready_tokens}"
        assert "holdb" in eng.ready_tokens[2:], f"READY missing holdb: {eng.ready_tokens}"
        print(f"  READY: {' '.join(eng.ready_tokens)}", flush=True)

        # 1. Invalid hold= formats must be rejected with ERR bad request and keep engine alive.
        base_prompt, base_q = build_prompt(prompt_len, seed_offset=1, tok=tok)
        for bad_hold in ("0:10", "-1:10", "5:-1", "5:", ":10", "abc:10", "5:abc", "5:10:1"):
            res = eng.gen(base_prompt[:16], 4, f"temperature=0 hold={bad_hold}")
            assert res["err"] is not None, f"invalid hold={bad_hold} was not rejected"
        print("  invalid hold= rejection: PASS", flush=True)

        # 2. Discover deterministic greedy continuation of base_prompt (20 tokens) to pick real non-EOS tokens.
        use_query = kvmem and query_span is not None
        qkeys_for = lambda q: f"query_begin={q[0]} query_end={q[1]}" if use_query else ""
        qkeys = qkeys_for(base_q)
        probe = eng.gen(base_prompt, 20, f"temperature=0 {qkeys}".strip())
        assert probe["err"] is None, f"probe failed: {probe['err']}"
        assert_eq(len(probe["tokens"]), 20, "probe token count")
        greedy = probe["tokens"]
        no_id = max(greedy) + 999  # guaranteed not emitted during greedy decode
        extra_wrap = [201, 202, 203, 204]

        # 3. Exact stop at K = 1, 2, 3, 4, 16 + zero-rollback wrap-up + KVMEM_QUERY follow_up=1.
        for idx, k in enumerate((1, 2, 3, 4, 16)):
            prompt, pq = build_prompt(prompt_len, seed_offset=10 + idx, tok=tok)
            pk = qkeys_for(pq)
            # First pass: hold=K:no_id
            r1 = eng.gen(prompt, 32, f"temperature=0 hold={k}:{no_id} {pk}".strip())
            assert r1["err"] is None, f"K={k} pass1 err: {r1['err']}"
            assert_eq(len(r1["tokens"]), k, f"K={k} pass1 emitted count")
            assert_eq(r1["done"]["generated"], k, f"K={k} pass1 DONE generated")
            assert_eq(r1["done"]["finish"], "hold", f"K={k} pass1 finish")
            for ln in r1["stderr"]:
                m = re.search(r"KVMEM_MTP .*frontier=(\d+)", ln)
                if m:
                    assert_eq(int(m.group(1)), prompt_len + k - 1, f"K={k} pass1 KVMEM_MTP frontier")

            # Unclean-boundary intermediate pass for K=4: prompt + seg with hold=1:no_id
            seg = r1["tokens"]
            if k == 4:
                mid_prompt = prompt + seg
                r_mid = eng.gen(mid_prompt, 32, f"temperature=0 hold=1:{no_id} {pk}".strip())
                assert r_mid["err"] is None, f"K={k} mid pass err: {r_mid['err']}"
                assert_eq(len(r_mid["tokens"]), 1, f"K={k} mid pass emitted count")
                assert_eq(r_mid["done"]["finish"], "hold", f"K={k} mid pass finish")
                assert_eq(r_mid["done"]["reused"], prompt_len + k - 1, f"K={k} mid pass reused")
                assert_eq(r_mid["done"]["read"], 1, f"K={k} mid pass read")
                if kvmem:
                    assert_eq(r_mid["done"].get("cache_source"), "own", f"K={k} mid pass cache_source")
                    if use_query:
                        assert any("KVMEM_QUERY follow_up=1" in ln for ln in r_mid["stderr"]), (
                            f"K={k} mid pass missing follow_up=1:\n" + "\n".join(r_mid["stderr"])
                        )
                        assert not any("replay_token_limit" in ln for ln in r_mid["stderr"]), (
                            f"K={k} mid pass hit replay_token_limit"
                        )
                seg = seg + r_mid["tokens"]

            # Wrap-up continuation: prompt + seg + extra_wrap (no hold)
            wrap_prompt = prompt + seg + extra_wrap
            expected_reused = prompt_len + len(seg) - 1
            r2 = eng.gen(wrap_prompt, 4, f"temperature=0 {pk}".strip())
            assert r2["err"] is None, f"K={k} wrap pass err: {r2['err']}"
            assert_eq(r2["done"]["reused"], expected_reused, f"K={k} wrap reused")
            assert_eq(r2["done"]["read"], 1 + len(extra_wrap), f"K={k} wrap read")
            if kvmem:
                assert_eq(r2["done"].get("cache_source"), "own", f"K={k} wrap cache_source")
                if use_query:
                    assert any("KVMEM_QUERY follow_up=1" in ln for ln in r2["stderr"]), (
                        f"K={k} wrap missing KVMEM_QUERY follow_up=1:\n" + "\n".join(r2["stderr"])
                    )
                    assert not any("replay_token_limit" in ln for ln in r2["stderr"]), (
                        f"K={k} wrap hit replay_token_limit"
                    )
            print(
                f"  K={k:2d}: pass1={r1['done']['generated']}({r1['done']['finish']}), "
                f"wrap reused={r2['done']['reused']}/{len(wrap_prompt)} read={r2['done']['read']}"
                + (f" source={r2['done'].get('cache_source')}" if kvmem else "")
                + f" drafts={r1['done']['drafts_accepted']}/{r1['done']['drafts_offered']}",
                flush=True,
            )

        # 4. Natural closure: hold_end appears BEFORE K (pos 1) and AT EXACT K (pos 3 for K=4, pos 0 for K=1).
        nat_prompt, nat_q = build_prompt(prompt_len, seed_offset=50, tok=tok)
        nat_qk = qkeys_for(nat_q)
        nat_probe = eng.gen(nat_prompt, 12, f"temperature=0 {nat_qk}".strip())
        assert nat_probe["err"] is None and len(nat_probe["tokens"]) == 12
        nat_greedy = nat_probe["tokens"]
        for pos, k, max_new in ((1, 4, 10), (3, 4, 10), (0, 1, 6)):
            r_nat = eng.gen(nat_prompt, max_new, f"temperature=0 hold={k}:{nat_greedy[pos]} {nat_qk}".strip())
            assert r_nat["err"] is None, f"natural closure pos={pos} K={k} err: {r_nat['err']}"
            assert_eq(r_nat["done"]["finish"], "length", f"natural closure pos={pos} K={k} finish (emitted={r_nat['tokens']} want_id={nat_greedy[pos]})")
            assert_eq(r_nat["done"]["generated"], max_new, f"natural closure pos={pos} K={k} generated")
        print("  natural hold_end closure (<K and ==K): PASS", flush=True)

        # 5. Priority: hold_budget >= max_new -> finish="length" wins over "hold".
        for hold_b, max_new in ((4, 4), (10, 4), (1, 1)):
            r_len = eng.gen(base_prompt, max_new, f"temperature=0 hold={hold_b}:{no_id} {qkeys}".strip())
            assert r_len["err"] is None
            assert_eq(r_len["done"]["finish"], "length", f"hold={hold_b} max_new={max_new} finish")
            assert_eq(r_len["done"]["generated"], max_new, f"hold={hold_b} max_new={max_new} generated")
        print("  hold_budget >= max_new -> length priority: PASS", flush=True)

        # 6. Priority: STOP before hold -> finish="cancel".
        r_can = eng.gen(base_prompt, 64, f"temperature=0 hold=48:{no_id} {qkeys}".strip(), stop_after=2)
        assert r_can["err"] is None
        assert_eq(r_can["done"]["finish"], "cancel", "STOP before hold finish")
        assert r_can["done"]["generated"] < 48, f"STOP did not cancel before hold: {r_can['done']}"
        print(f"  STOP before hold -> cancel (at {r_can['done']['generated']} tokens): PASS", flush=True)
    finally:
        eng.close()


def verify_eos_priority(exe: str, model: str, extra_args: list[str], tok=None) -> None:
    print("\n=== E2E mode: EOS before hold priority ===", flush=True)
    # Probe greedy token #2 (0-based index 2) and restart with --eos-ids set to that token.
    prompt, _ = build_prompt(160, seed_offset=55, tok=tok)
    eng0 = PolyClient(exe, ["--model", model, *extra_args])
    try:
        r0 = eng0.gen(prompt, 8, "temperature=0")
        eos_tok = r0["tokens"][2]
        no_id = max(r0["tokens"]) + 999
    finally:
        eng0.close()

    eng1 = PolyClient(exe, ["--model", model, "--eos-ids", str(eos_tok), *extra_args])
    try:
        # EOS at token 3 while hold=6 -> finish="stop" at 3 tokens
        r1 = eng1.gen(prompt, 16, f"temperature=0 hold=6:{no_id}")
        assert_eq(r1["done"]["finish"], "stop", f"EOS before hold finish (emitted={r1['tokens']} eos={eos_tok})")
        assert_eq(r1["done"]["generated"], 3, "EOS before hold count")
        # EOS at exact hold=3 -> finish="stop" wins over "hold"
        r2 = eng1.gen(prompt, 16, f"temperature=0 hold=3:{no_id}")
        assert_eq(r2["done"]["finish"], "stop", f"EOS at exact hold finish (emitted={r2['tokens']} eos={eos_tok})")
        assert_eq(r2["done"]["generated"], 3, "EOS at exact hold count")
        print(f"  EOS ({eos_tok}) before/at hold -> stop: PASS", flush=True)
    finally:
        eng1.close()


def verify_batch_hold(exe: str, model: str, extra_args: list[str], tok=None) -> None:
    print("\n=== E2E mode: --batch 2 holdb ===", flush=True)
    eng = PolyClient(exe, ["--model", model, "--batch", "2", *extra_args])
    try:
        assert "holdb" in eng.ready_tokens[2:], f"READY missing holdb: {eng.ready_tokens}"
        prompt, _ = build_prompt(160, seed_offset=77, tok=tok)
        probe = eng.gen(prompt, 10, "temperature=0")
        greedy = probe["tokens"]
        no_id = max(greedy) + 999

        # BGEN with hold=1:no_id and admit_max=16 -> stops on admission token with DONE hold + BADM 0 0
        r1 = eng.bgen(0, prompt, 16, f"temperature=0 hold=1:{no_id}")
        assert r1["err"] is None, r1
        assert_eq(len(r1["tokens"]), 1, "BGEN hold=1 emitted")
        assert_eq(r1["done"]["finish"], "hold", "BGEN hold=1 DONE finish")
        assert_eq(r1["badm"], (0, 0), "BGEN hold=1 BADM")

        # BGEN with hold=4:no_id and admit_max=16 -> BADM 0 1, then BDONE 0 4 hold, followed by zero-rollback wrap-up
        r4 = eng.bgen(0, prompt, 16, f"temperature=0 hold=4:{no_id}")
        assert r4["err"] is None, r4
        assert_eq(r4["badm"], (0, 1), "BGEN hold=4 BADM")
        assert_eq(len(r4["tokens"]), 4, "BGEN hold=4 emitted")
        assert_eq(r4["bdone"]["finish"], "hold", "BGEN hold=4 BDONE finish")
        assert_eq(r4["bdone"]["produced"], 4, "BGEN hold=4 BDONE produced")
        extra_wrap = [201, 202, 203, 204]
        r4_wrap = eng.gen(prompt + r4["tokens"] + extra_wrap, 4, "temperature=0")
        assert r4_wrap["err"] is None, r4_wrap
        assert_eq(r4_wrap["done"]["reused"], len(prompt) + 4 - 1, "BGEN hold=4 wrap reused")
        assert_eq(r4_wrap["done"]["read"], 1 + len(extra_wrap), "BGEN hold=4 wrap read")

        # BGEN natural closure at token #1 (admission token == hold_end) and token #4 (exact K)
        for pos, k in ((0, 1), (3, 4)):
            rn = eng.bgen(0, prompt, 8, f"temperature=0 hold={k}:{greedy[pos]}")
            assert rn["err"] is None, rn
            assert_eq(rn["badm"], (0, 1), f"BGEN natural pos={pos} BADM")
            assert_eq(rn["bdone"]["finish"], "length", f"BGEN natural pos={pos} BDONE finish")
            assert_eq(rn["bdone"]["produced"], 8, f"BGEN natural pos={pos} BDONE produced")
        print("  --batch 2 BGEN/BT/BDONE hold & natural closure: PASS", flush=True)
    finally:
        eng.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True, help="Path to strata-poly executable")
    ap.add_argument("--model", required=True, help="Path to GGUF model file")
    ap.add_argument("--draft-model", default="", help="Optional external MTP/DSpark draft GGUF")
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--kvmem-budget", type=int, default=256)
    ap.add_argument("--kvmem-reserve", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=384, help="Long prompt > kvmem-budget to trigger KVMEM_QUERY")
    ap.add_argument("--skip-batch", action="store_true")
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    common = ["--max-context", str(args.max_context), "--vram-reserve-mib", "256"]
    draft_args = ["--draft-model", args.draft_model] if args.draft_model else []
    qspan = (args.prompt_len - 48, args.prompt_len - 8)
    kvmem_common = [
        "--kvmem-budget", str(args.kvmem_budget),
        "--kvmem-gen-reserve", str(args.kvmem_reserve),
        "--kvmem-host-mib", "1024",
        "--kvmem-history-reuse",
        "--kvmem-sessions", "2",
    ]

    # 1. KVMem + MTP (--kvmem-mtp --window 4) + long prompt > budget (triggers KVMEM_QUERY)
    verify_mode(
        args.exe,
        args.model,
        mode_name="KVMem + MTP (--kvmem-mtp --window 4)",
        extra_args=[*common, *kvmem_common, *draft_args, "--kvmem-mtp", "--window", "4", "--lookup", "0"],
        kvmem=True,
        prompt_len=args.prompt_len,
        query_span=qspan,
        tok=tok,
    )

    # 2. KVMem + serial (--window 1 --no-draft --lookup 0)
    verify_mode(
        args.exe,
        args.model,
        mode_name="KVMem + serial (--window 1 --no-draft --lookup 0)",
        extra_args=[*common, *kvmem_common, "--window", "1", "--no-draft", "--lookup", "0"],
        kvmem=True,
        prompt_len=args.prompt_len,
        query_span=qspan,
        tok=tok,
    )

    # 3. Non-KVMem + MTP (--window 4)
    verify_mode(
        args.exe,
        args.model,
        mode_name="Non-KVMem + MTP (--window 4)",
        extra_args=[*common, *draft_args, "--window", "4"],
        kvmem=False,
        prompt_len=96,
        query_span=None,
        tok=tok,
    )

    # 4. EOS before/at hold priority
    verify_eos_priority(
        args.exe,
        args.model,
        extra_args=[*common, *kvmem_common, *draft_args, "--kvmem-mtp", "--window", "4", "--lookup", "0"],
        tok=tok,
    )

    # 5. --batch 2 holdb
    if not args.skip_batch:
        verify_batch_hold(
            args.exe,
            args.model,
            extra_args=[*common, *draft_args, "--window", "4"],
            tok=tok,
        )

    print("\nALL E2E HOLD TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
