"""Exact frontend query spans for the opt-in KVMem worker."""
from __future__ import annotations

from array import array
from collections import OrderedDict
import copy
import hashlib
import threading
import uuid
from jinja2.exceptions import TemplateError

_ANCHOR_CACHE_MAX = 32
_ANCHOR_CACHE_PER_KEY = 4
_ANCHOR_CACHE_LOCK = threading.Lock()
_MIN_BACKTRACK_ANCHOR_CHARS = 12
_MAX_ANCHOR_CANDIDATES_TOOL = 4
_MAX_ANCHOR_CANDIDATES_USER = 3


def _extract_user_text(content) -> str:
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
        return "\n".join(texts)
    if isinstance(content, str):
        return content
    return ""


def _is_substantial_anchor_text(content) -> bool:
    return len(_extract_user_text(content).strip()) >= _MIN_BACKTRACK_ANCHOR_CHARS


def _normalize_anchor_spans(spans) -> tuple[tuple[int, int], ...]:
    if not spans:
        return ()
    if (isinstance(spans, (tuple, list)) and len(spans) == 2
            and type(spans[0]) is int and type(spans[1]) is int):
        return ((spans[0], spans[1]),) if 0 <= spans[0] < spans[1] else ()
    out = []
    for item in spans:
        if (isinstance(item, (tuple, list)) and len(item) == 2
                and type(item[0]) is int and type(item[1]) is int
                and 0 <= item[0] < item[1]):
            out.append((item[0], item[1]))
    return tuple(out)


def enabled(engine=None, *, args=None) -> bool:
    if (getattr(engine, "info", {}) or {}).get("kvmem") in (1, "1"):
        return True
    try:
        if args is None:
            args = getattr(engine, "spawn", (None, []))[1]
        return int(args[args.index("--kvmem-budget") + 1]) > 0
    except (ValueError, IndexError, TypeError, AttributeError, KeyError):
        return False


def check_truncate_middle(value, *, engine=None, args=None) -> None:
    """KVMem keeps the original history and Query coordinates; token splicing is unsupported."""
    if value and (enabled(engine) or enabled(args=args)):
        raise ValueError("truncate_middle is not supported with KVMem; set it to false or remove it. "
                         "Shorten the conversation if it exceeds the logical context.")


def cache_owner(req):
    req = req or {}
    k = req.get("kvmem", {})
    if not isinstance(k, dict):
        raise ValueError("kvmem must be an object")
    conversation = k.get("conversation_id")
    if conversation is not None and (not isinstance(conversation, str) or not conversation or len(conversation.encode()) > 256):
        raise ValueError("kvmem.conversation_id must be a nonempty string of at most 256 UTF-8 bytes")
    aliases = []
    for name in ("prompt_cache_key", "promptCacheKey"):
        value = req.get(name)
        if value is not None and (not isinstance(value, str) or len(value.encode()) > 256):
            raise ValueError(name + " must be a string of at most 256 UTF-8 bytes")
        if value: aliases.append(value)
    if len(set(aliases)) > 1:
        raise ValueError("conflicting prompt cache keys")
    return conversation or (aliases[0] if aliases else "")


class Prompt(list):
    """Request-local metadata survives appended generation-control tokens."""
    def __init__(self, ids, query, owner="", canonical_end=-1, user_anchor=True, user_anchor_spans=()):
        super().__init__(ids)
        self.kvmem_query = tuple(query)
        self.kvmem_owner = owner
        self.kvmem_canonical_end = canonical_end
        self.kvmem_user_anchor = bool(user_anchor)
        self.kvmem_user_anchor_spans = _normalize_anchor_spans(user_anchor_spans)

    @property
    def kvmem_user_anchor_span(self) -> tuple[int, int]:
        return self.kvmem_user_anchor_spans[0] if self.kvmem_user_anchor_spans else (0, 0)

    def __add__(self, tail):
        return Prompt(super().__add__(tail), self.kvmem_query, self.kvmem_owner, self.kvmem_canonical_end,
                      self.kvmem_user_anchor, self.kvmem_user_anchor_spans)

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(key, slice):
            first, last, step = key.indices(len(self))
            begin, end = self.kvmem_query
            canonical = self.kvmem_canonical_end if first == 0 and last >= self.kvmem_canonical_end else -1
            anchor_spans = tuple(
                (ab - first, ae - first)
                for ab, ae in self.kvmem_user_anchor_spans
                if step == 1 and first <= ab < ae <= last
            )
            if step == 1 and begin == end == 0:
                return Prompt(result, (0, 0), self.kvmem_owner, canonical, self.kvmem_user_anchor, anchor_spans)
            if step == 1 and first <= begin < end <= last:
                return Prompt(result, (begin - first, end - first), self.kvmem_owner, canonical,
                              self.kvmem_user_anchor, anchor_spans)
        return result


def _common(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def _render_history_prefix(service, messages, tools, kwargs):
    preserve = ({'preserve_thinking': service.preserve_thinking} if getattr(service, 'client_reasoning_history', False)
                else {'preserve_thinking': True} if getattr(service, 'preserve_thinking', False) else {})
    effort = kwargs.get('reasoning_effort')
    off = kwargs.get('enable_thinking') is False or str(effort or '').strip().lower() in ('off', 'none')
    options = {**getattr(service, 'template_tokens', {}), **preserve, **kwargs,
               'enable_thinking': not off, 'add_generation_prompt': False}
    if off:
        options.pop('reasoning_effort', None)
    elif getattr(service, 'qwen4', False) and options.get('reasoning_effort') == 'medium':
        options['reasoning_effort'] = 'high'
    if (getattr(service, 'openai_tools', False) or getattr(service, 'call_format', '') in ('gemma', 'dsml')) and tools:
        tools = [{'type': 'function', 'function': tool} for tool in tools]
    return service.template.render(messages, tools=tools, **options)


def canonical_end(service, messages, tools, kwargs, original, ids, tokenize=None):
    """Prove the complete history rendering, not a user-selected Query span.

    Unknown templates/effort-control rewrites and boundary merges opt out.
    Gemma's generation-turn repair is deliberately not applied to history.
    """
    from .frontend import unmark_think_literals
    try:
        if getattr(service, 'effort_end', False):
            return -1
        preserve = ({'preserve_thinking': service.preserve_thinking} if getattr(service, 'client_reasoning_history', False)
                    else {'preserve_thinking': True} if getattr(service, 'preserve_thinking', False) else {})
        effort = kwargs.get('reasoning_effort')
        off = kwargs.get('enable_thinking') is False or str(effort or '').strip().lower() in ('off', 'none')
        options = {**getattr(service, 'template_tokens', {}), **preserve, **kwargs,
                   'enable_thinking': not off, 'add_generation_prompt': False}
        if off:
            options.pop('reasoning_effort', None)
        elif getattr(service, 'qwen4', False) and options.get('reasoning_effort') == 'medium':
            options['reasoning_effort'] = 'high'
        if (getattr(service, 'openai_tools', False) or getattr(service, 'call_format', '') in ('gemma', 'dsml')) and tools:
            tools = [{'type': 'function', 'function': tool} for tool in tools]
        history = service.template.render(messages, tools=tools, **options)
        if not history or not original.startswith(history):
            return -1
        if tokenize is None:
            text, plain = unmark_think_literals(history, service.literals)
            prefix = service.tok.encode(text, parse_special=True, plain=plain)
        else:
            prefix = tokenize(history)
        return len(prefix) if prefix and len(prefix) <= len(ids) and list(ids[:len(prefix)]) == prefix else -1
    except (TemplateError, TypeError, ValueError, AttributeError):
        return -1


def _bounds(service, original, first, last, ids, tokenize=None):
    from .frontend import unmark_think_literals
    if tokenize is None:
        def tokenize(text):
            plain_text, plain = unmark_think_literals(text, service.literals)
            return service.tok.encode(plain_text, parse_special=True, plain=plain)
    prefix = tokenize(original[:first])
    through = tokenize(original[:last])
    begin, end = _common(ids, prefix), _common(ids, through)
    if end < len(through):
        end += 1
    if not 0 <= begin < end <= len(ids):
        raise ValueError("the tokenizer cannot prove a nonempty KVMem query span")
    return begin, end


def resolve_query(service, messages, tools, kwargs, ids, spec):
    """Explicit, half-open last-user character or rendered-token range.

    Only query metadata changes: the actual rendered prompt and its token IDs
    remain identical. Character indices count Unicode code points, not bytes.
    """
    from .frontend import mark_think_literals
    if not messages or messages[-1].get("role")!="user":
        raise ValueError("tool/assistant continuation has no new user Query")
    if not isinstance(spec, dict):
        raise ValueError("kvmem_query must be a range object")
    if set(spec) == {"tokens"}:
        span = spec["tokens"]
        if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError("kvmem_query.tokens must be [begin, end] integer token indices")
        first, last = ids.kvmem_query
        if not first <= span[0] < span[1] <= last:
            raise ValueError("kvmem_query.tokens must be nonempty and within the last user message")
        return Prompt(ids, span, getattr(ids, 'kvmem_owner', ''), getattr(ids, 'kvmem_canonical_end', -1),
                      getattr(ids, 'kvmem_user_anchor', True), getattr(ids, 'kvmem_user_anchor_spans', ()))
    if set(spec) != {"message", "start", "end"} or any(type(spec[k]) is not int for k in spec):
        raise ValueError("kvmem_query requires integer message/start/end, or a tokens range")
    user = next((i for i in range(len(messages)-1, -1, -1) if messages[i].get("role") == "user"), None)
    if spec["message"] != user:
        raise ValueError("kvmem_query.message must identify the last user message")
    content = messages[user].get("content")
    if not isinstance(content, str):
        raise ValueError("character query ranges require string user content; use tokens for text parts")
    start, end = spec["start"], spec["end"]
    if not 0 <= start < end <= len(content) or not content[start:end].strip():
        raise ValueError("kvmem_query character range is empty or outside the user content")
    keep_tool_wrap = not getattr(service, 'qwen4', False)
    marked, marked_tools, _ = mark_think_literals(messages, tools, service.literals, keep_tool_wrap=keep_tool_wrap)
    original = service.render_prompt(marked, marked_tools, kwargs)
    tag = uuid.uuid4().hex
    bm, em = f"\x01kvmem-begin-{tag}\x01", f"\x01kvmem-end-{tag}\x01"
    for trim in (False, True):
        body = content.strip() if trim else content
        left = len(content) - len(content.lstrip()) if trim else 0
        a, b = max(0, start-left), min(len(body), end-left)
        if a >= b:
            continue
        probe = copy.deepcopy(messages)
        probe[user]["content"] = body[:a] + bm + body[a:b] + em + body[b:]
        guarded, guarded_tools, _ = mark_think_literals(probe, tools, service.literals, keep_tool_wrap=keep_tool_wrap)
        rendered = service.render_prompt(guarded, guarded_tools, kwargs)
        if rendered.count(bm) != 1 or rendered.count(em) != 1:
            continue
        first, last = rendered.index(bm), rendered.index(em)-len(bm)
        if rendered.replace(bm, "", 1).replace(em, "", 1) != original:
            continue
        return Prompt(ids, _bounds(service, original, first, last, ids), getattr(ids, 'kvmem_owner', ''),
                      getattr(ids, 'kvmem_canonical_end', -1), getattr(ids, 'kvmem_user_anchor', True),
                      getattr(ids, 'kvmem_user_anchor_spans', ()))
    raise ValueError("the template cannot prove an unchanged explicit KVMem query; do not split literal control tags")


def _text_part_indices(content, *, require_non_whitespace=False):
    if not isinstance(content, list):
        return None
    if require_non_whitespace:
        return [
            i for i, part in enumerate(content)
            if isinstance(part, dict) and isinstance(part.get("text"), str) and bool(part.get("text").strip())
        ]
    return [i for i, part in enumerate(content) if isinstance(part, dict) and part.get("text")]


def _has_nonempty_user_text(content) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return bool(_text_part_indices(content, require_non_whitespace=True))
    return False


def _build_marked_probe(messages_slice, user_idx, begin_marker, end_marker, trim, text_parts):
    probe = list(messages_slice)
    msg = dict(probe[user_idx])
    content = msg.get("content")
    if isinstance(content, str):
        body = content.strip() if trim else content
        msg["content"] = begin_marker + body + end_marker
    else:
        parts = list(content)
        first_idx, last_idx = text_parts[0], text_parts[-1]
        first_part = dict(parts[first_idx])
        first_text = first_part["text"]
        if trim and first_idx == 0:
            first_text = first_text.lstrip()
        first_part["text"] = begin_marker + first_text
        parts[first_idx] = first_part
        if last_idx == first_idx:
            last_text = parts[last_idx]["text"]
            if trim and last_idx == len(parts) - 1:
                last_text = last_text.rstrip()
            parts[last_idx]["text"] = last_text + end_marker
        else:
            last_part = dict(parts[last_idx])
            last_text = last_part["text"]
            if trim and last_idx == len(parts) - 1:
                last_text = last_text.rstrip()
            last_part["text"] = last_text + end_marker
            parts[last_idx] = last_part
        msg["content"] = parts
    probe[user_idx] = msg
    return probe


def _locate_user_char_span(service, marked, marked_tools, kwargs, original, user_idx,
                           *, prefer_prefix=False, require_non_whitespace=False):
    content = marked[user_idx].get("content")
    text_parts = None
    if isinstance(content, list):
        text_parts = _text_part_indices(content, require_non_whitespace=require_non_whitespace)
        if not text_parts:
            return None
    elif not isinstance(content, str) or not content.strip():
        return None

    tag = uuid.uuid4().hex
    begin_marker, end_marker = f"\x01kvmem-begin-{tag}\x01", f"\x01kvmem-end-{tag}\x01"

    if prefer_prefix and user_idx < len(marked) - 1:
        prefix_msgs = marked[:user_idx + 1]
        for trim in (False, True):
            probe_prefix = _build_marked_probe(prefix_msgs, user_idx, begin_marker, end_marker, trim, text_parts)
            try:
                candidate = _render_history_prefix(service, probe_prefix, marked_tools, kwargs)
            except (TemplateError, TypeError, ValueError, AttributeError):
                break
            if candidate.count(begin_marker) != 1 or candidate.count(end_marker) != 1:
                continue
            first, last = candidate.index(begin_marker), candidate.index(end_marker)
            clean = candidate.replace(begin_marker, "", 1).replace(end_marker, "", 1)
            if clean and original.startswith(clean) and last > first + len(begin_marker):
                return first, last - len(begin_marker), len(clean)

    for trim in (False, True):
        probe = _build_marked_probe(marked, user_idx, begin_marker, end_marker, trim, text_parts)
        candidate = service.render_prompt(probe, marked_tools, kwargs)
        if candidate.count(begin_marker) != 1 or candidate.count(end_marker) != 1:
            continue
        first, last = candidate.index(begin_marker), candidate.index(end_marker)
        clean = candidate.replace(begin_marker, "", 1).replace(end_marker, "", 1)
        if clean == original and last > first + len(begin_marker):
            end_pos = last - len(begin_marker)
            return first, end_pos, end_pos
    return None


def _text_digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest()


def _ids_digest(span_ids) -> bytes:
    return hashlib.sha256(array("i", span_ids).tobytes()).digest()


def _user_content_digest(content) -> bytes:
    h = hashlib.sha256()
    if isinstance(content, str):
        h.update(b"s:")
        h.update(content.encode("utf-8", errors="surrogatepass"))
    elif isinstance(content, list):
        h.update(b"l:")
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    h.update(b"t:")
                    h.update(text.encode("utf-8", errors="surrogatepass"))
                else:
                    h.update(b"p:")
                    h.update(str(part.get("type", "")).encode("utf-8", errors="replace"))
            h.update(b"\x00")
    return h.digest()


def _anchor_cache_for(service):
    cache = getattr(service, "_kvmem_user_anchor_cache", None)
    if cache is None:
        cache = OrderedDict()
        try:
            setattr(service, "_kvmem_user_anchor_cache", cache)
        except AttributeError:
            return None
    return cache


def _anchor_cache_lookup(service, user_idx, content, original, ids):
    key = (user_idx, _user_content_digest(content))
    with _ANCHOR_CACHE_LOCK:
        cache = _anchor_cache_for(service)
        if cache is None:
            return None
        entries = cache.get(key)
        if not entries:
            return None
        cache.move_to_end(key)
        snapshot = list(entries)
    for check_len, prefix_digest, begin, end, span_digest, prev_tok in reversed(snapshot):
        if len(original) < check_len or end > len(ids) or begin < 0 or begin >= end:
            continue
        if begin > 0 and ids[begin - 1] != prev_tok:
            continue
        if _ids_digest(ids[begin:end]) != span_digest:
            continue
        if _text_digest(original[:check_len]) != prefix_digest:
            continue
        return (begin, end)
    return None


def _anchor_cache_store(service, user_idx, content, original, check_len, ids, span):
    begin, end = span
    if not (0 <= begin < end <= len(ids)) or not (0 < check_len <= len(original)):
        return
    key = (user_idx, _user_content_digest(content))
    entry = (
        check_len,
        _text_digest(original[:check_len]),
        begin,
        end,
        _ids_digest(ids[begin:end]),
        ids[begin - 1] if begin > 0 else None,
    )
    with _ANCHOR_CACHE_LOCK:
        cache = _anchor_cache_for(service)
        if cache is None:
            return
        entries = cache.get(key)
        if entries is None:
            entries = []
            cache[key] = entries
        else:
            cache.move_to_end(key)
            entries[:] = [e for e in entries if not (e[0] == check_len and e[1] == entry[1])]
        entries.append(entry)
        if len(entries) > _ANCHOR_CACHE_PER_KEY:
            del entries[:-_ANCHOR_CACHE_PER_KEY]
        while len(cache) > _ANCHOR_CACHE_MAX:
            cache.popitem(last=False)


def _select_user_anchor_indices(messages, marked, *, end_idx, max_candidates, allow_short_fallback) -> list[int]:
    if not messages or len(marked) != len(messages) or end_idx <= 0 or max_candidates <= 0:
        return []
    substantial: list[tuple[int, int]] = []
    all_nonempty: list[int] = []
    for i in range(min(end_idx, len(messages))):
        if messages[i].get("role") != "user":
            continue
        raw_content = messages[i].get("content")
        if not _has_nonempty_user_text(raw_content) or not _has_nonempty_user_text(marked[i].get("content")):
            continue
        all_nonempty.append(i)
        text_len = len(_extract_user_text(raw_content).strip())
        if text_len >= _MIN_BACKTRACK_ANCHOR_CHARS:
            substantial.append((i, text_len))
    if not substantial:
        return [all_nonempty[-1]] if (allow_short_fallback and all_nonempty) else []
    chosen: set[int] = set()
    # 1. Earliest substantial user message (compaction summary or original task).
    chosen.add(substantial[0][0])
    # 2. Longest substantial user message (handles short initial greeting before real task).
    if len(chosen) < max_candidates:
        longest_idx = max(substantial, key=lambda pair: (pair[1], -pair[0]))[0]
        chosen.add(longest_idx)
    # 3. Most recent substantial user messages (captures mid-session topic switches).
    for idx, _ in reversed(substantial):
        if len(chosen) >= max_candidates:
            break
        chosen.add(idx)
    return sorted(chosen)


def _resolve_user_anchor_spans(service, messages, marked, marked_tools, kwargs, original, ids, tokenize, *,
                               end_idx=None, max_candidates=_MAX_ANCHOR_CANDIDATES_TOOL,
                               allow_short_fallback=True, max_token_end=None) -> tuple[tuple[int, int], ...]:
    try:
        if not messages or len(marked) != len(messages):
            return ()
        limit_idx = len(messages) if end_idx is None else end_idx
        indices = _select_user_anchor_indices(
            messages, marked,
            end_idx=limit_idx,
            max_candidates=max_candidates,
            allow_short_fallback=allow_short_fallback,
        )
        if not indices:
            return ()
        token_cap = len(ids) if max_token_end is None else min(len(ids), max_token_end)
        resolved: list[tuple[int, int]] = []
        prev_end = 0
        for user_idx in indices:
            try:
                marked_content = marked[user_idx].get("content")
                span = _anchor_cache_lookup(service, user_idx, marked_content, original, ids)
                if span is None:
                    located = _locate_user_char_span(
                        service, marked, marked_tools, kwargs, original, user_idx,
                        prefer_prefix=True, require_non_whitespace=True,
                    )
                    if located is None:
                        continue
                    first, last, check_len = located
                    span = _bounds(service, original, first, last, ids, tokenize)
                    _anchor_cache_store(service, user_idx, marked_content, original, check_len, ids, span)
                ab, ae = max(span[0], prev_end), min(span[1], token_cap)
                if 0 <= ab < ae <= len(ids):
                    resolved.append((ab, ae))
                    prev_end = ae
            except Exception:
                continue
        return tuple(resolved)
    except Exception:
        return ()


def encode(service, messages, tools, kwargs, history=None, limit=0):
    from .frontend import mark_think_literals, unmark_think_literals

    marked, marked_tools, _ = mark_think_literals(messages, tools, service.literals,
                                                  keep_tool_wrap=not getattr(service, 'qwen4', False))
    original = service.render_prompt(marked, marked_tools, kwargs)

    def tokenize(text):
        plain_text, plain = unmark_think_literals(text, service.literals)
        return service.tok.encode(plain_text, parse_special=True, plain=plain)

    if history is not None:
        tokenize = history.encoder(service, original, tokenize, limit)
    if messages and messages[-1].get("role") != "user":
        ids = tokenize(original)
        anchor_spans = _resolve_user_anchor_spans(
            service, messages, marked, marked_tools, kwargs, original, ids, tokenize,
            end_idx=len(messages),
            max_candidates=_MAX_ANCHOR_CANDIDATES_TOOL,
            allow_short_fallback=True,
        )
        return Prompt(ids, (0, 0),
                      canonical_end=canonical_end(service, marked, marked_tools, kwargs, original, ids, tokenize),
                      user_anchor_spans=anchor_spans)
    user = next((i for i in range(len(marked) - 1, -1, -1) if marked[i].get("role") == "user"), None)
    if user is None:
        raise ValueError("KVMem retrieval needs a user message")
    content = marked[user].get("content")
    if isinstance(content, list):
        if not _text_part_indices(content, require_non_whitespace=False):
            raise ValueError("KVMem query needs text beside the image")
    elif not isinstance(content, str) or not content.strip():
        raise ValueError("KVMem query must contain text")

    located = _locate_user_char_span(
        service, marked, marked_tools, kwargs, original, user,
        prefer_prefix=False, require_non_whitespace=False,
    )
    if located is None:
        raise ValueError("the chat template cannot prove an unchanged KVMem user-query span")
    first, last, check_len = located

    ids = tokenize(original)
    # BPE can merge text on either side of a character boundary. Include the
    # boundary token that contains query text rather than changing the prompt.
    span = _bounds(service, original, first, last, ids, tokenize)
    if _is_substantial_anchor_text(messages[user].get("content")):
        _anchor_cache_store(service, user, content, original, check_len, ids, span)
    anchor_spans = _resolve_user_anchor_spans(
        service, messages, marked, marked_tools, kwargs, original, ids, tokenize,
        end_idx=user,
        max_candidates=_MAX_ANCHOR_CANDIDATES_USER,
        allow_short_fallback=False,
        max_token_end=span[0],
    )
    return Prompt(ids, span,
                  canonical_end=canonical_end(service, marked, marked_tools, kwargs, original, ids, tokenize),
                  user_anchor=True,
                  user_anchor_spans=anchor_spans)
