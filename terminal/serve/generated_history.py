"""Bounded, model-local storage for accepted generation IDs (text and multimodal), independent of native KV."""
from array import array
from collections import OrderedDict
from hashlib import sha256
import json
import threading


def _history_field(value):
    data = value.encode("utf-8") if isinstance(value, str) else value
    return f"{len(data)}#".encode("ascii") + data


def media_fingerprint(modality, data, options=""):
    digest = sha256(data).hexdigest()
    return (
        _history_field(modality)
        + _history_field(str(len(data)))
        + _history_field(digest)
        + _history_field(options)
    ).decode("utf-8")


def find_marker_media(text, marker, identities):
    if not identities:
        return ()
    if not marker:
        return None
    text_bytes = text.encode("utf-8")
    marker_bytes = marker.encode("utf-8")
    spans = []
    pos = 0
    for identity in identities:
        if not identity:
            return None
        at = text_bytes.find(marker_bytes, pos)
        if at < 0:
            return None
        end = at + len(marker_bytes)
        spans.append((at, end, identity))
        pos = end
    if text_bytes.find(marker_bytes, pos) >= 0:
        return None
    return tuple(spans)


def match_prefix_media(seam, prefix_media, incoming_media):
    if len(incoming_media) < len(prefix_media):
        return False, 0
    prev_end = 0
    for i, span in enumerate(prefix_media):
        b_begin, b_end, identity = span
        if b_begin < prev_end or b_begin >= b_end or b_end > seam or not identity:
            return False, 0
        if incoming_media[i] != span:
            return False, 0
        prev_end = b_end
    for span in incoming_media[len(prefix_media):]:
        if span[0] < seam:
            return False, 0
    return True, len(prefix_media)


def extend(key, message, media_identities=None, cursor=None):
    target = message
    content = message.get("content") if isinstance(message, dict) else None
    if media_identities is not None and cursor is not None and isinstance(content, list):
        parts = []
        changed = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                idx = cursor[0]
                cursor[0] += 1
                copied = dict(part)
                if idx < len(media_identities):
                    copied["source"] = media_identities[idx]
                parts.append(copied)
                changed = True
            else:
                parts.append(part)
        if changed:
            target = dict(message)
            target["content"] = parts
    encoded = json.dumps(target, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(key + encoded.encode("ascii")).digest()


def pieces(tokenizer, ids):
    return b"".join(tokenizer.token_bytes(i) for i in ids)


class Directory:
    def __init__(self, max_records=32, max_bytes=32 << 20):
        self.max_records = max_records
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()

    def begin(self, domain, messages, lookup=True, media_identities=None):
        parent = domain
        ancestors = []
        cursor = [0] if media_identities is not None else None
        for message in messages:
            parent = extend(parent, message, media_identities, cursor)
            if message["role"] == "assistant":
                ancestors.append(parent)
        if media_identities is not None and cursor[0] != len(media_identities):
            return None
        with self.lock:
            candidates = [self.entries[k] for k in reversed(ancestors) if self.entries.get(k)] if lookup else []
        return Request(self, parent, candidates, media_identities=media_identities or ())

    @staticmethod
    def charge(key, record):
        if not record:
            return len(key)
        total = len(key) + len(record[0]) + len(record[1])
        if len(record) > 2 and record[2]:
            total += sum(24 + len(span[2]) for span in record[2])
        return total

    def publish(self, key, record):
        with self.lock:
            if key in self.entries:
                old = self.entries.pop(key)
                self.size -= self.charge(key, old)
                if old != record:
                    record = None  # indistinguishable response; keep the tombstone until eviction
            cost = self.charge(key, record)
            if cost > self.max_bytes:
                return
            self.entries[key] = record
            self.size += cost
            while self.size > self.max_bytes or len(self.entries) > self.max_records:
                old_key, old_record = self.entries.popitem(last=False)
                self.size -= self.charge(old_key, old_record)


class Request:
    def __init__(self, directory, parent, candidates, media_identities=()):
        self.directory = directory
        self.parent = parent
        self.candidates = candidates
        self.media_identities = tuple(media_identities)
        self.incoming_media = ()
        self.media_ok = True
        self.prompt_ids = None
        self.reused = 0
        self.pre_expansion_reused = 0
        self.original = ""
        self.output = None

    def encoder(self, service, original, tokenize, limit):
        from .frontend import unmark_think_literals
        self.original = original
        if self.media_identities:
            marks = getattr(service, "image_marks", None)
            if not marks:
                self.media_ok = False
                return tokenize
            mark, before, _ = marks
            marker = (before + mark) if before else mark
            found = find_marker_media(original, marker, self.media_identities)
            if found is None:
                self.media_ok = False
                return tokenize
            self.incoming_media = found
        else:
            self.incoming_media = ()
        original_bytes = original.encode("utf-8")
        eog = getattr(service.engine, "eos_ids", ())
        for entry in self.candidates:
            marked_prefix, packed = entry[0], entry[1]
            prefix_media = entry[2] if len(entry) > 2 else ()
            if not original_bytes.startswith(marked_prefix) or len(marked_prefix) >= len(original_bytes):
                continue
            ok, _ = match_prefix_media(len(marked_prefix), prefix_media, self.incoming_media)
            if not ok:
                continue
            seam = len(marked_prefix.decode("utf-8"))
            suffix = original[seam:]
            tail = tokenize(suffix)
            plain_tail, literal = unmark_think_literals(suffix, service.literals)
            if (not tail or tail[0] not in eog or (literal and literal[0][0] == 0)
                    or pieces(service.tok, tail) != plain_tail.encode("utf-8")):
                continue
            # A worker can accept extra stop IDs. Require an explicitly declared end ID or
            # a complete ChatML end marker, never an ordinary byte inside a split marker.
            declared = getattr(service.tok, "special_ids", {}) or {}
            if (tail[0] not in (declared.get(k) for k in ("eos", "tokenizer.ggml.eos_token_id",
                    "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"))
                    and service.tok.token_bytes(tail[0]) not in (b"<|im_end|>", b"<|endoftext|>")):
                continue
            saved = array("i")
            saved.frombytes(packed)
            if len(saved) + len(tail) > limit:
                continue
            ids = saved.tolist()
            self.reused = len(ids)
            self.pre_expansion_reused = len(ids)

            def effective(text):
                if text == original:
                    return ids + tail
                if len(text) >= seam and original.startswith(text):
                    return ids + tokenize(text[seam:])
                return tokenize(text)
            return effective
        return tokenize

    def observe(self, service, ids, events, cancel):
        from .frontend import unmark_think_literals
        text, reasoning, calls = [], [], []
        for kind, value in events:
            if kind == "event":
                if value.kind == "content":
                    text.append(value.text)
                elif value.kind == "reasoning":
                    reasoning.append(value.text)
                elif value.kind == "tool_call":
                    call = value.call
                    calls.append({"id": call.id, "function": {"name": call.name, "arguments": call.arguments}})
            elif kind == "done" and value["finish"] in ("stop", "length") and not cancel.is_set():
                if not self.media_ok:
                    yield kind, value
                    continue
                assistant = {"role": "assistant", "content": "".join(text)}
                if reasoning:
                    assistant["reasoning_content"] = "".join(reasoning)
                if calls:
                    assistant["tool_calls"] = calls
                key = extend(self.parent, assistant)
                record = None
                base_ids = self.prompt_ids if self.prompt_ids is not None else ids
                if self.output and not any(k in value for k in ("stop_sequence", "tool_markup_retry",
                                                                "unread_tool_markup", "rejected_tool_calls")):
                    raw = self.output
                    if raw[-1] in getattr(service.engine, "eos_ids", ()):
                        raw = raw[:-1]
                    prompt_text, _ = unmark_think_literals(self.original, service.literals)
                    if raw and pieces(service.tok, base_ids) == prompt_text.encode("utf-8"):
                        suffix = pieces(service.tok, raw)
                        try:
                            decoded = suffix.decode("utf-8")
                        except UnicodeDecodeError:
                            pass
                        else:
                            # The frontend uses private-use characters to protect literal control tags.
                            # An actual model output containing one would change bytes on the next unmark.
                            unmarked, translated = unmark_think_literals(decoded, service.literals)
                            if unmarked == decoded and not translated:
                                record = (self.original.encode("utf-8") + suffix,
                                          array("i", list(base_ids) + raw).tobytes(),
                                          self.incoming_media)
                self.directory.publish(key, record)
            yield kind, value
