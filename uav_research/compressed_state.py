"""Versioned, self-contained zlib encoding of the complete canonical state.

Compression changes representation only. No state field, receipt, random draw,
cursor or trace is removed, and no file outside the snapshot is referenced.
"""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
import hashlib
import io
import json
import marshal
import re
import struct
import sys
import zlib

CODEC_SCHEMA = "uav-zlib-json-state/v1"
_KEYS = {"schema", "raw_sha256", "raw_bytes", "data"}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_BLOCK_BYTES = 1024 * 1024


class CompressedStateError(ValueError):
    """An encoded state fails its format, integrity or JSON requirements."""


def _require(condition, message):
    if not condition:
        raise CompressedStateError(message)


def _native_tree(value):
    """True exactly for ordinary JSON data/tuples accepted by the native encoder.

    The encoder itself checks finite numbers and UTF-8. Check exact types and
    string keys first: json.dumps alone also accepts integer keys and several
    scalar subclasses that have different ledger normalization rules.
    """
    kind = type(value)
    if kind is dict:
        if any(type(key) is not str for key in value):
            return False
        children = value.values()
    elif kind is list or kind is tuple:
        children = value
    else:
        return value is None or kind is str or kind is int or kind is bool or kind is float
    for child in children:
        kind = type(child)
        if child is None or kind is str or kind is int or kind is float or kind is bool:
            continue
        if not _native_tree(child):
            return False
    return True


def _canonical_fragment(value):
    from .ledger import _encode_plain, canonical_bytes
    return _encode_plain(value) if _native_tree(value) else canonical_bytes(value)


class SnapshotEncoder:
    """One writer's bounded cache of canonical snapshot fragments."""

    # These fields contain the repeated full histories. The cap covers retained
    # canonical bytes, not the input tree or temporary encoder workspace.
    _fields = frozenset({
        "initialization", "particles", "round", "archives", "owners", "update",
        "update_log", "repair_log", "complete_results",
    })
    _init_fields = frozenset({"pool", "events", "nearest_cache", "population",
                             "cells", "board_work", "sealed_pool"})
    _menu_fields = frozenset({"parent", "preferred_items", "backup_items",
                             "draws", "duplicate_sources"})
    _capacity = 32 * 1024 * 1024
    # Count digest keys and compressed data. Both caches are local to one
    # RunLedger; keep large checkpoints portable without retaining a raw
    # copy of each compressed block.
    _block_capacity = 32 * 1024 * 1024
    _min_reusable_block = 64 * 1024
    __slots__ = ("_entries", "_size", "_blocks", "_block_bytes")

    def __init__(self):
        self._entries = OrderedDict()
        self._size = 0
        self._blocks = OrderedDict()
        self._block_bytes = 0

    def _fragment(self, key, value, *, cache):
        from .ledger import _encode_plain, canonical_bytes
        if not _native_tree(value):
            return canonical_bytes(value)
        if not cache:
            return _encode_plain(value)
        # Limit marshal to EXACT builtin types before *every* lookup. In
        # particular numpy arrays and other buffer objects never become keys.
        # v2 encodes typed integers, binary64 bits, strings, container types,
        # lengths and contents, without object-sharing references or interning.
        # No marshal data is ever stored or decoded from disk. A reordering
        # of dictionary insertion order can cause only a safe cache miss.
        try:
            local_marker = marshal.dumps(value, 2)
        except (ValueError, OverflowError):
            # marshal can decline deep, acyclic data the JSON encoder accepts.
            return canonical_bytes(value)
        token = hashlib.sha256(local_marker).digest()
        prior = self._entries.get(key)
        if prior is not None and prior[0] == token:
            self._entries.move_to_end(key)
            return prior[1]
        # Compute the cached bytes from exactly the private immutable marker
        # that yielded the token. A concurrent edit of the caller's objects
        # after capture can never install another value under this key.
        captured = marshal.loads(local_marker)
        if not _native_tree(captured):
            # An exceptional external mutation between the initial type check
            # and capture introduced a foreign type. Do not memoize this value.
            return canonical_bytes(value)
        raw = _encode_plain(captured)
        if prior is not None:
            self._size -= len(self._entries.pop(key)[1])
        if len(raw) <= self._capacity:
            while self._size + len(raw) > self._capacity:
                self._size -= len(self._entries.popitem(last=False)[1][1])
            self._entries[key] = (token, raw)
            self._size += len(raw)
        return raw

    def _parts(self, value, path, fields, splits=None):
        from .ledger import _encode_plain
        if type(value) is not dict or any(type(k) is not str for k in value):
            return [_canonical_fragment(value)]
        if not value:
            return [b"{}"]
        parts = [b"{"]
        for name in sorted(value):
            child_path = (*path, name)
            parts.extend((_encode_plain(name), b":"))
            split_encoder = splits.get(name) if splits is not None else None
            if split_encoder is not None:
                parts.extend(split_encoder(value[name], child_path))
            else:
                parts.append(self._fragment(child_path, value[name], cache=name in fields))
            parts.append(b",")
        parts[-1] = b"}"
        return parts

    @staticmethod
    def in_initialization(state):
        phase = state.get("phase") if type(state) is dict else None
        return type(phase) is str and phase == "initialization"

    def encode(self, state, *, retain_parts=False):
        if self.in_initialization(state):
            parts = self._parts(state, (), self._fields, {"initialization": self._encode_initialization})
        else:
            parts = self._parts(state, (), self._fields)
        raw = b"".join(parts)
        return (raw, parts) if retain_parts else raw

    def _encode_initialization(self, state, path):
        return self._parts(state, path, self._init_fields,
                           {"menu": self._encode_menu, "population": self._encode_records,
                            "pool": self._encode_records, "events": self._encode_records})

    def _encode_menu(self, menu, path):
        return self._parts(menu, path, self._menu_fields)

    def _encode_records(self, value, path):
        if type(value) is not list:
            return [self._fragment(path, value, cache=True)]
        if not value:
            return [b"[]"]
        parts = [b"["]
        for index, record in enumerate(value):
            parts.extend((self._fragment((*path, index), record, cache=True), b","))
        parts[-1] = b"]"
        return parts

    @staticmethod
    def _deflate_block(raw):
        compressor = zlib.compressobj(level=1, wbits=-zlib.MAX_WBITS)
        # FULL_FLUSH ends on a byte boundary and clears the LZ77 history.
        # This fragment can precede any other block and has no final marker.
        return compressor.compress(raw) + compressor.flush(zlib.Z_FULL_FLUSH)

    def _reusable_block(self, raw):
        key = hashlib.sha256(raw).digest()
        cached = self._blocks.get(key)
        if cached is not None:
            self._blocks.move_to_end(key)
            return cached
        block = self._deflate_block(raw)
        size = len(key) + len(block)
        if size <= self._block_capacity:
            while self._block_bytes + size > self._block_capacity:
                old, old_block = self._blocks.popitem(last=False)
                self._block_bytes -= len(old) + len(old_block)
            self._blocks[key] = block
            self._block_bytes += size
        return block

    def compress_initialization(self, raw, parts):
        if not any(len(part) >= self._min_reusable_block for part in parts):
            return zlib.compress(raw, level=1)
        # Write one ordinary zlib member, not a chain of zlib streams or a
        # dependent snapshot. Reuse is based on exact immutable part bytes.
        blocks, small = [b"\x78\x01"], []
        for part in parts:
            if len(part) < self._min_reusable_block:
                small.append(part)
                continue
            if small:
                blocks.append(self._deflate_block(b"".join(small)))
                small.clear()
            blocks.append(self._reusable_block(part))
        if small:
            blocks.append(self._deflate_block(b"".join(small)))
        # Complete the DEFLATE stream with an empty final block and append
        # the Adler-32 of all original bytes in zlib's network byte order.
        blocks.extend((b"\x03\x00", struct.pack(">I", zlib.adler32(raw))))
        return b"".join(blocks)


def _checkpoint_fragments(value, depth):
    """Split the host's outer containers, retaining native JSON at the leaves."""
    from .ledger import _encode_plain
    kind = type(value)
    if depth and kind is dict and all(type(key) is str for key in value):
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if index:
                yield b","
            yield _encode_plain(key)
            yield b":"
            yield from _checkpoint_fragments(value[key], depth - 1)
        yield b"}"
    elif depth and kind in (list, tuple):
        yield b"["
        for index, item in enumerate(value):
            if index:
                yield b","
            yield from _checkpoint_fragments(item, depth - 1)
        yield b"]"
    else:
        yield _canonical_fragment(value)


def _compress_checkpoint(state):
    digest = hashlib.sha256()
    compressor = zlib.compressobj(level=1)
    output = io.BytesIO()
    size = 0
    for fragment in _checkpoint_fragments(state, depth=3):
        digest.update(fragment)
        size += len(fragment)
        output.write(compressor.compress(fragment))
    output.write(compressor.flush())
    return output.getvalue(), size, digest.hexdigest()


def _verify_new_stream(compressed, size, expected):
    """Check the exact output without retaining a full decompressed copy."""
    decoder = zlib.decompressobj()
    digest = hashlib.sha256()
    view = memoryview(compressed)
    offset = total = 0
    try:
        while not decoder.eof:
            part = decoder.unconsumed_tail
            if not part:
                part = view[offset:offset + _BLOCK_BYTES]
                offset += len(part)
            raw = decoder.decompress(part, min(_BLOCK_BYTES, size - total + 1))
            _require(raw or part or decoder.eof, "Truncated or oversized zlib state")
            total += len(raw)
            _require(total <= size, "Decompressed byte count differs")
            digest.update(raw)
    except zlib.error as exc:
        raise CompressedStateError("Invalid zlib compressed state") from exc
    _require(offset == len(view) and not decoder.unused_data and not decoder.unconsumed_tail,
             "Trailing or concatenated compressed data")
    _require(total == size and digest.hexdigest() == expected, "Compression round-trip differs")


def compress_state(state, *, encoder=None):
    """Compress exactly the same bytes ordinary ledger JSON would preserve."""
    _require(encoder is None or type(encoder) is SnapshotEncoder, "Invalid state encoder")
    try:
        if (encoder is not None and type(state) is dict and type(state.get("phase")) is str
                and state["phase"] in ("search", "finished")):
            # Search checkpoints contain long result/archive logs. Compress
            # their canonical fragments without joining the full raw state.
            compressed, size, digest = _compress_checkpoint(state)
        elif encoder is not None and encoder.in_initialization(state):
            raw, parts = encoder.encode(state, retain_parts=True)
            compressed = encoder.compress_initialization(raw, parts)
            size, digest = len(raw), hashlib.sha256(raw).hexdigest()
            del raw, parts
        else:
            raw = _canonical_fragment(state) if encoder is None else encoder.encode(state)
            compressed = zlib.compress(raw, level=1)
            size, digest = len(raw), hashlib.sha256(raw).hexdigest()
            del raw
    except (TypeError, ValueError, UnicodeError, OverflowError, RecursionError) as exc:
        raise CompressedStateError("State is not valid canonical JSON") from exc
    _verify_new_stream(compressed, size, digest)
    return {"schema": CODEC_SCHEMA, "raw_sha256": digest, "raw_bytes": size,
            "data": base64.b64encode(compressed).decode("ascii")}


def _read_raw(encoded):
    _require(type(encoded) is dict and set(encoded) == _KEYS, "Invalid compressed-state envelope")
    _require(type(encoded["schema"]) is str and encoded["schema"] == CODEC_SCHEMA,
             "Unsupported compressed-state schema")
    size = encoded["raw_bytes"]
    _require(type(size) is int and 1 <= size < sys.maxsize,
             "Invalid raw byte count")
    digest = encoded["raw_sha256"]
    _require(type(digest) is str and _SHA256.fullmatch(digest) is not None,
             "Invalid raw SHA256")
    data = encoded["data"]
    _require(type(data) is str, "Compressed data must be base64 text")
    try:
        ascii_data = data.encode("ascii")
        compressed = base64.b64decode(ascii_data, validate=True)
    except (UnicodeError, binascii.Error, ValueError) as exc:
        raise CompressedStateError("Invalid base64 compressed state") from exc
    # validate=True alone accepts some noncanonical padding/pad-bit forms.
    _require(base64.b64encode(compressed) == ascii_data, "Noncanonical base64 compressed state")
    raw = _inflate_exact(compressed, size)
    _require(hashlib.sha256(raw).hexdigest() == digest, "Decompressed state digest differs")
    return raw


def _inflate_exact(compressed, size):
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(compressed, max_length=size+1)
    except (zlib.error, OverflowError, ValueError) as exc:
        raise CompressedStateError("Invalid zlib compressed state") from exc
    _require(len(raw) == size, "Decompressed byte count differs")
    _require(decoder.eof, "Truncated or oversized zlib state")
    _require(not decoder.unused_data and not decoder.unconsumed_tail,
             "Trailing or concatenated compressed data")
    return raw


def _decode(encoded):
    raw = _read_raw(encoded)

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate JSON key in compressed state")
            result[key] = value
        return result

    def invalid(token):
        raise CompressedStateError("Non-finite JSON token: " + token)

    try:
        # Canonical state bytes are UTF-8, never encoding-detected UTF-16/32.
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
        # The native encoder rejects exponent-overflow floats and lone
        # surrogate escapes without copying the entire parsed object tree.
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode("utf-8")
    except CompressedStateError:
        raise
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
        raise CompressedStateError("Invalid JSON in compressed state") from exc
    return value


def validate_state(encoded):
    """Strictly validate integrity and JSON once, discarding the parsed value."""
    _decode(encoded)


def expand_state(encoded):
    """Return a new independently mutable full JSON state for every call."""
    return _decode(encoded)
