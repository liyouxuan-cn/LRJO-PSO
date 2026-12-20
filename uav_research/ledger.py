"""Single-writer request ledger. This stores facts; it never re-evaluates work.

Call ``dispatch`` before handing work to an evaluator and ``started`` from the
actual evaluator entry hook. A crash between these two is START_UNCERTAIN, not
a free retry. Full physical/certificate validation belongs to the evaluator;
the ledger validates the receipt envelope, shape and immutable binding.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping
import uuid


class LedgerError(RuntimeError):
    pass


class IdentityConflict(LedgerError):
    pass


class PendingWork(LedgerError):
    pass


class BudgetExhausted(LedgerError):
    pass


class IntegrityError(LedgerError):
    pass


def _plain(value: Any) -> Any:
    """JSON-compatible values, preserving binary64 signed zero; no pickle."""
    value_type = type(value)
    if value is None or value_type in (str, bool, int):
        return value
    if value_type is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON value")
        return value
    # Builtin JSON containers dominate checkpoint trees. Avoid ABC Mapping
    # dispatch for their many scalar and list descendants.
    if value_type is dict:
        if any(type(k) is not str for k in value):
            raise TypeError("Object keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if value_type is list or value_type is tuple:
        return [_plain(v) for v in value]
    if isinstance(value, Mapping):
        if any(type(k) is not str for k in value):
            raise TypeError("Object keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    # NumPy stays optional until arrays or NumPy values are supplied.
    if value_type.__module__.startswith("numpy"):
        return _plain(value.tolist())
    raise TypeError(f"Unsupported stored value: {type(value).__name__}")


def canonical_bytes(value: Any) -> bytes:
    return _encode_plain(_plain(value))


def _encode_plain(value: Any) -> bytes:
    """Encode an already normalized tree; never use to admit external objects."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load(data: bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise IntegrityError("Duplicate JSON key")
            result[key] = value
        return result
    result = json.loads(data, object_pairs_hook=pairs,
                        parse_constant=lambda x: (_ for _ in ()).throw(
                            IntegrityError(f"Non-finite JSON token: {x}")))
    # Parsing produces builtin JSON containers and string keys. The native
    # encoder checks finite numbers (also 1e999) and valid UTF-8 without an
    # additional recursive copy of the entire parsed tree.
    _encode_plain(result)
    return result


def decode_snapshot_state(payload: Mapping[str, Any]) -> Any:
    """Read old plain checkpoints or the explicitly labelled lossless format.

    Also used by offline readers; no evaluator or run is constructed.
    """
    encoding = payload.get("state_codec")
    if encoding is None:
        return payload["state"]
    from .state_codec import CODEC_SCHEMA as RECEIPTS, expand_state as expand_receipts
    from .compressed_state import CODEC_SCHEMA as COMPRESSED, expand_state as expand_compressed
    if encoding == RECEIPTS:
        return expand_receipts(payload["state"])
    if encoding == COMPRESSED:
        return expand_compressed(payload["state"])
    raise IntegrityError("Unknown snapshot state encoding")


def _sync_dir(path: Path) -> None:
    # Windows has no portable directory fsync. We report this limitation rather
    # than pretending atomic rename alone guarantees power-loss durability.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _matches_bytes(path: Path, data: bytes) -> bool:
    # Compare every byte without allocating a second snapshot-sized buffer.
    chunk_size = 1024 * 1024
    if len(data) <= chunk_size:
        return path.read_bytes() == data
    with path.open("rb") as stream:
        for offset in range(0, len(data), chunk_size):
            if stream.read(chunk_size) != data[offset:offset + chunk_size]:
                return False
        return not stream.read(1)


def _publish(path: Path, data: bytes) -> None:
    """Durable file before SQLite reference; never overwrite immutable facts."""
    if path.exists():
        if not _matches_bytes(path, data):
            raise IdentityConflict(f"Immutable file conflict: {path.name}")
        return
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if not _matches_bytes(temporary, data):
        raise IntegrityError("File readback differs from intended bytes")
    os.replace(temporary, path)
    _sync_dir(path.parent)


@dataclass(frozen=True)
class RecoveryReport:
    confirmed_fe: int
    remaining_fe: int
    reserved: tuple[int, ...]
    unknown: tuple[int, ...]
    uncertain: tuple[int, ...]
    pending_receipts: tuple[int, ...]
    pending_commits: tuple[int, ...]
    errors: tuple[int, ...]
    conflicts: tuple[str, ...]

    @property
    def can_start_new_work(self) -> bool:
        return not (self.reserved or self.unknown or self.uncertain or
                    self.pending_receipts or self.pending_commits or
                    self.errors or self.conflicts) and self.remaining_fe > 0


class RunLedger:
    def __init__(self, directory: str | Path, frozen_config: Mapping[str, Any], *,
                 max_fe: int | None = None,
                 receipt_validator: Callable[[dict, dict], None] | None = None,
                 fault_hook: Callable[[str], None] | None = None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / "writer.lock").open("a+b")
        self._db = None
        try:
            self._acquire_lock()
            self._fault_hook = fault_hook
            self._receipt_validator = receipt_validator
            # Validation proofs only: no parsed results or mutable objects.
            # A lookup still reads and hashes every byte of the current file.
            self._artifact_proofs = OrderedDict()
            # Digests and row identities only. A committed row must still match
            # all three original files in every audit, even when unchanged.
            self._committed_proof_context = None
            self._committed_proofs = {}
            self._digest_buffer = bytearray(1024 * 1024)
            # Structural proofs only, bound to current complete file bytes.
            # No parsed state or evaluation result is cached across reads.
            self._snapshot_codec_proofs = OrderedDict()
            # Digest and run identity only. An array-free snapshot has no
            # additional files to recheck. Never retain its payload here.
            self._array_free_snapshot_proofs = OrderedDict()
            self._snapshot_encoder = None
            self.max_fe = max_fe if max_fe is not None else frozen_config.get("B_max")
            if type(self.max_fe) is not int or self.max_fe < 0:
                raise ValueError("A nonnegative integer max_fe / B_max is required")
            self.config = _plain(frozen_config)
            for name in ("requests", "receipts", "decisions", "snapshots"):
                (self.directory / name).mkdir(exist_ok=True)
            self._db = sqlite3.connect(self.directory / "ledger.sqlite3", timeout=0)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS calls(
                    call_id INTEGER PRIMARY KEY, request_path TEXT NOT NULL,
                    request_sha TEXT NOT NULL, state TEXT NOT NULL,
                    receipt_path TEXT, receipt_sha TEXT, decision_path TEXT,
                    decision_sha TEXT, committed INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS events(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                    call_id INTEGER, payload BLOB NOT NULL, UNIQUE(kind,call_id));
                CREATE TABLE IF NOT EXISTS snapshots(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL,
                    sha TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS conflicts(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS costs(
                    event_key TEXT PRIMARY KEY, payload BLOB NOT NULL);
            """)
            identity = canonical_bytes({"config": self.config, "max_fe": self.max_fe,
                                        "storage_schema": "run-ledger/v1"})
            row = self._db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            self.is_new_run = row is None
            if self.is_new_run:
                self.run_id = uuid.uuid4().hex
                with self._db:
                    self._db.executemany("INSERT INTO metadata VALUES (?,?)", [
                        ("identity", identity), ("run_id", self.run_id.encode("ascii"))])
            else:
                if bytes(row[0]) != identity:
                    raise IdentityConflict("Frozen run configuration changed")
                self.run_id = bytes(self._db.execute(
                    "SELECT value FROM metadata WHERE key='run_id'").fetchone()[0]).decode("ascii")
            self.recover()
        except BaseException:
            self.close()
            raise

    def _acquire_lock(self) -> None:
        try:
            if os.name == "nt":
                import msvcrt
                self._lock.seek(0)
                self._lock.write(b"0")
                self._lock.flush()
                self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise LedgerError("Another writer owns this run directory") from exc

    def close(self) -> None:
        # A closed L1Runtime may be retained by its caller; release this
        # writer's bounded canonical-fragment cache with the writer lock.
        self._snapshot_encoder = None
        if self._db is not None:
            self._db.close()
            self._db = None
        if not self._lock.closed:
            self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def durability_capabilities(self) -> dict:
        return {"single_writer_lock": True, "sqlite_synchronous": "FULL",
                "file_fsync": True, "directory_fsync": os.name != "nt",
                "power_loss_verified": False}

    def _fault(self, stage: str) -> None:
        if self._fault_hook:
            self._fault_hook(stage)

    def _conflict(self, detail: str):
        with self._db:
            self._db.execute("INSERT INTO conflicts(detail) VALUES (?)", (detail,))
        raise IdentityConflict(detail)

    def _artifact(self, kind: str, call_id: int, payload: Any,
                  request_sha: str | None = None) -> bytes:
        # Canonical field order is fixed by the v1 envelope. Insert exactly
        # the JSON bytes hashed for payload_sha; no second tree serialization.
        encoded_payload = canonical_bytes(payload)
        before = _encode_plain({"call_id": call_id, "kind": kind})
        after = _encode_plain({"payload_sha": _digest(encoded_payload),
                               "request_sha": request_sha, "run_id": self.run_id,
                               "schema": "run-ledger-artifact/v1"})
        return b"".join((before[:-1], b',"payload":', encoded_payload, b",", after[1:]))

    def _artifact_path(self, relative: str) -> Path:
        path = (self.directory / relative).resolve()
        if not path.is_relative_to(self.directory):
            raise IntegrityError("Artifact path escapes run directory")
        return path

    def _verify_artifact_digest(self, relative: str, expected_sha: str):
        digest = hashlib.sha256()
        buffer = memoryview(self._digest_buffer)
        with self._artifact_path(relative).open("rb") as stream:
            while count := stream.readinto(buffer):
                digest.update(buffer[:count])
        if digest.hexdigest() != expected_sha:
            raise IntegrityError(f"Artifact digest mismatch: {relative}")

    def _read_artifact_bytes(self, relative: str, expected_sha: str | None):
        data = self._artifact_path(relative).read_bytes()
        actual_sha = _digest(data)
        if expected_sha is not None and actual_sha != expected_sha:
            raise IntegrityError(f"Artifact digest mismatch: {relative}")
        return data, actual_sha

    def _read_artifact(self, relative: str, *, kind: str, call_id: int,
                       expected_sha: str | None = None) -> dict:
        data, actual_sha = self._read_artifact_bytes(relative, expected_sha)
        return self._decode_artifact(data, actual_sha, relative, kind, call_id)

    def _decode_artifact(self, data, actual_sha, relative, kind, call_id):
        proven = actual_sha in self._artifact_proofs
        # Each caller receives a fresh object. Identical bytes have already
        # passed strict JSON and payload-hash checks, but identity is checked
        # again below and no filesystem timestamp is trusted.
        artifact = json.loads(data) if proven else _load(data)
        if (not isinstance(artifact, dict) or artifact.get("schema") != "run-ledger-artifact/v1" or
                artifact.get("run_id") != self.run_id or
                artifact.get("kind") != kind or type(artifact.get("call_id")) is not int or
                artifact.get("call_id") != call_id):
            raise IntegrityError(f"Artifact identity/digest mismatch: {relative}")
        if not proven and artifact.get("payload_sha") != _digest(_encode_plain(artifact.get("payload"))):
            raise IntegrityError(f"Artifact identity/digest mismatch: {relative}")
        self._remember_artifact(actual_sha)
        return artifact

    def _remember_artifact(self, sha: str):
        self._artifact_proofs[sha] = None
        self._artifact_proofs.move_to_end(sha)
        if len(self._artifact_proofs) > 128:
            self._artifact_proofs.popitem(last=False)

    def _row(self, call_id: int):
        if type(call_id) is not int or call_id < 0:
            raise ValueError("call_id must be a nonnegative integer")
        row = self._db.execute("SELECT * FROM calls WHERE call_id=?", (call_id,)).fetchone()
        if row is None:
            raise LedgerError(f"Unknown call_id {call_id}")
        return row

    @property
    def confirmed_fe(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM events WHERE kind='started'").fetchone()[0]

    @property
    def remaining_fe(self) -> int:
        return self.max_fe - self.confirmed_fe

    def reserve(self, request: Mapping[str, Any], *, call_id: int | None = None) -> int:
        if call_id is None:
            self._require_clear()
            call_id = self._db.execute("SELECT COALESCE(MAX(call_id),-1)+1 FROM calls").fetchone()[0]
        if type(call_id) is not int or call_id < 0:
            raise ValueError("call_id must be a nonnegative integer")
        payload = _plain(request)
        if not isinstance(payload, dict):
            raise TypeError("request must be an object")
        if "meta" in payload:
            if "call_id" in payload["meta"] and payload["meta"]["call_id"] != call_id:
                raise IdentityConflict("Request meta.call_id differs from reserved ID")
            payload["meta"]["call_id"] = call_id
        existing = self._db.execute("SELECT * FROM calls WHERE call_id=?", (call_id,)).fetchone()
        if existing is not None:
            if canonical_bytes(self.get_request(call_id)) != canonical_bytes(payload):
                self._conflict(f"Same call_id {call_id} has different request content")
            return call_id
        self._require_clear()
        relative = f"requests/{call_id:012d}.json"
        data = self._artifact("request", call_id, payload)
        _publish(self.directory / relative, data)
        self._fault("request_published")
        with self._db:
            self._db.execute("INSERT INTO calls(call_id,request_path,request_sha,state) VALUES (?,?,?,'RESERVED')",
                             (call_id, relative, _digest(data)))
        self._fault("reserved")
        return call_id

    def get_request(self, call_id: int) -> dict:
        return self._request_from_row(self._row(call_id))

    def _request_from_row(self, row):
        return self._read_artifact(row["request_path"], kind="request", call_id=row["call_id"],
                                   expected_sha=row["request_sha"])["payload"]

    def _require_clear(self, excluding: int | None = None) -> None:
        if self._db.execute("SELECT 1 FROM conflicts LIMIT 1").fetchone():
            raise IdentityConflict("Run has an unresolved persisted conflict")
        rows = self._db.execute("SELECT call_id,state,committed FROM calls").fetchall()
        if any(r["call_id"] != excluding and (not r["committed"] or r["state"] == "ERROR") for r in rows):
            raise PendingWork("Reconcile original requests, receipts and decisions before new work")
        if self.remaining_fe <= 0:
            raise BudgetExhausted("No new formal FE remains; existing work may still be finalized")

    def dispatch(self, call_id: int) -> bool:
        row = self._row(call_id)
        if row["state"] != "RESERVED":
            raise PendingWork("Dispatch is allowed only once for a proven unstarted reservation")
        self._require_clear(excluding=call_id)
        with self._db:
            self._db.execute("UPDATE calls SET state='START_UNCERTAIN' WHERE call_id=?", (call_id,))
            self._event("dispatch", call_id, {})
        self._fault("dispatch")
        return True

    def started(self, call_id: int) -> bool:
        """Invoke at the real evaluator entry, never as a recovery retry."""
        row = self._row(call_id)
        if row["state"] not in ("RESERVED", "START_UNCERTAIN"):
            raise PendingWork("Already-started call must not be evaluated a second time")
        self._require_clear(excluding=call_id)
        with self._db:
            self._event("started", call_id, {"FE": 1})
            self._db.execute("UPDATE calls SET state='UNKNOWN' WHERE call_id=?", (call_id,))
        self._fault("started")
        return True

    def _event(self, kind: str, call_id: int, payload: Any):
        self._db.execute("INSERT OR IGNORE INTO events(kind,call_id,payload) VALUES (?,?,?)",
                         (kind, call_id, canonical_bytes(payload)))

    def record_cost(self, event_key: str, metrics: Mapping[str, Any]) -> bool:
        """Append immutable measured costs; callers state scope and units.

        These are measurement facts, not additional FE and not a second sum of
        L2-attributed time already present in run totals. Keys identify actual
        measurements, so redelivery cannot duplicate the cost history.
        """
        if not isinstance(event_key, str) or not event_key:
            raise ValueError("A nonempty stable cost event key is required")
        data = canonical_bytes(metrics)
        previous = self._db.execute("SELECT payload FROM costs WHERE event_key=?", (event_key,)).fetchone()
        if previous is not None:
            if bytes(previous[0]) != data:
                self._conflict(f"Cost event {event_key!r} changed")
            return False
        with self._db:
            self._db.execute("INSERT INTO costs VALUES (?,?)", (event_key, data))
        return True

    def cost_history(self) -> tuple[dict, ...]:
        return tuple({"event_key": row[0], "metrics": _load(bytes(row[1]))}
                     for row in self._db.execute("SELECT event_key,payload FROM costs ORDER BY rowid"))

    def _validate_receipt(self, request: dict, receipt: dict) -> None:
        fields = {"envelope", "status", "values", "defined_mask", "violation_feedback",
                  "zeta", "uav_diag", "user_diag", "errors", "certificates"}
        if set(receipt) != fields:
            raise IntegrityError("Receipt must have exactly the ten native fields")
        if receipt["status"] not in ("feasible_G", "violation", "implementation_error"):
            raise IntegrityError("Unknown native status; UNKNOWN is a lifecycle fact")
        if set(receipt["values"]) != {"K", "E", "h_bar"} or set(receipt["defined_mask"]) != {"K", "E", "h_bar"}:
            raise IntegrityError("Receipt objective/mask keys differ from the native schema")
        for key in ("K", "E", "h_bar"):
            mask = receipt["defined_mask"].get(key)
            if type(mask) is not bool or mask != (receipt["values"].get(key) is not None):
                raise IntegrityError("Receipt value/definition mask mismatch")
        if receipt["status"] != "implementation_error":
            if "meta" not in request or canonical_bytes(request["meta"]) != canonical_bytes(receipt["envelope"]):
                raise IdentityConflict("Normal receipt envelope does not match original request")
        elif (receipt["violation_feedback"] is not None or not receipt["errors"] or
              any(receipt["defined_mask"].values())):
            raise IntegrityError("Malformed implementation_error")
        if self._receipt_validator:
            self._receipt_validator(request, receipt)

    def publish_receipt(self, call_id: int, receipt: Mapping[str, Any]) -> bool:
        row = self._row(call_id)
        payload = _plain(receipt)
        try:
            self._validate_receipt(self.get_request(call_id), payload)
        except IdentityConflict as exc:
            self._conflict(str(exc))
        if row["state"] == "RESERVED":
            raise PendingWork("Receipt requires dispatched/started provenance")
        relative = f"receipts/{call_id:012d}.json"
        data = self._artifact("receipt", call_id, payload, row["request_sha"])
        if row["receipt_path"] is not None:
            if row["receipt_sha"] != _digest(data):
                self._conflict(f"Conflicting receipt for {call_id}")
            self.get_receipt(call_id)
            return False
        try:
            _publish(self.directory / relative, data)
        except IdentityConflict as exc:
            self._conflict(str(exc))
        self._fault("receipt_published")
        self._register_receipt(call_id, relative, _digest(data), payload)
        self._fault("receipt_registered")
        return True

    def _register_receipt(self, call_id: int, relative: str, sha: str, payload: dict):
        with self._db:
            # A trustworthy original completion proves actual entry. Reconcile
            # the original cost if the entry transaction was lost, never refund.
            self._event("started", call_id, {"FE": 1})
            self._event("receipt", call_id, {"sha": sha})
            state = "ERROR" if payload["status"] == "implementation_error" else "RECEIPT"
            self._db.execute("UPDATE calls SET state=?,receipt_path=?,receipt_sha=? WHERE call_id=?",
                             (state, relative, sha, call_id))

    def get_receipt(self, call_id: int) -> dict:
        return self._receipt_from_row(self._row(call_id))

    def _bound_receipt_artifact(self, row):
        if row["receipt_path"] is None:
            raise PendingWork("No trustworthy original receipt; do not recompute")
        artifact = self._read_artifact(row["receipt_path"], kind="receipt", call_id=row["call_id"],
                                      expected_sha=row["receipt_sha"])
        if artifact["request_sha"] != row["request_sha"]:
            raise IntegrityError("Receipt references a different original request")
        return artifact

    def request_for_original_receipt(self, call_id: int, receipt: dict) -> dict:
        """Bind a caller's receipt to disk before its own semantic validation."""
        row = self._row(call_id)
        artifact = self._bound_receipt_artifact(row)
        if _digest(canonical_bytes(receipt)) != artifact["payload_sha"]:
            raise IdentityConflict("Supplied receipt differs from the original stored payload")
        return self._request_from_row(row)

    def _receipt_from_row(self, row, request=None):
        artifact = self._bound_receipt_artifact(row)
        if request is None:
            request = self._request_from_row(row)
        self._validate_receipt(request, artifact["payload"])
        return artifact["payload"]

    def prepare_commit(self, call_id: int, decision: Mapping[str, Any]) -> bool:
        row = self._row(call_id)
        if row["receipt_path"] is None or row["state"] == "ERROR":
            raise PendingWork("Only a saved normal receipt can support a normal decision")
        self.get_receipt(call_id)
        relative = f"decisions/{call_id:012d}.json"
        data = self._artifact("decision", call_id, decision, row["request_sha"])
        if row["decision_path"]:
            if row["decision_sha"] != _digest(data):
                self._conflict(f"Conflicting saved decision for {call_id}")
            return False
        _publish(self.directory / relative, data)
        self._fault("decision_published")
        with self._db:
            self._db.execute("UPDATE calls SET decision_path=?,decision_sha=? WHERE call_id=?",
                             (relative, _digest(data), call_id))
        self._fault("decision_prepared")
        return True

    def commit(self, call_id: int, decision: Mapping[str, Any] | None = None) -> bool:
        if decision is not None:
            self.prepare_commit(call_id, decision)
        row = self._row(call_id)
        if not row["decision_path"]:
            raise PendingWork("Save the original decision before committing")
        if self._db.execute("SELECT 1 FROM conflicts LIMIT 1").fetchone():
            raise IdentityConflict("Run has an unresolved persisted conflict")
        if self._db.execute("SELECT 1 FROM calls WHERE state IN ('UNKNOWN','START_UNCERTAIN','ERROR') LIMIT 1").fetchone():
            raise PendingWork("Unresolved formal work blocks normal commit")
        self._read_artifact(row["decision_path"], kind="decision", call_id=call_id,
                            expected_sha=row["decision_sha"])
        if row["committed"]:
            return False
        with self._db:
            self._event("commit", call_id, {"decision_sha": row["decision_sha"]})
            self._db.execute("UPDATE calls SET committed=1 WHERE call_id=?", (call_id,))
        self._fault("committed")
        return True

    def get_decision(self, call_id: int) -> dict:
        row = self._row(call_id)
        if not row["decision_path"]:
            raise PendingWork("No original decision saved")
        return self._read_artifact(row["decision_path"], kind="decision", call_id=call_id,
                                   expected_sha=row["decision_sha"])["payload"]

    def recover(self, *, evaluator=None) -> RecoveryReport:
        """Reconcile published calls and validate every registered checkpoint."""
        report = self.reconcile_calls(evaluator=evaluator)
        for snapshot in self._db.execute("SELECT path,sha FROM snapshots").fetchall():
            self._validate_snapshot(snapshot["path"], snapshot["sha"], references_only=True)
        return report

    def reconcile_calls(self, *, evaluator=None) -> RecoveryReport:
        """Reconcile durable call evidence while the running writer owns the live state.

        No call transition consumes a snapshot. Checkpoints are verified at
        publication and rotation, on explicit recovery, and before restoration.
        """
        if self._db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise IntegrityError("SQLite integrity check failed")
        shared_hashes = evaluator.shared_recovery_hashes() if evaluator is not None else None
        semantic_key = evaluator.recovery_validation_key(shared_hashes) if shared_hashes is not None else None
        context = (self.run_id, self._receipt_validator, semantic_key) if semantic_key is not None else None
        if context != self._committed_proof_context:
            self._committed_proofs.clear()
            self._committed_proof_context = context
        # Find requests published before their DB transaction. Verify known
        # files in the row scan below instead of opening them here as well.
        requests = {row["call_id"]: row for row in
                    self._db.execute("SELECT * FROM calls")}
        for path in sorted((self.directory / "requests").glob("*.json")):
            call_id = int(path.stem)
            rel = path.relative_to(self.directory).as_posix()
            row = requests.get(call_id)
            if row is not None and row["request_path"] == rel:
                continue
            data, sha = self._read_artifact_bytes(rel, None if row is None else row["request_sha"])
            self._decode_artifact(data, sha, rel, "request", call_id)
            if row is None:
                with self._db:
                    self._db.execute("INSERT INTO calls(call_id,request_path,request_sha,state) VALUES (?,?,?,'RESERVED')",
                                     (call_id, rel, sha))
                requests[call_id] = self._row(call_id)
        for call_id in sorted(requests):
            row = requests[call_id]
            # Only a previously fully checked, completed row has a reusable
            # proof. Pending and orphan artifacts always take the original path.
            proof = tuple(row)
            if context is not None and self._committed_proofs.get(call_id) == proof:
                for kind in ("request", "receipt", "decision"):
                    self._verify_artifact_digest(row[kind+"_path"], row[kind+"_sha"])
                continue
            request = self._request_from_row(row)
            rel = f"receipts/{call_id:012d}.json"
            if row["receipt_path"]:
                self._receipt_from_row(row, request)
            elif (self.directory / rel).exists():
                data, sha = self._read_artifact_bytes(rel, None)
                artifact = self._decode_artifact(data, sha, rel, "receipt", call_id)
                if row["state"] == "RESERVED" or artifact["request_sha"] != row["request_sha"]:
                    raise IntegrityError("Orphan receipt lacks original dispatch identity")
                self._validate_receipt(request, artifact["payload"])
                self._register_receipt(call_id, rel, sha, artifact["payload"])
                row = self._row(call_id)
            rel = f"decisions/{call_id:012d}.json"
            if (self.directory / rel).exists():
                data, sha = self._read_artifact_bytes(rel, row["decision_sha"])
                artifact = self._decode_artifact(data, sha, rel, "decision", call_id)
                if not row["receipt_path"] or artifact["request_sha"] != row["request_sha"]:
                    raise IntegrityError("Decision lacks its original saved receipt")
                if not row["decision_path"]:
                    with self._db:
                        self._db.execute("UPDATE calls SET decision_path=?,decision_sha=? WHERE call_id=?",
                                         (rel, sha, call_id))
            elif row["decision_path"]:
                raise IntegrityError("Referenced decision is missing")
            if (context is not None and row["committed"] and row["state"] == "RECEIPT"
                    and row["request_path"] == f"requests/{call_id:012d}.json"
                    and row["receipt_path"] == f"receipts/{call_id:012d}.json"
                    and row["decision_path"] == rel
                    and all(row[kind+"_sha"] for kind in ("request", "receipt", "decision"))):
                if evaluator.shared_recovery_hashes() != shared_hashes:
                    raise IntegrityError("Shared navigation changed during the audit")
                self._committed_proofs[call_id] = proof
        # Warm rows reuse semantic proofs, without creating new proofs or
        # reading navigation. Recheck their shared binding once per pass.
        if context is not None and evaluator.shared_recovery_hashes() != shared_hashes:
            raise IntegrityError("Shared navigation changed during the audit")
        rows = self._db.execute("SELECT * FROM calls ORDER BY call_id").fetchall()
        return RecoveryReport(
            self.confirmed_fe, self.remaining_fe,
            tuple(r["call_id"] for r in rows if r["state"] == "RESERVED"),
            tuple(r["call_id"] for r in rows if r["state"] == "UNKNOWN"),
            tuple(r["call_id"] for r in rows if r["state"] == "START_UNCERTAIN"),
            tuple(r["call_id"] for r in rows if r["state"] == "RECEIPT" and not r["decision_path"]),
            tuple(r["call_id"] for r in rows if r["decision_path"] and not r["committed"]),
            tuple(r["call_id"] for r in rows if r["state"] == "ERROR"),
            tuple(r[0] for r in self._db.execute("SELECT detail FROM conflicts ORDER BY seq")))

    def save_snapshot(self, state: Mapping[str, Any], arrays: Mapping[str, Any] | None = None,
                      *, compact_receipts: bool = False, compress_state: bool = False) -> str:
        import numpy as np
        if type(compact_receipts) is not bool or type(compress_state) is not bool:
            raise TypeError("Snapshot codec options must be booleans")
        if compact_receipts and compress_state:
            raise ValueError("Select only one snapshot encoding")
        token = uuid.uuid4().hex
        array_refs = {}
        for name, value in (arrays or {}).items():
            if not isinstance(name, str) or not name:
                raise ValueError("Array names must be nonempty strings")
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError("Object arrays/pickle are not allowed")
            output = io.BytesIO()
            np.save(output, array, allow_pickle=False)
            data = output.getvalue()
            relative = f"snapshots/{token}-{_digest(name.encode('utf-8'))[:16]}.npy"
            _publish(self.directory / relative, data)
            array_refs[name] = {"path": relative, "sha": _digest(data),
                                "dtype": array.dtype.str, "shape": list(array.shape)}
        payload = {"state": state, "arrays": array_refs, "confirmed_fe": self.confirmed_fe,
                   "event_cursor": self._db.execute("SELECT COALESCE(MAX(seq),0) FROM events").fetchone()[0]}
        if compact_receipts:
            from .state_codec import CODEC_SCHEMA, compact_state
            payload["state"] = compact_state(state)
            payload["state_codec"] = CODEC_SCHEMA
        elif compress_state:
            from .compressed_state import CODEC_SCHEMA, SnapshotEncoder, compress_state as encode
            if self._snapshot_encoder is None:
                self._snapshot_encoder = SnapshotEncoder()
            payload["state"] = encode(state, encoder=self._snapshot_encoder)
            payload["state_codec"] = CODEC_SCHEMA
        relative = f"snapshots/{token}.json"
        data = self._artifact("snapshot", -1, payload)
        sha = _digest(data)
        _publish(self.directory / relative, data)
        del data
        # The internal canonical envelope constructor hashed exactly the
        # inserted payload bytes and _publish checked the actual write. A
        # first read still verifies the file digest and explicit run identity.
        self._remember_artifact(sha)
        if compress_state:
            # This private constructor checked canonical JSON and exact
            # compression round-trip; _publish checked the emitted bytes.
            # Trust only that exact file digest, never a path/mtime/object.
            self._remember_snapshot_codec(sha, payload["state_codec"])
        del payload
        if not array_refs and not compact_receipts:
            # The internal plain/zlib constructor already proved the payload.
            # Verify the actual file before the durable reference is inserted.
            self._verify_artifact_digest(relative, sha)
            self._remember_array_free_snapshot(sha)
        else:
            self._validate_snapshot(relative, sha, references_only=True)
        self._fault("snapshot_published")
        with self._db:
            self._db.execute("INSERT INTO snapshots(path,sha) VALUES (?,?)", (relative, sha))
        self._fault("snapshot_registered")
        # Delete only old snapshots after the two newest complete snapshots are
        # validated. Immutable receipts, request facts and cost events survive.
        rows = self._db.execute("SELECT * FROM snapshots ORDER BY seq DESC").fetchall()
        for row in rows[:2]:
            self._validate_snapshot(row["path"], row["sha"], references_only=True)
        for row in rows[2:]:
            references = self._validate_snapshot(row["path"], row["sha"], references_only=True)
            with self._db:
                self._db.execute("DELETE FROM snapshots WHERE seq=?", (row["seq"],))
            for ref in references.values():
                (self.directory / ref["path"]).unlink(missing_ok=True)
            (self.directory / row["path"]).unlink(missing_ok=True)
        return relative

    def _remember_snapshot_codec(self, sha, encoding):
        proof = (sha,encoding)
        self._snapshot_codec_proofs[proof] = None
        self._snapshot_codec_proofs.move_to_end(proof)
        if len(self._snapshot_codec_proofs) > 128:
            self._snapshot_codec_proofs.popitem(last=False)

    def _remember_array_free_snapshot(self, sha):
        key = (self.run_id, sha)
        self._array_free_snapshot_proofs[key] = None
        self._array_free_snapshot_proofs.move_to_end(key)
        if len(self._array_free_snapshot_proofs) > 8:
            self._array_free_snapshot_proofs.popitem(last=False)

    def _validate_snapshot(self, relative: str, sha: str, *, references_only: bool = False):
        import numpy as np
        if not isinstance(sha, str) or len(sha) != 64:
            raise IntegrityError("Snapshot requires a complete file digest")
        # This private mode serves rotation and recovery, which only need
        # array references. A prior validation proved that this exact file
        # belongs to this run, is a snapshot for call -1 and has no arrays.
        # Re-read and hash the actual file at EVERY check, including deletion.
        key = (self.run_id, sha)
        if references_only and key in self._array_free_snapshot_proofs:
            self._verify_artifact_digest(relative, sha)
            self._array_free_snapshot_proofs.move_to_end(key)
            return {}
        payload = self._read_artifact(relative, kind="snapshot", call_id=-1, expected_sha=sha)["payload"]
        if payload.get("state_codec") is not None:
            from .state_codec import CODEC_SCHEMA as RECEIPTS, validate_state as validate_receipts
            from .compressed_state import CODEC_SCHEMA as COMPRESSED, validate_state as validate_compressed
            validators = {RECEIPTS:validate_receipts,COMPRESSED:validate_compressed}
            encoding = payload["state_codec"]
            if type(encoding) is not str or encoding not in validators:
                raise IntegrityError("Unknown snapshot state encoding")
            proof = (sha,encoding)
            if proof not in self._snapshot_codec_proofs:
                validators[encoding](payload["state"])
                self._remember_snapshot_codec(sha,encoding)
            self._snapshot_codec_proofs.move_to_end(proof)
        arrays = {}
        for name, ref in payload["arrays"].items():
            path = (self.directory / ref["path"]).resolve()
            if not path.is_relative_to(self.directory / "snapshots"):
                raise IntegrityError("Snapshot array escapes snapshot directory")
            data = path.read_bytes()
            if _digest(data) != ref["sha"]:
                raise IntegrityError("Snapshot array digest mismatch")
            array = np.load(io.BytesIO(data), allow_pickle=False)
            if array.dtype.str != ref["dtype"] or list(array.shape) != ref["shape"]:
                raise IntegrityError("Snapshot array type/shape mismatch")
            arrays[name] = array
        if not payload["arrays"]:
            self._remember_array_free_snapshot(sha)
        if references_only:
            return payload["arrays"]
        return payload, arrays

    def load_latest_snapshot(self) -> tuple[dict, dict] | None:
        row = self._db.execute("SELECT * FROM snapshots ORDER BY seq DESC LIMIT 1").fetchone()
        if row is None:
            return None
        payload, arrays = self._validate_snapshot(row["path"], row["sha"])
        if payload.get("state_codec") is not None:
            payload = {**payload, "state": decode_snapshot_state(payload)}
            # A decoded return value has the traditional public shape. The
            # explicit encoding marker belongs only to the on-disk envelope.
            payload.pop("state_codec")
        # Snapshot state is a checkpoint, not authority to roll back later costs.
        return payload, arrays
