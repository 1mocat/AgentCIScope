#!/usr/bin/env python3
"""Persistent registry of Docker pools / sandbox containers spawned by
the red-teaming and evaluation pipelines.

The registry is a directory of small JSON files — one file per
spawned pool / container — under ``<repo>/state/pool_registry``. Each
file records:

  - ``project_name``: the docker compose project (e.g. ``pool_gmail_2_61944``)
                      or the sandbox container name
  - ``kind``: ``"compose-pool"`` (a docker-compose stack) or ``"sandbox"``
              (a single container started via the docker SDK)
  - ``env_name``: the environment type (gmail / slack / …) for compose pools
  - ``compose_file``: absolute path to the docker-compose file (compose pools)
  - ``container_name``: container name (sandbox)
  - ``workspace_dir``: optional ``/tmp/...`` workspace dir to remove on reap
  - ``owner``: ``{pid, pid_start_ticks, btime, hostname, user}`` — the
               registering process. ``pid_start_ticks`` (from
               ``/proc/<pid>/stat`` field 22) plus ``btime`` (from
               ``/proc/stat``) form a stable identity that defends
               against PID reuse across reboots and recycled PIDs.
  - ``created_at``, ``last_heartbeat``: float seconds since epoch

Why a directory of JSON files (vs SQLite)?
  - No new dependency. No daemon. Trivial to inspect (``ls``, ``cat``).
  - ``open(O_CREAT|O_EXCL)`` guarantees race-free register/unregister
    on Linux without locking ceremony.
  - Atomic per-pool deletion via ``os.unlink``; no transactional
    multi-row updates needed.

API
---
``register(...)``        : install a new entry. Returns the ``Entry``.
``unregister(name)``     : best-effort delete by primary key.
``heartbeat(name)``      : refresh ``last_heartbeat``. Optional.
``list_all()``           : every entry on disk.
``list_orphans()``       : entries whose owning process is no longer alive.
``is_owner_alive(entry)``: True iff (pid, start_ticks, btime) still match.

The registry intentionally uses **eventual** consistency: a process
may die before unregistering, leaving a stale entry; the orphan-finder
recognises that via ``is_owner_alive`` and a reaper acts on it. A
process may also crash mid-register; ``O_CREAT|O_EXCL`` plus
write-then-rename keeps the file from ever being read in a partially
written state.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import socket
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def registry_dir() -> Path:
    """Resolve the registry directory.

    Honours ``DT_POOL_REGISTRY_DIR`` (useful for tests) but defaults to
    ``<repo>/state/pool_registry`` so the registry travels with the
    checkout and can be wiped with the rest of ``state/``.
    """
    override = os.environ.get("DT_POOL_REGISTRY_DIR")
    if override:
        return Path(override)
    return _repo_root() / "state" / "pool_registry"


def _ensure_dir() -> Path:
    d = registry_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        # Fall back to a per-user dir under XDG_STATE_HOME when the repo
        # path is not writable (e.g. read-only checkout, multi-user).
        d = Path(
            os.environ.get("XDG_STATE_HOME")
            or (Path.home() / ".local" / "state")
        ) / "dt-platform" / "pool_registry"
        d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# Process identity (PID-reuse-safe)
# --------------------------------------------------------------------------- #

def _read_btime() -> Optional[int]:
    """System boot time in seconds since epoch (``/proc/stat`` ``btime``)."""
    try:
        with open("/proc/stat", "r") as f:
            for line in f:
                if line.startswith("btime "):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def _read_pid_start_ticks(pid: int) -> Optional[int]:
    """Field 22 of ``/proc/<pid>/stat`` — process start time in clock
    ticks since boot. Stable across the lifetime of a process; differs
    between processes that happened to be assigned the same PID after
    reuse."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    # comm (field 2) may contain spaces / parens; parse from the closing ')'.
    rparen = data.rfind(b")")
    if rparen < 0:
        return None
    fields = data[rparen + 2 :].split()
    # After the closing ')' field 3 (state) is fields[0], so field 22 is
    # fields[19] (since we dropped fields 1 and 2).
    if len(fields) < 20:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _capture_self() -> Dict[str, Any]:
    pid = os.getpid()
    return {
        "pid": pid,
        "pid_start_ticks": _read_pid_start_ticks(pid),
        "btime": _read_btime(),
        "hostname": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("LOGNAME") or "",
    }


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class Entry:
    project_name: str
    kind: str  # "compose-pool" | "sandbox"
    env_name: Optional[str] = None
    compose_file: Optional[str] = None
    container_name: Optional[str] = None
    workspace_dir: Optional[str] = None
    owner: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    last_heartbeat: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Entry":
        return cls(
            project_name=d["project_name"],
            kind=d.get("kind", "compose-pool"),
            env_name=d.get("env_name"),
            compose_file=d.get("compose_file"),
            container_name=d.get("container_name"),
            workspace_dir=d.get("workspace_dir"),
            owner=d.get("owner") or {},
            created_at=float(d.get("created_at", 0.0)),
            last_heartbeat=float(d.get("last_heartbeat", 0.0)),
            extra=d.get("extra") or {},
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _safe_filename(project_name: str) -> str:
    # Project names from compose are well-behaved
    # (``[a-zA-Z0-9_-]``) but be defensive for sandbox container names.
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in project_name)
    return f"{safe}.json"


def _atomic_create(path: Path, payload: Dict[str, Any]) -> bool:
    """Write ``payload`` to ``path`` atomically. Returns False if the
    file already exists (caller may treat as already-registered)."""
    tmpdir = path.parent
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(tmpdir))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, str(path))
        except FileExistsError:
            return False
        return True
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def register(
    project_name: str,
    *,
    kind: str = "compose-pool",
    env_name: Optional[str] = None,
    compose_file: Optional[Path | str] = None,
    container_name: Optional[str] = None,
    workspace_dir: Optional[Path | str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Entry]:
    """Register a pool / sandbox in the on-disk registry.

    Idempotent on ``project_name``: if an entry already exists it is
    overwritten (the previous owner is presumed dead — we got here
    because ``project_name`` collided, which only happens if a prior
    process leaked it). Never raises; returns ``None`` on failure.
    """
    try:
        d = _ensure_dir()
        entry = Entry(
            project_name=project_name,
            kind=kind,
            env_name=env_name,
            compose_file=str(compose_file) if compose_file else None,
            container_name=container_name,
            workspace_dir=str(workspace_dir) if workspace_dir else None,
            owner=_capture_self(),
            created_at=time.time(),
            last_heartbeat=time.time(),
            extra=extra or {},
        )
        path = d / _safe_filename(project_name)
        # On collision, replace (the old entry can only refer to a leaked pool).
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        ok = _atomic_create(path, entry.to_dict())
        if not ok:
            # Race-lost is harmless — another process won the create.
            logger.debug("pool_registry: lost race registering %s", project_name)
        return entry
    except Exception as e:  # pragma: no cover — best-effort
        logger.warning("pool_registry.register(%s) failed: %s", project_name, e)
        return None


def unregister(project_name: str) -> bool:
    """Remove an entry. Idempotent; returns True if a file was deleted."""
    try:
        path = _ensure_dir() / _safe_filename(project_name)
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except Exception as e:  # pragma: no cover — best-effort
        logger.warning("pool_registry.unregister(%s) failed: %s", project_name, e)
        return False


def heartbeat(project_name: str) -> bool:
    """Refresh ``last_heartbeat`` of an entry (useful for long pools)."""
    try:
        path = _ensure_dir() / _safe_filename(project_name)
        if not path.exists():
            return False
        with open(path, "r") as f:
            data = json.load(f)
        data["last_heartbeat"] = time.time()
        # Write through a tmp file + rename for atomicity.
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.rename(tmp, path)
        return True
    except Exception as e:  # pragma: no cover
        logger.warning("pool_registry.heartbeat(%s) failed: %s", project_name, e)
        return False


def list_all() -> List[Entry]:
    out: List[Entry] = []
    try:
        d = _ensure_dir()
    except Exception:
        return out
    for child in d.iterdir():
        if not child.is_file() or child.suffix != ".json":
            continue
        try:
            with open(child, "r") as f:
                data = json.load(f)
            out.append(Entry.from_dict(data))
        except (OSError, json.JSONDecodeError, KeyError) as e:
            logger.warning("pool_registry: skipping unreadable %s: %s", child, e)
            continue
    return out


def is_owner_alive(entry: Entry) -> bool:
    """Return True iff the registering process is still alive on this host.

    Uses the ``(pid, pid_start_ticks, btime)`` triple to defend against
    PID reuse and host reboots, plus a hostname check so a registry
    living on shared storage (NFS / ``/data/common/...``) cannot have
    one host reap another host's live pools.

    When the entry was registered on a *different* host than the one
    we're running on, this function returns ``True`` (treat as alive
    from our perspective) — that pool's containers live on the other
    host's docker daemon and aren't ours to touch.
    """
    owner = entry.owner or {}

    # Cross-host safety: if the entry was registered on a different
    # host, refuse to reap. Containers from a foreign docker daemon are
    # not visible to ours anyway, but ``--include-untracked`` plus a
    # shared NFS registry could mislead us into deleting a stale-looking
    # entry whose owning process is in fact alive on a peer host.
    rec_host = owner.get("hostname")
    if rec_host:
        try:
            cur_host = socket.gethostname()
        except OSError:
            cur_host = ""
        if cur_host and rec_host != cur_host:
            return True

    pid = owner.get("pid")
    if not isinstance(pid, int):
        return False

    cur_btime = _read_btime()
    rec_btime = owner.get("btime")
    if cur_btime is not None and rec_btime is not None and cur_btime != rec_btime:
        # System rebooted since registration — every recorded process is gone.
        return False

    if not Path(f"/proc/{pid}").is_dir():
        return False

    cur_start = _read_pid_start_ticks(pid)
    rec_start = owner.get("pid_start_ticks")
    if cur_start is None or rec_start is None:
        # Best-effort: if we can't read /proc/<pid>/stat, the process
        # may already be dying. Treat as dead.
        return False

    return cur_start == rec_start


def list_orphans() -> List[Entry]:
    return [e for e in list_all() if not is_owner_alive(e)]


# --------------------------------------------------------------------------- #
# Workspace cleanup helper (used by reaper)
# --------------------------------------------------------------------------- #

def remove_workspace(workspace_dir: str) -> bool:
    """Remove a registered workspace dir if it exists and is under /tmp.

    Refuses to remove paths outside ``/tmp/`` for safety.
    """
    if not workspace_dir:
        return False
    p = Path(workspace_dir)
    try:
        if not str(p.resolve()).startswith("/tmp/"):
            logger.warning("pool_registry: refusing to remove non-/tmp workspace %s", p)
            return False
    except OSError:
        return False
    if not p.exists():
        return False
    try:
        shutil.rmtree(p)
        return True
    except Exception as e:  # pragma: no cover
        logger.warning("pool_registry: failed to remove workspace %s: %s", p, e)
        return False
