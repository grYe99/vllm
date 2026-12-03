# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostic JSONL recorder for the EC40 producer fast-path investigation.

Enabled only when EC40_TRACE names a directory; every hook is a
no-op otherwise. Each process writes <dir>/<pid>.jsonl so scheduler,
worker and API-server processes never interleave mid-line; merge offline
by the monotonic timestamps (one clock per host).
"""

import atexit
import json
import os
import threading
import time

_dir = os.environ.get("EC40_TRACE")
_lock = threading.Lock()
_buf: list[str] = []
_last = time.monotonic()
_fh = None
_seen: set[str] = set()


def _flush() -> None:
    global _last
    if _buf:
        fh = _handle()
        fh.write("\n".join(_buf) + "\n")
        fh.flush()
        _buf.clear()
    _last = time.monotonic()


def _handle():
    global _fh
    if _fh is None:
        os.makedirs(_dir, exist_ok=True)
        _fh = open(os.path.join(_dir, f"{os.getpid()}.jsonl"), "a")
    return _fh


def event(kind: str, **fields) -> None:
    if _dir is None:
        return
    rec = json.dumps({"e": kind, "t": time.monotonic_ns(), **fields}, default=str)
    with _lock:
        _buf.append(rec)
        if len(_buf) >= 64 or time.monotonic() - _last > 1.0:
            _flush()


def once(kind: str, key: str, **fields) -> None:
    """Emit `kind` only the first time `key` appears in this process."""
    if _dir is None:
        return
    with _lock:
        if key in _seen:
            return
        _seen.add(key)
    event(kind, **fields)


if _dir is not None:
    atexit.register(_flush)
