"""Session anti-false-green guards and offline socket guards for ChemChat tests.

Works identically under both `python -m unittest discover` (zero pytest dependency)
and `pytest` (automatically registers session-scoped real-dir leak fixture and
`no_network` fixture when `pytest` is installed).
"""
from __future__ import annotations

import os
import pathlib
import socket
from typing import Iterable, Sequence

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib unittest environments
    pytest = None


class OfflineNetworkBlockedError(RuntimeError):
    """Raised when an offline test attempts to open a network socket."""


class RealDirLeakError(AssertionError):
    """Raised when a test writes to a protected user directory (e.g. %APPDATA%\\ChemChat)."""


def default_guarded_dirs() -> list[pathlib.Path]:
    """Return user directories that unit tests must never mutate."""
    dirs: list[pathlib.Path] = []
    try:
        from chemchat.config import config_path, default_out_dir

        dirs.append(config_path().parent)
        dirs.append(pathlib.Path(default_out_dir()))
    except Exception:
        base = os.environ.get("APPDATA") or str(pathlib.Path.home())
        dirs.append(pathlib.Path(base) / "ChemChat")
        docs = pathlib.Path.home() / "Documents"
        dirs.append((docs if docs.exists() else pathlib.Path.home()) / "ChemChat")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[pathlib.Path] = []
    for d in dirs:
        key = os.path.normcase(os.path.abspath(str(d)))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _snapshot_tree(root: pathlib.Path) -> dict[str, tuple[int, int, int]] | None:
    """Snapshot a directory tree as {rel_posix: (is_dir, size, mtime_ns)} or None if absent."""
    if not root.exists():
        return None
    snap: dict[str, tuple[int, int, int]] = {}
    if root.is_file():
        st = root.stat()
        snap["."] = (0, st.st_size, st.st_mtime_ns)
        return snap
    for entry in sorted(root.rglob("*")):
        rel = entry.relative_to(root).as_posix()
        try:
            st = entry.stat()
        except OSError:
            continue
        if entry.is_dir():
            snap[rel] = (1, 0, 0)
        else:
            snap[rel] = (0, st.st_size, st.st_mtime_ns)
    return snap


class RealDirLeakGuard:
    """Context manager / helper asserting zero unintended writes to real ChemChat user dirs."""

    def __init__(self, paths: Sequence[str | pathlib.Path] | None = None) -> None:
        raw = list(paths) if paths is not None else default_guarded_dirs()
        self.paths: list[pathlib.Path] = [pathlib.Path(p) for p in raw]
        self._before: dict[pathlib.Path, dict[str, tuple[int, int, int]] | None] = {}

    def start(self) -> "RealDirLeakGuard":
        self._before = {p: _snapshot_tree(p) for p in self.paths}
        return self

    def diff(self) -> list[str]:
        """Return list of human-readable filesystem mutations since `start()`."""
        leaks: list[str] = []
        for p in self.paths:
            before = self._before.get(p)
            after = _snapshot_tree(p)
            if before is None and after is None:
                continue
            if before is None and after is not None:
                leaks.append(f"Created protected path {p} (entries={sorted(after.keys())[:5]})")
                continue
            if before is not None and after is None:
                leaks.append(f"Removed protected path {p}")
                continue
            assert before is not None and after is not None
            before_keys = set(before.keys())
            after_keys = set(after.keys())
            for k in sorted(after_keys - before_keys):
                kind = "directory" if after[k][0] else "file"
                leaks.append(f"Created {kind}: {p / k}")
            for k in sorted(before_keys - after_keys):
                kind = "directory" if before[k][0] else "file"
                leaks.append(f"Removed {kind}: {p / k}")
            for k in sorted(before_keys & after_keys):
                if before[k] != after[k]:
                    leaks.append(f"Modified entry: {p / k}")
        return leaks

    def assert_clean(self) -> None:
        leaks = self.diff()
        if leaks:
            joined = "\n  - ".join(leaks)
            raise RealDirLeakError(f"Detected unintended real-directory writes during test:\n  - {joined}")

    def __enter__(self) -> "RealDirLeakGuard":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.assert_clean()
        return False


def _is_loopback_address(address: object) -> bool:
    if isinstance(address, tuple) and address:
        host = str(address[0]).strip().lower()
        return host in ("127.0.0.1", "::1", "localhost")
    return False


class OfflineSocketGuard:
    """Context manager blocking `socket.socket.connect` / `connect_ex` / `create_connection`."""

    def __init__(self, *, allow_loopback: bool = False) -> None:
        self.allow_loopback = bool(allow_loopback)
        self.blocked_attempts: list[tuple[str, object]] = []
        self._orig_connect = None
        self._orig_connect_ex = None
        self._orig_create_connection = None
        self._active = False

    def start(self) -> "OfflineSocketGuard":
        if self._active:
            return self
        self._orig_connect = socket.socket.connect
        self._orig_connect_ex = socket.socket.connect_ex
        self._orig_create_connection = socket.create_connection

        guard = self
        orig_connect = self._orig_connect
        orig_connect_ex = self._orig_connect_ex
        orig_create = self._orig_create_connection

        def _guarded_connect(sock_self, address):
            if guard.allow_loopback and _is_loopback_address(address):
                return orig_connect(sock_self, address)
            guard.blocked_attempts.append(("socket.connect", address))
            raise OfflineNetworkBlockedError(
                f"Offline test blocked network connection via socket.connect({address!r})"
            )

        def _guarded_connect_ex(sock_self, address):
            if guard.allow_loopback and _is_loopback_address(address):
                return orig_connect_ex(sock_self, address)
            guard.blocked_attempts.append(("socket.connect_ex", address))
            raise OfflineNetworkBlockedError(
                f"Offline test blocked network connection via socket.connect_ex({address!r})"
            )

        def _guarded_create_connection(address, *args, **kwargs):
            if guard.allow_loopback and _is_loopback_address(address):
                return orig_create(address, *args, **kwargs)
            guard.blocked_attempts.append(("socket.create_connection", address))
            raise OfflineNetworkBlockedError(
                f"Offline test blocked network connection via socket.create_connection({address!r})"
            )

        socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
        socket.create_connection = _guarded_create_connection
        self._active = True
        return self

    def stop(self) -> None:
        if not self._active:
            return
        socket.socket.connect = self._orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = self._orig_connect_ex  # type: ignore[method-assign]
        socket.create_connection = self._orig_create_connection
        self._active = False

    def __enter__(self) -> "OfflineSocketGuard":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        return False


if pytest is not None:

    @pytest.fixture(autouse=True, scope="session")
    def _chemchat_session_real_dir_leak_guard():
        with RealDirLeakGuard() as guard:
            yield guard

    @pytest.fixture
    def no_network():
        with OfflineSocketGuard() as guard:
            yield guard
