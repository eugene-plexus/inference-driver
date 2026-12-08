"""Tiny shared helper for invoking a CLI subprocess from an adapter.

Centralizes the asyncio plumbing so each adapter only has to write its argv
builder and its output parser.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import AsyncGenerator, Collection
from dataclasses import dataclass
from typing import Any

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _PROCESS_ASSIGN_JOB = 0x0101  # PROCESS_SET_QUOTA | PROCESS_TERMINATE

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    def _win32_kernel32() -> ctypes.WinDLL:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, ctypes.c_uint]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        return k32

    _KERNEL32: ctypes.WinDLL | None = None

    def _get_kernel32() -> ctypes.WinDLL:
        global _KERNEL32
        if _KERNEL32 is None:
            _KERNEL32 = _win32_kernel32()
        return _KERNEL32

    def _attach_job_object(pid: int) -> int | None:
        """Put `pid` in a kill-on-close Job Object so terminating/closing it
        ends the whole child process tree (Node wrappers, shell shims, etc.)."""
        k32 = _get_kernel32()
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            k32.CloseHandle(job)
            return None
        proc_handle = k32.OpenProcess(_PROCESS_ASSIGN_JOB, False, pid)
        if not proc_handle:
            k32.CloseHandle(job)
            return None
        try:
            assigned = bool(k32.AssignProcessToJobObject(job, proc_handle))
        finally:
            k32.CloseHandle(proc_handle)
        if not assigned:
            k32.CloseHandle(job)
            return None
        return int(job)

    def _close_job_object(job: int | None, *, terminate: bool) -> None:
        if job is None:
            return
        k32 = _get_kernel32()
        try:
            if terminate:
                k32.TerminateJobObject(job, 1)
        finally:
            k32.CloseHandle(job)
else:

    def _attach_job_object(pid: int) -> int | None:
        return None

    def _close_job_object(job: int | None, *, terminate: bool) -> None:
        return None


# Forced-UTF-8 environment for child processes. The smoke test on
# 2026-05-09 surfaced em-dashes coming back as `â€"` triple-byte
# mojibake on Windows — UTF-8 bytes from the child reinterpreted via
# the system codepage somewhere in the pipeline. Setting these vars
# makes Python children unconditionally use UTF-8 for stdio. Node-based
# tools (claude.cmd, codex.cmd) generally already write UTF-8 to stdout,
# so this primarily protects any future Python-based adapters; harmless
# elsewhere. We also set LC_ALL/LANG so native tools that consult the
# locale (less common on Windows but normal on Linux) get a UTF-8 hint.
_UTF8_ENV: dict[str, str] = {
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
}


#: Eugene credentials that do not carry the `EUGENE_PLEXUS_` prefix.
#: `EUGENE_API_KEY` is the variable Eugene's own Codex recipe tells a user
#: to export for their client key (`ui/src/lib/clientKeys.ts`), so on a
#: machine that is both a client and a driver host it is in the driver's
#: environment -- and a backend CLI has no use for a key to Eugene.
_PLEXUS_CREDENTIALS = frozenset({"EUGENE_API_KEY"})


def _utf8_subprocess_env(drop: Collection[str] = ()) -> dict[str, str]:
    """Keep backend credentials and UTF-8 hints, but no Plexus credentials.

    `drop` names further variables the calling engine's CLI must not see
    -- each engine's own list of what would point its CLI somewhere other
    than the provider it fronts. Matched case-insensitively, because
    Windows environment names are.
    """
    dropped = {name.upper() for name in drop} | _PLEXUS_CREDENTIALS
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("EUGENE_PLEXUS_") and key.upper() not in dropped
    }
    env.update(_UTF8_ENV)
    return env


class CliError(RuntimeError):
    """Raised when a backend invocation fails.

    Named for the CLI engines it was written for, and since M0 also the
    way the HTTP engine reports an upstream failure -- so it carries the
    upstream status when there was one.

    `upstream_status` is what makes the difference between a refusal the
    next backend would repeat and one worth trying elsewhere, and the
    route turns it into the driver's own 400 or 502. Without it every
    backend failure looked the same from one layer up, and llama.cpp's
    exact "your prompt is 20597 tokens and the window is 512" arrived as
    a retryable 502 that cascaded through every replica in the slot.
    `None` for a subprocess backend or a transport failure, where there
    is no status to carry and 502 is the honest answer.
    """

    def __init__(
        self,
        *args: object,
        upstream_status: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(*args)
        self.upstream_status = upstream_status
        self.retry_after_seconds = retry_after_seconds


class BackendTimeout(CliError):
    """The deadline fired. **The backend has not failed; it has not finished.**

    A `CliError` subclass, so every `except CliError` in the routes keeps
    working -- what it adds is identity, and identity is the whole fix
    (R2.5). Three things were wrong with a timeout arriving as an
    ordinary transport error:

    * **It was anonymous.** `str(httpx.ReadTimeout(""))` is the empty
      string, so the driver's own message read literally
      ``"openai_compat_http request failed: "`` -- a blank, for the one
      failure whose cause is known exactly. The operator whose CPU box
      needs four minutes cannot act on that.
    * **It cascaded.** The gateway's taxonomy folds every
      `httpx.HTTPError` into "transport, try the next backend", so the
      same prompt was handed to the next replica and then the next tier,
      each taking the same time to do the same work, and the caller was
      told "every backend failed" at the sum of the deadlines with two
      engines having computed the answer.
    * **It named no knob.** `limit_seconds` is carried so the message
      can say which deadline fired and what to raise.

    A **connect** timeout is deliberately NOT one of these: nothing was
    handed to an engine, so the next backend is a real rescue and that
    one keeps cascading.
    """

    def __init__(
        self,
        *args: object,
        upstream_status: int | None = None,
        limit_seconds: float | None = None,
    ) -> None:
        super().__init__(*args, upstream_status=upstream_status)
        self.limit_seconds = limit_seconds


class ToolsRefused(CliError):
    """The backend refused a request BECAUSE IT CARRIES TOOLS, in words this
    driver has measured (`failures.tools_refusal`).

    A `CliError` subclass for `BackendTimeout`'s reason: every `except CliError`
    in the routes keeps working, and what it adds is identity. The identity
    matters because of the status. llama-server answers this with a **500**
    (b10948, `--no-jinja`, measured 2026-10-12), which on its own reads as a
    broken backend: an `indeterminate` 502, which the gateway does not replay
    on another backend but does count against the circuit of an engine that is
    perfectly healthy. It is the request's, and another replica of the same
    engine would refuse it in the same words, so `failures.disposition` calls
    it `terminal` and the caller gets a 400 with the backend's own words, as it
    does for any other refusal a second backend would repeat.

    `words` is the backend's message on its own, without the JSON around it.
    """

    def __init__(
        self,
        *args: object,
        words: str,
        upstream_status: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            *args, upstream_status=upstream_status, retry_after_seconds=retry_after_seconds
        )
        self.words = words


@dataclass
class CliResult:
    stdout: bytes
    stderr: bytes
    returncode: int
    elapsed_ms: int


async def _spawn_cli(
    argv: list[str],
    *,
    stdin_input: bytes | None,
    drop_env: Collection[str],
    cwd: str | None = None,
) -> tuple[asyncio.subprocess.Process, int | None]:
    """Spawn a CLI subprocess in its own process tree so cancel/timeout kills
    grandchildren too (Windows Job Object with KILL_ON_JOB_CLOSE; POSIX new
    session + process-group kill)."""
    spawn_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        spawn_kwargs["start_new_session"] = True
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_input is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env=_utf8_subprocess_env(drop_env),
        **spawn_kwargs,
    )
    job = _attach_job_object(proc.pid)
    return proc, job


async def stream_cli_lines(
    argv: list[str],
    *,
    timeout_seconds: float,
    stdin_input: bytes | None = None,
    drop_env: Collection[str] = (),
    cwd: str | None = None,
) -> AsyncGenerator[str, None]:
    """Run argv and yield its stdout a line at a time, as it arrives.

    The streaming counterpart to `run_cli`, which buffers to completion
    and therefore cannot be used for token delivery -- a CLI backend
    that emits JSONL is already producing tokens, and `communicate()`
    hides them until the process exits.

    Three things this owes the caller that a naive read loop does not:

      * **The child dies with the iterator.** A consumer that stops
        early -- which is what a client disconnecting mid-stream looks
        like from here -- runs the `finally`, which kills the process
        tree rather than leaving a model generating into a closed pipe.
      * **The timeout covers the whole stream**, not one read, because a
        CLI that emits one line and then wedges is the case worth
        bounding.
      * **stderr is drained concurrently.** A child that fills the
        stderr pipe while we only read stdout deadlocks, and the CLI
        backends are chatty on stderr -- codex writes an auth-refresh
        error per event.

    Decoding is UTF-8 with replacement, matching `run_cli`: a mangled
    character must not end a half-delivered answer.
    """
    if not argv:
        raise ValueError("argv is empty")
    binary = argv[0]
    resolved = shutil.which(binary)
    if resolved is None:
        raise CliError(f"binary {binary!r} not found on PATH")
    argv = [resolved, *argv[1:]]

    proc, job = await _spawn_cli(argv, stdin_input=stdin_input, drop_env=drop_env, cwd=cwd)
    assert proc.stdout is not None

    async def _drain_stderr() -> bytes:
        if proc.stderr is None:
            return b""
        return await proc.stderr.read()

    stderr_task = asyncio.create_task(_drain_stderr())
    deadline = time.perf_counter() + timeout_seconds

    try:
        if stdin_input is not None and proc.stdin is not None:
            proc.stdin.write(stdin_input)
            await proc.stdin.drain()
            proc.stdin.close()
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise BackendTimeout(
                    f"CLI {binary!r} did not finish within {timeout_seconds}s; killed. "
                    f"Raise requestTimeoutSeconds on this driver if it needs longer.",
                    limit_seconds=timeout_seconds,
                )
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
            except TimeoutError as e:
                raise BackendTimeout(
                    f"CLI {binary!r} did not finish within {timeout_seconds}s; killed. "
                    f"Raise requestTimeoutSeconds on this driver if it needs longer.",
                    limit_seconds=timeout_seconds,
                ) from e
            if not line:
                break
            yield line.decode("utf-8", "replace").rstrip()
        await asyncio.wait_for(proc.wait(), timeout=max(0.1, deadline - time.perf_counter()))
        if proc.returncode:
            stderr = (await stderr_task).decode("utf-8", "replace").strip()
            raise CliError(f"{binary} exited {proc.returncode}: {stderr or '<no stderr>'}")
    finally:
        await _kill_and_reap(proc, job)
        stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await stderr_task


#: How long a killed child may take to be reaped before the caller moves on.
_REAP_SECONDS = 5.0


async def _kill_and_reap(proc: asyncio.subprocess.Process, job: int | None = None) -> None:
    """Kill `proc` and its entire child tree if still running, reap it, and
    release any Job Object handle.

    Called from a `finally`, so it can run while a `CancelledError` is
    already on its way out. The wait is shielded: a second cancel stops
    this coroutine waiting, but the wait itself finishes, so the child is
    still reaped and the `CancelledError` is not swallowed. The wait is
    bounded as well, so a child that ignores the kill cannot hold the
    request. The streaming path (`stream_cli_lines`) ends its child the
    same way.
    """
    try:
        if proc.returncode is not None:
            return
        if sys.platform == "win32":
            if job is not None:
                _close_job_object(job, terminate=True)
                job = None
            else:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(proc.wait()), _REAP_SECONDS)
    finally:
        _close_job_object(job, terminate=False)


async def run_cli(
    argv: list[str],
    *,
    timeout_seconds: float,
    stdin_input: bytes | None = None,
    drop_env: Collection[str] = (),
    cwd: str | None = None,
) -> CliResult:
    """Run argv as a subprocess. Returns stdout/stderr/returncode + elapsed time.

    When `stdin_input` is None, stdin is closed (DEVNULL) so the CLI never
    blocks. When provided, stdin_input is written to the child's stdin and
    closed — useful for prompt content that contains newlines, which can't
    safely round-trip through argv on Windows (cmd.exe interprets a literal
    newline inside a quoted argv item as a command separator). Raises
    `CliError` on timeout; non-zero exit is returned to the caller for
    inspection.
    """
    if not argv:
        raise ValueError("argv is empty")

    # Resolve the binary up-front so the error message is clearer than
    # asyncio's default "FileNotFoundError" if it isn't on PATH.
    binary = argv[0]
    resolved = shutil.which(binary)
    if resolved is None:
        raise CliError(f"binary {binary!r} not found on PATH")
    argv = [resolved, *argv[1:]]

    start = time.perf_counter()
    proc, job = await _spawn_cli(argv, stdin_input=stdin_input, drop_env=drop_env, cwd=cwd)
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=stdin_input),
            timeout=timeout_seconds,
        )
    except TimeoutError as e:
        raise BackendTimeout(
            f"CLI {argv[0]!r} did not respond within {timeout_seconds}s; killed. "
            f"Raise requestTimeoutSeconds on this driver if it needs longer.",
            limit_seconds=timeout_seconds,
        ) from e
    finally:
        # Any way out of the wait but a normal return -- a timeout, or the
        # request's task being cancelled because the client went away --
        # ends the child tree. Without this a cancelled request left the CLI
        # (or its wrapped child) running and spending subscription quota.
        await _kill_and_reap(proc, job)

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return CliResult(
        stdout=stdout, stderr=stderr, returncode=proc.returncode or 0, elapsed_ms=elapsed_ms
    )
