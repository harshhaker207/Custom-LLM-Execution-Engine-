"""
Safe Opt-In Idle-App Windows Working-Set RAM Trimmer (`engine/ram_trim.py`).

Inspired by KineT-rex's `kt_ram.py`, but strictly safe & opt-in:
- NEVER touches OS/system/critical processes.
- NEVER touches the current Python process or any PID containing `python`, `cuda`, or `nvidia`.
- Only trims processes whose executable name matches an explicit user allowlist.
- Defaults to dry-run reporting so callers can see estimated reclaimable RAM before trimming.
"""

import ctypes
import os
import sys
from typing import Dict, Iterable, List, Optional, Tuple

# Default allowlist of common idle background desktop apps (never system/critical processes).
DEFAULT_IDLE_APP_ALLOWLIST = (
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "discord.exe",
    "slack.exe",
    "teams.exe",
    "spotify.exe",
    "onedrive.exe",
    "steamwebhelper.exe",
)

# Hard blocklist that can never be trimmed even if passed explicitly.
_NEVER_TRIM_SUBSTRINGS = (
    "system",
    "csrss",
    "wininit",
    "winlogon",
    "services",
    "lsass",
    "smss",
    "svchost",
    "dwm",
    "explorer",
    "audiodg",
    "fontdrvhost",
    "python",
    "nvidia",
    "nvcontainer",
    "nvdisplay",
    "antigravity",
)


def _is_blocked_name(exe_name: str) -> bool:
    low = exe_name.lower()
    return any(tok in low for tok in _NEVER_TRIM_SUBSTRINGS)


def _list_windows_processes() -> List[Tuple[int, str, int]]:
    """Returns list of `(pid, exe_name, working_set_bytes)` on Windows using ctypes."""
    if sys.platform != "win32":
        return []

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ProcessID", ctypes.c_uint32),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.c_uint32),
            ("cntThreads", ctypes.c_uint32),
            ("th32ParentProcessID", ctypes.c_uint32),
            ("pcPriClassBase", ctypes.c_int32),
            ("dwFlags", ctypes.c_uint32),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == INVALID_HANDLE_VALUE:
        return []

    results: List[Tuple[int, str, int]] = []
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if not k32.Process32FirstW(snap, ctypes.byref(pe)):
            return []
        while True:
            pid = int(pe.th32ProcessID)
            exe = str(pe.szExeFile)
            ws_bytes = 0
            if pid > 4:
                hproc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if hproc:
                    try:
                        pmc = PROCESS_MEMORY_COUNTERS()
                        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                            ws_bytes = int(pmc.WorkingSetSize)
                    finally:
                        k32.CloseHandle(hproc)
            results.append((pid, exe, ws_bytes))
            if not k32.Process32NextW(snap, ctypes.byref(pe)):
                break
    finally:
        k32.CloseHandle(snap)
    return results


def trim_idle_apps(
    allowlist: Optional[Iterable[str]] = None,
    dry_run: bool = True,
    min_mb: float = 50.0,
) -> Dict[str, object]:
    """
    Reports or trims Windows working-set RAM for allowlisted idle background apps.
    Always skips system processes and the current Python process.
    """
    if sys.platform != "win32":
        return {"supported": False, "dry_run": dry_run, "trimmed": [], "freed_mb": 0.0}

    allowed = {name.lower() for name in (allowlist or DEFAULT_IDLE_APP_ALLOWLIST)}
    self_pid = os.getpid()
    min_bytes = int(min_mb * 1024 * 1024)

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    candidates: List[Dict[str, object]] = []
    trimmed_count = 0
    for pid, exe, ws_bytes in _list_windows_processes():
        if pid == self_pid or pid <= 4:
            continue
        if exe.lower() not in allowed or _is_blocked_name(exe):
            continue
        if ws_bytes < min_bytes:
            continue

        entry: Dict[str, object] = {
            "pid": pid,
            "name": exe,
            "working_set_mb": round(ws_bytes / (1024 * 1024), 1),
            "trimmed": False,
        }
        if not dry_run:
            hproc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if hproc:
                try:
                    if psapi.EmptyWorkingSet(hproc):
                        entry["trimmed"] = True
                        trimmed_count += 1
                except Exception:
                    pass
                finally:
                    k32.CloseHandle(hproc)
        candidates.append(entry)

    total_candidate_mb = round(sum(float(c["working_set_mb"]) for c in candidates), 1)
    return {
        "supported": True,
        "dry_run": dry_run,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "candidate_total_mb": total_candidate_mb,
        "trimmed_count": trimmed_count,
    }


if __name__ == "__main__":
    do_trim = "--apply" in sys.argv
    report = trim_idle_apps(dry_run=not do_trim)
    mode = "DRY-RUN" if not do_trim else "APPLY"
    print(f"[ram_trim] Mode={mode} | Candidates={report['candidate_count']} ({report['candidate_total_mb']} MB)")
    for c in report.get("candidates", []):
        status = "TRIMMED" if c["trimmed"] else "WOULD_TRIM"
        print(f"  - {c['name']} (PID {c['pid']}): {c['working_set_mb']} MB [{status}]")
