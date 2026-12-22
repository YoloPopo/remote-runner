"""
Universal Attached Colab Runner for GitHub Actions (v4.2.2 — Full Parallel Multi-Session Orchestration + Live Sessions Registry + Targeted Mid-Cell ABORT_BATCH + True SAVE_AND_KILL VM Stop + Hardware-Mismatch Guard + Standardized 4-Status Email Subjects).

Upgrades in v4.2.2 over v4.0.0:
- Live Sessions Registry for Google Sheet `Sessions` tab:
  - Writes per-session live metadata to `gdrive:_colab_runner/session_registry/<session_slug>.json`
    (`session_name`, `gpu`, `high_mem`, `state` = BOOTING/RUNNING/IDLE_WARM/ABORTING/STOPPED/FAILED,
    `drive_folder`, `notebook_name`, `cells`, `run_id`, `kernel_pid`, `reason`, `run_url`, `last_seen`).
  - Adds `ACTION=LIST_SESSIONS` (writes `gdrive:_colab_runner/live_colab_backends.json` from read-only
    merged `colab sessions`) and `ACTION=REAP_ORPHANS` (safely reaps only truly untracked `[?]` runtimes).
- Parallelism Safety & Zero-Collision Fixes:
  - Eliminates sibling-kill race on simultaneous boot: normal `provision_fresh_session()` stops ONLY its
    own `SESSION` and does NOT reap global `[?]` runtimes unless `Allocation refused` occurs (after a 10s
    re-sync of `sessions/*.json` + `session_registry/*.json`).
  - Eliminates zombie VM billing on `next_cmd` `SAVE_AND_KILL` and 45-min `IDLE_TIMEOUT`:
    `attach_and_relay()` now explicitly runs `colab stop -s SESSION`, removes `sessions/<session_slug>.json`,
    and marks `session_registry/<session_slug>.json` as `STOPPED` whenever the worker exits with `SAVED_AND_KILLED`.
  - Eliminates `WORKER_BUSY` crash when reusing an `IDLE_WARM` session: distinguishes `BUSY_EXECUTING`
    vs. `IDLE_WARM` via `/tmp/colab_worker_state.json`, cleanly handing off idle waiters while keeping
    the persistent Jupyter kernel alive.
  - Eliminates same-project plot/output clobbering across parallel workers: plots upload to per-session
    `logs/plots_<session_slug>/` (plus non-destructive copy to `logs/plots/`); `push_heavy_outputs()`
    excludes `logs/**` and `*_output*.ipynb`; per-session `<stem>_output_<session_slug>.ipynb` is also saved.
  - Embeds exact `run_url` in `run_status_<session_slug>.json` and `session_registry/<session_slug>.json`
    so `Code.gs` never mis-matches concurrent GitHub Actions runs by timestamp.
- Standardized 4-status email subjects (`RUNNING`, `DONE`, `ABORTED`, `FAILED`) — zero dynamic cell/row numbers.
"""

import configparser
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ACTION = os.environ.get("ACTION", "RUN").strip().upper()
SESSION = os.environ.get("SESSION_NAME", "colab_t4").strip() or "colab_t4"
SESSION_SLUG = re.sub(r"[^a-zA-Z0-9_.-]+", "_", SESSION).strip("_") or "colab_t4"
CONFIG_PATH = os.path.abspath(f"work/colab_sessions_{SESSION_SLUG}.json")
LAUNCH_LOG_PATH = os.path.abspath("work/launch.log")

DRIVE_FOLDER = os.environ.get("DRIVE_FOLDER", "").strip()
NOTEBOOK_NAME = os.environ.get("NOTEBOOK_NAME", "").strip()
CELLS_SPEC = os.environ.get("CELLS_SPEC", "all").strip() or "all"
GPU_TYPE_RAW = os.environ.get("GPU_TYPE", "none").strip() or "none"
HIGH_MEM = os.environ.get("HIGH_MEM", "false").strip().lower() == "true"
RCLONE_CONF_PATH = os.environ["RCLONE_CONF_PATH"]
SYNC_SUBFOLDERS_RAW = os.environ.get("SYNC_SUBFOLDERS", "ALL").strip() or "ALL"
RUN_ID = os.environ.get("RUN_ID", "").strip() or f"manual_{int(time.time())}"
QUEUE_SHEET_NAME = os.environ.get("QUEUE_SHEET_NAME", "Colab_Job_Queue").strip() or "Colab_Job_Queue"
BOOT_TS = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

GH_TOKEN = os.environ.get("GH_TOKEN", "").strip()
GITHUB_REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "").strip()
GITHUB_RUN_ID = os.environ.get("GITHUB_RUN_ID", "").strip() or "local"
GITHUB_RUN_URL = (
    f"https://github.com/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}"
    if (GITHUB_REPOSITORY and GITHUB_RUN_ID != "local")
    else ""
)
WORKFLOW_FILE = os.environ.get("WORKFLOW_FILE", "run_colab_drive.yml").strip() or "run_colab_drive.yml"

ALLOWED_GPUS = {"T4", "L4", "G4", "A100", "H100"}


def normalize_gpu_type(raw: str) -> str:
    val = (raw or "").strip().upper()
    if val in ("", "NONE", "CPU", "NO", "FALSE"):
        return "NONE"
    if val.startswith("TPU") or val in ("V5E1", "V6E1"):
        raise ValueError(f"TPU runtimes are disabled by policy (got gpu={raw!r}). Use CPU/none or a GPU.")
    if val not in ALLOWED_GPUS:
        raise ValueError(f"Unsupported gpu={raw!r}. Allowed: CPU/none or {sorted(ALLOWED_GPUS)}.")
    return val


GPU_TYPE = normalize_gpu_type(GPU_TYPE_RAW)

# Defaults (overridden at startup by Colab_Job_Queue!Config if available)
CELL_TIMEOUT = int(os.environ.get("CELL_TIMEOUT", "86400") or "86400")
ATTACHED_TIMEOUT = int(os.environ.get("ATTACHED_TIMEOUT", "21000") or "21000")
RELAY_HANDOFF_SEC = int(os.environ.get("RELAY_HANDOFF_SEC", "18000") or "18000")
SYNC_INTERVAL_SEC = int(os.environ.get("SYNC_INTERVAL_SEC", "300") or "300")
SNAPSHOT_INTERVAL_SEC = int(os.environ.get("SNAPSHOT_INTERVAL_SEC", "60") or "60")
PROBE_TIMEOUT_SEC = int(os.environ.get("PROBE_TIMEOUT_SEC", "30") or "30")
SURVIVAL_INTERVALS_RAW = os.environ.get("SURVIVAL_INTERVALS_MIN", "0.5,1,2,3,4").strip() or "0.5,1,2,3,4"
IDLE_TIMEOUT_MIN = int(os.environ.get("IDLE_TIMEOUT_MIN", "20") or "20")
IDLE_POLL_SEC = int(os.environ.get("IDLE_POLL_SEC", "5") or "5")
PROGRESS_NOTIFY_SEC = int(os.environ.get("PROGRESS_NOTIFY_SEC", "600") or "600")
NOTIFY_RELAY_URL = os.environ.get("NOTIFY_RELAY_URL", "").strip()
NOTIFY_RELAY_SECRET = os.environ.get("NOTIFY_RELAY_SECRET", "").strip()
NOTIFY_TO = os.environ.get("NOTIFY_TO", "").strip()
NOTIFIED_MARKER = os.path.abspath("work/.notified_in_runner")
EMAIL_DISABLED_MARKER = os.path.abspath("work/.email_disabled")
EMAIL_NOTIFICATIONS = os.environ.get("EMAIL_NOTIFICATIONS", "false").strip().lower() in ("true", "1", "yes", "on")


def standardize_email_status(raw_status: str) -> str:
    """Collapse all internal states into 4 fixed subject labels: RUNNING, DONE, ABORTED, FAILED."""
    s = (raw_status or "").strip().upper()
    if s in ("RUNNING", "PROGRESS", "STARTED"):
        return "RUNNING"
    if s in ("DONE", "SAVED_AND_KILLED", "COMPLETED", "SUCCESS"):
        return "DONE"
    if s in ("ABORTED", "CANCELLED", "KILLED", "STOPPED"):
        return "ABORTED"
    return "FAILED"


def _parse_config_tab_from_xlsx(xlsx_path: str) -> dict[str, str]:
    cfg = {}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"]
                    shared.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            rel.attrib["Id"]: rel.attrib.get("Target", "")
            for rel in rels_root
            if "Id" in rel.attrib
        }

        config_target = None
        for sheet in wb_root.iter():
            if sheet.tag.endswith("}sheet") or sheet.tag == "sheet":
                if sheet.attrib.get("name", "").strip().lower() == "config":
                    for k, v in sheet.attrib.items():
                        if k.endswith("}id") or k == "r:id":
                            config_target = rel_map.get(v)
                            break
                    break
        if not config_target:
            return cfg

        sheet_zip_path = config_target.lstrip("/")
        if not sheet_zip_path.startswith("xl/"):
            sheet_zip_path = "xl/" + sheet_zip_path
        if sheet_zip_path not in names:
            return cfg

        sh_root = ET.fromstring(zf.read(sheet_zip_path))
        for row in sh_root.iter():
            if not (row.tag.endswith("}row") or row.tag == "row"):
                continue
            cols = {}
            for c in row:
                if not (c.tag.endswith("}c") or c.tag == "c"):
                    continue
                ref = c.attrib.get("r", "")
                col_letter = re.sub(r"\d+", "", ref)
                ctype = c.attrib.get("t", "")
                val = ""
                if ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_el = next((ch for ch in c if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        if ctype == "s":
                            idx = int(v_el.text)
                            val = shared[idx] if 0 <= idx < len(shared) else ""
                        elif ctype == "b":
                            val = "TRUE" if v_el.text == "1" else "FALSE"
                        else:
                            val = v_el.text
                if col_letter:
                    cols[col_letter] = val.strip()
            key = cols.get("A", "").strip()
            val = cols.get("B", "").strip()
            if key and key.lower() != "key" and val != "":
                cfg[key] = val
    return cfg


def load_sheet_config():
    global CELL_TIMEOUT, ATTACHED_TIMEOUT, RELAY_HANDOFF_SEC
    global SYNC_INTERVAL_SEC, SNAPSHOT_INTERVAL_SEC, PROBE_TIMEOUT_SEC, SURVIVAL_INTERVALS_RAW, IDLE_TIMEOUT_MIN
    global EMAIL_NOTIFICATIONS
    os.makedirs("work", exist_ok=True)
    xlsx_path = os.path.abspath("work/_queue_config.xlsx")
    res = subprocess.run(
        ["rclone", "copyto", f"gdrive:{QUEUE_SHEET_NAME}.xlsx", xlsx_path],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not os.path.exists(xlsx_path):
        print(f"[CONFIG] Using env/default timers (Sheet fetch skipped: rc={res.returncode})", flush=True)
        return
    try:
        sheet_cfg = _parse_config_tab_from_xlsx(xlsx_path)
    except Exception as e:
        print(f"[CONFIG] Failed to parse Config tab ({e}); using env/default timers.", flush=True)
        return

    def _int_opt(name: str, current: int, min_val: int = 0) -> int:
        raw = sheet_cfg.get(name, "").strip()
        if not raw:
            return current
        try:
            return max(min_val, int(float(raw)))
        except Exception:
            return current

    ATTACHED_TIMEOUT = _int_opt("attached_timeout_sec", ATTACHED_TIMEOUT, min_val=60)
    RELAY_HANDOFF_SEC = _int_opt("relay_handoff_sec", RELAY_HANDOFF_SEC, min_val=120)
    CELL_TIMEOUT = _int_opt("cell_timeout_sec", CELL_TIMEOUT, min_val=0)
    SNAPSHOT_INTERVAL_SEC = _int_opt("snapshot_interval_sec", SNAPSHOT_INTERVAL_SEC, min_val=30)
    SYNC_INTERVAL_SEC = _int_opt("sync_interval_sec", SYNC_INTERVAL_SEC, min_val=0)
    PROBE_TIMEOUT_SEC = _int_opt("probe_timeout_sec", PROBE_TIMEOUT_SEC, min_val=10)
    IDLE_TIMEOUT_MIN = _int_opt("idle_timeout_min", IDLE_TIMEOUT_MIN, min_val=0)
    if sheet_cfg.get("survival_intervals_min"):
        SURVIVAL_INTERVALS_RAW = sheet_cfg["survival_intervals_min"].strip()
    raw_email_flag = sheet_cfg.get("email_notifications", "").strip().lower()
    if raw_email_flag:
        EMAIL_NOTIFICATIONS = raw_email_flag in ("true", "1", "yes", "on")
    if EMAIL_NOTIFICATIONS:
        if os.path.exists(EMAIL_DISABLED_MARKER):
            os.remove(EMAIL_DISABLED_MARKER)
    else:
        with open(EMAIL_DISABLED_MARKER, "w", encoding="utf-8") as ef:
            ef.write("FALSE\n")

    print(
        f"[CONFIG] Loaded from {QUEUE_SHEET_NAME}!Config -> "
        f"session={SESSION}, gpu={GPU_TYPE}, high_mem={HIGH_MEM}, "
        f"attached_timeout_sec={ATTACHED_TIMEOUT}, relay_handoff_sec={RELAY_HANDOFF_SEC}, "
        f"cell_timeout_sec={CELL_TIMEOUT}, snapshot_interval_sec={SNAPSHOT_INTERVAL_SEC}, "
        f"sync_interval_sec={SYNC_INTERVAL_SEC}, probe_timeout_sec={PROBE_TIMEOUT_SEC}, "
        f"idle_timeout_min={IDLE_TIMEOUT_MIN}, email_notifications={EMAIL_NOTIFICATIONS}",
        flush=True,
    )


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_colab(*args, check=True, capture=False, timeout=180):
    cmd = ["colab", "--config", CONFIG_PATH, "--auth=adc", *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    try:
        res = subprocess.run(cmd, check=False, capture_output=capture, text=capture, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        msg = f"Command timed out after {timeout}s: {' '.join(cmd)}"
        print(f"[TIMEOUT] {msg}", flush=True)
        if check:
            raise RuntimeError(msg) from exc
        return subprocess.CompletedProcess(cmd, 124, stdout=getattr(exc, "stdout", "") or "", stderr=msg)
    if capture and res.stdout:
        print(res.stdout.strip(), flush=True)
    if capture and res.stderr:
        print(res.stderr.strip(), flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")
    return res


def get_session_hardware_info() -> tuple[str, str, str]:
    """Return (variant, accelerator, endpoint) from local CONFIG_PATH for SESSION."""
    if not os.path.exists(CONFIG_PATH):
        return ("", "", "")
    try:
        data = json.load(open(CONFIG_PATH, "r", encoding="utf-8"))
        entry = data.get(SESSION, {}) if isinstance(data, dict) else {}
        return (
            str(entry.get("variant", "")).strip().upper(),
            str(entry.get("accelerator", "")).strip().upper(),
            str(entry.get("endpoint", "")).strip(),
        )
    except Exception:
        return ("", "", "")


def push_session_registry(
    state: str,
    reason: str = "",
    *,
    drive_folder: str | None = None,
    notebook_name: str | None = None,
    cells: str | None = None,
    run_id: str | None = None,
    kernel_pid: int | None = None,
    idle_since: str = "",
):
    """Update per-session registry file on Drive for the Sheet `Sessions` tab."""
    variant, acc, endpoint = get_session_hardware_info()
    hw_label = "CPU" if GPU_TYPE == "NONE" else GPU_TYPE
    if variant == "GPU" and acc:
        hw_label = acc
    payload = {
        "session_name": SESSION,
        "session_slug": SESSION_SLUG,
        "gpu": "none" if GPU_TYPE == "NONE" else GPU_TYPE,
        "hardware": hw_label,
        "high_mem": HIGH_MEM,
        "state": state,
        "drive_folder": DRIVE_FOLDER if drive_folder is None else drive_folder,
        "notebook_name": NOTEBOOK_NAME if notebook_name is None else notebook_name,
        "cells": CELLS_SPEC if cells is None else cells,
        "run_id": RUN_ID if run_id is None else run_id,
        "kernel_pid": kernel_pid,
        "reason": (reason or "")[:500],
        "run_url": GITHUB_RUN_URL,
        "endpoint": endpoint,
        "idle_since": idle_since,
        "last_seen": utc_now(),
    }
    tmp = os.path.join(tempfile.gettempdir(), f"reg_{SESSION_SLUG}.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", tmp, f"gdrive:_colab_runner/session_registry/{SESSION_SLUG}.json"],
        check=False,
    )


def _build_merged_sessions_dict() -> dict:
    """Merge all active per-session configs from Drive + local CONFIG_PATH so sibling workers are never reaped."""
    merged = {}
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["rclone", "copy", "gdrive:_colab_runner/sessions", td, "--include", "*.json"],
            check=False,
            capture_output=True,
        )
        for fn in sorted(os.listdir(td)):
            if not fn.endswith(".json"):
                continue
            try:
                data = json.load(open(os.path.join(td, fn), "r", encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
            except Exception:
                pass
    if os.path.exists(CONFIG_PATH):
        try:
            local_data = json.load(open(CONFIG_PATH, "r", encoding="utf-8"))
            if isinstance(local_data, dict):
                merged.update(local_data)
        except Exception:
            pass
    return merged


def run_colab_sessions_readonly(include_all_workers: bool = True):
    """Run `colab sessions` against a temp merged copy so CLI pruning never wipes CONFIG_PATH or sibling workers."""
    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = os.path.join(td, "colab_sessions.json")
        data = _build_merged_sessions_dict() if include_all_workers else (
            json.load(open(CONFIG_PATH, "r", encoding="utf-8")) if os.path.exists(CONFIG_PATH) else {}
        )
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        cmd = ["colab", "--config", tmp_cfg, "--auth=adc", "sessions"]
        print(f"\n>>> {' '.join(cmd)} (read-only merged snapshot, tracked={list(data.keys())})", flush=True)
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.stdout:
            print(res.stdout.strip(), flush=True)
        if res.stderr:
            print(res.stderr.strip(), flush=True)
        return res


def publish_live_colab_backends() -> dict:
    """Snapshot live Colab backend runtimes (tracked + untracked `[?]`) to Drive for the Sheet `Sessions` tab."""
    res = run_colab_sessions_readonly(include_all_workers=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    tracked = _build_merged_sessions_dict()
    orphans = re.findall(r"^\s*\[\?\]\s+(\S+)", combined, flags=re.MULTILINE)
    payload = {
        "updated_at": utc_now(),
        "tracked_sessions": sorted(tracked.keys()),
        "untracked_orphans": orphans,
        "raw_output": combined.strip()[-4000:],
    }
    tmp = os.path.join(tempfile.gettempdir(), "live_colab_backends.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", tmp, "gdrive:_colab_runner/live_colab_backends.json"],
        check=False,
    )
    return payload


def _has_recently_booting_sibling() -> bool:
    """Check if another session is mid-boot (<60s old) to avoid reaping a sibling before its config uploads."""
    now_ts = time.time()
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["rclone", "copy", "gdrive:_colab_runner/session_registry", td, "--include", "*.json"],
            check=False,
            capture_output=True,
        )
        for fn in os.listdir(td):
            if not fn.endswith(".json") or fn == f"{SESSION_SLUG}.json":
                continue
            try:
                rec = json.load(open(os.path.join(td, fn), "r", encoding="utf-8"))
                if str(rec.get("state", "")).upper() == "BOOTING":
                    ts = rec.get("last_seen", "")
                    if ts:
                        dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        if (now_ts - dt.timestamp()) < 60:
                            return True
            except Exception:
                pass
    return False


def reap_untracked_colab_runtimes(force: bool = False) -> int:
    """Detect and terminate ONLY truly orphaned remote Colab runtimes listed as `[?] <id>`."""
    if not force and _has_recently_booting_sibling():
        print("[REAP] Skipping orphan reap because a sibling session is currently BOOTING.", flush=True)
        return 0
    res = run_colab_sessions_readonly(include_all_workers=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    orphans = re.findall(r"^\s*\[\?\]\s+(\S+)", combined, flags=re.MULTILINE)
    if not orphans:
        return 0
    stopped = 0
    for runtime_id in orphans:
        print(f"[REAP] Stopping untracked orphan runtime: {runtime_id}", flush=True)
        r = run_colab("stop", runtime_id, check=False, capture=True)
        if r.returncode != 0:
            r = run_colab("stop", "-s", runtime_id, check=False, capture=True)
        if r.returncode == 0:
            stopped += 1
        else:
            err_txt = ((r.stderr or "") + " " + (r.stdout or "")).strip()
            print(f"[REAP WARN] Could not stop {runtime_id}: {err_txt[:300]}", flush=True)
    return stopped


class ColabCapacityRefusedError(RuntimeError):
    """Raised when Colab refuses a new VM due to dynamic concurrent session limits."""


def provision_fresh_session(new_args: list[str]) -> None:
    """Stop ONLY this session and allocate a fresh Colab VM. Reaps `[?]` orphans and raises ColabCapacityRefusedError if still at capacity."""
    push_session_registry("BOOTING", f"Provisioning fresh {'CPU' if GPU_TYPE == 'NONE' else GPU_TYPE} runtime")
    run_colab("stop", "-s", SESSION, check=False, capture=True)

    res = run_colab(*new_args, check=False, capture=True)
    if res.returncode == 0:
        return

    combined = ((res.stdout or "") + "\n" + (res.stderr or "")).lower()
    if "allocation refused" in combined or "precondition failed" in combined:
        print("[REAP] Allocation refused (precondition failed) — waiting 10s for sibling configs, then reaping true orphans...", flush=True)
        time.sleep(10)
        reap_untracked_colab_runtimes(force=False)
        time.sleep(6)
        res2 = run_colab(*new_args, check=False, capture=True)
        if res2.returncode == 0:
            return
        combined2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).lower()
        if "allocation refused" in combined2 or "precondition failed" in combined2:
            raise ColabCapacityRefusedError(
                "Colab concurrent session limit reached (Allocation refused / precondition failed) — auto-requeuing to PENDING"
            )
        raise RuntimeError(f"Command failed (exit {res2.returncode}): colab {' '.join(new_args)}")

    raise RuntimeError(f"Command failed (exit {res.returncode}): colab {' '.join(new_args)}")


def session_matches_requested_hardware() -> bool:
    """Check whether the warm session's allocated hardware matches requested GPU_TYPE (CPU vs GPU)."""
    variant, acc, _ = get_session_hardware_info()
    if GPU_TYPE == "NONE":
        if variant in ("GPU", "TPU") or (acc and acc not in ("NONE", "CPU")):
            print(
                f"[HW MISMATCH] Session '{SESSION}' is {variant}/{acc} but requested CPU (gpu=none) -> will replace.",
                flush=True,
            )
            return False
        return True
    if variant != "GPU" or acc != GPU_TYPE:
        print(
            f"[HW MISMATCH] Session '{SESSION}' is {variant or 'CPU'}/{acc or 'NONE'} "
            f"but requested GPU={GPU_TYPE} -> will replace.",
            flush=True,
        )
        return False
    return True


def remove_session_config_from_drive():
    subprocess.run(
        ["rclone", "deletefile", f"gdrive:_colab_runner/sessions/{SESSION_SLUG}.json"],
        check=False,
        capture_output=True,
    )
    if os.path.exists(CONFIG_PATH):
        try:
            os.remove(CONFIG_PATH)
        except Exception:
            pass
    if SESSION == "colab_t4":
        empty_tmp = os.path.join(tempfile.gettempdir(), "empty_colab_sessions.json")
        try:
            with open(empty_tmp, "w", encoding="utf-8") as ef:
                ef.write("{}")
            subprocess.run(
                ["rclone", "copyto", empty_tmp, "gdrive:_colab_runner/colab_sessions.json"],
                check=False,
                capture_output=True,
            )
        except Exception:
            pass


def stop_and_deregister_session(reason: str = "Stopped cleanly"):
    run_colab("stop", "-s", SESSION, check=False, capture=True)
    remove_session_config_from_drive()
    push_session_registry("STOPPED", reason)
    publish_live_colab_backends()


def push_launch_log_now():
    if os.path.exists(LAUNCH_LOG_PATH):
        subprocess.run(
            ["rclone", "copyto", LAUNCH_LOG_PATH, f"gdrive:_colab_runner/latest_launch_{SESSION_SLUG}.log"],
            check=False,
        )
        subprocess.run(
            ["rclone", "copyto", LAUNCH_LOG_PATH, "gdrive:_colab_runner/latest_launch.log"],
            check=False,
        )
        archive_name = f"{BOOT_TS}_{SESSION_SLUG}_{RUN_ID}_{ACTION}_{GITHUB_RUN_ID}.log"
        subprocess.run(
            ["rclone", "copyto", LAUNCH_LOG_PATH, f"gdrive:_colab_runner/logs/{archive_name}"],
            check=False,
        )


def push_host_status(state: str, reason: str = ""):
    push_session_registry(state, reason)
    if not DRIVE_FOLDER:
        return
    payload = {
        "run_id": RUN_ID,
        "session_name": SESSION,
        "gpu": "none" if GPU_TYPE == "NONE" else GPU_TYPE,
        "drive_folder": DRIVE_FOLDER,
        "notebook": NOTEBOOK_NAME,
        "state": state,
        "reason": reason[:500],
        "run_url": GITHUB_RUN_URL,
        "last_seen": utc_now(),
    }
    tmp = os.path.join(tempfile.gettempdir(), f"status_{SESSION_SLUG}_{RUN_ID}.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", tmp, f"gdrive:{DRIVE_FOLDER}/logs/run_status_{SESSION_SLUG}.json"],
        check=False,
    )
    subprocess.run(
        ["rclone", "copyto", tmp, f"gdrive:{DRIVE_FOLDER}/logs/run_status.json"],
        check=False,
    )


def read_drive_run_status() -> dict:
    if not DRIVE_FOLDER:
        return {}
    tmp = os.path.join(tempfile.gettempdir(), f"status_read_{SESSION_SLUG}_{RUN_ID}.json")
    for remote in (
        f"gdrive:{DRIVE_FOLDER}/logs/run_status_{SESSION_SLUG}.json",
        f"gdrive:{DRIVE_FOLDER}/logs/run_status.json",
    ):
        res = subprocess.run(["rclone", "copyto", remote, tmp], check=False, capture_output=True)
        if res.returncode == 0 and os.path.exists(tmp):
            try:
                with open(tmp, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return {}


_LAST_EMAIL_FLAG_CHECK = 0.0


def _refresh_email_notifications_live() -> bool:
    global EMAIL_NOTIFICATIONS, _LAST_EMAIL_FLAG_CHECK
    now = time.time()
    if now - _LAST_EMAIL_FLAG_CHECK < 30.0:
        return EMAIL_NOTIFICATIONS
    _LAST_EMAIL_FLAG_CHECK = now
    try:
        xlsx = os.path.abspath("work/_queue_config_live.xlsx")
        res = subprocess.run(
            ["rclone", "copyto", "--ignore-times", "gdrive:Colab_Job_Queue.xlsx", xlsx],
            check=False,
            capture_output=True,
            timeout=25,
        )
        if res.returncode == 0 and os.path.exists(xlsx):
            cfg = _parse_config_tab_from_xlsx(xlsx)
            if "email_notifications" in cfg:
                EMAIL_NOTIFICATIONS = str(cfg["email_notifications"]).strip().lower() in ("true", "1", "yes", "on")
    except Exception:
        pass
    return EMAIL_NOTIFICATIONS


def send_job_event_email(status: str, folder: str, notebook: str, cells: str, run_id: str, reason: str = ""):
    if not _refresh_email_notifications_live():
        with open(NOTIFIED_MARKER, "w", encoding="utf-8") as mf:
            mf.write(f"{run_id}:SUPPRESSED:{utc_now()}\n")
        print(f"[NOTIFY] Suppressed (Config!email_notifications=FALSE) for {status} (session={SESSION}, run_id={run_id})", flush=True)
        return False
    if not (NOTIFY_RELAY_URL and NOTIFY_RELAY_SECRET and NOTIFY_TO):
        return False
    now_iso = utc_now()
    project = (folder or "").strip("/").split("/")[-1] or ACTION
    std_status = standardize_email_status(status)
    subject = f"[COLAB_JOB_EVENT] {std_status}"
    body = "\n".join([
        f"project: {project}",
        f"session_name: {SESSION}",
        f"gpu: {'none' if GPU_TYPE == 'NONE' else GPU_TYPE}",
        f"action: {ACTION}",
        f"status: {std_status}",
        f"raw_status: {status}",
        f"drive_folder: {folder}",
        f"notebook_name: {notebook}",
        f"cells: {cells}",
        f"run_id: {run_id}",
        f"run_url: {GITHUB_RUN_URL}",
        f"reason: {reason}",
        f"updated_at: {now_iso}",
    ])
    payload = json.dumps({
        "secret": NOTIFY_RELAY_SECRET,
        "to": NOTIFY_TO,
        "subject": subject,
        "body": body,
    }).encode("utf-8")
    req = urllib.request.Request(
        NOTIFY_RELAY_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        with open(NOTIFIED_MARKER, "w", encoding="utf-8") as mf:
            mf.write(f"{run_id}:{std_status}:{now_iso}\n")
        print(f"[NOTIFY] Sent {subject} (session={SESSION}, run_id={run_id})", flush=True)
        return True
    except Exception as e:
        print(f"[NOTIFY WARN] Failed to send email: {e}", flush=True)
        return False


def write_relay_state(payload: dict):
    tmp = os.path.join(tempfile.gettempdir(), f"relay_state_{SESSION_SLUG}.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", tmp, f"gdrive:_colab_runner/relay_state_{SESSION_SLUG}.json"],
        check=False,
    )


def read_relay_state() -> dict:
    tmp = os.path.join(tempfile.gettempdir(), f"relay_state_read_{SESSION_SLUG}.json")
    res = subprocess.run(
        ["rclone", "copyto", f"gdrive:_colab_runner/relay_state_{SESSION_SLUG}.json", tmp],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0 or not os.path.exists(tmp):
        return {}
    try:
        with open(tmp, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def dispatch_relay_action(hop: int, relay_token: str) -> bool:
    if not GH_TOKEN or not GITHUB_REPOSITORY:
        print("[RELAY WARN] Missing GH_TOKEN or GITHUB_REPOSITORY — cannot dispatch next hop.", flush=True)
        return False
    url = f"https://api.github.com/repos/{GITHUB_REPOSITORY}/actions/workflows/{WORKFLOW_FILE}/dispatches"
    body = {
        "ref": "main",
        "inputs": {
            "action": "RELAY",
            "session_name": SESSION,
            "drive_folder": DRIVE_FOLDER,
            "notebook_name": NOTEBOOK_NAME,
            "cells": f"HOP:{hop}:{relay_token}",
            "gpu": "none" if GPU_TYPE == "NONE" else GPU_TYPE,
            "high_mem": "true" if HIGH_MEM else "false",
            "timeout": str(CELL_TIMEOUT),
            "sync_subfolders": SYNC_SUBFOLDERS_RAW,
            "sync_interval_sec": str(SYNC_INTERVAL_SEC),
            "run_id": RUN_ID,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {GH_TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            ok = resp.status == 204
            print(f"[RELAY] Dispatched HOP {hop} for session={SESSION} (HTTP {resp.status})", flush=True)
            return ok
    except Exception as e:
        print(f"[RELAY ERROR] Dispatch failed: {e}", flush=True)
        return False


def verify_colab_auth():
    res = run_colab_sessions_readonly(include_all_workers=True)
    combined = ((res.stdout or "") + "\n" + (res.stderr or "")).lower()
    if res.returncode != 0 and any(k in combined for k in ("invalid_grant", "refresherror", "401", "unauthorized", "credentials")):
        raise RuntimeError("[AUTH ERROR] COLAB_ADC_JSON is invalid or expired.")


def persist_sessions_now():
    if os.path.exists(CONFIG_PATH):
        subprocess.run(
            ["rclone", "copyto", CONFIG_PATH, f"gdrive:_colab_runner/sessions/{SESSION_SLUG}.json"],
            check=False,
        )
        if SESSION == "colab_t4":
            subprocess.run(
                ["rclone", "copyto", CONFIG_PATH, "gdrive:_colab_runner/colab_sessions.json"],
                check=False,
            )


def probe_session_alive() -> bool:
    if not os.path.exists(CONFIG_PATH):
        return False
    probe_py = os.path.abspath("work/_probe.py")
    with open(probe_py, "w", encoding="utf-8") as f:
        f.write("print('COLAB_ALIVE_OK')\n")
    res = run_colab("exec", "-s", SESSION, "--timeout", str(PROBE_TIMEOUT_SEC), "-f", probe_py, check=False, capture=True)
    return res.returncode == 0 and "COLAB_ALIVE_OK" in (res.stdout or "")


def build_relay_watch_script(hop: int, handoff_sec: int, ack_token: str = "") -> str:
    return f'''import json, os, time

PID_FILE = "/tmp/colab_job.pid"
LOG_FILE = "/tmp/vm_run.log"
OFFSET_FILE = "/tmp/vm_watch_offset.txt"
RESULT_FILE = "/tmp/job_result.json"
ACK_FILE = "/tmp/relay_ack.txt"
HOP = {hop}
HANDOFF_SEC = {handoff_sec}
ACK_TOKEN = {ack_token!r}

if ACK_TOKEN:
    with open(ACK_FILE, "w", encoding="utf-8") as af:
        af.write(f"{{ACK_TOKEN}}:HOP={{HOP}}")
    print(f"[RELAY_SOCKET_ACK] token={{ACK_TOKEN}} hop={{HOP}}", flush=True)

start = time.time()
offset = 0
if os.path.exists(OFFSET_FILE) and os.path.exists(LOG_FILE):
    try:
        saved = int(open(OFFSET_FILE, "r", encoding="utf-8").read().strip())
        if 0 <= saved <= os.path.getsize(LOG_FILE):
            offset = saved
    except Exception:
        offset = 0

print(f"[WATCH] Attached hop={{HOP}} watching worker (handoff_sec={{HANDOFF_SEC}}, offset={{offset}})", flush=True)

def read_new_log():
    global offset
    if not os.path.exists(LOG_FILE):
        return
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as lf:
            lf.seek(offset)
            chunk = lf.read()
            if chunk:
                offset = lf.tell()
                print(chunk, end="", flush=True)
                with open(OFFSET_FILE, "w", encoding="utf-8") as of:
                    of.write(str(offset))
    except Exception:
        pass

while True:
    read_new_log()
    if os.path.exists(RESULT_FILE):
        try:
            res = json.load(open(RESULT_FILE, "r", encoding="utf-8"))
        except Exception:
            res = {{"state": "FAILED", "reason": "Unreadable job_result.json"}}
        read_new_log()
        print(f"\\n[JOB_RESULT] {{json.dumps(res)}}", flush=True)
        break
    alive = False
    if os.path.exists(PID_FILE):
        try:
            os.kill(int(open(PID_FILE).read().strip()), 0)
            alive = True
        except Exception:
            alive = False
    if not alive and (time.time() - start) > 10:
        read_new_log()
        print('\\n[JOB_RESULT] ' + json.dumps({{'state': 'FAILED', 'reason': 'Worker PID exited without writing job_result.json'}}), flush=True)
        break
    if (time.time() - start) >= HANDOFF_SEC:
        print(f"\\n[RELAY_HANDOFF_DUE] hop={{HOP}} elapsed={{int(time.time()-start)}}s", flush=True)
        break
    if int(time.time() - start) > 0 and int(time.time() - start) % 60 < 2:
        print(f"[WATCH] alive hop={{HOP}} elapsed={{int(time.time()-start)}}s", flush=True)
    time.sleep(2)
'''


GDRIVE_OAUTH_LOCAL = os.path.abspath("work/_gdrive_oauth.json")
GDRIVE_CLIENT_LOCAL = os.path.abspath("work/_gdrive_client.py")


def extract_gdrive_oauth_from_rclone_conf(conf_path: str = RCLONE_CONF_PATH, refresh_via_rclone: bool = True) -> dict:
    if refresh_via_rclone and os.path.exists(conf_path):
        try:
            subprocess.run(
                ["rclone", "--config", conf_path, "about", "gdrive:", "--json"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except Exception as e:
            print(f"[OAUTH WARN] Host rclone token refresh check failed: {e}", flush=True)

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(conf_path, encoding="utf-8")
    sec_name = None
    for s in cp.sections():
        if s.strip().lower() == "gdrive":
            sec_name = s
            break
    if sec_name is None:
        raise RuntimeError(f"Section [gdrive] not found in {conf_path}")
    sec = cp[sec_name]
    tok_raw = sec.get("token", "").strip()
    if not tok_raw:
        raise RuntimeError(f"No 'token' field in [{sec_name}] of {conf_path}")
    tok = json.loads(tok_raw)
    return {
        "access_token": tok.get("access_token", ""),
        "token_type": tok.get("token_type", "Bearer"),
        "refresh_token": tok.get("refresh_token", ""),
        "expiry": tok.get("expiry", ""),
        "client_id": sec.get("client_id", "").strip(),
        "client_secret": sec.get("client_secret", "").strip(),
        "root_folder_id": sec.get("root_folder_id", "").strip() or "root",
        "team_drive": sec.get("team_drive", "").strip(),
        "updated_at": utc_now(),
    }


def build_gdrive_client_script() -> str:
    return r'''import concurrent.futures
import datetime
import fnmatch
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DRIVE_API = "https://www.googleapis.com/drive/v3"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
TOKEN_URL = "https://oauth2.googleapis.com/token"
FOLDER_MIME = "application/vnd.google-apps.folder"
CHUNK_SIZE = 8 * 1024 * 1024


def _parse_rfc3339(ts: str) -> float:
    if not ts:
        return 0.0
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.datetime.fromisoformat(s).timestamp()
    except Exception:
        return 0.0


def _format_rfc3339(epoch: float) -> str:
    dt = datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _escape_q(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def _matches_any(rel_posix: str, patterns) -> bool:
    if not patterns:
        return False
    name = os.path.basename(rel_posix)
    for pat in patterns:
        p = pat.strip()
        if not p:
            continue
        if p.endswith("/**"):
            prefix = p[:-3].rstrip("/")
            if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
                return True
        elif "/" in p:
            if fnmatch.fnmatch(rel_posix, p):
                return True
        else:
            if fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel_posix, p):
                return True
    return False


class DriveClient:
    def __init__(self, oauth_path: str = "/tmp/_gdrive_oauth.json"):
        self.oauth_path = oauth_path
        self._lock = threading.Lock()
        self._folder_cache: dict[str, str] = {}
        self._upload_lock = threading.Lock()
        self._uploaded_files: list[str] = []
        self._oauth_mtime = 0.0
        self._creds: dict = {}
        self._load_creds(force=True)

    def _load_creds(self, force: bool = False) -> None:
        if not os.path.exists(self.oauth_path):
            return
        mt = os.path.getmtime(self.oauth_path)
        if not force and mt <= self._oauth_mtime and self._creds.get("access_token"):
            return
        with open(self.oauth_path, "r", encoding="utf-8") as f:
            self._creds = json.load(f)
        self._oauth_mtime = mt
        root_id = self._creds.get("root_folder_id") or "root"
        self._folder_cache[""] = root_id

    def _refresh_access_token(self) -> bool:
        with self._lock:
            old_tok = self._creds.get("access_token", "")
            self._load_creds(force=True)
            if self._creds.get("access_token", "") and self._creds.get("access_token") != old_tok:
                return True
            cid = self._creds.get("client_id", "")
            csec = self._creds.get("client_secret", "")
            rtok = self._creds.get("refresh_token", "")
            if not (cid and csec and rtok):
                return False
            body = urllib.parse.urlencode({
                "client_id": cid,
                "client_secret": csec,
                "refresh_token": rtok,
                "grant_type": "refresh_token",
            }).encode("utf-8")
            req = urllib.request.Request(
                TOKEN_URL,
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if data.get("access_token"):
                    self._creds["access_token"] = data["access_token"]
                    exp_in = int(data.get("expires_in", 3600))
                    self._creds["expiry"] = _format_rfc3339(time.time() + exp_in - 60)
                    return True
            except Exception:
                return False
            return False

    def _get_token(self) -> str:
        with self._lock:
            self._load_creds(force=False)
            exp = _parse_rfc3339(self._creds.get("expiry", ""))
            tok = self._creds.get("access_token", "")
        if not tok or (exp > 0 and time.time() >= exp - 120):
            self._refresh_access_token()
            with self._lock:
                tok = self._creds.get("access_token", "")
        return tok

    def _request(self, method: str, url: str, *, data=None, headers=None, timeout: int = 60, stream: bool = False):
        hdrs = dict(headers or {})
        last_err = None
        for attempt in range(6):
            tok = self._get_token()
            hdrs["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
                if stream:
                    return resp
                raw = resp.read()
                resp_headers = dict(resp.headers.items())
                status = resp.status
                resp.close()
                return status, resp_headers, raw
            except urllib.error.HTTPError as e:
                code = e.code
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                if code == 401 and attempt < 3:
                    self._refresh_access_token()
                    time.sleep(1.5 * (attempt + 1))
                    last_err = e
                    continue
                if code in (429, 500, 502, 503, 504) or (code == 403 and "rateLimit" in err_body):
                    time.sleep(min(30, 1.5 * (2 ** attempt)))
                    last_err = e
                    continue
                raise RuntimeError(f"Drive API HTTP {code} on {method} {url}: {err_body}") from e
            except Exception as e:
                last_err = e
                if attempt < 5:
                    time.sleep(min(20, 1.5 * (2 ** attempt)))
                    continue
                raise
        raise last_err

    def _list_children(self, parent_id: str) -> list[dict]:
        items = []
        page_token = None
        while True:
            q = f"'{_escape_q(parent_id)}' in parents and trashed = false"
            params = {
                "q": q,
                "fields": "nextPageToken, files(id, name, mimeType, size, modifiedTime)",
                "pageSize": "1000",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            url = f"{DRIVE_API}/files?{urllib.parse.urlencode(params)}"
            _, _, raw = self._request("GET", url)
            payload = json.loads(raw.decode("utf-8"))
            items.extend(payload.get("files", []))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return items

    def _find_children(self, parent_id: str, name: str, is_folder: bool | None = None, limit: int = 20) -> list[dict]:
        q = f"'{_escape_q(parent_id)}' in parents and name = '{_escape_q(name)}' and trashed = false"
        if is_folder is True:
            q += f" and mimeType = '{FOLDER_MIME}'"
        elif is_folder is False:
            q += f" and mimeType != '{FOLDER_MIME}'"
        params = {
            "q": q,
            "fields": "files(id, name, mimeType, size, modifiedTime)",
            "orderBy": "modifiedTime desc",
            "pageSize": str(limit),
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        url = f"{DRIVE_API}/files?{urllib.parse.urlencode(params)}"
        _, _, raw = self._request("GET", url)
        return json.loads(raw.decode("utf-8")).get("files", [])

    def _find_child(self, parent_id: str, name: str, is_folder: bool | None = None) -> dict | None:
        files = self._find_children(parent_id, name, is_folder=is_folder, limit=5)
        return files[0] if files else None

    def trash_all_by_name(self, remote_path: str) -> int:
        norm = "/".join(p for p in remote_path.strip("/").split("/") if p)
        if "/" in norm:
            parent_rel, fname = norm.rsplit("/", 1)
        else:
            parent_rel, fname = "", norm
        parent_id = self.resolve_folder(parent_rel, create=False)
        if not parent_id:
            return 0
        matches = self._find_children(parent_id, fname, is_folder=False, limit=50)
        trashed = 0
        body = json.dumps({"trashed": True}).encode("utf-8")
        for item in matches:
            try:
                url = f"{DRIVE_API}/files/{item['id']}?supportsAllDrives=true"
                self._request("PATCH", url, data=body, headers={"Content-Type": "application/json; charset=UTF-8"})
                trashed += 1
            except Exception:
                pass
        return trashed

    def _create_folder(self, parent_id: str, name: str) -> str:
        meta = json.dumps({
            "name": name,
            "mimeType": FOLDER_MIME,
            "parents": [parent_id],
        }).encode("utf-8")
        url = f"{DRIVE_API}/files?fields=id&supportsAllDrives=true"
        _, _, raw = self._request("POST", url, data=meta, headers={"Content-Type": "application/json; charset=UTF-8"})
        return json.loads(raw.decode("utf-8"))["id"]

    def resolve_folder(self, remote_path: str, create: bool = False) -> str | None:
        norm = "/".join(p for p in remote_path.strip("/").split("/") if p)
        with self._lock:
            if norm in self._folder_cache:
                return self._folder_cache[norm]
            cur_id = self._folder_cache.get("", self._creds.get("root_folder_id") or "root")

        if not norm:
            return cur_id

        built = ""
        for part in norm.split("/"):
            built = f"{built}/{part}" if built else part
            with self._lock:
                cached = self._folder_cache.get(built)
            if cached:
                cur_id = cached
                continue
            found = self._find_child(cur_id, part, is_folder=True)
            if found:
                cur_id = found["id"]
            elif create:
                cur_id = self._create_folder(cur_id, part)
            else:
                return None
            with self._lock:
                self._folder_cache[built] = cur_id
        return cur_id

    def _upload_file_to_parent(self, local_path: str, parent_id: str, remote_name: str, existing_id: str | None = None) -> str:
        total_size = os.path.getsize(local_path)
        mtime_iso = _format_rfc3339(os.path.getmtime(local_path))
        mime, _ = mimetypes.guess_type(remote_name)
        mime = mime or "application/octet-stream"

        meta = {"name": remote_name, "modifiedTime": mtime_iso}
        if existing_id:
            init_url = f"{UPLOAD_API}/files/{existing_id}?uploadType=resumable&supportsAllDrives=true"
            init_method = "PATCH"
        else:
            meta["parents"] = [parent_id]
            init_url = f"{UPLOAD_API}/files?uploadType=resumable&supportsAllDrives=true"
            init_method = "POST"

        init_headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": mime,
            "X-Upload-Content-Length": str(total_size),
        }
        _, resp_headers, _ = self._request(
            init_method,
            init_url,
            data=json.dumps(meta).encode("utf-8"),
            headers=init_headers,
            timeout=60,
        )
        session_url = None
        for k, v in resp_headers.items():
            if k.lower() == "location":
                session_url = v
                break
        if not session_url:
            raise RuntimeError(f"Drive resumable upload did not return Location header for {remote_name}")

        if total_size == 0:
            _, _, raw = self._request(
                "PUT",
                session_url,
                data=b"",
                headers={"Content-Type": mime, "Content-Length": "0"},
                timeout=60,
            )
            return json.loads(raw.decode("utf-8")).get("id", existing_id or "")

        with open(local_path, "rb") as f:
            offset = 0
            while offset < total_size:
                chunk = f.read(CHUNK_SIZE)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                ch_headers = {
                    "Content-Type": mime,
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end}/{total_size}",
                }
                last_err = None
                for attempt in range(5):
                    req = urllib.request.Request(session_url, data=chunk, headers=ch_headers, method="PUT")
                    try:
                        with urllib.request.urlopen(req, timeout=180) as resp:
                            body = resp.read()
                            if resp.status in (200, 201):
                                return json.loads(body.decode("utf-8")).get("id", existing_id or "")
                        break
                    except urllib.error.HTTPError as e:
                        if e.code == 308:
                            break
                        if e.code in (429, 500, 502, 503, 504):
                            time.sleep(min(20, 1.5 * (2 ** attempt)))
                            last_err = e
                            continue
                        raise
                    except Exception as e:
                        last_err = e
                        if attempt < 4:
                            time.sleep(min(20, 1.5 * (2 ** attempt)))
                            continue
                        raise
                else:
                    if last_err:
                        raise last_err
                offset = end + 1
        return existing_id or ""

    def reset_upload_tracker(self) -> None:
        with self._upload_lock:
            self._uploaded_files = []

    def _record_upload(self, remote_path: str) -> None:
        norm = "/".join(p for p in (remote_path or "").strip("/").split("/") if p)
        if not norm or norm.startswith("_colab_runner/"):
            return
        with self._upload_lock:
            if norm not in self._uploaded_files:
                self._uploaded_files.append(norm)

    def get_uploaded_files(self, limit: int = 30) -> list[str]:
        with self._upload_lock:
            files = list(self._uploaded_files)
        if len(files) > limit:
            return files[:limit] + [f"... (+{len(files) - limit} more)"]
        return files

    def copyto_upload(self, local_path: str, remote_path: str) -> bool:
        if not os.path.exists(local_path):
            return False
        norm = "/".join(p for p in remote_path.strip("/").split("/") if p)
        if "/" in norm:
            parent_rel, fname = norm.rsplit("/", 1)
        else:
            parent_rel, fname = "", norm
        parent_id = self.resolve_folder(parent_rel, create=True)
        existing = self._find_child(parent_id, fname, is_folder=False)
        self._upload_file_to_parent(local_path, parent_id, fname, existing_id=(existing["id"] if existing else None))
        self._record_upload(norm)
        return True

    def _download_file_by_id(self, file_id: str, local_path: str, remote_mtime: float = 0.0) -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        tmp_path = f"{local_path}.part.{threading.get_ident()}"
        url = f"{DRIVE_API}/files/{file_id}?alt=media&supportsAllDrives=true"
        try:
            resp = self._request("GET", url, timeout=180, stream=True)
            with resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_path, local_path)
            if remote_mtime > 0:
                try:
                    os.utime(local_path, (remote_mtime, remote_mtime))
                except Exception:
                    pass
            return True
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            raise

    def copyto_download(self, remote_path: str, local_path: str) -> bool:
        norm = "/".join(p for p in remote_path.strip("/").split("/") if p)
        if "/" in norm:
            parent_rel, fname = norm.rsplit("/", 1)
        else:
            parent_rel, fname = "", norm
        parent_id = self.resolve_folder(parent_rel, create=False)
        if not parent_id:
            return False
        found = self._find_child(parent_id, fname, is_folder=False)
        if not found:
            return False
        rmt = _parse_rfc3339(found.get("modifiedTime", ""))
        return self._download_file_by_id(found["id"], local_path, remote_mtime=rmt)

    def copy_download_dir(
        self,
        remote_dir: str,
        local_dir: str,
        *,
        max_depth: int | None = None,
        includes=None,
        excludes=None,
        update: bool = True,
        workers: int = 4,
    ) -> int:
        root_id = self.resolve_folder(remote_dir, create=False)
        if not root_id:
            return 0
        os.makedirs(local_dir, exist_ok=True)
        tasks = []

        def _walk(fid: str, rel_prefix: str, depth: int):
            for item in self._list_children(fid):
                name = item["name"]
                rel = f"{rel_prefix}/{name}" if rel_prefix else name
                mime = item.get("mimeType", "")
                if mime == FOLDER_MIME:
                    if excludes and _matches_any(rel, excludes):
                        continue
                    if max_depth is None or depth < max_depth:
                        _walk(item["id"], rel, depth + 1)
                    continue
                if mime.startswith("application/vnd.google-apps."):
                    continue
                if excludes and _matches_any(rel, excludes):
                    continue
                if includes and not _matches_any(rel, includes):
                    continue
                dst = os.path.join(local_dir, *rel.split("/"))
                rmt = _parse_rfc3339(item.get("modifiedTime", ""))
                rsize = int(item.get("size", -1))
                if update and os.path.exists(dst):
                    lmt = os.path.getmtime(dst)
                    lsize = os.path.getsize(dst)
                    if lmt >= rmt - 2.0 and (rsize < 0 or lsize == rsize):
                        continue
                tasks.append((item["id"], dst, rmt))

        _walk(root_id, "", 1)
        if not tasks:
            return 0
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(self._download_file_by_id, fid, dst, rmt) for fid, dst, rmt in tasks]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    if fut.result():
                        done += 1
                except Exception:
                    pass
        return done

    def copy_upload_dir(
        self,
        local_dir: str,
        remote_dir: str,
        *,
        excludes=None,
        update: bool = True,
        workers: int = 4,
    ) -> int:
        if not os.path.exists(local_dir):
            return 0
        base_remote = "/".join(p for p in remote_dir.strip("/").split("/") if p)
        tasks = []
        for cur_root, dirnames, filenames in os.walk(local_dir):
            rel_dir = os.path.relpath(cur_root, local_dir).replace("\\", "/")
            if rel_dir == ".":
                rel_dir = ""
            kept_dirs = []
            for d in dirnames:
                d_rel = f"{rel_dir}/{d}" if rel_dir else d
                if excludes and _matches_any(d_rel, excludes):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            if not filenames:
                continue
            r_dir = f"{base_remote}/{rel_dir}" if rel_dir else base_remote
            parent_id = self.resolve_folder(r_dir, create=True)
            existing_map = {}
            for ch in self._list_children(parent_id):
                if ch.get("mimeType") != FOLDER_MIME and ch["name"] not in existing_map:
                    existing_map[ch["name"]] = ch

            for fn in filenames:
                f_rel = f"{rel_dir}/{fn}" if rel_dir else fn
                if excludes and _matches_any(f_rel, excludes):
                    continue
                lpath = os.path.join(cur_root, fn)
                if not os.path.isfile(lpath):
                    continue
                ex_item = existing_map.get(fn)
                if update and ex_item is not None:
                    rmt = _parse_rfc3339(ex_item.get("modifiedTime", ""))
                    rsize = int(ex_item.get("size", -1))
                    lmt = os.path.getmtime(lpath)
                    lsize = os.path.getsize(lpath)
                    if rmt >= lmt - 2.0 and rsize == lsize:
                        continue
                rpath_full = f"{r_dir}/{fn}" if r_dir else fn
                tasks.append((lpath, parent_id, fn, (ex_item["id"] if ex_item else None), rpath_full))

        if not tasks:
            return 0
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            fut_map = {
                ex.submit(self._upload_file_to_parent, lpath, pid, fn, eid): rpath_full
                for lpath, pid, fn, eid, rpath_full in tasks
            }
            for fut in concurrent.futures.as_completed(fut_map):
                try:
                    fut.result()
                    self._record_upload(fut_map[fut])
                    done += 1
                except Exception:
                    pass
        return done

    def sync_upload_dir(self, local_dir: str, remote_dir: str, *, workers: int = 4) -> int:
        if not os.path.exists(local_dir):
            return 0
        done = self.copy_upload_dir(local_dir, remote_dir, update=True, workers=workers)
        parent_id = self.resolve_folder(remote_dir, create=False)
        if parent_id:
            local_names = {fn for fn in os.listdir(local_dir) if os.path.isfile(os.path.join(local_dir, fn))}
            for ch in self._list_children(parent_id):
                if ch.get("mimeType") != FOLDER_MIME and ch["name"] not in local_names:
                    try:
                        url = f"{DRIVE_API}/files/{ch['id']}?supportsAllDrives=true"
                        self._request("DELETE", url)
                    except Exception:
                        pass
        return done
'''


def upload_gdrive_oauth_to_vm(include_client: bool = False) -> None:
    os.makedirs(os.path.dirname(GDRIVE_OAUTH_LOCAL), exist_ok=True)
    creds = extract_gdrive_oauth_from_rclone_conf(RCLONE_CONF_PATH, refresh_via_rclone=True)
    with open(GDRIVE_OAUTH_LOCAL, "w", encoding="utf-8") as f:
        json.dump(creds, f)
    try:
        os.chmod(GDRIVE_OAUTH_LOCAL, 0o600)
    except Exception:
        pass
    run_colab("upload", "-s", SESSION, GDRIVE_OAUTH_LOCAL, "/tmp/_gdrive_oauth.json")
    if include_client:
        with open(GDRIVE_CLIENT_LOCAL, "w", encoding="utf-8") as f:
            f.write(build_gdrive_client_script())
        run_colab("upload", "-s", SESSION, GDRIVE_CLIENT_LOCAL, "/tmp/_gdrive_client.py")


def attach_and_relay(hop: int, handoff_sec: int, ack_token: str = "", run_id_for_ack: str = ""):
    stop_evt = threading.Event()
    handoff_triggered = {"done": False, "token": ""}
    lead_sec = 90
    shift_start = time.time()

    def host_bg_loop():
        last_log_push = time.time()
        last_oauth_push = time.time()
        while not stop_evt.wait(10):
            now = time.time()
            if now - last_log_push >= 300:
                push_launch_log_now()
                last_log_push = now
            if now - last_oauth_push >= 2100:
                try:
                    upload_gdrive_oauth_to_vm(include_client=False)
                    print("[OAUTH REFRESH] Pushed fresh Drive OAuth token to VM.", flush=True)
                except Exception as e:
                    print(f"[OAUTH REFRESH WARN] {e}", flush=True)
                last_oauth_push = now
            if not handoff_triggered["done"] and (now - shift_start) >= max(30, handoff_sec - lead_sec):
                tok = f"RLY_{int(time.time())}_H{hop + 1}"
                handoff_triggered["done"] = True
                handoff_triggered["token"] = tok
                write_relay_state({
                    "run_id": RUN_ID,
                    "session_name": SESSION,
                    "hop": hop + 1,
                    "relay_token": tok,
                    "state": "DISPATCHING",
                    "updated_at": utc_now(),
                })
                print(f"[RELAY] Reaching handoff ({int(now - shift_start)}s) — spawning overlapping HOP {hop + 1} early...", flush=True)
                dispatch_relay_action(hop + 1, tok)
                push_launch_log_now()

    bg = threading.Thread(target=host_bg_loop, daemon=True)
    bg.start()

    job_result = None
    ack_posted = False
    rc = 0
    max_reconnects = 5

    for attempt in range(1, max_reconnects + 1):
        elapsed = int(time.time() - shift_start)
        remaining_handoff = max(15, handoff_sec - elapsed)
        watch_py = os.path.abspath("work/_relay_watch.py")
        with open(watch_py, "w", encoding="utf-8") as f:
            f.write(build_relay_watch_script(hop, remaining_handoff, ack_token=("" if ack_posted else ack_token)))

        exec_timeout = max(remaining_handoff + 300, 600)
        cmd = ["colab", "--config", CONFIG_PATH, "--auth=adc", "exec", "-s", SESSION, "--timeout", str(exec_timeout), "-f", watch_py]
        print(f"\n>>> (attach attempt {attempt}/{max_reconnects}) {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if ack_token and not ack_posted and f"[RELAY_SOCKET_ACK] token={ack_token}" in line:
                ack_posted = True
                write_relay_state({
                    "run_id": run_id_for_ack or RUN_ID,
                    "session_name": SESSION,
                    "hop": hop,
                    "relay_token": ack_token,
                    "state": "ACKED",
                    "updated_at": utc_now(),
                })
                push_launch_log_now()
            if "[IDLE_JOB_EVENT] " in line:
                try:
                    ev = json.loads(line.split("[IDLE_JOB_EVENT] ", 1)[1].strip())
                    send_job_event_email(
                        status=str(ev.get("state", "DONE")).upper(),
                        folder=str(ev.get("drive_folder", DRIVE_FOLDER)),
                        notebook=str(ev.get("notebook", NOTEBOOK_NAME)),
                        cells=str(ev.get("cells", CELLS_SPEC)),
                        run_id=str(ev.get("run_id", RUN_ID)),
                        reason=str(ev.get("reason", "")),
                    )
                    push_launch_log_now()
                except Exception as e:
                    print(f"[NOTIFY WARN] Could not parse IDLE_JOB_EVENT: {e}", flush=True)
            if "[JOB_RESULT] " in line:
                try:
                    job_result = json.loads(line.split("[JOB_RESULT] ", 1)[1].strip())
                except Exception:
                    pass
        rc = proc.wait()

        if job_result is not None or handoff_triggered["done"] or (time.time() - shift_start) >= handoff_sec:
            break
        if rc == 0:
            break

        if attempt < max_reconnects:
            drive_st = read_drive_run_status()
            if drive_st.get("run_id") == RUN_ID and str(drive_st.get("state", "")).upper() in ("DONE", "FAILED", "ABORTED", "SAVED_AND_KILLED"):
                job_result = {
                    "state": str(drive_st.get("state", "FAILED")).upper(),
                    "reason": str(drive_st.get("reason", "")),
                }
                print(f"[WATCH RECOVERED] Drive status already terminal ({job_result['state']}); skipping further reconnects.", flush=True)
                break
            print(
                f"[WATCH RECONNECT] WebSocket dropped (rc={rc}) before job_result.json; "
                f"re-attaching in 5s ({attempt}/{max_reconnects})...",
                flush=True,
            )
            push_launch_log_now()
            time.sleep(5)

    stop_evt.set()
    bg.join(timeout=3)
    persist_sessions_now()

    if job_result is not None:
        state = str(job_result.get("state", "FAILED")).upper()
        reason = str(job_result.get("reason", ""))
        if state == "HANDOFF":
            print(f"[HANDOFF] Session '{SESSION}' handed off cleanly to newer GHA run ({reason}); exiting without touching Drive status.", flush=True)
            try:
                with open(NOTIFIED_MARKER, "w", encoding="utf-8") as mf:
                    mf.write(f"{RUN_ID}:HANDOFF:{utc_now()}\n")
            except Exception:
                pass
            push_launch_log_now()
            return
        print(f"[FINAL] Worker completed: state={state} reason={reason}", flush=True)
        # CRITICAL FIX: Actually stop & release the Colab VM on SAVED_AND_KILLED / idle timeout!
        if state == "SAVED_AND_KILLED":
            print(f"[TEARDOWN] Releasing Colab VM for session '{SESSION}' ({reason})...", flush=True)
            stop_and_deregister_session(reason or "Saved and killed")
        push_launch_log_now()
        if state not in ("DONE", "SAVED_AND_KILLED", "ABORTED"):
            push_host_status("FAILED", reason or "Worker failed")
            sys.exit(1)
        return

    if handoff_triggered["done"]:
        tok = handoff_triggered["token"]
        print(f"[RELAY] Waiting up to 90s for HOP {hop + 1} WebSocket ACK ({tok})...", flush=True)
        for _ in range(18):
            st = read_relay_state()
            if st.get("relay_token") == tok and st.get("state") == "ACKED":
                print(f"[RELAY] HOP {hop + 1} WebSocket ACK confirmed! Exiting HOP {hop} cleanly.", flush=True)
                push_launch_log_now()
                return
            time.sleep(5)
        print("[RELAY WARN] Timed out waiting for HOP ACK; worker may still be running.", flush=True)
        push_launch_log_now()
        return

    if rc != 0:
        drive_st = read_drive_run_status()
        if drive_st.get("run_id") == RUN_ID:
            d_state = str(drive_st.get("state", "")).upper()
            d_reason = str(drive_st.get("reason", ""))
            if d_state == "SAVED_AND_KILLED":
                stop_and_deregister_session(d_reason or "Saved and killed")
                push_launch_log_now()
                return
            if d_state in ("DONE", "ABORTED"):
                print(
                    f"[FINAL RECOVERED] Watch socket dropped (rc={rc}), but Drive status confirms "
                    f"run_id={RUN_ID} completed {d_state}. Exiting cleanly.",
                    flush=True,
                )
                push_launch_log_now()
                return
            if d_state == "FAILED":
                print(f"[FINAL] Drive status confirms FAILED: {d_reason}", flush=True)
                push_launch_log_now()
                sys.exit(1)
        reason = f"Attached watch exited abnormally (rc={rc}) after {max_reconnects} reconnect attempts"
        print(f"[ATTACHED FAIL] {reason}", flush=True)
        push_host_status("FAILED", reason)
        push_launch_log_now()
        sys.exit(rc)


def parse_cells_spec(spec: str, total_code_cells: int) -> tuple[list[int], bool]:
    raw = (spec or "").strip()
    reset_kernel = False
    if raw.upper().startswith("RESET"):
        reset_kernel = True
        if ":" in raw:
            raw = raw.split(":", 1)[1].strip()
        else:
            return [], True

    if not raw or raw.lower() == "all":
        return list(range(1, total_code_cells + 1)), reset_kernel
    selected = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for idx in range(int(a), int(b) + 1):
                if 1 <= idx <= total_code_cells:
                    selected.add(idx)
        else:
            idx = int(part)
            if 1 <= idx <= total_code_cells:
                selected.add(idx)
    return sorted(selected), reset_kernel


def prepare_filtered_notebook(nb_in: str, nb_run: str, cells_spec: str) -> tuple[list[int], bool]:
    with open(nb_in, "r", encoding="utf-8") as f:
        nb = json.load(f)
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    selected, reset_kernel = parse_cells_spec(cells_spec, len(code_cells))
    selected_set = set(selected)

    new_cells = []
    code_idx = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            code_idx += 1
            if code_idx in selected_set:
                c = dict(cell)
                c["outputs"] = []
                c["execution_count"] = None
                c.setdefault("metadata", {})["orig_code_cell_index"] = code_idx
                new_cells.append(c)

    os.makedirs(os.path.dirname(nb_run), exist_ok=True)
    out_nb = dict(nb)
    out_nb["cells"] = new_cells
    with open(nb_run, "w", encoding="utf-8") as f:
        json.dump(out_nb, f, indent=1)
    print(f"[PREP] Selected {len(selected)}/{len(code_cells)} code cells ({cells_spec}, reset_kernel={reset_kernel}) -> {nb_run}", flush=True)
    return selected, reset_kernel


def build_vm_exec_script(selected_cells: list[int], is_fresh_vm: bool, reset_kernel: bool = False) -> str:
    stem = NOTEBOOK_NAME.removesuffix(".ipynb")
    sync_all = SYNC_SUBFOLDERS_RAW.upper() == "ALL"
    subfolders = [] if sync_all else [s.strip() for s in SYNC_SUBFOLDERS_RAW.split(",") if s.strip()]
    push_subs = [s for s in subfolders if s != "data"]
    nb_timeout = None if CELL_TIMEOUT == 0 else CELL_TIMEOUT
    variant, acc, endpoint = get_session_hardware_info()
    hw_label = "CPU" if GPU_TYPE == "NONE" else (acc or GPU_TYPE)

    cfg = {
        "run_id": RUN_ID,
        "session_name": SESSION,
        "session_slug": SESSION_SLUG,
        "gpu": "none" if GPU_TYPE == "NONE" else GPU_TYPE,
        "hardware": hw_label,
        "high_mem": HIGH_MEM,
        "endpoint": endpoint,
        "run_url": GITHUB_RUN_URL,
        "boot_ts": BOOT_TS,
        "drive_folder": DRIVE_FOLDER,
        "notebook_name": NOTEBOOK_NAME,
        "out_nb_rel": f"{stem}_output.ipynb",
        "out_nb_scoped_rel": f"{stem}_output_{SESSION_SLUG}.ipynb",
        "cells_spec": CELLS_SPEC,
        "selected_cells": selected_cells,
        "cell_timeout": nb_timeout,
        "sync_all": sync_all,
        "subfolders": subfolders,
        "push_subs": push_subs,
        "sync_interval_sec": SYNC_INTERVAL_SEC,
        "snapshot_interval_sec": SNAPSHOT_INTERVAL_SEC,
        "is_fresh_vm": is_fresh_vm,
        "reset_kernel": reset_kernel,
        "idle_timeout_sec": IDLE_TIMEOUT_MIN * 60,
        "idle_poll_sec": IDLE_POLL_SEC,
        "progress_notify_sec": PROGRESS_NOTIFY_SEC,
    }

    return f'''import base64
import datetime
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

CFG = {repr(cfg)}
PID_FILE = "/tmp/colab_job.pid"
WORKER_STATE_FILE = "/tmp/colab_worker_state.json"
RESULT_FILE = "/tmp/job_result.json"
RUN_NB = "/tmp/_run.ipynb"
OUT_NB = "/tmp/_output.ipynb"
LOG_FILE = "/tmp/vm_run.log"
OFFSET_FILE = "/tmp/vm_watch_offset.txt"
PLOTS_DIR = "/tmp/extracted_plots"
AUDIT_FILE = "/tmp/cell_audit.json"
STATUS_FILE = "/tmp/run_status.json"
REGISTRY_FILE = "/tmp/session_registry.json"

SESSION_NAME = CFG["session_name"]
SESSION_SLUG = CFG["session_slug"]
NEXT_CMD_SCOPED = f"_colab_runner/next_cmd_{{SESSION_SLUG}}.json"
NEXT_CMD_GLOBAL = "_colab_runner/next_cmd.json"

PROJECT_SLUG = re.sub(r"[^a-zA-Z0-9_.-]+", "_", CFG["drive_folder"]).strip("_") or "default"
KERNEL_CONN_FILE = f"/tmp/persistent_kernel_{{PROJECT_SLUG}}_{{SESSION_SLUG}}.json"
KERNEL_PID_FILE = f"/tmp/persistent_kernel_{{PROJECT_SLUG}}_{{SESSION_SLUG}}.pid"
KERNEL_LOG_FILE = f"/tmp/persistent_kernel_{{PROJECT_SLUG}}_{{SESSION_SLUG}}.log"

if "/tmp" not in sys.path:
    sys.path.insert(0, "/tmp")
from _gdrive_client import DriveClient

DRIVE = DriveClient("/tmp/_gdrive_oauth.json")
STOP_EVENT = threading.Event()
PUSH_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
CURRENT_REASON = "Initializing"


class PersistentCellError(RuntimeError):
    pass


class PersistentDeadKernelError(RuntimeError):
    pass


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def set_local_worker_state(phase):
    try:
        with open(WORKER_STATE_FILE, "w", encoding="utf-8") as wf:
            json.dump({{"pid": os.getpid(), "phase": phase, "run_id": CFG["run_id"], "updated_at": utc_now()}}, wf)
    except Exception:
        pass


def log(msg):
    line = f"[{{utc_now()}}] [{{SESSION_NAME}}] {{msg}}"
    with LOG_LOCK:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as lf:
                lf.write(line + "\\n")
        except Exception:
            pass


def _parse_next_cmd_type(cmd_obj):
    raw = str(cmd_obj.get("cmd") or cmd_obj.get("action") or "").strip().upper()
    if raw == "RUN_CELLS":
        return "RUN"
    return raw


def _cmd_targets_this_worker(cmd_obj, is_scoped):
    if is_scoped:
        return True
    target_sess = str(cmd_obj.get("session_name") or "").strip()
    target_run = str(cmd_obj.get("run_id") or "").strip()
    if target_sess:
        return target_sess == SESSION_NAME
    if target_run:
        return target_run == CFG["run_id"]
    return SESSION_NAME == "colab_t4"


def _download_next_cmd(tmp_path):
    for remote_path, is_scoped in ((NEXT_CMD_SCOPED, True), (NEXT_CMD_GLOBAL, False)):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if DRIVE.copyto_download(remote_path, tmp_path) and os.path.exists(tmp_path):
            try:
                obj = json.load(open(tmp_path, "r", encoding="utf-8"))
                if _cmd_targets_this_worker(obj, is_scoped):
                    return obj, remote_path
            except Exception:
                continue
    return None, ""


def _consume_next_cmd_on_drive(remote_path):
    if not remote_path:
        return
    try:
        n_tr = DRIVE.trash_all_by_name(remote_path)
        if n_tr:
            log(f"[NEXT_CMD] Consumed and trashed {{n_tr}} file(s) at {{remote_path}}.")
    except Exception as te:
        log(f"[NEXT_CMD TRASH WARN] {{te}}")


def _sync_project_from_drive(folder, dst_root):
    os.makedirs(dst_root, exist_ok=True)
    if CFG["sync_all"]:
        n_dl = DRIVE.copy_download_dir(
            folder,
            dst_root,
            excludes=["*_output*.ipynb", "logs/**"],
            update=True,
            workers=4,
        )
        log(f"[DRIVE SYNC] Downloaded {{n_dl}} updated file(s) from {{folder}}.")
    else:
        n_top = DRIVE.copy_download_dir(
            folder,
            dst_root,
            max_depth=1,
            includes=["*.py", "requirements.txt"],
            update=True,
            workers=4,
        )
        n_sub = 0
        for sub in CFG["subfolders"]:
            dst = os.path.join(dst_root, sub)
            os.makedirs(dst, exist_ok=True)
            n_sub += DRIVE.copy_download_dir(
                f"{{folder}}/{{sub}}",
                dst,
                update=True,
                workers=4,
            )
        log(f"[DRIVE SYNC] Downloaded {{n_top}} root + {{n_sub}} subfolder file(s).")


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _read_kernel_pid():
    if not os.path.exists(KERNEL_PID_FILE):
        return None
    try:
        return int(open(KERNEL_PID_FILE, "r", encoding="utf-8").read().strip())
    except Exception:
        return None


def kill_persistent_kernel():
    pid = _read_kernel_pid()
    if pid and _pid_alive(pid):
        log(f"[KERNEL RESET] Stopping persistent kernel pid={{pid}}...")
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
        for _ in range(10):
            if not _pid_alive(pid):
                break
            time.sleep(0.5)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
    for p in (KERNEL_PID_FILE, KERNEL_CONN_FILE):
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _run_silent_code(kc, code, timeout_sec=30):
    msg_id = kc.execute(code, store_history=False, allow_stdin=False)
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            msg = kc.get_iopub_msg(timeout=1.0)
        except queue.Empty:
            continue
        if msg.get("parent_header", {{}}).get("msg_id") != msg_id:
            continue
        if msg.get("msg_type") == "status" and msg.get("content", {{}}).get("execution_state") == "idle":
            break
    try:
        while True:
            reply = kc.get_shell_msg(timeout=5.0)
            if reply.get("parent_header", {{}}).get("msg_id") == msg_id:
                break
    except Exception:
        pass


def _hot_reload_project_modules(kc, root):
    code = (
        "import importlib, os, sys\\n"
        "importlib.invalidate_caches()\\n"
        f"_root = os.path.abspath({{root!r}})\\n"
        "_mtimes = globals().setdefault('_COLAB_MOD_MTIMES', {{}})\\n"
        "for _name, _mod in list(sys.modules.items()):\\n"
        "    _f = getattr(_mod, '__file__', None)\\n"
        "    if not _f or not os.path.exists(_f): continue\\n"
        "    if not os.path.abspath(_f).startswith(_root): continue\\n"
        "    _mt = os.path.getmtime(_f)\\n"
        "    _prev = _mtimes.get(_name)\\n"
        "    if _prev is None:\\n"
        "        _mtimes[_name] = _mt\\n"
        "    elif _mt > _prev:\\n"
        "        try:\\n"
        "            importlib.reload(_mod)\\n"
        "            _mtimes[_name] = _mt\\n"
        "        except Exception:\\n"
        "            pass\\n"
    )
    _run_silent_code(kc, code, timeout_sec=20)


def ensure_persistent_kernel(BlockingKernelClient, root, reset=False):
    if reset:
        kill_persistent_kernel()

    pid = _read_kernel_pid()
    if pid and _pid_alive(pid) and os.path.exists(KERNEL_CONN_FILE):
        kc = BlockingKernelClient()
        try:
            kc.load_connection_file(KERNEL_CONN_FILE)
            kc.start_channels()
            kc.wait_for_ready(timeout=20)
            _run_silent_code(kc, f"import os, sys; os.chdir({{root!r}}); ({{root!r}} in sys.path or sys.path.insert(0, {{root!r}}))", timeout_sec=15)
            _hot_reload_project_modules(kc, root)
            log(f"[KERNEL REUSED] Connected to persistent kernel pid={{pid}} (RAM/VRAM preserved + modified .py reloaded)")
            return kc, pid
        except Exception as e:
            log(f"[KERNEL REUSE WARN] Existing kernel pid={{pid}} unresponsive ({{e}}); restarting...")
            try:
                kc.stop_channels()
            except Exception:
                pass
            kill_persistent_kernel()

    kill_persistent_kernel()
    env = os.environ.copy()
    env["PYTHONPATH"] = root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TQDM_DISABLE"] = "1"
    with open(KERNEL_LOG_FILE, "a", encoding="utf-8") as klf:
        klf.write(f"\\n[{{utc_now()}}] Booting persistent ipykernel for {{CFG['drive_folder']}} ({{SESSION_NAME}})\\n")
        p = subprocess.Popen(
            [sys.executable, "-m", "ipykernel_launcher", "-f", KERNEL_CONN_FILE],
            cwd=root,
            env=env,
            stdout=klf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with open(KERNEL_PID_FILE, "w", encoding="utf-8") as pf:
        pf.write(str(p.pid))

    conn_ready = False
    for _ in range(60):
        if not _pid_alive(p.pid):
            raise PersistentDeadKernelError("Persistent ipykernel exited during startup; check " + KERNEL_LOG_FILE)
        if os.path.exists(KERNEL_CONN_FILE) and os.path.getsize(KERNEL_CONN_FILE) > 20:
            try:
                with open(KERNEL_CONN_FILE, "r", encoding="utf-8") as cf:
                    json.load(cf)
                conn_ready = True
                break
            except Exception:
                pass
        time.sleep(0.5)
    if not conn_ready:
        raise PersistentDeadKernelError("Timed out waiting for persistent kernel connection file")

    kc = BlockingKernelClient()
    kc.load_connection_file(KERNEL_CONN_FILE)
    kc.start_channels()
    kc.wait_for_ready(timeout=60)
    _run_silent_code(kc, f"import os; os.chdir({{root!r}})", timeout_sec=20)
    log(f"[KERNEL BOOT] Started persistent kernel pid={{p.pid}} (Python 3.13-safe hot-reload ready)")
    return kc, p.pid


def execute_cell_on_kernel(kc, kernel_pid, nbformat_mod, cell, timeout_sec):
    if cell.cell_type != "code":
        return
    cell["outputs"] = []
    cell["execution_count"] = None
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(src)
    if not src.strip():
        return

    msg_id = kc.execute(src, store_history=True, allow_stdin=False)
    t0 = time.time()
    last_alive_check = t0
    cell_error = None

    while True:
        now = time.time()
        if timeout_sec is not None and (now - t0) > timeout_sec:
            raise TimeoutError(f"Cell execution exceeded timeout ({{timeout_sec}}s)")
        if (now - last_alive_check) >= 5.0:
            last_alive_check = now
            if not _pid_alive(kernel_pid):
                raise PersistentDeadKernelError(f"Persistent kernel pid={{kernel_pid}} died mid-cell (likely RAM/CUDA OOM)")

        try:
            msg = kc.get_iopub_msg(timeout=1.0)
        except queue.Empty:
            continue

        if msg.get("parent_header", {{}}).get("msg_id") != msg_id:
            continue

        mtype = msg.get("msg_type", "")
        content = msg.get("content", {{}})

        if mtype == "execute_input":
            cell["execution_count"] = content.get("execution_count")
        elif mtype == "stream":
            cell["outputs"].append(
                nbformat_mod.v4.new_output(
                    "stream",
                    name=content.get("name", "stdout"),
                    text=content.get("text", ""),
                )
            )
        elif mtype == "display_data":
            cell["outputs"].append(
                nbformat_mod.v4.new_output(
                    "display_data",
                    data=content.get("data", {{}}),
                    metadata=content.get("metadata", {{}}),
                )
            )
        elif mtype == "execute_result":
            cell["outputs"].append(
                nbformat_mod.v4.new_output(
                    "execute_result",
                    execution_count=content.get("execution_count"),
                    data=content.get("data", {{}}),
                    metadata=content.get("metadata", {{}}),
                )
            )
        elif mtype == "error":
            ename = content.get("ename", "Error")
            evalue = content.get("evalue", "")
            tb = content.get("traceback", [])
            cell["outputs"].append(
                nbformat_mod.v4.new_output(
                    "error",
                    ename=ename,
                    evalue=evalue,
                    traceback=tb,
                )
            )
            cell_error = (ename, evalue)
        elif mtype == "status" and content.get("execution_state") == "idle":
            break

    try:
        shell_deadline = time.time() + 30.0
        while time.time() < shell_deadline:
            reply = kc.get_shell_msg(timeout=2.0)
            if reply.get("parent_header", {{}}).get("msg_id") != msg_id:
                continue
            rcontent = reply.get("content", {{}})
            if cell["execution_count"] is None and rcontent.get("execution_count") is not None:
                cell["execution_count"] = rcontent.get("execution_count")
            if rcontent.get("status") == "error" and cell_error is None:
                cell_error = (rcontent.get("ename", "Error"), rcontent.get("evalue", ""))
            break
    except Exception:
        pass

    if cell_error is not None:
        raise PersistentCellError(f"{{cell_error[0]}}: {{cell_error[1]}}")


UPDATE_TRACKER = {{
    "update_seq": 0,
    "update_event": "BOOT",
    "current_cell": "",
    "completed_cells": [],
    "updated_files": [],
    "last_output_tail": "",
    "last_update_at": "",
}}


def _extract_latest_output_tail(nb, target_cell_idx=None, max_chars=2500):
    try:
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        chosen = None
        if target_cell_idx is not None:
            for idx, c in enumerate(code_cells, 1):
                orig = c.get("metadata", {{}}).get("orig_code_cell_index", idx)
                if orig == target_cell_idx:
                    chosen = c
                    break
        if chosen is None:
            for c in reversed(code_cells):
                if c.get("outputs"):
                    chosen = c
                    break
        if chosen is None:
            return ""
        chunks = []
        for o in list(chosen.get("outputs", [])):
            otype = o.get("output_type")
            if otype == "stream":
                txt = o.get("text", "")
                chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
            elif otype in ("display_data", "execute_result"):
                txt = o.get("data", {{}}).get("text/plain", "")
                if txt:
                    chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
            elif otype == "error":
                chunks.append(f"{{o.get('ename', 'Error')}}: {{o.get('evalue', '')}}")
        raw = "\\n".join(chunks).strip()
        if not raw:
            return ""
        tail = raw[-max_chars:]
        tail = "\\n".join(line.rstrip() for line in tail.splitlines() if line.strip())
        return tail[-max_chars:]
    except Exception:
        return ""


def _record_progress_update(update_event, updated_files=None, output_tail=None):
    UPDATE_TRACKER["update_seq"] = int(UPDATE_TRACKER.get("update_seq", 0)) + 1
    UPDATE_TRACKER["update_event"] = update_event
    UPDATE_TRACKER["last_update_at"] = utc_now()
    if updated_files is not None:
        cleaned = []
        for fp in updated_files:
            if fp.endswith("/logs/run_status.json") or fp.endswith("/logs/vm_run.log") or fp.endswith("/logs/cell_audit.json"):
                continue
            if fp not in cleaned:
                cleaned.append(fp)
        UPDATE_TRACKER["updated_files"] = cleaned[:30]
    if output_tail is not None:
        UPDATE_TRACKER["last_output_tail"] = str(output_tail)[:2500]


def push_vm_session_registry(reg_state, reason="", idle_since=""):
    reg = {{
        "session_name": SESSION_NAME,
        "session_slug": SESSION_SLUG,
        "gpu": CFG["gpu"],
        "hardware": CFG["hardware"],
        "high_mem": CFG["high_mem"],
        "state": reg_state,
        "drive_folder": CFG["drive_folder"],
        "notebook_name": CFG["notebook_name"],
        "cells": CFG["cells_spec"],
        "current_cell": UPDATE_TRACKER.get("current_cell", ""),
        "completed_cells": list(UPDATE_TRACKER.get("completed_cells", [])),
        "update_seq": int(UPDATE_TRACKER.get("update_seq", 0)),
        "update_event": UPDATE_TRACKER.get("update_event", ""),
        "updated_files": list(UPDATE_TRACKER.get("updated_files", [])),
        "last_output_tail": UPDATE_TRACKER.get("last_output_tail", ""),
        "last_update_at": UPDATE_TRACKER.get("last_update_at", ""),
        "run_id": CFG["run_id"],
        "kernel_pid": _read_kernel_pid(),
        "reason": (reason or CURRENT_REASON)[:500],
        "run_url": CFG.get("run_url", ""),
        "endpoint": CFG.get("endpoint", ""),
        "idle_since": idle_since,
        "last_seen": utc_now(),
    }}
    with open(REGISTRY_FILE, "w", encoding="utf-8") as rf:
        json.dump(reg, rf, indent=2)
    try:
        DRIVE.copyto_upload(REGISTRY_FILE, f"_colab_runner/session_registry/{{SESSION_SLUG}}.json")
    except Exception as e:
        log(f"[REGISTRY WARN] {{e}}")


def write_and_push_status(state, reason="", reg_state=None, idle_since=""):
    global CURRENT_REASON
    if reason:
        CURRENT_REASON = reason
    payload = {{
        "run_id": CFG["run_id"],
        "session_name": SESSION_NAME,
        "gpu": CFG["gpu"],
        "drive_folder": CFG["drive_folder"],
        "notebook": CFG["notebook_name"],
        "state": state,
        "reason": reason or CURRENT_REASON,
        "current_cell": UPDATE_TRACKER.get("current_cell", ""),
        "completed_cells": list(UPDATE_TRACKER.get("completed_cells", [])),
        "update_seq": int(UPDATE_TRACKER.get("update_seq", 0)),
        "update_event": UPDATE_TRACKER.get("update_event", ""),
        "updated_files": list(UPDATE_TRACKER.get("updated_files", [])),
        "last_output_tail": UPDATE_TRACKER.get("last_output_tail", ""),
        "last_update_at": UPDATE_TRACKER.get("last_update_at", ""),
        "run_url": CFG.get("run_url", ""),
        "last_seen": utc_now(),
    }}
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    try:
        DRIVE.copyto_upload(STATUS_FILE, f"{{CFG['drive_folder']}}/logs/run_status_{{SESSION_SLUG}}.json")
        DRIVE.copyto_upload(STATUS_FILE, f"{{CFG['drive_folder']}}/logs/run_status.json")
    except Exception as e:
        log(f"[DRIVE STATUS WARN] {{e}}")
    push_vm_session_registry(reg_state or state, reason=reason or CURRENT_REASON, idle_since=idle_since)
    if os.path.exists(LOG_FILE):
        try:
            DRIVE.copyto_upload(LOG_FILE, f"{{CFG['drive_folder']}}/logs/vm_run_{{SESSION_SLUG}}.log")
            DRIVE.copyto_upload(LOG_FILE, f"{{CFG['drive_folder']}}/logs/vm_run.log")
            DRIVE.copyto_upload(LOG_FILE, f"{{CFG['drive_folder']}}/logs/history/vm_run_{{CFG['boot_ts']}}_{{SESSION_SLUG}}_{{CFG['run_id']}}.log")
        except Exception as e:
            log(f"[DRIVE LOG WARN] {{e}}")


def push_heavy_outputs(root):
    if not os.path.exists(root):
        return
    try:
        if CFG["sync_all"]:
            DRIVE.copy_upload_dir(
                root,
                CFG["drive_folder"],
                excludes=["data/**", "logs/**", "*_output*.ipynb", "*.tmp", "*.part"],
                update=True,
                workers=4,
            )
        else:
            for sub in CFG["push_subs"]:
                src = os.path.join(root, sub)
                if os.path.exists(src):
                    DRIVE.copy_upload_dir(
                        src,
                        f"{{CFG['drive_folder']}}/{{sub}}",
                        excludes=["*.tmp", "*.part"],
                        update=True,
                        workers=4,
                    )
    except Exception as e:
        log(f"[DRIVE PUSH WARN] {{e}}")


def audit_and_extract_plots(nb):
    shutil.rmtree(PLOTS_DIR, ignore_errors=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    report = {{
        "run_id": CFG["run_id"],
        "session_name": SESSION_NAME,
        "gpu": CFG["gpu"],
        "drive_folder": CFG["drive_folder"],
        "notebook": CFG["notebook_name"],
        "cells_spec": CFG["cells_spec"],
        "selected_cells": CFG["selected_cells"],
        "total_selected_cells": len(CFG["selected_cells"]),
        "passed_cells": 0,
        "failed_cells": [],
        "unexecuted_cells": [],
        "extracted_plots": [],
        "cells": [],
    }}
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    for idx, cell in enumerate(code_cells, 1):
        orig_idx = cell.get("metadata", {{}}).get("orig_code_cell_index", idx)
        ec = cell.get("execution_count")
        outputs = list(cell.get("outputs", []))
        errs = [o for o in outputs if o.get("output_type") == "error"]
        stdout_chunks = []
        cell_plots = []
        plot_num = 0
        for o in outputs:
            otype = o.get("output_type")
            if otype == "stream":
                txt = o.get("text", "")
                stdout_chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
            elif otype in ("display_data", "execute_result"):
                data = o.get("data", {{}})
                if "image/png" in data:
                    plot_num += 1
                    b64 = data["image/png"]
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    fname = f"cell_{{orig_idx:02d}}_plot_{{plot_num:02d}}.png"
                    with open(os.path.join(PLOTS_DIR, fname), "wb") as pf:
                        pf.write(base64.b64decode(b64))
                    cell_plots.append(fname)
                    report["extracted_plots"].append(fname)
                elif "text/plain" in data:
                    txt = data["text/plain"]
                    stdout_chunks.append(("".join(txt) if isinstance(txt, list) else str(txt)) + "\\n")
        entry = {{
            "code_cell_index": orig_idx,
            "execution_count": ec,
            "status": "ok",
            "plots": cell_plots,
            "stdout_tail": "".join(stdout_chunks)[-2000:],
        }}
        if errs:
            err = errs[0]
            entry["status"] = "error"
            entry["ename"] = err.get("ename", "Error")
            entry["evalue"] = err.get("evalue", "")
            entry["traceback"] = err.get("traceback", [])[-25:]
            report["failed_cells"].append(entry)
        elif ec is None:
            entry["status"] = "not_executed"
            report["unexecuted_cells"].append(orig_idx)
        else:
            report["passed_cells"] += 1
        report["cells"].append(entry)
    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def push_live_snapshot(nbformat_mod, nb, root, state="RUNNING", reason="", push_outputs=False, update_event="SNAPSHOT", target_cell_idx=None):
    with PUSH_LOCK:
        DRIVE.reset_upload_tracker()
        try:
            nbformat_mod.write(nb, OUT_NB)
            audit_and_extract_plots(nb)
        except Exception as e:
            log(f"[SNAPSHOT WARN] {{e}}")
        if push_outputs:
            push_heavy_outputs(root)
        try:
            if os.path.exists(OUT_NB):
                DRIVE.copyto_upload(OUT_NB, f"{{CFG['drive_folder']}}/{{CFG['out_nb_scoped_rel']}}")
                DRIVE.copyto_upload(OUT_NB, f"{{CFG['drive_folder']}}/{{CFG['out_nb_rel']}}")
            if os.path.exists(AUDIT_FILE):
                DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/cell_audit_{{SESSION_SLUG}}.json")
                DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/cell_audit.json")
                DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/history/cell_audit_{{CFG['boot_ts']}}_{{SESSION_SLUG}}_{{CFG['run_id']}}.json")
            if os.path.exists(PLOTS_DIR) and os.listdir(PLOTS_DIR):
                # Non-destructive copy to shared logs/plots + clean sync to per-session logs/plots_<session>
                DRIVE.sync_upload_dir(PLOTS_DIR, f"{{CFG['drive_folder']}}/logs/plots_{{SESSION_SLUG}}")
                DRIVE.copy_upload_dir(PLOTS_DIR, f"{{CFG['drive_folder']}}/logs/plots", update=True, workers=4)
        except Exception as e:
            log(f"[DRIVE SNAP WARN] {{e}}")
        uploaded = DRIVE.get_uploaded_files(limit=30)
        tail = _extract_latest_output_tail(nb, target_cell_idx=target_cell_idx, max_chars=2500)
        _record_progress_update(update_event, updated_files=uploaded, output_tail=tail)
        write_and_push_status(state, reason)


CMD_STATE = {{"last_cmd_id": "", "abort_cmd_id": "", "abort_reason": "", "kernel_pid": None}}
ABORT_EVENT = threading.Event()
PROGRESS_LOCK = threading.Lock()
LAST_PROGRESS_NOTIFY = 0.0


def _emit_job_event(state, reason="", folder=None, notebook=None, cells=None, run_id=None):
    ev = {{
        "state": state,
        "session_name": SESSION_NAME,
        "drive_folder": folder or CFG["drive_folder"],
        "notebook": notebook or CFG["notebook_name"],
        "cells": cells or CFG["cells_spec"],
        "run_id": run_id or CFG["run_id"],
        "reason": reason,
    }}
    log(f"[IDLE_JOB_EVENT] {{json.dumps(ev)}}")


def _check_abort_cmd(interrupt_if_running=True):
    if ABORT_EVENT.is_set():
        return True
    try:
        cmd_obj, remote_path = _download_next_cmd("/tmp/_abort_poll_cmd.json")
        if cmd_obj is not None:
            cmd_id = str(cmd_obj.get("cmd_id", "")).strip()
            cmd_type = _parse_next_cmd_type(cmd_obj)
            if cmd_id and cmd_id != CMD_STATE["last_cmd_id"] and cmd_type in ("ABORT_BATCH", "ABORT", "CANCEL_BATCH"):
                CMD_STATE["last_cmd_id"] = cmd_id
                CMD_STATE["abort_cmd_id"] = cmd_id
                CMD_STATE["abort_reason"] = str(cmd_obj.get("reason", "")).strip() or f"Aborted by next_cmd ({{cmd_id}})"
                ABORT_EVENT.set()
                log(f"[ABORT_BATCH] Received {{cmd_type}} (cmd_id={{cmd_id}}): {{CMD_STATE['abort_reason']}}")
                _consume_next_cmd_on_drive(remote_path)
                push_vm_session_registry("ABORTING", CMD_STATE["abort_reason"])
                kpid = CMD_STATE.get("kernel_pid")
                if interrupt_if_running and kpid and _pid_alive(kpid):
                    try:
                        log(f"[ABORT_BATCH] Sending SIGINT to persistent kernel pid={{kpid}} (preserving RAM/VRAM)...")
                        os.kill(int(kpid), signal.SIGINT)
                    except Exception as ie:
                        log(f"[ABORT_BATCH WARN] SIGINT failed: {{ie}}")
                return True
    except Exception as e:
        log(f"[ABORT_POLL WARN] {{e}}")
    return False


def background_loop(root, nbformat_mod, nb):
    global LAST_PROGRESS_NOTIFY
    last_lease = time.time()
    last_heavy = time.time()
    with PROGRESS_LOCK:
        LAST_PROGRESS_NOTIFY = time.time()
    snap_sec = max(30, int(CFG.get("snapshot_interval_sec", 60)))
    notify_sec = max(0, int(CFG.get("progress_notify_sec", 600)))
    while not STOP_EVENT.wait(20):
        if _check_abort_cmd(interrupt_if_running=True):
            continue
        now = time.time()
        with PROGRESS_LOCK:
            last_pn = LAST_PROGRESS_NOTIFY
        need_notify = notify_sec > 0 and (now - last_pn) >= notify_sec
        if (now - last_lease >= snap_sec) or need_notify:
            push_heavy = need_notify or (CFG["sync_interval_sec"] > 0 and (now - last_heavy) >= CFG["sync_interval_sec"])
            log(f"[PERIODIC SYNC {{snap_sec}}s] Pushing live snapshot (heavy={{push_heavy}}, notify={{need_notify}})...")
            cur_c = UPDATE_TRACKER.get("current_cell")
            push_live_snapshot(
                nbformat_mod,
                nb,
                root,
                state="RUNNING",
                reason=CURRENT_REASON,
                push_outputs=push_heavy,
                update_event=f"SNAPSHOT_{{snap_sec}}S",
                target_cell_idx=(cur_c if isinstance(cur_c, int) else None),
            )
            last_lease = now
            if push_heavy:
                last_heavy = now
            if need_notify:
                with PROGRESS_LOCK:
                    LAST_PROGRESS_NOTIFY = now
                _emit_job_event("RUNNING", f"{{notify_sec // 60}}m Drive sync — {{CURRENT_REASON}}")


def main():
    for p in (RESULT_FILE, OFFSET_FILE):
        if os.path.exists(p):
            os.remove(p)
    with open(LOG_FILE, "w", encoding="utf-8") as lf:
        lf.write(f"[{{utc_now()}}] [{{SESSION_NAME}}] [BOOT] Persistent-kernel VM worker v4.2.2 (hw={{CFG['hardware']}}, parallel-safe, live registry, 4-status email) started (run_id={{CFG['run_id']}})\\n")
    with open(PID_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    set_local_worker_state("BUSY_EXECUTING")

    os.environ["TQDM_DISABLE"] = "1"
    root = "/content/drive/MyDrive/" + CFG["drive_folder"]
    os.makedirs(root, exist_ok=True)
    os.environ["PYTHONPATH"] = root + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    write_and_push_status("RUNNING", "Syncing Drive files via Drive API v3")
    log(f"[START] run_id={{CFG['run_id']}} session={{SESSION_NAME}} hw={{CFG['hardware']}} folder={{CFG['drive_folder']}} nb={{CFG['notebook_name']}} cells={{CFG['cells_spec']}} reset_kernel={{CFG['reset_kernel']}}")

    try:
        _sync_project_from_drive(CFG["drive_folder"], root)
    except Exception as e:
        log(f"[DRIVE SYNC WARN] {{e}}")

    try:
        import nbformat
        from jupyter_client import BlockingKernelClient
    except ImportError:
        log("[PIP] Installing nbformat and jupyter_client...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbformat", "jupyter_client", "ipykernel"], check=True)
        import nbformat
        from jupyter_client import BlockingKernelClient

    req_path = os.path.join(root, "requirements.txt")
    req_marker = f"/tmp/.req_installed_{{PROJECT_SLUG}}"
    if os.path.exists(req_path) and not os.path.exists(req_marker):
        log(f"[PIP] Installing {{req_path}}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req_path], check=False)
        open(req_marker, "w").close()

    def _parse_cells_spec_vm(spec, total_code_cells):
        raw = (spec or "").strip()
        rst = False
        if raw.upper().startswith("RESET"):
            rst = True
            if ":" in raw:
                raw = raw.split(":", 1)[1].strip()
            else:
                return [], True
        if not raw or raw.lower() == "all":
            return list(range(1, total_code_cells + 1)), rst
        sel = set()
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                for idx in range(int(a), int(b) + 1):
                    if 1 <= idx <= total_code_cells:
                        sel.add(idx)
            else:
                idx = int(part)
                if 1 <= idx <= total_code_cells:
                    sel.add(idx)
        return sorted(sel), rst

    def _filter_nb_vm(nb_in_path, nb_out_path, spec):
        with open(nb_in_path, "r", encoding="utf-8") as f_in:
            nb_raw = json.load(f_in)
        code_cells = [c for c in nb_raw.get("cells", []) if c.get("cell_type") == "code"]
        sel, rst = _parse_cells_spec_vm(spec, len(code_cells))
        sel_set = set(sel)
        new_cells = []
        c_idx = 0
        for cell in nb_raw.get("cells", []):
            if cell.get("cell_type") == "code":
                c_idx += 1
                if c_idx in sel_set:
                    c = dict(cell)
                    c["outputs"] = []
                    c["execution_count"] = None
                    c.setdefault("metadata", {{}})["orig_code_cell_index"] = c_idx
                    new_cells.append(c)
        out_raw = dict(nb_raw)
        out_raw["cells"] = new_cells
        with open(nb_out_path, "w", encoding="utf-8") as f_out:
            json.dump(out_raw, f_out, indent=1)
        return sel, rst

    def _run_one_job(cur_nb_path, cur_run_id, cur_cells_spec, cur_reset, cur_folder, cur_nb_name):
        global STOP_EVENT, LAST_PROGRESS_NOTIFY
        set_local_worker_state("BUSY_EXECUTING")
        ABORT_EVENT.clear()
        UPDATE_TRACKER["update_seq"] = 0
        UPDATE_TRACKER["update_event"] = "BOOT"
        UPDATE_TRACKER["current_cell"] = ""
        UPDATE_TRACKER["completed_cells"] = []
        UPDATE_TRACKER["updated_files"] = []
        UPDATE_TRACKER["last_output_tail"] = ""
        UPDATE_TRACKER["last_update_at"] = utc_now()
        CMD_STATE["abort_cmd_id"] = ""
        CMD_STATE["abort_reason"] = ""
        CMD_STATE["kernel_pid"] = None
        CFG["run_id"] = cur_run_id
        CFG["cells_spec"] = cur_cells_spec
        CFG["reset_kernel"] = cur_reset
        CFG["drive_folder"] = cur_folder
        CFG["notebook_name"] = cur_nb_name
        stem = cur_nb_name.removesuffix(".ipynb")
        CFG["out_nb_rel"] = f"{{stem}}_output.ipynb"
        CFG["out_nb_scoped_rel"] = f"{{stem}}_output_{{SESSION_SLUG}}.ipynb"
        nb = nbformat.read(cur_nb_path, as_version=4)
        STOP_EVENT = threading.Event()
        bg = threading.Thread(target=background_loop, args=(root, nbformat, nb), daemon=True)
        bg.start()

        final_state = "DONE"
        final_reason = ""
        total_cells = len(nb.cells)
        kc = None
        synced_after_last_cell = False
        try:
            if total_cells == 0 and cur_reset:
                kill_persistent_kernel()
                final_reason = "Persistent kernel reset cleanly."
                log("[KERNEL RESET] Done (no cells requested).")
            else:
                kc, kernel_pid = ensure_persistent_kernel(BlockingKernelClient, root, reset=cur_reset)
                CMD_STATE["kernel_pid"] = kernel_pid
                for cell_pos, cell in enumerate(nb.cells):
                    if _check_abort_cmd(interrupt_if_running=False):
                        final_state = "ABORTED"
                        final_reason = CMD_STATE["abort_reason"] or f"Aborted before cell {{cell_pos + 1}}/{{total_cells}}"
                        log(f"[ABORT_BATCH] Stopping batch cleanly before cell {{cell_pos + 1}}/{{total_cells}} (kernel pid={{kernel_pid}} preserved).")
                        break
                    synced_after_last_cell = False
                    orig_idx = cell.get("metadata", {{}}).get("orig_code_cell_index", cell_pos + 1)
                    UPDATE_TRACKER["current_cell"] = orig_idx
                    step_msg = f"Running cell {{orig_idx}} ({{cell_pos + 1}}/{{total_cells}}) [kernel pid={{kernel_pid}}]"
                    log(f"[CELL START] {{step_msg}}")
                    with PUSH_LOCK:
                        write_and_push_status("RUNNING", step_msg)
                    execute_cell_on_kernel(kc, kernel_pid, nbformat, cell, CFG["cell_timeout"])
                    if cell.cell_type == "code":
                        if orig_idx not in UPDATE_TRACKER["completed_cells"]:
                            UPDATE_TRACKER["completed_cells"].append(orig_idx)
                        done_msg = f"Completed cell {{orig_idx}} ({{cell_pos + 1}}/{{total_cells}})"
                        is_last = (cell_pos + 1) == total_cells
                        if is_last:
                            log(f"[CELL DONE] {{done_msg}} — proceeding directly to final push...")
                        else:
                            log(f"[CELL DONE] {{done_msg}} — syncing outputs & *_output.ipynb to Drive...")
                            push_live_snapshot(
                                nbformat,
                                nb,
                                root,
                                state="RUNNING",
                                reason=done_msg,
                                push_outputs=True,
                                update_event="CELL_FINISHED",
                                target_cell_idx=orig_idx,
                            )
                            synced_after_last_cell = True
                            with PROGRESS_LOCK:
                                LAST_PROGRESS_NOTIFY = time.time()
                            _emit_job_event("RUNNING", f"{{done_msg}} — outputs synced to Drive (inspect/continue/abort)")
        except PersistentDeadKernelError as e:
            final_state = "FAILED"
            final_reason = f"Persistent kernel died (likely RAM/CUDA OOM): {{e}}"
            log(f"[OOM/DEAD KERNEL] {{final_reason}}")
            kill_persistent_kernel()
        except PersistentCellError as e:
            if ABORT_EVENT.is_set():
                final_state = "ABORTED"
                final_reason = CMD_STATE["abort_reason"] or "Aborted mid-cell via ABORT_BATCH"
                log(f"[ABORT_BATCH] Interrupted active cell cleanly (kernel pid={{kernel_pid}} preserved): {{final_reason}}")
            else:
                final_state = "FAILED"
                final_reason = str(e)[:500]
                log(f"[CELL ERROR] {{final_reason}}")
        except Exception as e:
            final_state = "FAILED"
            final_reason = f"{{type(e).__name__}}: {{e}}"
            log(f"[UNEXPECTED ERROR] {{final_reason}}\\n{{traceback.format_exc()}}")
        finally:
            CMD_STATE["kernel_pid"] = None
            if kc is not None:
                try:
                    kc.stop_channels()
                except Exception:
                    pass
            STOP_EVENT.set()
            bg.join(timeout=5)
            try:
                with PUSH_LOCK:
                    nbformat.write(nb, OUT_NB)
                    report = audit_and_extract_plots(nb)
                if final_state != "ABORTED" and (report["failed_cells"] or report["unexecuted_cells"]):
                    final_state = "FAILED"
                    if not final_reason:
                        final_reason = f"failed={{len(report['failed_cells'])}} unexecuted={{len(report['unexecuted_cells'])}}"
            except Exception as e:
                final_state = "FAILED"
                final_reason = final_reason or f"Audit failed: {{e}}"

            log("[FINAL PUSH] Pushing heavy outputs, *_output.ipynb, audit, and plots...")
            with PUSH_LOCK:
                DRIVE.reset_upload_tracker()
                if not synced_after_last_cell:
                    push_heavy_outputs(root)
                try:
                    if os.path.exists(OUT_NB):
                        DRIVE.copyto_upload(OUT_NB, f"{{CFG['drive_folder']}}/{{CFG['out_nb_scoped_rel']}}")
                        DRIVE.copyto_upload(OUT_NB, f"{{CFG['drive_folder']}}/{{CFG['out_nb_rel']}}")
                    if os.path.exists(AUDIT_FILE):
                        DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/cell_audit_{{SESSION_SLUG}}.json")
                        DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/cell_audit.json")
                        DRIVE.copyto_upload(AUDIT_FILE, f"{{CFG['drive_folder']}}/logs/history/cell_audit_{{CFG['boot_ts']}}_{{SESSION_SLUG}}_{{CFG['run_id']}}.json")
                        DRIVE.copyto_upload(AUDIT_FILE, f"_colab_runner/latest_audit_{{SESSION_SLUG}}.json")
                        DRIVE.copyto_upload(AUDIT_FILE, "_colab_runner/latest_audit.json")
                    if os.path.exists(PLOTS_DIR) and os.listdir(PLOTS_DIR):
                        DRIVE.sync_upload_dir(PLOTS_DIR, f"{{CFG['drive_folder']}}/logs/plots_{{SESSION_SLUG}}")
                        DRIVE.copy_upload_dir(PLOTS_DIR, f"{{CFG['drive_folder']}}/logs/plots", update=True, workers=4)
                except Exception as e:
                    log(f"[DRIVE FINAL PUSH WARN] {{e}}")
                final_uploaded = DRIVE.get_uploaded_files(limit=30)
                final_tail = _extract_latest_output_tail(nb, max_chars=2500)
                _record_progress_update(final_state, updated_files=final_uploaded, output_tail=final_tail)
                log(f"[FINISHED] state={{final_state}} reason={{final_reason}} (kernel stays warm)")
                write_and_push_status(final_state, final_reason, reg_state="IDLE_WARM", idle_since=utc_now())
        return final_state, final_reason

    idle_timeout_sec = max(0, int(CFG.get("idle_timeout_sec", 1200)))
    idle_poll_sec = max(3, int(CFG.get("idle_poll_sec", 5)))
    next_cmd_local = "/tmp/next_cmd.json"
    try:
        init_cmd, _ = _download_next_cmd(next_cmd_local)
        if init_cmd is not None:
            CMD_STATE["last_cmd_id"] = str(init_cmd.get("cmd_id", ""))
    except Exception:
        pass

    final_state, final_reason = _run_one_job(
        RUN_NB, CFG["run_id"], CFG["cells_spec"], CFG["reset_kernel"], CFG["drive_folder"], CFG["notebook_name"]
    )
    ev = {{
        "state": final_state,
        "session_name": SESSION_NAME,
        "drive_folder": CFG["drive_folder"],
        "notebook": CFG["notebook_name"],
        "cells": CFG["cells_spec"],
        "run_id": CFG["run_id"],
        "reason": final_reason,
    }}
    log(f"[IDLE_JOB_EVENT] {{json.dumps(ev)}}")

    if idle_timeout_sec > 0:
        idle_start = time.time()
        idle_since_iso = utc_now()
        last_idle_log = idle_start
        set_local_worker_state("IDLE_WARM")
        push_vm_session_registry("IDLE_WARM", f"Warm idle after {{final_state}}", idle_since=idle_since_iso)
        log(f"[IDLE_WAIT] Staying attached for up to {{idle_timeout_sec // 60}} min waiting for {{NEXT_CMD_SCOPED}} (or {{NEXT_CMD_GLOBAL}})...")
        while True:
            elapsed_idle = time.time() - idle_start
            if elapsed_idle >= idle_timeout_sec:
                log(f"[IDLE_TIMEOUT] Reached {{idle_timeout_sec // 60}} min idle with no new command; shutting down cleanly.")
                final_state = "SAVED_AND_KILLED"
                final_reason = f"Idle timeout after {{idle_timeout_sec // 60}} min"
                write_and_push_status(final_state, final_reason, reg_state="STOPPED")
                break
            if time.time() - last_idle_log >= 60:
                push_vm_session_registry("IDLE_WARM", f"Warm idle ({{int(elapsed_idle // 60)}}m/{{idle_timeout_sec // 60}}m)", idle_since=idle_since_iso)
                if int(elapsed_idle // 60) % 5 == 0:
                    log(f"[IDLE_WAIT] Still warm ({{int(elapsed_idle // 60)}}m/{{idle_timeout_sec // 60}}m idle)")
                last_idle_log = time.time()
            try:
                cmd_obj, remote_path = _download_next_cmd(next_cmd_local)
                if cmd_obj is not None:
                    cmd_id = str(cmd_obj.get("cmd_id", "")).strip()
                    cmd_type = _parse_next_cmd_type(cmd_obj)
                    if cmd_id and cmd_id != CMD_STATE["last_cmd_id"]:
                        CMD_STATE["last_cmd_id"] = cmd_id
                        _consume_next_cmd_on_drive(remote_path)
                        if cmd_type in ("ABORT_BATCH", "ABORT", "CANCEL_BATCH"):
                            log(f"[NEXT_CMD] Received {{cmd_type}} (cmd_id={{cmd_id}}) while idle — kernel remains warm.")
                            continue
                        if cmd_type in ("STOP", "KILL", "SAVE_AND_KILL"):
                            log(f"[NEXT_CMD] Received {{cmd_type}} (cmd_id={{cmd_id}}); pushing final sync and exiting.")
                            with PUSH_LOCK:
                                push_heavy_outputs(root)
                            final_state = "SAVED_AND_KILLED"
                            final_reason = f"Stopped by next_cmd ({{cmd_id}})"
                            write_and_push_status(final_state, final_reason, reg_state="STOPPED")
                            break
                        if cmd_type == "RUN":
                            n_folder = str(cmd_obj.get("drive_folder", CFG["drive_folder"])).strip() or CFG["drive_folder"]
                            n_nb = str(cmd_obj.get("notebook_name") or cmd_obj.get("notebook") or CFG["notebook_name"]).strip() or CFG["notebook_name"]
                            n_cells = str(cmd_obj.get("cells", "all")).strip() or "all"
                            n_run_id = str(cmd_obj.get("run_id", cmd_id)).strip() or cmd_id
                            n_reset_flag = bool(cmd_obj.get("reset_kernel", False))
                            project_switched = (n_folder != CFG["drive_folder"])
                            if project_switched and not bool(cmd_obj.get("keep_kernel_across_projects", False)):
                                n_reset_flag = True
                            log(f"[NEXT_CMD] Received RUN cmd_id={{cmd_id}} folder={{n_folder}} nb={{n_nb}} cells={{n_cells}} reset_kernel={{n_reset_flag}} project_switched={{project_switched}}")
                            root = "/content/drive/MyDrive/" + n_folder
                            os.makedirs(root, exist_ok=True)
                            try:
                                _sync_project_from_drive(n_folder, root)
                            except Exception as se:
                                log(f"[NEXT_CMD SYNC WARN] {{se}}")
                            n_proj_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", n_folder).strip("_") or "default"
                            n_req_path = os.path.join(root, "requirements.txt")
                            n_req_marker = f"/tmp/.req_installed_{{n_proj_slug}}"
                            if os.path.exists(n_req_path) and not os.path.exists(n_req_marker):
                                log(f"[PIP] Installing {{n_req_path}}...")
                                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", n_req_path], check=False)
                                open(n_req_marker, "w").close()
                            nb_full = "/tmp/_next_full.ipynb"
                            nb_filt = "/tmp/_next_run.ipynb"
                            if os.path.exists(nb_full):
                                os.remove(nb_full)
                            DRIVE.copyto_download(f"{{n_folder}}/{{n_nb}}", nb_full)
                            if not os.path.exists(nb_full):
                                final_state, final_reason = "FAILED", f"Missing notebook {{n_folder}}/{{n_nb}}"
                                write_and_push_status(final_state, final_reason, reg_state="IDLE_WARM", idle_since=utc_now())
                            else:
                                sel, n_rst = _filter_nb_vm(nb_full, nb_filt, n_cells)
                                CFG["selected_cells"] = sel
                                final_state, final_reason = _run_one_job(nb_filt, n_run_id, n_cells, (n_rst or n_reset_flag), n_folder, n_nb)
                            ev = {{
                                "state": final_state,
                                "session_name": SESSION_NAME,
                                "drive_folder": n_folder,
                                "notebook": n_nb,
                                "cells": n_cells,
                                "run_id": n_run_id,
                                "reason": final_reason,
                            }}
                            log(f"[IDLE_JOB_EVENT] {{json.dumps(ev)}}")
                            idle_start = time.time()
                            idle_since_iso = utc_now()
                            last_idle_log = idle_start
                            set_local_worker_state("IDLE_WARM")
                            push_vm_session_registry("IDLE_WARM", f"Warm idle after {{final_state}}", idle_since=idle_since_iso)
                            continue
                        log(f"[NEXT_CMD WARN] Unrecognized cmd/action={{cmd_type!r}} in cmd_id={{cmd_id}}; expected RUN, ABORT_BATCH, or SAVE_AND_KILL.")
            except Exception as e:
                log(f"[IDLE_WAIT WARN] {{e}}")
            time.sleep(idle_poll_sec)

    with open(RESULT_FILE, "w", encoding="utf-8") as rf:
        json.dump({{"state": final_state, "reason": final_reason}}, rf)
    for p in (PID_FILE, WORKER_STATE_FILE):
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
'''


def run_relay_test():
    handoff_sec = 150
    if ":" in CELLS_SPEC:
        try:
            handoff_sec = max(120, int(CELLS_SPEC.split(":", 1)[1].strip()))
        except Exception:
            pass
    total_sec = handoff_sec + 90
    print(f"[RELAY_TEST] Running {total_sec}s test on gpu={GPU_TYPE} with early overlapping handoff (handoff={handoff_sec}s)...", flush=True)
    new_args = ["new", "-s", SESSION]
    if GPU_TYPE != "NONE":
        new_args += ["--gpu", GPU_TYPE]
    if HIGH_MEM:
        new_args.append("--high-mem")
    provision_fresh_session(new_args)
    persist_sessions_now()

    launch_py = os.path.abspath("work/_launch_relay_test.py")
    worker_code = (
        "import json, os, time, torch\n"
        f"total = {total_sec}\n"
        "open('/tmp/vm_run.log', 'w').write('[RELAY_TEST] worker started\\n')\n"
        "t0 = time.time()\n"
        "tick = 0\n"
        "while time.time() - t0 < total:\n"
        "    tick += 1\n"
        "    x = torch.randn((512, 512), device='cuda' if torch.cuda.is_available() else 'cpu')\n"
        "    y = (x @ x).mean().item()\n"
        "    with open('/tmp/vm_run.log', 'a') as lf:\n"
        "        lf.write(f'[RELAY_TEST] tick={tick} elapsed={int(time.time()-t0)}s val={y:.4f}\\n')\n"
        "    time.sleep(10)\n"
        "json.dump({'state': 'DONE', 'reason': f'RELAY_TEST completed {tick} ticks'}, open('/tmp/job_result.json', 'w'))\n"
        "os.path.exists('/tmp/colab_job.pid') and os.remove('/tmp/colab_job.pid')\n"
    )
    with open(launch_py, "w", encoding="utf-8") as f:
        f.write(
            "import os, subprocess\n"
            "for p in ('/tmp/job_result.json', '/tmp/relay_ack.txt', '/tmp/vm_watch_offset.txt'):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"open('/tmp/_relay_test_worker.py', 'w').write({worker_code!r})\n"
            "p = subprocess.Popen(['python3', '/tmp/_relay_test_worker.py'], start_new_session=True)\n"
            "open('/tmp/colab_job.pid', 'w').write(str(p.pid))\n"
            "print(f'RELAY_TEST_PID={p.pid}', flush=True)\n"
        )
    run_colab("exec", "-s", SESSION, "--timeout", "60", "-f", launch_py, check=True)
    attach_and_relay(hop=1, handoff_sec=handoff_sec)


def graceful_save_and_kill_vm():
    try:
        upload_gdrive_oauth_to_vm(include_client=True)
    except Exception as e:
        print(f"[SAVE_AND_KILL OAUTH WARN] {e}", flush=True)
    sync_all = SYNC_SUBFOLDERS_RAW.upper() == "ALL"
    push_subs = [] if sync_all else [s.strip() for s in SYNC_SUBFOLDERS_RAW.split(",") if s.strip() and s.strip() != "data"]
    script_path = os.path.abspath("work/_graceful_stop.py")
    body = f"""
import datetime, json, os, signal, subprocess, sys, time
if '/tmp' not in sys.path:
    sys.path.insert(0, '/tmp')
from _gdrive_client import DriveClient

pid_file = '/tmp/colab_job.pid'
if os.path.exists(pid_file):
    try:
        pid = int(open(pid_file).read().strip())
        os.kill(pid, signal.SIGTERM)
        print(f'[SAVE_AND_KILL] Sent SIGTERM to PID {{pid}}; waiting up to 15s...', flush=True)
        for _ in range(15):
            time.sleep(1)
            try:
                os.kill(pid, 0)
            except OSError:
                break
    except Exception as e:
        print(f'[SAVE_AND_KILL] PID stop note: {{e}}', flush=True)

subprocess.run('pkill -f "ipykernel_launcher" || true', shell=True)
drive = DriveClient('/tmp/_gdrive_oauth.json')
folder = {DRIVE_FOLDER!r}
if folder:
    root = '/content/drive/MyDrive/' + folder
    if os.path.exists(root):
        if {sync_all!r}:
            drive.copy_upload_dir(root, folder, excludes=['data/**', 'logs/**', '*_output*.ipynb', '*.tmp', '*.part'], update=True, workers=4)
        else:
            for sub in {repr(push_subs)}:
                src = os.path.join(root, sub)
                if os.path.exists(src):
                    drive.copy_upload_dir(src, f'{{folder}}/{{sub}}', excludes=['*.tmp', '*.part'], update=True, workers=4)
    status_path = '/tmp/run_status.json'
    with open(status_path, 'w') as f:
        json.dump({{'run_id': {RUN_ID!r}, 'session_name': {SESSION!r}, 'state': 'SAVED_AND_KILLED', 'last_seen': datetime.datetime.now(datetime.timezone.utc).isoformat()}}, f)
    drive.copyto_upload(status_path, f'{{folder}}/logs/run_status_{SESSION_SLUG}.json')
    drive.copyto_upload(status_path, f'{{folder}}/logs/run_status.json')
print('[SAVE_AND_KILL PUSH DONE]', flush=True)
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(body)
    run_colab("exec", "-s", SESSION, "--timeout", "600", "-f", script_path, check=False, timeout=660)


def main():
    if os.path.exists(NOTIFIED_MARKER):
        os.remove(NOTIFIED_MARKER)
    load_sheet_config()
    verify_colab_auth()

    if ACTION == "LIST_SESSIONS":
        snap = publish_live_colab_backends()
        print(f"[LIST_SESSIONS] Published live backends: tracked={snap['tracked_sessions']} orphans={snap['untracked_orphans']}", flush=True)
        return

    if ACTION == "REAP_ORPHANS":
        reaped = reap_untracked_colab_runtimes(force=True)
        publish_live_colab_backends()
        print(f"[REAP_ORPHANS] Reaped {reaped} untracked orphan runtime(s).", flush=True)
        return

    if ACTION == "RELAY":
        hop = 2
        tok = ""
        if CELLS_SPEC.startswith("HOP:"):
            parts = CELLS_SPEC.split(":")
            if len(parts) >= 2:
                hop = int(parts[1])
            if len(parts) >= 3:
                tok = parts[2]
        print(f"[RELAY] Taking over session '{SESSION}' (hop={hop}, token={tok})...", flush=True)
        try:
            upload_gdrive_oauth_to_vm(include_client=False)
        except Exception as e:
            print(f"[RELAY OAUTH WARN] {e}", flush=True)
        attach_and_relay(hop=hop, handoff_sec=RELAY_HANDOFF_SEC, ack_token=tok, run_id_for_ack=RUN_ID)
        return

    if ACTION in ("KILL", "STOP"):
        stop_and_deregister_session(f"Killed by {ACTION} ({RUN_ID})")
        print(f"[KILLED] Session '{SESSION}' terminated immediately (sibling sessions untouched).", flush=True)
        return

    if ACTION == "KILL_ALL":
        merged = _build_merged_sessions_dict()
        stopped_slugs = set()
        for s_name in list(merged.keys()):
            print(f"[KILL_ALL] Stopping tracked session '{s_name}'...", flush=True)
            with tempfile.TemporaryDirectory() as td:
                tmp_cfg = os.path.join(td, "all.json")
                with open(tmp_cfg, "w", encoding="utf-8") as f:
                    json.dump(merged, f)
                subprocess.run(["colab", "--config", tmp_cfg, "--auth=adc", "stop", "-s", s_name], check=False)
            slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", s_name).strip("_") or s_name
            stopped_slugs.add(slug)
            subprocess.run(["rclone", "deletefile", f"gdrive:_colab_runner/sessions/{slug}.json"], check=False, capture_output=True)
        # Mark ALL non-STOPPED session_registry entries as STOPPED so the Sheet `Sessions` tab updates immediately
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["rclone", "copy", "gdrive:_colab_runner/session_registry", td, "--include", "*.json"],
                check=False,
                capture_output=True,
            )
            for fn in sorted(os.listdir(td)):
                if not fn.endswith(".json"):
                    continue
                fp = os.path.join(td, fn)
                slug = fn[:-5]
                try:
                    rec = json.load(open(fp, "r", encoding="utf-8"))
                except Exception:
                    continue
                if slug in stopped_slugs or str(rec.get("state", "")).upper() != "STOPPED":
                    rec["state"] = "STOPPED"
                    rec["reason"] = f"Killed by KILL_ALL ({RUN_ID})"
                    rec["last_seen"] = utc_now()
                    with open(fp, "w", encoding="utf-8") as wf:
                        json.dump(rec, wf, indent=2)
                    subprocess.run(
                        ["rclone", "copyto", fp, f"gdrive:_colab_runner/session_registry/{fn}"],
                        check=False,
                        capture_output=True,
                    )
        if os.path.exists(CONFIG_PATH):
            try:
                os.remove(CONFIG_PATH)
            except Exception:
                pass
        empty_tmp = os.path.join(tempfile.gettempdir(), "empty_colab_sessions_killall.json")
        try:
            with open(empty_tmp, "w", encoding="utf-8") as ef:
                ef.write("{}")
            subprocess.run(
                ["rclone", "copyto", empty_tmp, "gdrive:_colab_runner/colab_sessions.json"],
                check=False,
                capture_output=True,
            )
        except Exception:
            pass
        reaped = reap_untracked_colab_runtimes(force=True)
        publish_live_colab_backends()
        print(f"[KILL_ALL] Stopped {len(merged)} tracked session(s) + reaped {reaped} orphan(s).", flush=True)
        return

    if ACTION == "SAVE_AND_KILL":
        if probe_session_alive():
            print(f"[SAVE_AND_KILL] Gracefully stopping job & syncing Drive from '{SESSION}'...", flush=True)
            graceful_save_and_kill_vm()
        else:
            print(f"[SAVE_AND_KILL] Session '{SESSION}' already stopped or unreachable.", flush=True)
        stop_and_deregister_session(f"Saved and killed ({RUN_ID})")
        print(f"[SAVED & KILLED] Session '{SESSION}' shut down cleanly (sibling sessions untouched).", flush=True)
        return

    if ACTION == "HEARTBEAT":
        if probe_session_alive():
            print(f"[HEARTBEAT OK] Session '{SESSION}' is alive.", flush=True)
        else:
            print(f"[HEARTBEAT SKIP] Session '{SESSION}' is not running.", flush=True)
        return

    if CELLS_SPEC.upper().startswith("RELAY_TEST"):
        run_relay_test()
        return

    if not DRIVE_FOLDER or not NOTEBOOK_NAME:
        raise ValueError("DRIVE_FOLDER and NOTEBOOK_NAME are required for ACTION=RUN")

    stem = NOTEBOOK_NAME.removesuffix(".ipynb")
    nb_in = os.path.abspath(os.path.join("work", NOTEBOOK_NAME))
    nb_run = os.path.abspath(os.path.join("work", f"{stem}_run.ipynb"))
    selected_cells, reset_kernel = prepare_filtered_notebook(nb_in, nb_run, CELLS_SPEC)

    alive = probe_session_alive()
    if alive and not session_matches_requested_hardware():
        print(f"[HW SWITCH] Stopping mismatched warm session '{SESSION}' before provisioning {GPU_TYPE}...", flush=True)
        stop_and_deregister_session(f"Hardware switch to {GPU_TYPE}")
        alive = False

    if alive:
        print(f"[REUSE] Live Colab session '{SESSION}' (gpu={GPU_TYPE}) detected — reusing warm VM!", flush=True)
        is_fresh_vm = False
    else:
        hw_label = "CPU" if GPU_TYPE == "NONE" else GPU_TYPE
        print(f"[BOOT] Provisioning fresh {hw_label} runtime for session '{SESSION}' (high_mem={HIGH_MEM})...", flush=True)
        new_args = ["new", "-s", SESSION]
        if GPU_TYPE != "NONE":
            new_args += ["--gpu", GPU_TYPE]
        if HIGH_MEM:
            new_args.append("--high-mem")
        try:
            provision_fresh_session(new_args)
        except ColabCapacityRefusedError as cap_err:
            print(f"[CAPACITY_WAIT] {cap_err}", flush=True)
            push_host_status("CAPACITY_WAIT", str(cap_err))
            publish_live_colab_backends()
            with open(NOTIFIED_MARKER, "w", encoding="utf-8") as mf:
                mf.write(f"{RUN_ID}:CAPACITY_WAIT:{utc_now()}\n")
            return
        persist_sessions_now()
        publish_live_colab_backends()
        is_fresh_vm = True

    if not is_fresh_vm:
        busy_py = os.path.abspath("work/_check_busy.py")
        with open(busy_py, "w", encoding="utf-8") as f:
            f.write(
                "import json, os, signal, sys, time\n"
                "p = '/tmp/colab_job.pid'\n"
                "sf = '/tmp/colab_worker_state.json'\n"
                "if os.path.exists(p):\n"
                "    try:\n"
                "        pid = int(open(p).read().strip())\n"
                "        os.kill(pid, 0)\n"
                "        phase = 'BUSY_EXECUTING'\n"
                "        if os.path.exists(sf):\n"
                "            try:\n"
                "                phase = json.load(open(sf)).get('phase', 'BUSY_EXECUTING')\n"
                "            except Exception:\n"
                "                pass\n"
                "        if phase == 'IDLE_WARM':\n"
                "            # Cleanly hand off idle waiter while preserving persistent Jupyter kernel\n"
                "            with open('/tmp/job_result.json', 'w', encoding='utf-8') as rf:\n"
                "                json.dump({'state': 'HANDOFF', 'reason': 'Handed off to newer GHA run'}, rf)\n"
                "            time.sleep(0.5)\n"
                "            os.kill(pid, signal.SIGTERM)\n"
                "            time.sleep(1.5)\n"
                "            print('WORKER_IDLE_HANDOFF_OK')\n"
                "            sys.exit(0)\n"
                "        print('WORKER_BUSY')\n"
                "        sys.exit(2)\n"
                "    except OSError:\n"
                "        pass\n"
                "print('WORKER_IDLE_OK')\n"
            )
        busy_res = run_colab("exec", "-s", SESSION, "--timeout", str(PROBE_TIMEOUT_SEC), "-f", busy_py, check=False, capture=True)
        if "WORKER_BUSY" in (busy_res.stdout or ""):
            raise RuntimeError(f"[WORKER_BUSY] Another cell is actively executing on '{SESSION}'. Use ABORT_BATCH or pick another session.")

    vm_exec_path = os.path.abspath("work/_vm_exec.py")
    with open(vm_exec_path, "w", encoding="utf-8") as f:
        f.write(build_vm_exec_script(selected_cells, is_fresh_vm=is_fresh_vm, reset_kernel=reset_kernel))

    try:
        upload_gdrive_oauth_to_vm(include_client=True)
        run_colab("upload", "-s", SESSION, nb_run, "/tmp/_run.ipynb", timeout=120)
        run_colab("upload", "-s", SESSION, vm_exec_path, "/tmp/_vm_exec.py", timeout=120)

        launcher_py = os.path.abspath("work/_start_worker.py")
        with open(launcher_py, "w", encoding="utf-8") as f:
            f.write(
                "import os, subprocess, sys\n"
                "for p in ('/tmp/job_result.json', '/tmp/relay_ack.txt', '/tmp/vm_watch_offset.txt'):\n"
                "    if os.path.exists(p): os.remove(p)\n"
                "p = subprocess.Popen([sys.executable, '-u', '/tmp/_vm_exec.py'], "
                "stdout=open('/tmp/vm_exec_boot.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                "open('/tmp/colab_job.pid', 'w').write(str(p.pid))\n"
                "print(f'[WORKER_STARTED] pid={p.pid}', flush=True)\n"
            )
        run_colab("exec", "-s", SESSION, "--timeout", "60", "-f", launcher_py, check=True, timeout=120)
    except Exception as boot_err:
        print(f"[BOOT ABORT] Upload/launch failed on '{SESSION}': {boot_err}", flush=True)
        if is_fresh_vm:
            print(f"[BOOT CLEANUP] Immediately releasing freshly provisioned VM '{SESSION}' to prevent idle CU burn...", flush=True)
            stop_and_deregister_session(f"Boot/upload failed: {str(boot_err)[:200]}")
        push_host_status("FAILED", f"Boot/upload failed: {str(boot_err)[:300]}")
        raise
    attach_and_relay(hop=1, handoff_sec=RELAY_HANDOFF_SEC)


if __name__ == "__main__":
    main()
