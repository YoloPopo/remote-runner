"""
Universal Attached Colab Runner for GitHub Actions (v3.4.3 — Sheet-Driven Timers + Attached Mode + Multi-Mode Survival Test).

Key features:
- Reads all timers live from `Colab_Job_Queue` -> `Config` tab via rclone + stdlib XML/zipfile
  (zero workflow YAML or Apps Script input-limit changes; falls back cleanly to env/defaults):
    - attached_timeout_sec   (default 21000 = 5h 50m)
    - cell_timeout_sec       (default 7200  = 2h)
    - snapshot_interval_sec  (default 300   = 5 min live notebook/audit/log sync)
    - sync_interval_sec      (default 300   = 5 min heavy output sync)
    - probe_timeout_sec      (default 30s   = liveness probe / heartbeat timeout)
    - survival_intervals_min (default "0.5,1,2,3,4" for SURVIVAL_TEST)
- Keeps `colab exec` attached for the duration of the run so Colab never sees an orphaned kernel.
- Built-in `SURVIVAL_TEST` modes (triggered via CELLS_SPEC or ACTION=SURVIVAL_TEST):
    - `SURVIVAL_TEST` / `SURVIVAL_TEST:idle`   -> disconnected pure idle grace-period test
    - `SURVIVAL_TEST:busy`                     -> disconnected while detached GPU/CPU worker runs & logs 15s ticks to Drive
    - `SURVIVAL_TEST:socket`                   -> attached WebSocket open across the same intervals
    - `SURVIVAL_TEST:all`                      -> runs idle, busy, and socket back-to-back
    - Optional custom intervals: `SURVIVAL_TEST:busy:0.5,1,2,3,4`
  Pushes live results to `gdrive:_colab_runner/survival_test_results.json`.
- Streams live progress to GitHub Actions logs AND tees every line to /tmp/vm_run.log.
- Executes cells one-by-one in an isolated child kernel (nbclient), syncing *_output.ipynb,
  logs/cell_audit.json, logs/plots/, logs/run_status.json, logs/vm_run.log, and outputs
  immediately after EVERY cell finishes and every `snapshot_interval_sec` during long cells.
- If `colab exec` disconnects or exits abnormally, marks logs/run_status.json as FAILED immediately.
"""

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

CONFIG_PATH = os.path.abspath("work/colab_sessions.json")
ACTION = os.environ.get("ACTION", "RUN").strip().upper()
SESSION = os.environ.get("SESSION_NAME", "colab_t4").strip() or "colab_t4"
DRIVE_FOLDER = os.environ.get("DRIVE_FOLDER", "").strip()
NOTEBOOK_NAME = os.environ.get("NOTEBOOK_NAME", "").strip()
CELLS_SPEC = os.environ.get("CELLS_SPEC", "all").strip() or "all"
GPU_TYPE = os.environ.get("GPU_TYPE", "T4").strip() or "T4"
HIGH_MEM = os.environ.get("HIGH_MEM", "false").strip().lower() == "true"
RCLONE_CONF_PATH = os.environ["RCLONE_CONF_PATH"]
SYNC_SUBFOLDERS_RAW = os.environ.get("SYNC_SUBFOLDERS", "ALL").strip() or "ALL"
RUN_ID = os.environ.get("RUN_ID", "").strip() or f"manual_{int(time.time())}"
QUEUE_SHEET_NAME = os.environ.get("QUEUE_SHEET_NAME", "Colab_Job_Queue").strip() or "Colab_Job_Queue"

# Defaults (overridden at startup by Colab_Job_Queue!Config if available)
CELL_TIMEOUT = int(os.environ.get("CELL_TIMEOUT", "7200") or "7200")
ATTACHED_TIMEOUT = int(os.environ.get("ATTACHED_TIMEOUT", "21000") or "21000")
SYNC_INTERVAL_SEC = int(os.environ.get("SYNC_INTERVAL_SEC", "300") or "300")
SNAPSHOT_INTERVAL_SEC = int(os.environ.get("SNAPSHOT_INTERVAL_SEC", "300") or "300")
PROBE_TIMEOUT_SEC = int(os.environ.get("PROBE_TIMEOUT_SEC", "30") or "30")
SURVIVAL_INTERVALS_RAW = os.environ.get("SURVIVAL_INTERVALS_MIN", "0.5,1,2,3,4").strip() or "0.5,1,2,3,4"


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
        rel_map = {}
        for rel in rels_root:
            rid = rel.attrib.get("Id")
            target = rel.attrib.get("Target", "")
            if rid:
                rel_map[rid] = target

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
    global CELL_TIMEOUT, ATTACHED_TIMEOUT, SYNC_INTERVAL_SEC, SNAPSHOT_INTERVAL_SEC, PROBE_TIMEOUT_SEC, SURVIVAL_INTERVALS_RAW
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
            v = int(float(raw))
            return max(min_val, v)
        except Exception:
            return current

    ATTACHED_TIMEOUT = _int_opt("attached_timeout_sec", ATTACHED_TIMEOUT, min_val=60)
    CELL_TIMEOUT = _int_opt("cell_timeout_sec", CELL_TIMEOUT, min_val=30)
    SNAPSHOT_INTERVAL_SEC = _int_opt("snapshot_interval_sec", SNAPSHOT_INTERVAL_SEC, min_val=30)
    SYNC_INTERVAL_SEC = _int_opt("sync_interval_sec", SYNC_INTERVAL_SEC, min_val=0)
    PROBE_TIMEOUT_SEC = _int_opt("probe_timeout_sec", PROBE_TIMEOUT_SEC, min_val=10)
    if sheet_cfg.get("survival_intervals_min"):
        SURVIVAL_INTERVALS_RAW = sheet_cfg["survival_intervals_min"].strip()

    print(
        f"[CONFIG] Loaded from {QUEUE_SHEET_NAME}!Config -> "
        f"attached_timeout_sec={ATTACHED_TIMEOUT}, cell_timeout_sec={CELL_TIMEOUT}, "
        f"snapshot_interval_sec={SNAPSHOT_INTERVAL_SEC}, sync_interval_sec={SYNC_INTERVAL_SEC}, "
        f"probe_timeout_sec={PROBE_TIMEOUT_SEC}, survival_intervals_min='{SURVIVAL_INTERVALS_RAW}'",
        flush=True,
    )


def run_colab(*args, check=True, capture=False):
    cmd = ["colab", "--config", CONFIG_PATH, "--auth=adc", *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False, capture_output=capture, text=capture)
    if capture and res.stdout:
        print(res.stdout.strip(), flush=True)
    if capture and res.stderr:
        print(res.stderr.strip(), flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")
    return res


def push_host_status(state: str, reason: str = ""):
    if not DRIVE_FOLDER:
        return
    payload = {
        "run_id": RUN_ID,
        "drive_folder": DRIVE_FOLDER,
        "notebook": NOTEBOOK_NAME,
        "state": state,
        "reason": reason[:500],
        "last_seen": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    tmp = os.path.join(tempfile.gettempdir(), f"status_{RUN_ID}.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", tmp, f"gdrive:{DRIVE_FOLDER}/logs/run_status.json"],
        check=False,
    )


def verify_colab_auth():
    res = run_colab("sessions", check=False, capture=True)
    combined = ((res.stdout or "") + "\n" + (res.stderr or "")).lower()
    if res.returncode != 0 and any(k in combined for k in ("invalid_grant", "refresherror", "401", "unauthorized", "credentials")):
        raise RuntimeError("[AUTH ERROR] COLAB_ADC_JSON is invalid or expired. Refresh your Colab ADC secret in GitHub.")


def persist_sessions_now():
    if os.path.exists(CONFIG_PATH):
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


def _parse_survival_spec() -> tuple[list[str], list[float]]:
    parts = [p.strip() for p in CELLS_SPEC.split(":") if p.strip()]
    modes = ["idle"]
    raw_intervals = SURVIVAL_INTERVALS_RAW

    if len(parts) >= 2:
        second = parts[1].lower()
        if second in ("idle", "busy", "socket", "all"):
            modes = ["idle", "busy", "socket"] if second == "all" else [second]
            if len(parts) >= 3:
                raw_intervals = parts[2]
        else:
            raw_intervals = parts[1]

    intervals = [float(x.strip()) for x in raw_intervals.split(",") if x.strip()] or [0.5, 1.0, 2.0, 3.0, 4.0]
    return modes, intervals


def _boot_fresh_test_session():
    run_colab("stop", "-s", SESSION, check=False)
    new_args = ["new", "-s", SESSION]
    if GPU_TYPE.lower() != "none":
        new_args += ["--gpu", GPU_TYPE]
    if HIGH_MEM:
        new_args.append("--high-mem")
    run_colab(*new_args)
    persist_sessions_now()


def _run_single_survival_mode(mode: str, intervals: list[float], push_report_fn, report: dict) -> dict:
    token = f"SURV_{mode.upper()}_{int(time.time())}"
    mode_res = {
        "mode": mode,
        "marker_token": token,
        "intervals_min": intervals,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "results": [],
        "summary": "",
    }
    report["modes"][mode] = mode_res
    push_report_fn()

    print(f"\n========== [SURVIVAL TEST: {mode.upper()}] intervals={intervals} min ==========", flush=True)
    _boot_fresh_test_session()

    if mode == "socket":
        sock_py = os.path.abspath("work/_surv_socket.py")
        total_sec = int(sum(round(m * 60) for m in intervals))
        with open(sock_py, "w", encoding="utf-8") as f:
            f.write(
                "import datetime, json, time\n"
                f"intervals = {repr(intervals)}\n"
                "results = []\n"
                "for m in intervals:\n"
                "    sec = int(round(m * 60))\n"
                "    print(f'[SOCKET] Sleeping {m}m ({sec}s) with socket ATTACHED...', flush=True)\n"
                "    time.sleep(sec)\n"
                "    up = float(open('/proc/uptime').read().split()[0])\n"
                "    now = datetime.datetime.now(datetime.timezone.utc).isoformat()\n"
                "    print(f'SOCKET_OK:{m}:{up}:{now}', flush=True)\n"
                "    results.append({'interval_min': m, 'sleep_sec': sec, 'alive': True, 'vm_uptime_sec': up, 'checked_at': now})\n"
                "print('SOCKET_JSON:' + json.dumps(results), flush=True)\n"
            )
        push_host_status("RUNNING", f"SURVIVAL_TEST[socket] running attached ({total_sec}s total)")
        res = run_colab("exec", "-s", SESSION, "--timeout", str(total_sec + 180), "-f", sock_py, check=False, capture=True)
        out = res.stdout or ""
        parsed = []
        for line in out.splitlines():
            if line.startswith("SOCKET_JSON:"):
                try:
                    parsed = json.loads(line.split("SOCKET_JSON:", 1)[1])
                except Exception:
                    pass
        mode_res["results"] = parsed
        mode_res["exit_code"] = res.returncode
        mode_res["stderr"] = (res.stderr or "")[:300]
        if res.returncode == 0 and len(parsed) == len(intervals):
            mode_res["summary"] = f"Socket attached: survived ALL {intervals} min"
        else:
            mode_res["summary"] = f"Socket attached: dropped early (rc={res.returncode}, completed {len(parsed)}/{len(intervals)})"
        mode_res["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        push_report_fn()
        return mode_res

    # Disconnected modes: "idle" (pure idle) or "busy" (detached background worker + 15s Drive ticks)
    if mode == "busy":
        run_colab("upload", "-s", SESSION, RCLONE_CONF_PATH, "/content/.rclone.conf")

    init_py = os.path.abspath("work/_surv_init.py")
    if mode == "idle":
        with open(init_py, "w", encoding="utf-8") as f:
            f.write(
                f"open('/tmp/surv_marker.txt', 'w').write({token!r})\n"
                "uptime = open('/proc/uptime').read().split()[0]\n"
                f"print('INIT_OK:' + {token!r} + ':UPTIME=' + uptime)\n"
            )
    else:
        bg_worker = (
            "import datetime, os, subprocess, time\n"
            "import torch\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "t0 = time.time()\n"
            "tick = 0\n"
            "while True:\n"
            "    tick += 1\n"
            "    x = torch.randn((512, 512), device=device)\n"
            "    y = (x @ x).mean().item()\n"
            "    elapsed = round(time.time() - t0, 1)\n"
            "    now = datetime.datetime.now(datetime.timezone.utc).isoformat()\n"
            "    line = f'{now} tick={tick} elapsed={elapsed}s device={device} val={y:.4f}\\n'\n"
            "    with open('/tmp/bg_ticks.log', 'a') as lf:\n"
            "        lf.write(line)\n"
            "    if tick % 3 == 1:\n"
            "        subprocess.run(['rclone', 'copyto', '/tmp/bg_ticks.log', 'gdrive:_colab_runner/survival_bg_ticks.txt'], check=False)\n"
            "    time.sleep(5)\n"
        )
        with open(init_py, "w", encoding="utf-8") as f:
            f.write(
                "import os, shutil, subprocess\n"
                f"open('/tmp/surv_marker.txt', 'w').write({token!r})\n"
                "os.makedirs('/root/.config/rclone', exist_ok=True)\n"
                "if os.path.exists('/content/.rclone.conf'):\n"
                "    shutil.copyfile('/content/.rclone.conf', '/root/.config/rclone/rclone.conf')\n"
                "    os.chmod('/root/.config/rclone/rclone.conf', 0o600)\n"
                "if shutil.which('rclone') is None:\n"
                "    subprocess.run('curl -fsSL https://rclone.org/install.sh | bash > /tmp/rclone_inst.log 2>&1', shell=True)\n"
                f"open('/tmp/_bg_worker.py', 'w').write({bg_worker!r})\n"
                "p = subprocess.Popen(['python3', '/tmp/_bg_worker.py'], stdout=open('/tmp/bg_out.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                "open('/tmp/bg_worker.pid', 'w').write(str(p.pid))\n"
                "uptime = open('/proc/uptime').read().split()[0]\n"
                f"print('INIT_BUSY_OK:' + {token!r} + ':PID=' + str(p.pid) + ':UPTIME=' + uptime)\n"
            )

    init_res = run_colab("exec", "-s", SESSION, "--timeout", "120", "-f", init_py, check=True, capture=True)
    mode_res["init_output"] = (init_res.stdout or "").strip()
    push_report_fn()

    check_py = os.path.abspath("work/_surv_check.py")
    with open(check_py, "w", encoding="utf-8") as f:
        f.write(
            "import os\n"
            "tok = open('/tmp/surv_marker.txt').read().strip() if os.path.exists('/tmp/surv_marker.txt') else 'MISSING'\n"
            "uptime = open('/proc/uptime').read().split()[0]\n"
            "bg_alive = 'NA'\n"
            "if os.path.exists('/tmp/bg_worker.pid'):\n"
            "    try:\n"
            "        os.kill(int(open('/tmp/bg_worker.pid').read().strip()), 0)\n"
            "        bg_alive = 'YES'\n"
            "    except OSError:\n"
            "        bg_alive = 'NO'\n"
            "last_tick = open('/tmp/bg_ticks.log').read().splitlines()[-1] if os.path.exists('/tmp/bg_ticks.log') else ''\n"
            "print(f'SURV_CHECK:{tok}:UPTIME={uptime}:BG={bg_alive}:TICK={last_tick}')\n"
        )

    last_alive = None
    first_dead = None
    for minutes in intervals:
        sleep_sec = int(round(minutes * 60))
        msg = f"SURVIVAL_TEST[{mode}] sleeping {minutes}m ({sleep_sec}s) disconnected"
        print(f"\n[SURVIVAL TEST:{mode}] {msg}...", flush=True)
        push_host_status("RUNNING", msg)
        time.sleep(sleep_sec)

        t0 = time.time()
        res = run_colab("exec", "-s", SESSION, "--timeout", str(max(45, PROBE_TIMEOUT_SEC)), "-f", check_py, check=False, capture=True)
        probe_sec = round(time.time() - t0, 2)
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        same_vm = f"SURV_CHECK:{token}:" in out
        alive = (res.returncode == 0) and same_vm
        vm_uptime = None
        bg_status = "NA"
        if ":UPTIME=" in out:
            try:
                vm_uptime = float(out.split(":UPTIME=", 1)[1].split(":")[0])
            except Exception:
                pass
        if ":BG=" in out:
            bg_status = out.split(":BG=", 1)[1].split(":")[0]

        entry = {
            "interval_min": minutes,
            "sleep_sec": sleep_sec,
            "alive": alive,
            "same_vm": same_vm,
            "bg_worker_alive": bg_status,
            "probe_sec": probe_sec,
            "vm_uptime_sec": vm_uptime,
            "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stdout": out[:300],
            "stderr": err[:300],
        }
        mode_res["results"].append(entry)
        print(f"[SURVIVAL TEST:{mode}] {minutes}m -> {'ALIVE' if alive else 'DEAD'} (bg={bg_status}, probe={probe_sec}s, uptime={vm_uptime})", flush=True)
        push_report_fn()

        if alive:
            last_alive = minutes
        else:
            first_dead = minutes
            print(f"[SURVIVAL TEST:{mode}] VM died during {minutes}m disconnect — stopping mode early.", flush=True)
            break

    if first_dead is None:
        mode_res["summary"] = f"{mode}: survived ALL up to {last_alive}m"
    else:
        mode_res["summary"] = f"{mode}: last alive={last_alive}m | first dead={first_dead}m"
    mode_res["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    push_report_fn()
    return mode_res


def run_survival_test():
    modes, intervals = _parse_survival_spec()
    os.makedirs("work", exist_ok=True)
    report_path = os.path.abspath("work/survival_test_results.json")
    report = {
        "run_id": RUN_ID,
        "session": SESSION,
        "gpu": GPU_TYPE,
        "high_mem": HIGH_MEM,
        "modes_requested": modes,
        "intervals_min": intervals,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "modes": {},
        "summary": "",
    }

    def push_report():
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        subprocess.run(
            ["rclone", "copyto", report_path, "gdrive:_colab_runner/survival_test_results.json"],
            check=False,
        )

    push_host_status("RUNNING", f"SURVIVAL_TEST modes={modes} intervals={intervals}")
    try:
        summaries = []
        for mode in modes:
            mres = _run_single_survival_mode(mode, intervals, push_report, report)
            summaries.append(mres["summary"])
            run_colab("stop", "-s", SESSION, check=False)
            persist_sessions_now()
        report["summary"] = " ; ".join(summaries)
        report["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        print(f"\n[SURVIVAL TEST COMPLETE] {report['summary']}", flush=True)
    finally:
        run_colab("stop", "-s", SESSION, check=False)
        persist_sessions_now()
        push_report()
        push_host_status("DONE", f"SURVIVAL_TEST: {report.get('summary', 'finished')}")


def parse_cells_spec(spec: str, total_code_cells: int) -> list[int]:
    if not spec or spec.lower() == "all":
        return list(range(1, total_code_cells + 1))
    selected = set()
    for part in spec.split(","):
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
    return sorted(selected)


def prepare_filtered_notebook(nb_in: str, nb_run: str, cells_spec: str) -> list[int]:
    with open(nb_in, "r", encoding="utf-8") as f:
        nb = json.load(f)
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    selected = parse_cells_spec(cells_spec, len(code_cells))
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
    print(f"[PREP] Selected {len(selected)}/{len(code_cells)} code cells ({cells_spec}) -> {nb_run}", flush=True)
    return selected


def build_vm_exec_script(selected_cells: list[int], is_fresh_vm: bool) -> str:
    stem = NOTEBOOK_NAME.removesuffix(".ipynb")
    sync_all = SYNC_SUBFOLDERS_RAW.upper() == "ALL"
    subfolders = [] if sync_all else [s.strip() for s in SYNC_SUBFOLDERS_RAW.split(",") if s.strip()]
    push_subs = [s for s in subfolders if s != "data"]

    cfg = {
        "run_id": RUN_ID,
        "drive_folder": DRIVE_FOLDER,
        "notebook_name": NOTEBOOK_NAME,
        "out_nb_rel": f"{stem}_output.ipynb",
        "cells_spec": CELLS_SPEC,
        "selected_cells": selected_cells,
        "cell_timeout": CELL_TIMEOUT,
        "sync_all": sync_all,
        "subfolders": subfolders,
        "push_subs": push_subs,
        "sync_interval_sec": SYNC_INTERVAL_SEC,
        "snapshot_interval_sec": SNAPSHOT_INTERVAL_SEC,
        "is_fresh_vm": is_fresh_vm,
    }

    return f'''import base64
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

CFG = {repr(cfg)}
PID_FILE = "/tmp/colab_job.pid"
RUN_NB = "/tmp/_run.ipynb"
OUT_NB = "/tmp/_output.ipynb"
LOG_FILE = "/tmp/vm_run.log"
PLOTS_DIR = "/tmp/extracted_plots"
AUDIT_FILE = "/tmp/cell_audit.json"
STATUS_FILE = "/tmp/run_status.json"

STOP_EVENT = threading.Event()
PUSH_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
CURRENT_REASON = "Initializing"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(msg):
    line = f"[{{utc_now()}}] {{msg}}"
    print(line, flush=True)
    with LOG_LOCK:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as lf:
                lf.write(line + "\\n")
        except Exception:
            pass


def write_and_push_status(state, reason=""):
    global CURRENT_REASON
    if reason:
        CURRENT_REASON = reason
    payload = {{
        "run_id": CFG["run_id"],
        "drive_folder": CFG["drive_folder"],
        "notebook": CFG["notebook_name"],
        "state": state,
        "reason": reason or CURRENT_REASON,
        "last_seen": utc_now(),
    }}
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    subprocess.run(
        ["rclone", "copyto", STATUS_FILE, f"gdrive:{{CFG['drive_folder']}}/logs/run_status.json"],
        check=False,
    )
    if os.path.exists(LOG_FILE):
        subprocess.run(
            ["rclone", "copyto", LOG_FILE, f"gdrive:{{CFG['drive_folder']}}/logs/vm_run.log"],
            check=False,
        )


def push_heavy_outputs(root):
    if not os.path.exists(root):
        return
    if CFG["sync_all"]:
        subprocess.run([
            "rclone", "copy", root, f"gdrive:{{CFG['drive_folder']}}",
            "--update", "--exclude", "data/**", "--exclude", "*.tmp", "--exclude", "*.part",
            "--transfers=4", "--checkers=8", "--buffer-size=8M"
        ], check=False)
    else:
        for sub in CFG["push_subs"]:
            src = os.path.join(root, sub)
            if os.path.exists(src):
                subprocess.run([
                    "rclone", "copy", src, f"gdrive:{{CFG['drive_folder']}}/{{sub}}",
                    "--update", "--exclude", "*.tmp", "--exclude", "*.part",
                    "--transfers=4", "--checkers=8", "--buffer-size=8M"
                ], check=False)


def audit_and_extract_plots(nb):
    shutil.rmtree(PLOTS_DIR, ignore_errors=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    report = {{
        "run_id": CFG["run_id"],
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
        outputs = cell.get("outputs", [])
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


def push_live_snapshot(nbformat_mod, nb, root, state="RUNNING", reason="", push_outputs=False):
    with PUSH_LOCK:
        try:
            nbformat_mod.write(nb, OUT_NB)
            audit_and_extract_plots(nb)
        except Exception as e:
            log(f"[SNAPSHOT WARN] {{e}}")
        if push_outputs:
            push_heavy_outputs(root)
        if os.path.exists(OUT_NB):
            subprocess.run(["rclone", "copyto", OUT_NB, f"gdrive:{{CFG['drive_folder']}}/{{CFG['out_nb_rel']}}"], check=False)
        if os.path.exists(AUDIT_FILE):
            subprocess.run(["rclone", "copyto", AUDIT_FILE, f"gdrive:{{CFG['drive_folder']}}/logs/cell_audit.json"], check=False)
        if os.path.exists(PLOTS_DIR) and os.listdir(PLOTS_DIR):
            subprocess.run(["rclone", "sync", PLOTS_DIR, f"gdrive:{{CFG['drive_folder']}}/logs/plots"], check=False)
        write_and_push_status(state, reason)


def background_loop(root, nbformat_mod, nb):
    last_lease = time.time()
    last_heavy = time.time()
    snap_sec = max(30, int(CFG.get("snapshot_interval_sec", 300)))
    while not STOP_EVENT.wait(20):
        now = time.time()
        if now - last_lease >= snap_sec:
            push_heavy = CFG["sync_interval_sec"] > 0 and (now - last_heavy) >= CFG["sync_interval_sec"]
            log(f"[PERIODIC SYNC {{snap_sec}}s] Pushing live *_output.ipynb, audit, logs, and status (heavy={{push_heavy}})...")
            push_live_snapshot(nbformat_mod, nb, root, state="RUNNING", reason=CURRENT_REASON, push_outputs=push_heavy)
            last_lease = now
            if push_heavy:
                last_heavy = now


def main():
    with open(LOG_FILE, "w", encoding="utf-8") as lf:
        lf.write(f"[{{utc_now()}}] [BOOT] Attached runner v3.4.3 started\\n")
    with open(PID_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    os.environ["TQDM_DISABLE"] = "1"
    os.makedirs("/root/.config/rclone", exist_ok=True)
    if os.path.exists("/content/.rclone.conf"):
        shutil.copyfile("/content/.rclone.conf", "/root/.config/rclone/rclone.conf")
        os.chmod("/root/.config/rclone/rclone.conf", 0o600)

    if shutil.which("rclone") is None:
        log("[SETUP] Installing rclone...")
        rc = subprocess.run("curl -fsSL https://rclone.org/install.sh | bash > /tmp/rclone_install.log 2>&1", shell=True)
        if rc.returncode != 0:
            raise RuntimeError("rclone install failed; check /tmp/rclone_install.log")
        log("[SETUP] rclone installed.")

    root = "/content/drive/MyDrive/" + CFG["drive_folder"]
    os.makedirs(root, exist_ok=True)
    os.environ["PYTHONPATH"] = root + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    write_and_push_status("RUNNING", "Syncing Drive files")
    log(f"[START] run_id={{CFG['run_id']}} folder={{CFG['drive_folder']}} nb={{CFG['notebook_name']}} cells={{CFG['cells_spec']}}")

    # Pull project files (--update never clobbers newer warm-VM checkpoints)
    if CFG["sync_all"]:
        subprocess.run([
            "rclone", "copy", f"gdrive:{{CFG['drive_folder']}}", root,
            "--update", "--exclude", "*_output.ipynb", "--exclude", "logs/**",
            "--transfers=4", "--checkers=8", "--buffer-size=8M"
        ], check=False)
    else:
        subprocess.run([
            "rclone", "copy", f"gdrive:{{CFG['drive_folder']}}", root,
            "--update", "--max-depth", "1", "--include", "*.py", "--include", "requirements.txt",
            "--transfers=4", "--checkers=8"
        ], check=False)
        for sub in CFG["subfolders"]:
            dst = os.path.join(root, sub)
            os.makedirs(dst, exist_ok=True)
            subprocess.run([
                "rclone", "copy", f"gdrive:{{CFG['drive_folder']}}/{{sub}}", dst,
                "--update", "--transfers=4", "--checkers=8", "--buffer-size=8M"
            ], check=False)

    # Ensure nbformat & nbclient exist
    try:
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError, DeadKernelError
    except ImportError:
        log("[PIP] Installing nbformat and nbclient...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbformat", "nbclient"], check=True)
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError, DeadKernelError

    # Auto-install optional requirements.txt once per VM boot
    req_path = os.path.join(root, "requirements.txt")
    req_marker = f"/tmp/.req_installed_{{CFG['drive_folder'].replace('/', '_')}}"
    if os.path.exists(req_path) and not os.path.exists(req_marker):
        log(f"[PIP] Installing {{req_path}}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req_path], check=False)
        open(req_marker, "w").close()

    nb = nbformat.read(RUN_NB, as_version=4)
    bg = threading.Thread(target=background_loop, args=(root, nbformat, nb), daemon=True)
    bg.start()

    final_state = "DONE"
    final_reason = ""
    total_cells = len(nb.cells)
    try:
        client = NotebookClient(
            nb,
            timeout=CFG["cell_timeout"],
            kernel_name="python3",
            resources={{"metadata": {{"path": root}}}},
        )
        with client.setup_kernel():
            for cell_pos, cell in enumerate(nb.cells):
                orig_idx = cell.get("metadata", {{}}).get("orig_code_cell_index", cell_pos + 1)
                step_msg = f"Running cell {{orig_idx}} ({{cell_pos + 1}}/{{total_cells}})"
                log(f"[CELL START] {{step_msg}}")
                with PUSH_LOCK:
                    write_and_push_status("RUNNING", step_msg)
                client.execute_cell(cell, cell_pos)
                if cell.cell_type == "code":
                    done_msg = f"Completed cell {{orig_idx}} ({{cell_pos + 1}}/{{total_cells}})"
                    log(f"[CELL DONE] {{done_msg}} — syncing outputs & *_output.ipynb to Drive...")
                    push_live_snapshot(nbformat, nb, root, state="RUNNING", reason=done_msg, push_outputs=True)
    except DeadKernelError as e:
        final_state = "FAILED"
        final_reason = f"Child kernel died (likely RAM/CUDA OOM): {{e}}"
        log(f"[OOM/DEAD KERNEL] {{final_reason}}")
    except CellExecutionError as e:
        final_state = "FAILED"
        final_reason = str(e)[:500]
        log(f"[CELL ERROR] {{final_reason}}")
    except Exception as e:
        final_state = "FAILED"
        final_reason = f"{{type(e).__name__}}: {{e}}"
        log(f"[UNEXPECTED ERROR] {{final_reason}}\\n{{traceback.format_exc()}}")
    finally:
        STOP_EVENT.set()
        bg.join(timeout=5)
        try:
            with PUSH_LOCK:
                nbformat.write(nb, OUT_NB)
                report = audit_and_extract_plots(nb)
            if report["failed_cells"] or report["unexecuted_cells"]:
                final_state = "FAILED"
                if not final_reason:
                    final_reason = f"failed={{len(report['failed_cells'])}} unexecuted={{len(report['unexecuted_cells'])}}"
        except Exception as e:
            final_state = "FAILED"
            final_reason = final_reason or f"Audit failed: {{e}}"

        log("[FINAL PUSH] Pushing heavy outputs, *_output.ipynb, audit, and plots...")
        with PUSH_LOCK:
            push_heavy_outputs(root)
            if os.path.exists(OUT_NB):
                subprocess.run(["rclone", "copyto", OUT_NB, f"gdrive:{{CFG['drive_folder']}}/{{CFG['out_nb_rel']}}"], check=False)
            if os.path.exists(AUDIT_FILE):
                subprocess.run(["rclone", "copyto", AUDIT_FILE, f"gdrive:{{CFG['drive_folder']}}/logs/cell_audit.json"], check=False)
                subprocess.run(["rclone", "copyto", AUDIT_FILE, "gdrive:_colab_runner/latest_audit.json"], check=False)
            if os.path.exists(PLOTS_DIR):
                subprocess.run(["rclone", "sync", PLOTS_DIR, f"gdrive:{{CFG['drive_folder']}}/logs/plots"], check=False)
            write_and_push_status(final_state, final_reason)
        if os.path.exists(PID_FILE):
            os.remove(PID_FILE)
        log(f"[FINISHED] state={{final_state}} reason={{final_reason}}")

    if final_state != "DONE":
        sys.exit(1)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
'''


def graceful_save_and_kill_vm():
    sync_all = SYNC_SUBFOLDERS_RAW.upper() == "ALL"
    push_subs = [] if sync_all else [s.strip() for s in SYNC_SUBFOLDERS_RAW.split(",") if s.strip() and s.strip() != "data"]
    script_path = os.path.abspath("work/_graceful_stop.py")
    body = f"""
import datetime, json, os, signal, subprocess, time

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

subprocess.run('pkill -f "rclone copy" || true', shell=True)
folder = {DRIVE_FOLDER!r}
if folder:
    root = '/content/drive/MyDrive/' + folder
    if os.path.exists(root):
        if {sync_all!r}:
            subprocess.run([
                'rclone', 'copy', root, 'gdrive:' + folder,
                '--update', '--exclude', 'data/**', '--exclude', '*.tmp', '--exclude', '*.part',
                '--transfers=4', '--checkers=8', '--buffer-size=8M'
            ], check=False)
        else:
            for sub in {repr(push_subs)}:
                src = os.path.join(root, sub)
                if os.path.exists(src):
                    subprocess.run([
                        'rclone', 'copy', src, f'gdrive:{{folder}}/{{sub}}',
                        '--update', '--exclude', '*.tmp', '--exclude', '*.part',
                        '--transfers=4', '--checkers=8', '--buffer-size=8M'
                    ], check=False)
    status_path = '/tmp/run_status.json'
    with open(status_path, 'w') as f:
        json.dump({{'run_id': {RUN_ID!r}, 'state': 'SAVED_AND_KILLED', 'last_seen': datetime.datetime.now(datetime.timezone.utc).isoformat()}}, f)
    subprocess.run(['rclone', 'copyto', status_path, f'gdrive:{{folder}}/logs/run_status.json'], check=False)
print('[SAVE_AND_KILL PUSH DONE]', flush=True)
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(body)
    run_colab("exec", "-s", SESSION, "--timeout", "600", "-f", script_path, check=False)


def main():
    load_sheet_config()
    verify_colab_auth()

    if ACTION == "SURVIVAL_TEST" or CELLS_SPEC.upper().startswith("SURVIVAL_TEST"):
        run_survival_test()
        return

    if ACTION in ("KILL", "STOP"):
        run_colab("stop", "-s", SESSION, check=False)
        persist_sessions_now()
        run_colab("sessions", check=False)
        print(f"[KILLED] Session '{SESSION}' terminated immediately.", flush=True)
        return

    if ACTION == "SAVE_AND_KILL":
        if probe_session_alive():
            print(f"[SAVE_AND_KILL] Gracefully stopping job & syncing Drive from '{SESSION}'...", flush=True)
            graceful_save_and_kill_vm()
        else:
            print(f"[SAVE_AND_KILL] Session '{SESSION}' already stopped or unreachable.", flush=True)
        run_colab("stop", "-s", SESSION, check=False)
        persist_sessions_now()
        run_colab("sessions", check=False)
        print(f"[SAVED & KILLED] Session '{SESSION}' shut down cleanly.", flush=True)
        return

    if ACTION == "HEARTBEAT":
        if probe_session_alive():
            print(f"[HEARTBEAT OK] Session '{SESSION}' is alive and idle timer reset.", flush=True)
        else:
            print(f"[HEARTBEAT SKIP] Session '{SESSION}' is not running.", flush=True)
        return

    if not DRIVE_FOLDER or not NOTEBOOK_NAME:
        raise ValueError("DRIVE_FOLDER and NOTEBOOK_NAME are required for ACTION=RUN")

    stem = NOTEBOOK_NAME.removesuffix(".ipynb")
    nb_in = os.path.abspath(os.path.join("work", NOTEBOOK_NAME))
    nb_run = os.path.abspath(os.path.join("work", f"{stem}_run.ipynb"))
    selected_cells = prepare_filtered_notebook(nb_in, nb_run, CELLS_SPEC)

    alive = probe_session_alive()
    if alive:
        print(f"[REUSE] Live Colab session '{SESSION}' detected — reusing warm T4 VM!", flush=True)
        is_fresh_vm = False
    else:
        print(f"[BOOT] Provisioning fresh {GPU_TYPE} (high_mem={HIGH_MEM})...", flush=True)
        run_colab("stop", "-s", SESSION, check=False)
        new_args = ["new", "-s", SESSION]
        if GPU_TYPE.lower() != "none":
            new_args += ["--gpu", GPU_TYPE]
        if HIGH_MEM:
            new_args.append("--high-mem")
        run_colab(*new_args)
        persist_sessions_now()
        is_fresh_vm = True

    # GPU_BUSY lock check on warm VM before uploading/launching
    if not is_fresh_vm:
        busy_py = os.path.abspath("work/_check_busy.py")
        with open(busy_py, "w", encoding="utf-8") as f:
            f.write(
                "import os, sys\n"
                "p = '/tmp/colab_job.pid'\n"
                "if os.path.exists(p):\n"
                "    try:\n"
                "        pid = int(open(p).read().strip())\n"
                "        os.kill(pid, 0)\n"
                "        print(f'GPU_BUSY_PID={pid}')\n"
                "        sys.exit(2)\n"
                "    except OSError:\n"
                "        pass\n"
                "print('GPU_IDLE_OK')\n"
            )
        busy_res = run_colab("exec", "-s", SESSION, "--timeout", str(PROBE_TIMEOUT_SEC), "-f", busy_py, check=False, capture=True)
        if "GPU_BUSY_PID=" in (busy_res.stdout or ""):
            raise RuntimeError(f"[GPU_BUSY] Another job is still running on '{SESSION}'. Wait or trigger KILL.")

    vm_exec_path = os.path.abspath("work/_vm_exec.py")
    with open(vm_exec_path, "w", encoding="utf-8") as f:
        f.write(build_vm_exec_script(selected_cells, is_fresh_vm=is_fresh_vm))

    if is_fresh_vm:
        run_colab("upload", "-s", SESSION, RCLONE_CONF_PATH, "/content/.rclone.conf")
    run_colab("upload", "-s", SESSION, nb_run, "/tmp/_run.ipynb")
    run_colab("upload", "-s", SESSION, vm_exec_path, "/tmp/_vm_exec.py")

    print(
        f"[ATTACHED RUN] run_id={RUN_ID} streaming live via colab exec "
        f"(timeout={ATTACHED_TIMEOUT}s, snapshot={SNAPSHOT_INTERVAL_SEC}s, heavy_sync={SYNC_INTERVAL_SEC}s)...",
        flush=True,
    )
    exec_res = run_colab(
        "exec", "-s", SESSION, "--timeout", str(ATTACHED_TIMEOUT), "-f", vm_exec_path, check=False
    )
    persist_sessions_now()

    if exec_res.returncode != 0:
        reason = f"Attached colab exec exited with code {exec_res.returncode} (cell error, OOM, or VM disconnect)"
        print(f"[ATTACHED FAIL] {reason}", flush=True)
        push_host_status("FAILED", reason)
        sys.exit(exec_res.returncode)

    print(f"[ATTACHED DONE] run_id={RUN_ID} finished cleanly on '{SESSION}'.", flush=True)


if __name__ == "__main__":
    main()
