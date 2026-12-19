"""
Universal Detached Colab Launcher for GitHub Actions (v3.3 — Live Per-Cell & 5-Min Sync).

GitHub Actions runs this script for ~1-2 minutes to:
- RUN:           Verify auth, reuse/boot colab_t4 (persisting colab_sessions.json immediately),
                 check /tmp/colab_job.pid (GPU_BUSY guard), upload filtered *_run.ipynb + _vm_exec.py,
                 launch _vm_exec.py detached via nohup, and exit immediately.
- SAVE_AND_KILL: Send SIGTERM to /tmp/colab_job.pid (15s grace), run final rclone --update push,
                 write SAVED_AND_KILLED status, and stop colab_t4.
- KILL / STOP:   Terminate colab_t4 immediately.
- HEARTBEAT:     Ping live colab_t4 without booting a new VM.

Inside the Colab T4 VM, _vm_exec.py:
- Pulls Drive files (--update + top-level *.py) and auto-installs requirements.txt on fresh VM boot.
- Executes cells one-by-one in an isolated local child kernel (nbclient) for clean VRAM & sys.modules,
  pushing *_output.ipynb, logs/cell_audit.json, logs/run_status.json, logs/vm_run.log, and new
  results/figures/checkpoints to Drive immediately after EVERY cell finishes.
- Also pushes a live snapshot (run_status.json, vm_run.log, *_output.ipynb, cell_audit.json) and
  pings the main Colab kernel every 5 minutes during long-running cells.
- Survives child-kernel OOM (SIGKILL), catches DeadKernelError, and writes FAILED immediately.
"""

import json
import os
import subprocess
import sys
import time

CONFIG_PATH = os.path.abspath("work/colab_sessions.json")
ACTION = os.environ.get("ACTION", "RUN").strip().upper()
SESSION = os.environ.get("SESSION_NAME", "colab_t4").strip() or "colab_t4"
DRIVE_FOLDER = os.environ.get("DRIVE_FOLDER", "").strip()
NOTEBOOK_NAME = os.environ.get("NOTEBOOK_NAME", "").strip()
CELLS_SPEC = os.environ.get("CELLS_SPEC", "all").strip() or "all"
GPU_TYPE = os.environ.get("GPU_TYPE", "T4").strip() or "T4"
HIGH_MEM = os.environ.get("HIGH_MEM", "false").strip().lower() == "true"
CELL_TIMEOUT = int(os.environ.get("CELL_TIMEOUT", "7200") or "7200")
RCLONE_CONF_PATH = os.environ["RCLONE_CONF_PATH"]
SYNC_SUBFOLDERS_RAW = os.environ.get("SYNC_SUBFOLDERS", "ALL").strip() or "ALL"
SYNC_INTERVAL_SEC = int(os.environ.get("SYNC_INTERVAL_SEC", "300") or "300")
RUN_ID = os.environ.get("RUN_ID", "").strip() or f"manual_{int(time.time())}"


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
    res = run_colab("exec", "-s", SESSION, "--timeout", "30", "-f", probe_py, check=False, capture=True)
    return res.returncode == 0 and "COLAB_ALIVE_OK" in (res.stdout or "")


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
        "is_fresh_vm": is_fresh_vm,
    }

    return f'''import base64
import datetime
import glob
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
CURRENT_REASON = "Initializing"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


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


def ping_main_colab_kernel():
    try:
        from jupyter_client import BlockingKernelClient
        cfiles = sorted(glob.glob("/root/.local/share/jupyter/runtime/kernel-*.json"))
        if not cfiles:
            return
        kc = BlockingKernelClient()
        kc.load_connection_file(cfiles[0])
        kc.start_channels()
        try:
            kc.execute("pass", silent=True, store_history=False)
        finally:
            kc.stop_channels()
    except Exception:
        pass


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
            print(f"[SNAPSHOT WARN] {{e}}", flush=True)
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
    last_ping = time.time()
    last_heavy = time.time()
    while not STOP_EVENT.wait(20):
        now = time.time()
        if now - last_ping >= 300:  # 5-min main-kernel keep-alive ping
            ping_main_colab_kernel()
            last_ping = now
        if now - last_lease >= 300:  # 5-min live notebook + audit + status push
            push_heavy = CFG["sync_interval_sec"] > 0 and (now - last_heavy) >= CFG["sync_interval_sec"]
            print(f"[5-MIN SYNC] Pushing live *_output.ipynb, logs, and status (heavy={{push_heavy}})...", flush=True)
            push_live_snapshot(nbformat_mod, nb, root, state="RUNNING", reason=CURRENT_REASON, push_outputs=push_heavy)
            last_lease = now
            if push_heavy:
                last_heavy = now


def main():
    with open(PID_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    os.environ["TQDM_DISABLE"] = "1"
    os.makedirs("/root/.config/rclone", exist_ok=True)
    if os.path.exists("/content/.rclone.conf"):
        shutil.copyfile("/content/.rclone.conf", "/root/.config/rclone/rclone.conf")
        os.chmod("/root/.config/rclone/rclone.conf", 0o600)

    if shutil.which("rclone") is None:
        subprocess.run("curl -fsSL https://rclone.org/install.sh | bash", shell=True, check=True)

    root = "/content/drive/MyDrive/" + CFG["drive_folder"]
    os.makedirs(root, exist_ok=True)
    os.environ["PYTHONPATH"] = root + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    write_and_push_status("RUNNING", "Syncing Drive files")
    print(f"[START] run_id={{CFG['run_id']}} folder={{CFG['drive_folder']}} nb={{CFG['notebook_name']}}", flush=True)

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

    # Ensure nbformat & nbclient exist (pre-installed on most Colab VMs)
    try:
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError, DeadKernelError
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbformat", "nbclient"], check=True)
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError, DeadKernelError

    # Auto-install optional requirements.txt once per VM boot
    req_path = os.path.join(root, "requirements.txt")
    req_marker = f"/tmp/.req_installed_{{CFG['drive_folder'].replace('/', '_')}}"
    if os.path.exists(req_path) and not os.path.exists(req_marker):
        print(f"[PIP] Installing {{req_path}}...", flush=True)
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
                print(f"[CELL START] {{step_msg}}", flush=True)
                with PUSH_LOCK:
                    write_and_push_status("RUNNING", step_msg)
                client.execute_cell(cell, cell_pos)
                if cell.cell_type == "code":
                    done_msg = f"Completed cell {{orig_idx}} ({{cell_pos + 1}}/{{total_cells}})"
                    print(f"[CELL DONE] {{done_msg}} — syncing outputs & *_output.ipynb to Drive...", flush=True)
                    push_live_snapshot(nbformat, nb, root, state="RUNNING", reason=done_msg, push_outputs=True)
    except DeadKernelError as e:
        final_state = "FAILED"
        final_reason = f"Child kernel died (likely RAM/CUDA OOM): {{e}}"
        print(f"[OOM/DEAD KERNEL] {{final_reason}}", flush=True)
    except CellExecutionError as e:
        final_state = "FAILED"
        final_reason = str(e)[:500]
        print(f"[CELL ERROR] {{final_reason}}", flush=True)
    except Exception as e:
        final_state = "FAILED"
        final_reason = f"{{type(e).__name__}}: {{e}}"
        traceback.print_exc()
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

        print("[FINAL PUSH] Pushing heavy outputs, *_output.ipynb, audit, and plots...", flush=True)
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
        print(f"[FINISHED] state={{final_state}} reason={{final_reason}}", flush=True)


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
    verify_colab_auth()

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
        busy_res = run_colab("exec", "-s", SESSION, "--timeout", "30", "-f", busy_py, check=False, capture=True)
        if "GPU_BUSY_PID=" in (busy_res.stdout or ""):
            raise RuntimeError(f"[GPU_BUSY] Another detached job is still running on '{SESSION}'. Wait or trigger KILL.")

    vm_exec_path = os.path.abspath("work/_vm_exec.py")
    with open(vm_exec_path, "w", encoding="utf-8") as f:
        f.write(build_vm_exec_script(selected_cells, is_fresh_vm=is_fresh_vm))

    if is_fresh_vm:
        run_colab("upload", "-s", SESSION, RCLONE_CONF_PATH, "/content/.rclone.conf")
    run_colab("upload", "-s", SESSION, nb_run, "/tmp/_run.ipynb")
    run_colab("upload", "-s", SESSION, vm_exec_path, "/tmp/_vm_exec.py")

    launch_py = os.path.abspath("work/_launch_detached.py")
    with open(launch_py, "w", encoding="utf-8") as f:
        f.write(
            "import subprocess, time\n"
            "log = open('/tmp/vm_run.log', 'w')\n"
            "p = subprocess.Popen(['python3', '-u', '/tmp/_vm_exec.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "time.sleep(2)\n"
            "rc = p.poll()\n"
            "if rc is not None:\n"
            "    log.close()\n"
            "    print(open('/tmp/vm_run.log').read(), flush=True)\n"
            "    raise RuntimeError(f'_vm_exec.py exited immediately with code {rc}')\n"
            "print(f'[LAUNCHED DETACHED] pid={p.pid}', flush=True)\n"
        )
    run_colab("exec", "-s", SESSION, "--timeout", "60", "-f", launch_py, check=True)
    print(f"[DONE LAUNCHING] run_id={RUN_ID} is now running detached on '{SESSION}'. GitHub Actions exiting.", flush=True)


if __name__ == "__main__":
    main()
