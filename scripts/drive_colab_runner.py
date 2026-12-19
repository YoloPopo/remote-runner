"""
Drive-backed Colab runner for GitHub Actions (zero manual drivemount).

Workflow:
1. Provisions a fresh Colab runtime (`gha_run`) via google-colab-cli (--auth=adc).
2. Uploads rclone.conf to the Colab VM, installs rclone, and syncs
   `gdrive:<DRIVE_FOLDER>` directly into `/content/drive/MyDrive/<DRIVE_FOLDER>`
   so existing notebooks work unchanged without interactive `colab drivemount`.
3. Executes `work/<NOTEBOOK_NAME>` end-to-end via `colab exec`.
4. Parses `work/<NOTEBOOK_NAME>_output.ipynb` into `work/cell_audit.json` with
   per-cell status, execution counts, stdout tails, and full error tracebacks.
5. Syncs updated `checkpoints`, `results`, `figures`, and `logs` from the Colab VM
   back to Google Drive (even if a cell failed, so checkpoints are preserved).
"""

import json
import os
import subprocess
import sys

CONFIG_PATH = os.path.abspath("work/colab_sessions.json")
SESSION = "gha_run"
DRIVE_FOLDER = os.environ["DRIVE_FOLDER"]
NOTEBOOK_NAME = os.environ["NOTEBOOK_NAME"]
GPU_TYPE = os.environ.get("GPU_TYPE", "T4")
HIGH_MEM = os.environ.get("HIGH_MEM", "false").lower() == "true"
CELL_TIMEOUT = os.environ.get("CELL_TIMEOUT", "1800")
RCLONE_CONF_PATH = os.environ["RCLONE_CONF_PATH"]
SYNC_SUBFOLDERS = [s.strip() for s in os.environ.get("SYNC_SUBFOLDERS", "data,checkpoints,results,figures,logs").split(",") if s.strip()]

NB_IN = os.path.abspath(os.path.join("work", NOTEBOOK_NAME))
NB_OUT = os.path.abspath(os.path.join("work", NOTEBOOK_NAME.replace(".ipynb", "_output.ipynb")))
AUDIT_OUT = os.path.abspath("work/cell_audit.json")


def run_colab(*args, check=True):
    cmd = ["colab", "--config", CONFIG_PATH, "--auth=adc", *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")
    return res.returncode


def sync_vm_drive(direction: str):
    """Sync between Google Drive (`gdrive:<DRIVE_FOLDER>`) and `/content/drive/MyDrive/<DRIVE_FOLDER>` on the Colab VM."""
    assert direction in ("pull", "push")
    subfolders_json = json.dumps(SYNC_SUBFOLDERS)
    script_path = os.path.abspath(f"work/_sync_{direction}.py")
    if direction == "pull":
        body = f"""
import os, shutil, subprocess
os.makedirs('/content/drive/MyDrive/{DRIVE_FOLDER}', exist_ok=True)
os.makedirs('/root/.config/rclone', exist_ok=True)
shutil.copyfile('/content/.rclone.conf', '/root/.config/rclone/rclone.conf')
os.chmod('/root/.config/rclone/rclone.conf', 0o600)
if shutil.which('rclone') is None:
    subprocess.run('curl -fsSL https://rclone.org/install.sh | bash', shell=True, check=True)
for sub in {subfolders_json}:
    dst = f'/content/drive/MyDrive/{DRIVE_FOLDER}/{{sub}}'
    os.makedirs(dst, exist_ok=True)
    print(f'[PULL] gdrive:{DRIVE_FOLDER}/{{sub}} -> {{dst}}', flush=True)
    subprocess.run(['rclone', 'copy', f'gdrive:{DRIVE_FOLDER}/{{sub}}', dst, '--transfers=8', '--checkers=16'], check=False)
print('[PULL DONE]', os.listdir('/content/drive/MyDrive/{DRIVE_FOLDER}'), flush=True)
"""
    else:
        push_subs = [s for s in SYNC_SUBFOLDERS if s != "data"]
        body = f"""
import os, subprocess
for sub in {json.dumps(push_subs)}:
    src = f'/content/drive/MyDrive/{DRIVE_FOLDER}/{{sub}}'
    if os.path.exists(src):
        print(f'[PUSH] {{src}} -> gdrive:{DRIVE_FOLDER}/{{sub}}', flush=True)
        subprocess.run(['rclone', 'copy', src, f'gdrive:{DRIVE_FOLDER}/{{sub}}', '--transfers=8', '--checkers=16'], check=False)
if os.path.exists('/content/.rclone.conf'):
    os.remove('/content/.rclone.conf')
print('[PUSH DONE]', flush=True)
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(body)
    run_colab("exec", "-s", SESSION, "--timeout", "900", "-f", script_path, check=(direction == "pull"))


def audit_notebook(nb_path: str) -> dict:
    report = {
        "notebook": NOTEBOOK_NAME,
        "output_exists": os.path.exists(nb_path),
        "total_code_cells": 0,
        "passed_cells": 0,
        "failed_cells": [],
        "unexecuted_cells": [],
        "cells": [],
    }
    if not os.path.exists(nb_path):
        return report

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    code_cells = [(i, c) for i, c in enumerate(nb.get("cells", [])) if c.get("cell_type") == "code"]
    report["total_code_cells"] = len(code_cells)

    for code_idx, (nb_idx, cell) in enumerate(code_cells, 1):
        ec = cell.get("execution_count")
        outputs = cell.get("outputs", [])
        errs = [o for o in outputs if o.get("output_type") == "error"]
        stdout_chunks = []
        for o in outputs:
            if o.get("output_type") == "stream":
                txt = o.get("text", "")
                stdout_chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
        stdout_tail = "".join(stdout_chunks)[-1500:]

        entry = {
            "code_cell_index": code_idx,
            "notebook_cell_index": nb_idx,
            "execution_count": ec,
            "status": "ok",
            "stdout_tail": stdout_tail,
        }
        if errs:
            err = errs[0]
            entry["status"] = "error"
            entry["ename"] = err.get("ename", "Error")
            entry["evalue"] = err.get("evalue", "")
            entry["traceback"] = err.get("traceback", [])[-25:]
            report["failed_cells"].append(entry)
        elif ec is None:
            entry["status"] = "not_executed"
            report["unexecuted_cells"].append(code_idx)
        else:
            report["passed_cells"] += 1
        report["cells"].append(entry)

    return report


def main():
    # 1. Provision fresh Colab runtime
    new_args = ["new", "-s", SESSION]
    if GPU_TYPE.lower() != "none":
        new_args += ["--gpu", GPU_TYPE]
    if HIGH_MEM:
        new_args.append("--high-mem")
    run_colab(*new_args)

    # 2. Upload rclone.conf and pull Drive workspace into /content/drive/MyDrive/<DRIVE_FOLDER>
    run_colab("upload", "-s", SESSION, RCLONE_CONF_PATH, "/content/.rclone.conf")
    sync_vm_drive("pull")

    # 3. Execute notebook end-to-end
    exec_rc = run_colab("exec", "-s", SESSION, "--timeout", CELL_TIMEOUT, "-f", NB_IN, check=False)

    # 4. Always push updated checkpoints/results/figures/logs back to Google Drive
    try:
        sync_vm_drive("push")
    except Exception as e:
        print(f"[WARN] Push sync failed: {e}", flush=True)

    # 5. Audit output notebook for structured Gemini debugging
    report = audit_notebook(NB_OUT)
    report["colab_exec_exit_code"] = exec_rc
    with open(AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n=== AUDIT SUMMARY: {report['passed_cells']}/{report['total_code_cells']} passed | "
        f"failed={len(report['failed_cells'])} | unexecuted={len(report['unexecuted_cells'])} ===",
        flush=True,
    )
    for fc in report["failed_cells"]:
        print(f"\n[FAIL] Code cell {fc['code_cell_index']} (nb idx {fc['notebook_cell_index']}): {fc['ename']}: {fc['evalue']}", flush=True)
        for line in fc["traceback"]:
            print(line, flush=True)

    if exec_rc != 0 or report["failed_cells"] or report["unexecuted_cells"] or not report["output_exists"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
