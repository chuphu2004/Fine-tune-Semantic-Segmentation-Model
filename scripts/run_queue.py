"""Run several notebook sessions back to back without anyone at the keyboard.

Each queue entry = one run of notebooks/train_gpu_local.ipynb with its parameter cell overridden (keys = variable
names of that cell). The executed notebook is saved after every cell to
<PROGRESS_DIR>/archive/<run>/train_gpu_local.executed.ipynb (README §0.3). Cell output is echoed to this console.

A failed attempt (kernel death, crash) is retried: src.train resumes from last.pt and finished steps are skipped.
A run that is done gets checkpoints/<run>/queue_done, so relaunching the queue (e.g. after a reboot) continues.
Runs offline (HF_HUB_OFFLINE=1, models already cached) and keeps Windows awake while it runs.

Usage: python scripts/run_queue.py configs/queue/<name>.yaml      Stop: Ctrl+C in this window.
"""
import ctypes
import os
import re
import sys
import time
from pathlib import Path

import nbformat
import psutil
import yaml
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_gpu_local.ipynb"
LOG = ROOT / "checkpoints" / "run_queue.log"
ATTEMPTS, RETRY_WAIT_S = 3, 120
PIPELINE = ("src.train", "src.evaluate", "src.visualize", "src.ensemble", "benchmark.py", "report_run.py",
            "update_leaderboard.py", "check_data.py")


def log(msg):
    line = f"[queue {time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_params(nb, params):
    """Replace `KEY = ...` lines of the parameter cell (the one defining RUN_NAME) with repr(value)."""
    cell = next(c for c in nb.cells if c.cell_type == "code" and "RUN_NAME = f" in c.source)
    src = cell.source
    for key, value in params.items():
        src, n = re.subn(rf"^{re.escape(key)} = .*$", lambda _: f"{key} = {value!r}", src, flags=re.M)
        assert n == 1, f"parameter {key} found {n} times in the parameter cell"
    cell.source = src
    return nb


def run_name(nb):
    ns = {}
    exec(next(c for c in nb.cells if c.cell_type == "code" and "RUN_NAME = f" in c.source).source, ns)
    return ns["RUN_NAME"], ns["PROGRESS_DIR"], ns["HW"]


def python_procs(*keys):
    """Other python processes whose command line has one of `keys` (not this process or its venv launcher).
    Matched on the executable name: a shell whose command line merely mentions python.exe and src.* is not one."""
    mine = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if p.info["pid"] not in mine and (p.info["name"] or "").lower().startswith("python") and any(k in cmd for k in keys):
            yield p


def kill_orphans():
    """Kill pipeline processes whose parent is gone (e.g. after a kernel death) -> pids still owned by a live parent."""
    live = []
    for p in python_procs(*PIPELINE):
        try:
            if p.parent() is None:
                log(f"killing orphan pid {p.pid}: {' '.join(p.cmdline())[:120]}")
                p.kill()
            else:
                live.append(p.pid)
        except psutil.NoSuchProcess:
            pass
    return live


def clear_strays():
    """No stray pipeline process before an attempt: orphans are killed, live ones (someone else's notebook) are
    waited for, so two trainings never share the GPU."""
    while live := kill_orphans():
        log(f"waiting for running pipeline processes {live} (another notebook?)")
        time.sleep(300)


class EchoClient(NotebookClient):
    """Echoes kernel output to the console; `[progress]` display updates are redrawn in place."""
    _in_place = False

    def process_message(self, msg, cell, cell_index):
        t, c = msg["msg_type"], msg["content"]
        text = (c.get("text") if t == "stream" else "\n".join(c.get("traceback", [])) + "\n" if t == "error"
                else (c.get("data") or {}).get("text/plain") if t in ("display_data", "update_display_data",
                                                                     "execute_result") else None)
        if text:
            if t == "update_display_data":
                sys.stdout.write("\r" + text.strip("'\n")[:200].ljust(120))
                self._in_place = True
            else:
                sys.stdout.write(("\n" if self._in_place else "") + (text if t != "display_data" else
                                                                      text.strip("'") + "\n"))
                self._in_place = False
            sys.stdout.flush()
        return super().process_message(msg, cell, cell_index)


def run_once(params):
    nb = set_params(nbformat.read(NOTEBOOK, as_version=4), params)
    name, progress_dir, hw = run_name(nb)
    out = ROOT / progress_dir / "archive" / name / "train_gpu_local.executed.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    client = EchoClient(nb, timeout=None, startup_timeout=180, kernel_name=nb.metadata.kernelspec.name,
                        resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.on_cell_executed = lambda **kw: nbformat.write(nb, out)
    try:
        client.execute()
    finally:
        nbformat.write(nb, out)
    return name


def main(queue_file):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.system("")  # enable ANSI colors of kernel tracebacks in the Windows console
    LOG.parent.mkdir(exist_ok=True)
    while others := [p.pid for p in python_procs("run_queue.py")]:  # a second queue starts after the first ends
        log(f"waiting for the running run_queue.py (pids {others}) to finish")
        time.sleep(300)
    os.environ.update(HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS|ES_SYSTEM_REQUIRED
    queue = yaml.safe_load(Path(queue_file).read_text(encoding="utf-8"))
    names = [run_name(set_params(nbformat.read(NOTEBOOK, as_version=4), p))[0] for p in queue]  # fail fast on typos
    log(f"queue {queue_file}: {names}")
    for params, name in zip(queue, names):
        done = ROOT / "checkpoints" / name / "queue_done"
        if done.exists():
            log(f"{name}: already done, skip")
            continue
        for attempt in range(1, ATTEMPTS + 1):
            clear_strays()
            log(f"{name}: attempt {attempt}/{ATTEMPTS}")
            try:
                run_once(params)
                done.parent.mkdir(parents=True, exist_ok=True)
                done.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")
                log(f"{name}: DONE")
                break
            except KeyboardInterrupt:
                log("stopped by Ctrl+C")
                for p in psutil.Process().children(recursive=True):  # kernel still alive
                    p.kill()
                kill_orphans()  # training child of an already closed kernel
                raise
            except Exception as e:  # kernel death, failed cell: retry, training resumes from last.pt
                last = (re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip().splitlines() or [""])[-1]
                log(f"{name}: attempt {attempt} FAILED: {type(e).__name__}: {last[:300]}")
                time.sleep(RETRY_WAIT_S)
        else:
            log(f"{name}: gave up after {ATTEMPTS} attempts, next run")
    log("queue finished")


if __name__ == "__main__":
    main(sys.argv[1])
