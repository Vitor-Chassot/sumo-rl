"""Functions to run the trainings and evaluations, shared by the reproduction scripts (reproduce.py, train_front.py and
evaluate_front.py): execution options of the command line, checks of the computer, folder lock, background execution,
progress log and tasks in parallel.

This file is not meant to be run. What is run (fronts, weights, seeds and protocol) is in config_fronts.py.
"""
import atexit
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from config_fronts import EXPECTED_SUMO, ROOT, SCRIPTS, rel

CONFLICT = 2  # exit code of train_front.py when the folder has models from another protocol
CHILD_ENV = {**os.environ, "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1"}  # for the child processes


# ---------------------------------------------------------------- time
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def duration(seconds):
    if seconds < 60:
        return f"{round(seconds)} s"
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


# ---------------------------------------------------------------- command line
def add_run_options(prs, parallel=True):
    g = prs.add_argument_group("execution")
    if parallel:
        g.add_argument("--parallel", type=int, default=default_parallel(),
                       help="How many processes at the same time (default: half of the CPU threads, "
                            f"{default_parallel()} here). Each one uses ~1 core and ~400 MB of RAM.")
        g.add_argument("--min-free-mb", type=int, default=500,
                       help="Only starts a process with at least this much free disk space; below it, waits "
                            "(default 500).")
    g.add_argument("--background", action="store_true",
                   help="Runs detached from the terminal (the terminal can be closed); the output goes to a log.")
    g.add_argument("--allow-suspend", action="store_true",
                   help="Does not prevent the computer from suspending when idle (by default, it does while running).")
    g.add_argument("--list", action="store_true", help="Only shows what would be done, without running anything.")


def default_parallel():
    """Half of the CPU threads (usually, the physical cores)."""
    return max(1, (os.cpu_count() or 2) // 2)


# ---------------------------------------------------------------- environment
def check_environment():
    """Checks SUMO_HOME and the SUMO version."""
    if "SUMO_HOME" not in os.environ:
        sys.exit("Set the SUMO_HOME variable (for example: export SUMO_HOME=/usr/share/sumo).")
    binary = Path(os.environ["SUMO_HOME"]) / "bin" / "sumo"
    binary = str(binary) if binary.exists() else shutil.which("sumo")
    if binary is None:
        sys.exit("Could not find the sumo program (neither in $SUMO_HOME/bin nor in PATH). Check the SUMO installation.")
    try:
        output = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Could not run SUMO ({error}). Check the installation.")
    version = re.search(r"sumo Version (\S+)|sumo (\d+\.\d+\.\d+)", output)
    version = next(v for v in version.groups() if v) if version else "?"
    if version != EXPECTED_SUMO:
        print(f"Warning: this SUMO is {version}; this work used {EXPECTED_SUMO}. Another version changes the "
              "simulation, and the numbers will not match the ones of this work exactly.", file=sys.stderr)


def warn_memory(parallel, gb_per_process=0.4):
    try:
        free_kb = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return
    if parallel * gb_per_process > free_kb / 2**20:
        print(f"Warning: {parallel} processes at the same time use ~{parallel * gb_per_process:.1f} GB of RAM, and "
              f"{free_kb / 2**20:.1f} GB are free. If memory runs out, everything gets very slow: use a lower "
              "--parallel.", file=sys.stderr)


def lock(folder):
    """Prevents two runs in the same folder at the same time (their files would get mixed). The lock goes away by itself
    when the process ends, even if it is interrupted."""
    try:
        import fcntl
    except ImportError:  # Windows: no lock
        return None
    folder.mkdir(parents=True, exist_ok=True)
    file = open(folder / ".in_use", "w")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Another run is already using {rel(folder)}. Wait for it to finish (or stop it) before starting one.")
    file.write(f"{os.getpid()}\n")
    file.flush()
    return file


def keep_awake(reason):
    """Prevents the computer from suspending when idle while the process runs (systemd-inhibit, on Linux). It does not
    prevent suspension when the laptop lid is closed."""
    if not shutil.which("systemd-inhibit"):
        print("Warning: without systemd-inhibit, suspension cannot be prevented; set the power options of the computer "
              "so that it does not suspend during the run.", file=sys.stderr)
        return None
    watcher = (f"import os, time\nwhile True:\n    try:\n        os.kill({os.getpid()}, 0)\n    except OSError:\n"
               f"        break\n    time.sleep(20)\n")  # the inhibitor ends by itself when this process ends
    try:
        proc = subprocess.Popen(["systemd-inhibit", "--what=idle:sleep", "--who=sumo-rl", f"--why={reason}",
                                 sys.executable, "-c", watcher], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
    except OSError:
        proc = None
    if proc is None or proc.poll() is not None:
        print("Warning: suspension could not be prevented; set the power options of the computer so that it does not "
              "suspend during the run.", file=sys.stderr)
        return None
    atexit.register(proc.terminate)
    return proc


def run_in_background(log):
    """Relaunches the script itself without --background, detached from the terminal: the terminal (and the session) can
    be closed without stopping the run. The output goes to the log."""
    arguments = [a for a in sys.argv[1:] if a != "--background"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as output:
        output.write(f"\n===== {now()} {Path(sys.argv[0]).name} {' '.join(arguments)}\n")
        output.flush()
        proc = subprocess.Popen([sys.executable, str(Path(sys.argv[0]).resolve()), *arguments],
                                stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=CHILD_ENV)
    print(f"Running in the background (process {proc.pid}). The terminal can be closed.\n"
          f"  Follow: tail -f {rel(log)}\n"
          f"  Stop:   kill -- -{proc.pid}\n"
          "After stopping, the same command continues from where it stopped.")


def prepare(args, folder, background_log, reason):
    """Common to the steps: background (relaunches and exits), folder lock and suspension inhibitor. Returns the lock
    (keep the reference until the end)."""
    if args.background:
        run_in_background(background_log)
        sys.exit(0)
    folder_lock = lock(folder)
    if not args.allow_suspend:
        keep_awake(reason)
    return folder_lock


# ---------------------------------------------------------------- parallel execution
_progress_lock = threading.Lock()
STOP = threading.Event()


def log_progress(folder, text):
    """Prints to the screen and appends to the progress.txt of the front."""
    line = f"{now()} {text}"
    with _progress_lock:
        print(line, flush=True)
        with open(folder / "progress.txt", "a") as f:
            f.write(line + "\n")


def wait_for_space(folder, min_free_mb, label):
    warned = False
    while not STOP.is_set() and shutil.disk_usage(folder).free / 2**20 < min_free_mb:
        if not warned:
            log_progress(folder, f"{label}: WAITING FOR DISK SPACE (less than {min_free_mb} MB free)")
            warned = True
        time.sleep(60)


@dataclass
class Task:
    label: str  # e.g. "training w80_20 seed 1"
    command: list  # the first item is a script (e.g. training/train_idqn.py), run with the same Python
    log: Path
    after: Optional[Callable] = None  # called only if the command succeeds


def command_line(command):
    """The command (a script of experiments/morl_vehicles_pedestrians and its arguments) as typed in the terminal, from
    the repository root."""
    parts = ["python3", str(rel(SCRIPTS / command[0]))]
    for a in map(str, command[1:]):
        if a.startswith("/"):
            a = str(rel(a))
        parts.append(f"'{a}'" if any(c in a for c in " +*?$") else a)
    return " ".join(parts)


def run_tasks(tasks, parallel, folder, min_free_mb):
    """Runs the tasks, up to `parallel` at the same time. Returns the labels of the ones that failed."""
    failures, done = [], [0]
    if not tasks:
        return failures
    (folder / "logs").mkdir(parents=True, exist_ok=True)

    def execute(t):
        wait_for_space(folder, min_free_mb, t.label)
        if STOP.is_set():
            return
        log_progress(folder, f"{t.label}: started")
        command = [sys.executable, str(SCRIPTS / t.command[0]), *map(str, t.command[1:])]
        start = time.time()
        with open(t.log, "a") as log:
            log.write(f"\n===== {now()} {command_line(t.command)}\n")
            log.flush()
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  cwd=ROOT, env=CHILD_ENV).returncode
        if code == 0 and t.after:
            try:
                t.after()
            except OSError as error:
                log_progress(folder, f"{t.label}: warning: {error}")
        with _progress_lock:
            done[0] += 1
            k = done[0]
        if code == 0:
            log_progress(folder, f"{t.label}: finished in {duration(time.time() - start)} [{k}/{len(tasks)}]")
        else:
            status = "INTERRUPTED" if STOP.is_set() else f"FAILED (code {code}; see {rel(t.log)})"
            log_progress(folder, f"{t.label}: {status} [{k}/{len(tasks)}]")
            failures.append(t.label)

    executor = ThreadPoolExecutor(max_workers=parallel)
    futures = [executor.submit(execute, t) for t in tasks]
    try:
        for future in as_completed(futures):
            future.result()
    except KeyboardInterrupt:
        STOP.set()
        print("\nStopping (wait for the processes to close)...", flush=True)
        executor.shutdown(wait=True, cancel_futures=True)
        sys.exit("Interrupted. Run the same command to continue: what has finished is skipped, and interrupted "
                 "trainings continue from the last checkpoint (every 10 episodes).")
    executor.shutdown()
    return failures
