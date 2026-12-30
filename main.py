"""Tesla P40 toggle, clock tuner and LLM runner.

Data flow
    GUI (never elevated by this app) -> worker thread -> nvidia-smi (reads)
    GPU changes -> one UAC prompt -> "main.py --smi-helper ..." -> nvidia-smi
    Runner -> llama-server, or "ollama serve" followed by an HTTP model load

Only the Python standard library is used, so there is nothing to pip install.
Keys: F5 refresh, Ctrl+B boost, Ctrl+Enter start, Ctrl+. stop.
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import namedtuple
from pathlib import Path

WINDOWS = sys.platform == "win32"
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
HELPER_FLAG = "--smi-helper"
HELPER_OK = 64          # set in the helper exit code when it ran to completion
MAX_HELPER_STEPS = 5
LOG_LINES = 2000
POLL_MS = 2000
WRITE_PATTERNS = {
    "-ac": r"\d{2,5},\d{2,5}",
    "-rac": None,
    "-pl": r"\d{2,4}(\.\d{1,2})?",
    "-e": r"[01]",
    "-pm": r"[01]",
}
QUERY_FIELDS = (
    "name", "uuid", "temperature.gpu", "power.draw", "power.limit",
    "power.default_limit", "power.min_limit", "power.max_limit",
    "clocks.current.graphics", "clocks.current.memory",
    "clocks.applications.graphics", "clocks.applications.memory",
    "clocks.default_applications.graphics",
    "clocks.default_applications.memory",
    "persistence_mode", "ecc.mode.current", "ecc.mode.pending",
)

Gpu = namedtuple("Gpu", "index name uuid")


# ---------------------------------------------------------------- pure logic
def is_admin() -> bool:
    if not WINDOWS:
        return hasattr(os, "geteuid") and os.geteuid() == 0
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def find_program(name: str) -> str | None:
    """Resolve to an absolute path without ever searching the current folder."""
    expanded = os.path.expandvars(name.strip().strip('"'))
    if not expanded:
        return None
    if os.path.dirname(expanded):
        path = os.path.abspath(expanded)
        return path if os.path.isfile(path) else None
    names = [expanded]
    if WINDOWS and not expanded.lower().endswith(".exe"):
        names.append(expanded + ".exe")
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        folder = folder.strip('"')
        if not os.path.isabs(folder):
            continue
        for candidate in names:
            path = os.path.join(folder, candidate)
            if os.path.isfile(path) and (WINDOWS or os.access(path, os.X_OK)):
                return path
    return None


def find_nvidia_smi() -> str | None:
    """On Windows only the protected install folders are trusted."""
    if not WINDOWS:
        return find_program("nvidia-smi")
    roots = (
        (os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
        (os.environ.get("ProgramFiles", r"C:\Program Files"),
         r"NVIDIA Corporation\NVSMI"),
    )
    for root, sub in roots:
        path = os.path.join(root, sub, "nvidia-smi.exe")
        if os.path.isfile(path):
            return path
    return None


def split_args(text: str) -> list[str]:
    """Split a command line, keeping quoted paths together."""
    text = text.strip()
    if not text:
        return []
    if not WINDOWS:
        return shlex.split(text)
    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    split.restype = ctypes.POINTER(ctypes.c_wchar_p)
    local_free = ctypes.windll.kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    count = ctypes.c_int()
    # The first token follows different quoting rules, so add a dummy one.
    argv = split("x " + text, ctypes.byref(count))
    if not argv:
        raise ValueError("Could not parse arguments")
    try:
        return [argv[i] for i in range(1, count.value)]
    finally:
        local_free(argv)


def parse_gpu_list(text: str) -> list[Gpu]:
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit() and parts[2].startswith("GPU-"):
            gpus.append(Gpu(*parts))
    return gpus


def is_p40(name: str) -> bool:
    return re.search(r"\bP40\b", name) is not None and "Quadro" not in name


def parse_query(line: str) -> dict[str, str] | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(QUERY_FIELDS):
        return None
    return dict(zip(QUERY_FIELDS, parts))


def as_float(value: str | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clocks_are_raised(info: dict[str, str]) -> bool:
    """True only when application clocks differ from the card's defaults."""
    for kind in ("graphics", "memory"):
        now = as_float(info.get(f"clocks.applications.{kind}"))
        default = as_float(info.get(f"clocks.default_applications.{kind}"))
        if now is not None and default is not None and now != default:
            return True
    return False


def max_supported_pair(text: str) -> tuple[int, int] | None:
    """Highest memory clock and the highest graphics clock listed under it."""
    pairs: dict[int, list[int]] = {}
    memory = None
    for line in text.splitlines():
        found = re.match(r"\s*(Memory|Graphics)\s*:\s*(\d+)\s*MHz", line)
        if not found:
            continue
        kind, value = found.group(1), int(found.group(2))
        if kind == "Memory":
            memory = value
            pairs.setdefault(value, [])
        elif memory is not None:
            pairs[memory].append(value)
    usable = [m for m, g in pairs.items() if g]
    if not usable:
        return None
    best = max(usable)
    return best, max(pairs[best])


def check_power(text: str, info: dict[str, str]) -> str:
    value = as_float(text.strip())
    if value is None or not re.fullmatch(WRITE_PATTERNS["-pl"], text.strip()):
        raise ValueError("Power limit must be a number of watts.")
    low = as_float(info.get("power.min_limit"))
    high = as_float(info.get("power.max_limit"))
    if low is not None and high is not None and not low <= value <= high:
        raise ValueError(f"This card accepts {low:g} to {high:g} W.")
    return text.strip()


def valid_step(step: list[str]) -> bool:
    if not step or step[0] not in WRITE_PATTERNS:
        return False
    pattern = WRITE_PATTERNS[step[0]]
    if pattern is None:
        return len(step) == 1
    return len(step) == 2 and re.fullmatch(pattern, step[1]) is not None


def run_capture(cmd: list[str], timeout: float = 20) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, encoding="utf-8", errors="replace",
            creationflags=NO_WINDOW, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, f"Error running {os.path.basename(cmd[0])}: {exc}"
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or "")).strip()


# ------------------------------------------------------------ elevated writes
def smi_helper(argv: list[str]) -> int:
    """Elevated entry point. Accepts only whitelisted nvidia-smi changes."""
    try:
        uuid, payload = argv
        steps = json.loads(payload)
        smi = find_nvidia_smi()
        if (not smi or not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid)
                or not 0 < len(steps) <= MAX_HELPER_STEPS
                or not all(valid_step(s) for s in steps)):
            return 1
        code, name = run_capture(
            [smi, "-i", uuid, "--query-gpu=name", "--format=csv,noheader"])
        if code != 0 or not is_p40(name):
            return 1
        result = HELPER_OK
        for bit, step in enumerate(steps):
            if run_capture([smi, "-i", uuid, *step])[0] != 0:
                result |= 1 << bit
        return result
    except (ValueError, TypeError):
        return 1


def run_elevated(params: list[str]) -> int | None:
    """Run this script elevated and wait. None means the prompt was declined."""
    from ctypes import wintypes

    class Info(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG),
            ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR),
            ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int),
            ("hInstApp", wintypes.HINSTANCE), ("lpIDList", ctypes.c_void_p),
            ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
            ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE),
            ("hProcess", wintypes.HANDLE),
        ]

    if not getattr(sys, "frozen", False):
        # -I keeps user environment variables and site packages out.
        params = ["-I", os.path.abspath(__file__), *params]
    info = Info()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = 0x00000040 | 0x00000100  # keep process handle, wait for DDE
    info.lpVerb = "runas"
    info.lpFile = sys.executable
    info.lpParameters = subprocess.list2cmdline(params)
    info.nShow = 0
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        return None
    kernel = ctypes.windll.kernel32
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    code = wintypes.DWORD(1)
    try:
        kernel.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
        kernel.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
    finally:
        kernel.CloseHandle(info.hProcess)
    return code.value


def apply_steps(smi: str, uuid: str, steps: list[list[str]], log) -> list[bool]:
    """Apply GPU changes and return one success flag per step."""
    if not all(valid_step(s) for s in steps):
        raise ValueError("Unsupported GPU setting")
    for step in steps:
        log(f"> nvidia-smi -i {uuid} {' '.join(step)}")
    if WINDOWS and not is_admin():
        code = run_elevated([HELPER_FLAG, uuid, json.dumps(steps)])
        if code is None:
            log("Administrator prompt was declined. Nothing changed.")
            return [False] * len(steps)
        if not code & HELPER_OK:
            log("The administrator helper failed. Nothing is confirmed.")
            return [False] * len(steps)
        results = [not code & (1 << bit) for bit in range(len(steps))]
    else:
        results = []
        for step in steps:
            code, out = run_capture([smi, "-i", uuid, *step])
            if out:
                log(out)
            results.append(code == 0)
    for step, ok in zip(steps, results):
        log(f"  {' '.join(step)}: {'OK' if ok else 'FAILED'}")
    return results


# ------------------------------------------------------------- runner command
def build_launch(cfg: dict[str, str], gpu_uuid: str | None,
                 base_env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Return (command, extra environment) for the selected backend."""
    ollama = cfg["backend"] == "Ollama"
    exe = cfg["exe"].strip() or ("ollama" if ollama else "llama-server")
    host = cfg["host"].strip() or "127.0.0.1"
    port = cfg["port"].strip() or ("11434" if ollama else "8080")
    ctx = cfg["ctx"].strip() or "8192"
    ngl = cfg["ngl"].strip() or "99"
    if not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError("Port must be 1 to 65535.")
    if not ctx.isdigit() or not (ngl.isdigit() or ngl in {"auto", "all"}):
        raise ValueError("Context and layers must be numbers.")
    extra: dict[str, str] = {}
    if gpu_uuid:
        extra["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    if ollama:
        if cfg["kv_k"] not in {"f16", "q8_0", "q4_0"}:
            raise ValueError("Ollama KV cache must be f16, q8_0 or q4_0.")
        shown_host = f"[{host}]" if ":" in host else host
        extra.update({
            "OLLAMA_HOST": f"{shown_host}:{port}",
            "OLLAMA_FLASH_ATTENTION": "0" if cfg["fa"] == "off" else "1",
            "OLLAMA_KV_CACHE_TYPE": cfg["kv_k"],
            "OLLAMA_CONTEXT_LENGTH": ctx,
        })
        for item in split_args(cfg["ollama_env"]):
            key, sep, value = item.partition("=")
            if not sep or not key.startswith("OLLAMA_"):
                raise ValueError("Ollama extras must look like OLLAMA_NAME=value.")
            extra[key] = value
        return [exe, "serve"], extra
    model = cfg["model"].strip()
    if not model:
        raise ValueError("Choose a GGUF model first.")
    if "LLAMA_API_KEY" not in base_env and cfg.get("api_key"):
        extra["LLAMA_API_KEY"] = cfg["api_key"]
    cmd = [exe, "--host", host, "--port", port, "-m", model, "-ngl", ngl,
           "-c", ctx, "-fa", cfg["fa"], "-ctk", cfg["kv_k"], "-ctv", cfg["kv_v"]]
    return cmd + split_args(cfg["llama_args"]), extra


def is_loopback(host: str) -> bool:
    host = host.strip().lower()
    return host in {"", "localhost", "::1"} or host.startswith("127.")


def client_address(host: str, port: str) -> str:
    host = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://{f'[{host}]' if ':' in host else host}:{port}"


def server_answers(url: str) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        opener.open(url, timeout=1).close()
        return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


def load_ollama_model(url: str, model: str) -> None:
    body = json.dumps({"model": model, "keep_alive": -1, "stream": False})
    request = urllib.request.Request(
        url + "/api/generate", body.encode("utf-8"),
        {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open(request, timeout=900).close()


def stop_tree(proc: subprocess.Popen) -> None:
    """Stop the server and any child processes it started."""
    if proc.poll() is not None:
        return
    if WINDOWS:
        taskkill = os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        run_capture([taskkill, "/PID", str(proc.pid), "/T", "/F"], timeout=10)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


# -------------------------------------------------------------------- settings
def settings_path() -> Path:
    base = os.environ.get("APPDATA") or os.path.join(Path.home(), ".config")
    return Path(base) / "P40Tuner" / "settings.json"


def load_settings(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)}


def save_settings(path: Path, data: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, path)


# ------------------------------------------------------------------------- GUI
import tkinter as tk  # noqa: E402  (kept below the headless logic)
from tkinter import filedialog, messagebox, scrolledtext, ttk  # noqa: E402

SAVED = {
    "backend": "llama.cpp", "llama_exe": "llama-server", "ollama_exe": "ollama",
    "llama_model": "", "ollama_model": "qwen3:8b", "host": "127.0.0.1",
    "llama_port": "8080", "ollama_port": "11434", "ngl": "99", "ctx": "8192",
    "fa": "on", "kv_k": "q8_0", "kv_v": "q8_0", "llama_args": "--jinja",
    "ollama_env": "", "mem_clock": "", "gfx_clock": "", "power": "",
    "warn_temp": "80", "gpu_uuid": "",
}


class P40TunerApp(tk.Tk):
    def __init__(self, config_file: Path | None = None) -> None:
        super().__init__()
        self.title("Tesla P40 Toggle, Clock Tuner & LLM Runner")
        self.geometry("900x760")
        self.minsize(820, 640)
        self.config_file = config_file or settings_path()
        stored = load_settings(self.config_file)
        self.vars = {key: tk.StringVar(value=stored.get(key, default))
                     for key, default in SAVED.items()}
        if self.vars["backend"].get() not in {"llama.cpp", "Ollama"}:
            self.vars["backend"].set("llama.cpp")
        self.api_key_var = tk.StringVar()   # never written to disk
        self.gpu_choice = tk.StringVar()
        self.persistence_var = tk.BooleanVar()
        self.ecc_var = tk.BooleanVar()
        self.clocks_var = tk.BooleanVar()
        self.status_var = tk.StringVar(value="Looking for a Tesla P40...")
        self.runner_status_var = tk.StringVar(value="Stopped")

        self.smi = find_nvidia_smi()
        self.gpus: list[Gpu] = []
        self.info: dict[str, str] = {}
        self.power_filled_for: str | None = None
        self.proc: subprocess.Popen | None = None
        self.gpu_busy = False
        self.poll_pending = False
        self.closing = False
        self.gpu_buttons: list[tk.Widget] = []
        self.ui_queue: queue.Queue = queue.Queue()
        self.jobs: queue.Queue = queue.Queue()

        self._build_ui()
        self._bind_keys()
        for var in (*self.vars.values(), self.api_key_var):
            var.trace_add("write", lambda *_: self._update_preview())
        self._on_backend_change()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        threading.Thread(target=self._worker, daemon=True).start()
        self.after(50, self._drain_ui)
        self.discover()
        self.after(POLL_MS, self._poll)

    # ---- threading: only the main thread touches Tk
    def _worker(self) -> None:
        while True:
            job, done = self.jobs.get()
            try:
                result, error = job(), None
            except Exception as exc:  # reported in the window, never swallowed
                result, error = None, exc
            self.ui_queue.put(lambda d=done, r=result, e=error: d(r, e))

    def _drain_ui(self) -> None:
        for _ in range(200):
            try:
                action = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            action()
        if not self.closing:
            self.after(50, self._drain_ui)

    def _gpu_log(self, text: str) -> None:
        self.ui_queue.put(lambda: self._append(self.log, text))

    def _run_log(self, text: str) -> None:
        self.ui_queue.put(lambda: self._append(self.llm_log, text))

    @staticmethod
    def _append(widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", text.rstrip() + "\n")
        extra = int(widget.index("end-1c").split(".")[0]) - LOG_LINES
        if extra > 0:
            widget.delete("1.0", f"{extra + 1}.0")
        widget.see("end")
        widget.configure(state="disabled")

    # ---- layout
    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 5}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        mode = ("Running as Administrator: the model server inherits it"
                if is_admin() else "Admin is requested only for GPU changes")
        ttk.Label(top, text=mode).pack(side="left")
        ttk.Button(top, text="Refresh (F5)", command=self.discover).pack(side="right")
        self.gpu_box = ttk.Combobox(top, textvariable=self.gpu_choice,
                                    state="readonly", width=34)
        self.gpu_box.pack(side="right", padx=6)
        self.gpu_box.bind("<<ComboboxSelected>>", self._on_gpu_selected)
        ttk.Label(top, text="GPU:").pack(side="right")

        telemetry = ttk.LabelFrame(self, text="Telemetry (every 2 seconds)")
        telemetry.pack(fill="x", **pad)
        self.telem_label = ttk.Label(telemetry, text="No data", font="TkFixedFont",
                                     justify="left")
        self.telem_label.pack(side="left", padx=10, pady=6)
        ttk.Entry(telemetry, textvariable=self.vars["warn_temp"], width=4).pack(
            side="right", padx=(2, 10))
        ttk.Label(telemetry, text="Warn at C:").pack(side="right")
        self.temp_warning = ttk.Label(self, foreground="#b00020")
        self.temp_warning.pack(anchor="w", padx=12)

        book = ttk.Notebook(self)
        book.pack(fill="both", expand=True, **pad)
        gpu_tab, llm_tab = ttk.Frame(book), ttk.Frame(book)
        book.add(gpu_tab, text="GPU Tuner", underline=0)
        book.add(llm_tab, text="LLM Launch Profiles", underline=0)
        book.enable_traversal()
        self._build_gpu_tab(gpu_tab)
        self._build_llm_tab(llm_tab)
        ttk.Label(self, textvariable=self.status_var).pack(
            anchor="w", padx=12, pady=(0, 6))

    def _gpu_button(self, widget: tk.Widget) -> tk.Widget:
        self.gpu_buttons.append(widget)
        widget.state(["disabled"])
        return widget

    def _build_gpu_tab(self, parent: ttk.Frame) -> None:
        pad = {"padx": 10, "pady": 5}
        box = ttk.LabelFrame(parent, text="Settings")
        box.pack(fill="x", **pad)
        row = 0
        if not WINDOWS:  # persistence mode does not exist on Windows
            self._gpu_button(ttk.Checkbutton(
                box, text="Persistence mode", variable=self.persistence_var,
                command=self.toggle_persistence)).grid(
                    row=row, column=0, sticky="w", **pad)
            row += 1
        power = ttk.Frame(box)
        power.grid(row=row, column=0, sticky="w", **pad)
        ttk.Label(power, text="Power limit (W):").pack(side="left")
        ttk.Entry(power, textvariable=self.vars["power"], width=7).pack(
            side="left", padx=6)
        self._gpu_button(ttk.Button(
            power, text="Apply", command=self.apply_power_limit)).pack(side="left")
        self.power_hint = ttk.Label(box, text="")
        self.power_hint.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        clocks = ttk.Frame(box)
        clocks.grid(row=row, column=0, sticky="w", **pad)
        self._gpu_button(ttk.Checkbutton(
            clocks, text="Raised application clocks", variable=self.clocks_var,
            command=self.toggle_clocks)).pack(side="left")
        for label, key in (("Mem:", "mem_clock"), ("Gfx:", "gfx_clock")):
            ttk.Label(clocks, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(clocks, textvariable=self.vars[key], width=6).pack(side="left")
        self._gpu_button(ttk.Button(
            clocks, text="Detect max", command=self.detect_max_clocks)).pack(
                side="left", padx=6)

        row += 1
        self._gpu_button(ttk.Checkbutton(
            box, text="ECC memory", variable=self.ecc_var,
            command=self.toggle_ecc)).grid(row=row, column=0, sticky="w", **pad)
        self.ecc_hint = ttk.Label(box, text="Takes effect after a reboot")
        self.ecc_hint.grid(row=row, column=1, sticky="w", **pad)

        presets = ttk.Frame(parent)
        presets.pack(fill="x", **pad)
        self._gpu_button(ttk.Button(
            presets, text="LLM boost (Ctrl+B)", command=self.apply_llm_boost)).pack(
                side="left", padx=(0, 8))
        self._gpu_button(ttk.Button(
            presets, text="Restore clocks and power", command=self.reset_defaults)
        ).pack(side="left")
        ttk.Label(presets, text="ECC is left as it is").pack(side="left", padx=8)

        frame = ttk.LabelFrame(parent, text="nvidia-smi log")
        frame.pack(fill="both", expand=True, **pad)
        self.log = scrolledtext.ScrolledText(
            frame, height=10, font="TkFixedFont", state="disabled")
        self.log.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_llm_tab(self, parent: ttk.Frame) -> None:
        pad = {"padx": 6, "pady": 4}
        cfg = ttk.LabelFrame(parent, text="Launch profile")
        cfg.pack(fill="x", padx=10, pady=5)
        cfg.columnconfigure(5, weight=1)

        def label(text: str, row: int, column: int) -> ttk.Label:
            widget = ttk.Label(cfg, text=text)
            widget.grid(row=row, column=column, sticky="w", **pad)
            return widget

        def combo(key: str, values: list[str], row: int, column: int,
                  state: str = "readonly") -> ttk.Combobox:
            widget = ttk.Combobox(cfg, textvariable=self.vars[key], values=values,
                                  state=state, width=9)
            widget.grid(row=row, column=column, sticky="w", **pad)
            return widget

        label("Backend:", 0, 0)
        combo("backend", ["llama.cpp", "Ollama"], 0, 1).bind(
            "<<ComboboxSelected>>", self._on_backend_change)
        label("Flash attn:", 0, 2)
        combo("fa", ["on", "auto", "off"], 0, 3)
        label("KV K / V:", 0, 4)
        kv = ttk.Frame(cfg)
        kv.grid(row=0, column=5, sticky="w")
        values = ["f16", "q8_0", "q4_0", "q5_0", "q5_1"]
        self.kv_k_box = ttk.Combobox(kv, textvariable=self.vars["kv_k"],
                                     state="readonly", width=7, values=values)
        self.kv_v_box = ttk.Combobox(kv, textvariable=self.vars["kv_v"],
                                     state="readonly", width=7, values=values)
        self.kv_k_box.pack(side="left", padx=2)
        self.kv_v_box.pack(side="left", padx=2)

        label("Executable:", 1, 0)
        self.exe_entry = ttk.Entry(cfg)
        self.exe_entry.grid(row=1, column=1, columnspan=5, sticky="ew", **pad)
        ttk.Button(cfg, text="Browse", command=self._browse_exe).grid(
            row=1, column=6, **pad)
        self.model_label = label("GGUF model:", 2, 0)
        self.model_entry = ttk.Entry(cfg)
        self.model_entry.grid(row=2, column=1, columnspan=5, sticky="ew", **pad)
        self.model_button = ttk.Button(cfg, text="Browse", command=self._browse_model)
        self.model_button.grid(row=2, column=6, **pad)

        label("Layers:", 3, 0)
        self.ngl_entry = ttk.Entry(cfg, textvariable=self.vars["ngl"], width=10)
        self.ngl_entry.grid(row=3, column=1, sticky="w", **pad)
        label("Context:", 3, 2)
        ttk.Entry(cfg, textvariable=self.vars["ctx"], width=10).grid(
            row=3, column=3, sticky="w", **pad)
        label("Host : Port:", 3, 4)
        hp = ttk.Frame(cfg)
        hp.grid(row=3, column=5, sticky="w")
        ttk.Entry(hp, textvariable=self.vars["host"], width=15).pack(side="left")
        ttk.Label(hp, text=":").pack(side="left", padx=2)
        self.port_entry = ttk.Entry(hp, width=7)
        self.port_entry.pack(side="left")

        self.extra_label = label("Extra args:", 4, 0)
        self.extra_entry = ttk.Entry(cfg)
        self.extra_entry.grid(row=4, column=1, columnspan=6, sticky="ew", **pad)
        label("API key:", 5, 0)
        self.key_entry = ttk.Entry(cfg, textvariable=self.api_key_var, show="*")
        self.key_entry.grid(row=5, column=1, columnspan=3, sticky="ew", **pad)
        ttk.Label(cfg, text="llama.cpp only, not saved").grid(
            row=5, column=4, columnspan=2, sticky="w", **pad)

        preview = ttk.LabelFrame(parent, text="Command and environment preview")
        preview.pack(fill="x", padx=10, pady=5)
        self.preview = tk.Text(preview, height=4, font="TkFixedFont", wrap="word",
                               state="disabled")
        self.preview.pack(fill="x", padx=6, pady=6)

        actions = ttk.Frame(parent)
        actions.pack(fill="x", padx=10, pady=5)
        self.start_button = ttk.Button(
            actions, text="Start (Ctrl+Enter)", command=self.start_llm)
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(
            actions, text="Stop (Ctrl+.)", command=self.stop_llm, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 6))
        self._gpu_button(ttk.Button(
            actions, text="Boost P40 + start", command=self.boost_and_start)).pack(
                side="left")
        ttk.Label(actions, textvariable=self.runner_status_var).pack(side="right")

        frame = ttk.LabelFrame(parent, text="Runner log")
        frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.llm_log = scrolledtext.ScrolledText(
            frame, height=8, font="TkFixedFont", state="disabled")
        self.llm_log.pack(fill="both", expand=True, padx=6, pady=6)

    def _bind_keys(self) -> None:
        self.bind("<F5>", lambda _e: self.discover())
        self.bind("<Control-b>", lambda _e: self.apply_llm_boost())
        self.bind("<Control-Return>", lambda _e: self.start_llm())
        self.bind("<Control-period>", lambda _e: self.stop_llm())

    # ---- runner form
    def _prefix(self) -> str:
        return "ollama" if self.vars["backend"].get() == "Ollama" else "llama"

    def _on_backend_change(self, _event=None) -> None:
        prefix = self._prefix()
        ollama = prefix == "ollama"
        self.exe_entry.configure(textvariable=self.vars[f"{prefix}_exe"])
        self.model_entry.configure(textvariable=self.vars[f"{prefix}_model"])
        self.port_entry.configure(textvariable=self.vars[f"{prefix}_port"])
        self.extra_entry.configure(
            textvariable=self.vars["ollama_env" if ollama else "llama_args"])
        self.model_label.configure(text="Model tag:" if ollama else "GGUF model:")
        self.extra_label.configure(text="Extra env:" if ollama else "Extra args:")
        self.model_button.configure(state="disabled" if ollama else "normal")
        self.ngl_entry.configure(state="disabled" if ollama else "normal")
        self.key_entry.configure(state="disabled" if ollama else "normal")
        self.kv_v_box.configure(state="disabled" if ollama else "readonly")
        allowed = ["f16", "q8_0", "q4_0"] + ([] if ollama else ["q5_0", "q5_1"])
        self.kv_k_box.configure(values=allowed)
        if self.vars["kv_k"].get() not in allowed:
            self.vars["kv_k"].set("q8_0")
        self._update_preview()

    def _form(self) -> dict[str, str]:
        prefix = self._prefix()
        cfg = {key: var.get() for key, var in self.vars.items()}
        cfg.update(exe=cfg[f"{prefix}_exe"], model=cfg[f"{prefix}_model"],
                   port=cfg[f"{prefix}_port"], api_key=self.api_key_var.get())
        return cfg

    def _selected_gpu(self) -> Gpu | None:
        index = self.gpu_box.current()
        return self.gpus[index] if 0 <= index < len(self.gpus) else None

    def _target_uuid(self) -> str | None:
        gpu = self._selected_gpu()
        return gpu.uuid if gpu and is_p40(gpu.name) else None

    def _update_preview(self) -> None:
        try:
            cmd, env = build_launch(self._form(), self._target_uuid(), os.environ)
            if "LLAMA_API_KEY" in env:
                env["LLAMA_API_KEY"] = "********"
            text = "ENV: " + " ".join(f"{k}={v}" for k, v in env.items())
            text += "\nCMD: " + subprocess.list2cmdline(cmd)
            if self._prefix() == "ollama":
                text += f"\nTHEN: load {self.vars['ollama_model'].get()}"
        except ValueError as exc:
            text = str(exc)
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", text)
        self.preview.configure(state="disabled")

    def _browse_exe(self) -> None:
        path = filedialog.askopenfilename(
            title="Select executable",
            filetypes=[("Executables", "*.exe"), ("All files", "*.*")])
        if path:
            self.vars[f"{self._prefix()}_exe"].set(path)

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select GGUF model",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")])
        if path:
            self.vars["llama_model"].set(path)

    # ---- GPU discovery and telemetry
    def discover(self) -> None:
        if self.gpu_busy:
            return
        self.smi = find_nvidia_smi()
        if not self.smi:
            self._no_gpu("nvidia-smi was not found. Install the NVIDIA driver.")
            return
        cmd = [self.smi, "--query-gpu=index,name,uuid", "--format=csv,noheader"]
        self.jobs.put((lambda: run_capture(cmd), self._discovered))

    def _no_gpu(self, message: str) -> None:
        self.gpus, self.info = [], {}
        self.gpu_box.configure(values=[])
        self.gpu_choice.set("")
        self.telem_label.configure(text="No data")
        self.temp_warning.configure(text="")
        self._enable_gpu(False)
        self.status_var.set(message)

    def _discovered(self, result, error) -> None:
        if error or result[0] != 0:
            self._no_gpu("GPU query failed. See the log.")
            self._append(self.log, str(error or result[1]))
            return
        self.gpus = parse_gpu_list(result[1])
        self.gpu_box.configure(
            values=[f"{g.index}: {g.name} ({g.uuid[:12]})" for g in self.gpus])
        saved = self.vars["gpu_uuid"].get()
        p40s = [i for i, g in enumerate(self.gpus) if is_p40(g.name)]
        if not p40s:
            self._no_gpu("No Tesla P40 found. GPU changes are disabled.")
            return
        chosen = next((i for i in p40s if self.gpus[i].uuid == saved), p40s[0])
        self.gpu_box.current(chosen)
        self._on_gpu_selected()

    def _on_gpu_selected(self, _event=None) -> None:
        gpu = self._selected_gpu()
        self.info = {}
        self.telem_label.configure(text="No data")
        self.temp_warning.configure(text="")
        if not self._target_uuid():
            self._enable_gpu(False)
            self.status_var.set("Not a Tesla P40. GPU changes are disabled.")
            self._update_preview()
            return
        if self.vars["gpu_uuid"].get() != gpu.uuid:
            for key in ("power", "mem_clock", "gfx_clock"):
                self.vars[key].set("")
            self.vars["gpu_uuid"].set(gpu.uuid)
        self.status_var.set(f"Selected {gpu.name}")
        self._update_preview()
        # Queued ahead of telemetry, so clocks are filled before buttons enable.
        if not (self.vars["mem_clock"].get() or self.vars["gfx_clock"].get()):
            self.detect_max_clocks(only_if_empty=True)
        self.refresh_status()

    def _query_job(self, uuid: str):
        cmd = [self.smi, "-i", uuid, "--query-gpu=" + ",".join(QUERY_FIELDS),
               "--format=csv,noheader,nounits"]
        return lambda: (uuid, *run_capture(cmd))

    def refresh_status(self) -> None:
        uuid = self._target_uuid()
        if uuid and not self.poll_pending:
            self.poll_pending = True
            self.jobs.put((self._query_job(uuid), self._show_status))

    def _poll(self) -> None:
        if not self.gpu_busy:
            self.refresh_status()
        if not self.closing:
            self.after(POLL_MS, self._poll)

    def _show_status(self, result, error) -> None:
        """Update telemetry. Leaves the status line alone on success."""
        self.poll_pending = False
        if result and result[0] != self._target_uuid():
            return
        lines = result[2].splitlines() if result and result[1] == 0 else []
        info = parse_query(lines[0]) if lines else None
        if not info:
            self.info = {}
            self._enable_gpu(False)
            self.telem_label.configure(text="Telemetry unavailable")
            self.temp_warning.configure(text="Temperature is not being monitored")
            return
        self.info = info
        self._enable_gpu(not self.gpu_busy)
        self.telem_label.configure(text=(
            f"{info['name']} | {info['temperature.gpu']} C | "
            f"{info['power.draw']}/{info['power.limit']} W\n"
            f"Clocks: {info['clocks.current.memory']} mem / "
            f"{info['clocks.current.graphics']} gfx MHz | "
            f"ECC: {info['ecc.mode.current']}"))
        temp = as_float(info["temperature.gpu"])
        limit = as_float(self.vars["warn_temp"].get()) or 80
        self.temp_warning.configure(
            text=f"HOT: {temp:g} C. Check the P40 airflow."
            if temp is not None and temp >= limit else "")
        self.persistence_var.set(info["persistence_mode"] == "Enabled")
        pending = info["ecc.mode.pending"]
        self.ecc_var.set(pending == "Enabled")
        self.ecc_hint.configure(
            text="Change pending: reboot to apply"
            if pending != info["ecc.mode.current"] else "Takes effect after a reboot")
        self.clocks_var.set(clocks_are_raised(info))
        low, high = info["power.min_limit"], info["power.max_limit"]
        self.power_hint.configure(text=f"Card range: {low} to {high} W")
        # Fill the default once per card, never while the user is editing.
        if self.power_filled_for != result[0]:
            self.power_filled_for = result[0]
            if not self.vars["power"].get():
                self.vars["power"].set(info["power.default_limit"])

    def _enable_gpu(self, enabled: bool) -> None:
        for widget in self.gpu_buttons:
            widget.state(["!disabled" if enabled else "disabled"])

    # ---- GPU changes
    def _change(self, steps: list[list[str]], title: str, then=None) -> None:
        uuid = self._target_uuid()
        if not uuid or not self.info or self.gpu_busy:
            self.status_var.set("No Tesla P40 is ready. Nothing changed.")
            return
        self.gpu_busy = True
        self._enable_gpu(False)
        self.status_var.set(f"{title}: working...")
        smi = self.smi

        def done(result, error) -> None:
            self.gpu_busy = False
            if error:
                self._append(self.log, f"Error: {error}")
                result = [False] * len(steps)
            failed = [s[0] for s, ok in zip(steps, result) if not ok]
            ok = not failed
            self.status_var.set(
                f"{title}: done" if ok
                else f"{title}: FAILED ({', '.join(failed)}). See the log.")
            self._enable_gpu(True)
            self.refresh_status()
            if then:
                then(ok)

        self.jobs.put((lambda: apply_steps(smi, uuid, steps, self._gpu_log), done))

    def _power_value(self) -> str | None:
        try:
            return check_power(self.vars["power"].get(), self.info)
        except ValueError as exc:
            messagebox.showwarning("Invalid power limit", str(exc))
            return None

    def _clock_step(self) -> list[str] | None:
        mem = self.vars["mem_clock"].get().strip()
        gfx = self.vars["gfx_clock"].get().strip()
        step = ["-ac", f"{mem},{gfx}"]
        if valid_step(step):
            return step
        messagebox.showwarning("Clocks needed", "Press Detect max, or enter both clocks.")
        return None

    def toggle_persistence(self) -> None:
        flag = "1" if self.persistence_var.get() else "0"
        self._change([["-pm", flag]], "Persistence mode")

    def apply_power_limit(self) -> None:
        watts = self._power_value()
        if watts:
            self._change([["-pl", watts]], "Power limit")

    def toggle_clocks(self) -> None:
        if not self.clocks_var.get():
            self._change([["-rac"]], "Restore default clocks")
            return
        step = self._clock_step()
        if step:
            self._change([step], "Raise clocks")
        else:
            self.clocks_var.set(False)

    def toggle_ecc(self) -> None:
        enable = self.ecc_var.get()
        word = "Enable" if enable else "Disable"
        if not messagebox.askyesno(
                "Change ECC", f"{word} ECC? It applies after a reboot."):
            self.ecc_var.set(not enable)
            return
        self._change([["-e", "1" if enable else "0"]], f"{word} ECC (reboot needed)")

    def detect_max_clocks(self, only_if_empty: bool = False) -> None:
        uuid = self._target_uuid()
        if not uuid:
            return
        cmd = [self.smi, "-i", uuid, "-q", "-d", "SUPPORTED_CLOCKS"]

        def done(result, error) -> None:
            pair = None
            if result and result[0] == 0 and uuid == self._target_uuid():
                pair = max_supported_pair(result[1])
            if not pair:
                self.status_var.set("Could not detect supported clocks.")
                return
            if only_if_empty and (self.vars["mem_clock"].get()
                                  or self.vars["gfx_clock"].get()):
                return
            self.vars["mem_clock"].set(str(pair[0]))
            self.vars["gfx_clock"].set(str(pair[1]))
            self.status_var.set(f"Detected {pair[0]} mem / {pair[1]} gfx MHz")

        self.jobs.put((lambda: run_capture(cmd), done))

    def apply_llm_boost(self, then=None) -> None:
        if not self.info:
            self.status_var.set("No Tesla P40 is ready. Nothing changed.")
            return
        watts, clocks = self._power_value(), self._clock_step()
        if not watts or not clocks:
            return
        steps = [["-pl", watts], clocks]
        if not WINDOWS:
            steps.insert(0, ["-pm", "1"])
        self._change(steps, "LLM boost", then)

    def reset_defaults(self) -> None:
        steps = [["-rac"]]
        default = self.info.get("power.default_limit", "")
        if valid_step(["-pl", default]):
            steps.append(["-pl", default])
            self.vars["power"].set(default)
        if not WINDOWS:
            steps.append(["-pm", "0"])
        self._change(steps, "Restore clocks and power")

    # ---- runner
    def boost_and_start(self) -> None:
        def after_boost(ok: bool) -> None:
            if ok or messagebox.askyesno(
                    "Boost failed", "Start the model server without the boost?"):
                self.start_llm()

        self.apply_llm_boost(after_boost)

    def start_llm(self) -> None:
        if str(self.start_button.cget("state")) == "disabled":
            return
        cfg = self._form()
        uuid = self._target_uuid()
        try:
            cmd, env_extra = build_launch(cfg, uuid, os.environ)
        except ValueError as exc:
            messagebox.showwarning("Check the profile", str(exc))
            return
        exe = find_program(cmd[0])
        if not exe:
            messagebox.showwarning(
                "Not found", f"Could not find {cmd[0]}. Use Browse to select it.")
            return
        cmd[0] = exe
        ollama = cfg["backend"] == "Ollama"
        key = not ollama and (cfg["api_key"] or os.environ.get("LLAMA_API_KEY"))
        if not is_loopback(cfg["host"]) and not key and not messagebox.askyesno(
                "Open to the network",
                "Other devices can reach this server with no API key. Continue?"):
            return
        if is_admin() and not messagebox.askyesno(
                "Running as Administrator",
                "The model server will run as Administrator. Continue?"):
            return
        if not uuid:
            self._append(self.llm_log,
                         "Warning: no P40 selected; the runner picks the GPU.")
        url = client_address(cfg["host"].strip(), cfg["port"].strip() or "11434")
        if ollama and server_answers(url):
            messagebox.showwarning(
                "Ollama is already running",
                "Quit the running Ollama first, or these settings will not apply.")
            return
        self._append(self.llm_log, "> " + subprocess.list2cmdline(cmd))
        try:
            proc = subprocess.Popen(
                cmd, env={**os.environ, **env_extra}, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", bufsize=1,
                creationflags=NO_WINDOW)
        except OSError as exc:
            self._append(self.llm_log, f"Failed to start: {exc}")
            self.runner_status_var.set("Error")
            return
        self.proc = proc
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.runner_status_var.set(f"Running (PID {proc.pid})")
        threading.Thread(target=self._stream, args=(proc,), daemon=True).start()
        if ollama and cfg["model"].strip():
            threading.Thread(target=self._load_model,
                             args=(proc, url, cfg["model"].strip()),
                             daemon=True).start()

    def _stream(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            self._run_log(line)
        code = proc.wait()
        self._run_log(f"[Process exited with code {code}]")
        self.ui_queue.put(lambda: self._stopped(proc, code))

    def _load_model(self, proc: subprocess.Popen, url: str, model: str) -> None:
        for _ in range(60):
            if proc.poll() is not None:
                return
            if server_answers(url):
                break
            time.sleep(0.5)
        self._run_log(f"Loading {model}...")
        try:
            load_ollama_model(url, model)
            self._run_log(f"{model} is loaded and ready.")
        except OSError as exc:
            self._run_log(
                f"Could not load {model}: {exc}. Try: ollama pull {model}")

    def _stopped(self, proc: subprocess.Popen, code: int) -> None:
        if proc is not self.proc:
            return
        self.proc = None
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.runner_status_var.set(f"Stopped (exit code {code})")

    def stop_llm(self) -> None:
        proc = self.proc
        if proc:
            self._append(self.llm_log, "[Stopping...]")
            threading.Thread(target=stop_tree, args=(proc,), daemon=True).start()

    def _on_close(self) -> None:
        self.closing = True
        if self.proc:
            stop_tree(self.proc)
        try:
            save_settings(self.config_file,
                          {k: v.get() for k, v in self.vars.items()})
        except OSError as exc:
            messagebox.showwarning("Settings not saved", str(exc))
        self.destroy()


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == HELPER_FLAG:
        return smi_helper(sys.argv[2:])
    P40TunerApp().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
