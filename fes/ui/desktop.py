# Mode B interface - the desktop application.
"""A single workspace showing the input, the whole process, and the result.

The screen is laid out so that the three questions a user actually has are
answered without navigating anywhere:

    what did I put in, and what came out    the pair of large images at the top
    what did the system do to it            the process strip beneath them
    what do the numbers mean                the readings panel on the right

An earlier version split those across separate tabs, so the input and the
result were never visible together and the process was never visible as one
thing. Object detection and video remain separate views because they are
different tasks rather than steps of this one.

Parameters that change the method's decisions are exposed as controls along
the bottom, so their effect can be seen immediately rather than reasoned about.
"""

import os
import queue
import threading

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    TK_AVAILABLE = True
except ImportError:                     # headless environment
    TK_AVAILABLE = False

import cv2
import numpy as np

from .. import pipeline
from ..config import DEFAULT_CONFIG, TUNABLE_CONTROLS, PipelineConfig
from ..evaluation import groundtruth, metrics
from ..reporting import report
from ..shared import dataset, detection
from ..shared.calibration import calibrate

BG = "#0F172A"
PANEL = "#1E293B"
PANEL2 = "#273449"
INK = "#E2E8F0"
MUTE = "#94A3B8"
ACCENT = "#38BDF8"
GOOD = "#22C55E"
WARN = "#F97316"
BAD = "#EF4444"

# What each setting does, shown by the "What do these mean?" button. Kept
# beside the interface that offers them rather than only in the README, so the
# person changing a value can find out what it changes.
_SETTING_HELP = {
    "gabor_kernel":
        "Width of the Gabor filter window, in pixels. It must be odd, so it "
        "has a centre pixel, and it must be wide enough to hold at least one "
        "ridge and its neighbouring valley - which is why the smallest "
        "offered is 7 and not 3. Larger spans more ridges: steadier on noisy "
        "prints, but it starts imposing a ridge flow of its own.",
    "gabor_sigma":
        "Width of the Gaussian envelope inside that window. Small keeps the "
        "filter local and faithful; large averages over more of the "
        "neighbourhood, which resists noise but is more willing to invent a "
        "ridge where none was.",
    "block_size":
        "Side of the square block the orientation and ridge spacing are "
        "measured over, in pixels. Small follows tight curvature near the "
        "core but is noisier; large is steadier but smooths that curvature "
        "away.",
    "denoise_strength":
        "Strength of the non-local means filter. At the lowest setting the "
        "value is chosen automatically from the noise measured in the image, "
        "which is the default. Raise it to clean a very noisy print at the "
        "cost of fine detail.",
    "segment_grow":
        "How far the detected print outline is pushed outward, in pixels. "
        "The block measurements lose part of a block at the edge, so a little "
        "growth recovers the faint periphery; too much lets background in, "
        "and background gets enhanced into ridges that were never there.",
    "unrecoverable_amplitude":
        "How weak the ridge signal may be before an area is declared beyond "
        "recovery and left blank. Raise it to be stricter and blank more; "
        "lower it to attempt more, at the risk of drawing ridges on no "
        "evidence.",
}


class PipelineApp:
    """The application window."""

    def __init__(self, root):
        self.root = root
        root.title("Fingerprint Enhancement System - BMDS2133 (Mode B)")
        root.geometry("1320x900")
        root.minsize(1100, 760)
        root.configure(bg=BG)

        self.status = tk.StringVar(value="Select a fingerprint image to begin.")
        self.out_dir = os.path.abspath("outputs")
        os.makedirs(self.out_dir, exist_ok=True)

        self.events = queue.Queue()
        self._image_path = None
        self._result = None
        self._scores = None
        self._batch = []
        self._foreground = None
        self._objects = []
        self._reference = None
        self._tunables = DEFAULT_CONFIG.tunables
        self._sliders = {}
        self._video_stop = False
        self._rerun_job = None
        self._busy = False
        self._pending = False

        self._style()
        self._build()
        root.after(120, self._drain)

    # ------------------------------------------------------------ styling ---

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTE,
                        padding=(16, 8), font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab", background=[("selected", ACCENT)],
                  foreground=[("selected", "#082F49")])
        style.configure("A.TButton", background=ACCENT, foreground="#082F49",
                        font=("Segoe UI Semibold", 10), borderwidth=0,
                        padding=(14, 7))
        style.map("A.TButton", background=[("active", "#7DD3FC")])
        style.configure("G.TButton", background=PANEL2, foreground=INK,
                        borderwidth=0, padding=(12, 6))
        style.map("G.TButton", background=[("active", "#334155")])
        style.configure("TCombobox", fieldbackground=PANEL2,
                        background=PANEL2, foreground=INK)
        style.configure("W.Horizontal.TScale", background=PANEL)

    # ------------------------------------------------------------- layout ---

    def _build(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(header, text="Fingerprint Enhancement System", bg=BG, fg=INK,
                 font=("Segoe UI Semibold", 16)).pack(side="left")
        tk.Label(header, text="orientation and frequency Gabor method, "
                 "after Hong, Wan and Jain (1998)", bg=BG, fg=MUTE,
                 font=("Segoe UI", 9)).pack(side="left", padx=12)

        bar = tk.Frame(self.root, bg=PANEL)
        bar.pack(fill="x", padx=16)
        row = tk.Frame(bar, bg=PANEL)
        row.pack(fill="x", padx=10, pady=8)
        ttk.Button(row, text="Select image", style="A.TButton",
                   command=self.pick_image).pack(side="left")
        ttk.Button(row, text="Select folder", style="G.TButton",
                   command=self.pick_folder).pack(side="left", padx=6)
        self.batch_box = ttk.Combobox(row, width=24, state="readonly")
        self.batch_box.pack(side="left", padx=6)
        self.batch_box.bind("<<ComboboxSelected>>", self._pick_from_batch)
        self.info = tk.Label(row, text="No image loaded.", bg=PANEL, fg=MUTE,
                             font=("Segoe UI", 9))
        self.info.pack(side="left", padx=10)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=8)
        self._tab_workspace()
        self._tab_detection()
        self._tab_video()

        footer = tk.Frame(self.root, bg=PANEL)
        footer.pack(fill="x", side="bottom")
        tk.Label(footer, textvariable=self.status, bg=PANEL, fg=MUTE,
                 anchor="w", font=("Segoe UI", 9)).pack(fill="x", padx=12,
                                                        pady=5)

    def _tab_workspace(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Workspace")

        # The settings sit at the top and stay put. Putting them underneath
        # the images meant adjusting one, scrolling up to see the effect, and
        # scrolling back down for the next adjustment.
        self._build_settings(tab)

        body = tk.Frame(tab, bg=BG)
        body.pack(fill="both", expand=True)

        right = tk.Frame(body, bg=PANEL, width=270)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)
        tk.Label(right, text="READINGS", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI Semibold", 9)).pack(anchor="w", padx=12,
                                                     pady=(10, 2))
        self.readings = tk.Frame(right, bg=PANEL)
        self.readings.pack(fill="both", expand=True, padx=4)
        tk.Label(self.readings, text="Load an image to see the readings.",
                 bg=PANEL, fg=MUTE, font=("Segoe UI", 9),
                 wraplength=240).pack(padx=10, pady=10)

        # Everything else scrolls, so nothing can end up unreachable on a
        # short window.
        canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(body, orient="vertical",
                                  command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=BG)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfigure(window, width=e.width))
        self._bind_wheel(canvas)

        tk.Label(inner, text="INPUT  —  what went in", bg=BG, fg=ACCENT,
                 font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=6,
                                                     pady=(6, 2))
        self.input_view = tk.Label(inner, bg=BG)
        self.input_view.pack(anchor="w", padx=4)

        tk.Label(inner, text="OUTPUT  —  what the system produced",
                 bg=BG, fg=GOOD, font=("Segoe UI Semibold", 8)).pack(
                     anchor="w", padx=6, pady=(10, 2))
        tk.Label(inner, text="The enhanced greyscale is the enhancement "
                 "itself, used for matching and for the PSNR and SSIM "
                 "figures. The binary ridge map is derived from it and "
                 "isolates the ridge structures.", bg=BG, fg=MUTE,
                 font=("Segoe UI", 8), wraplength=520,
                 justify="left").pack(anchor="w", padx=6, pady=(0, 3))
        self.output_view = tk.Label(inner, bg=BG)
        self.output_view.pack(anchor="w", padx=4)

        tk.Label(inner, text="THE COMPLETE PROCESS", bg=BG, fg=ACCENT,
                 font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=6,
                                                     pady=(10, 2))
        self.process_view = tk.Label(inner, bg=BG)
        self.process_view.pack(anchor="w", padx=4, pady=(0, 6))

        tk.Label(inner, text="IS THE RESULT FAITHFUL?", bg=BG, fg=ACCENT,
                 font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=6,
                                                     pady=(6, 2))
        self.check_view = tk.Label(inner, bg=BG)
        self.check_view.pack(anchor="w", padx=4)
        self.check_note = tk.Label(inner, text="", bg=BG, fg=MUTE,
                                   font=("Segoe UI", 8), wraplength=700,
                                   justify="left")
        self.check_note.pack(anchor="w", padx=6, pady=(2, 10))

    def _bind_wheel(self, canvas):
        """Scroll the canvas with the wheel while the pointer is over it."""
        def on_wheel(event):
            step = -1 if getattr(event, "delta", 0) > 0 else 1
            if getattr(event, "num", None) == 4:
                step = -1
            elif getattr(event, "num", None) == 5:
                step = 1
            canvas.yview_scroll(step, "units")
            return "break"

        for widget in (canvas,):
            widget.bind("<Enter>", lambda _e: (
                canvas.bind_all("<MouseWheel>", on_wheel),
                canvas.bind_all("<Button-4>", on_wheel),
                canvas.bind_all("<Button-5>", on_wheel)))
            widget.bind("<Leave>", lambda _e: (
                canvas.unbind_all("<MouseWheel>"),
                canvas.unbind_all("<Button-4>"),
                canvas.unbind_all("<Button-5>")))

    def _build_settings(self, parent):
        controls = tk.Frame(parent, bg=PANEL)
        controls.pack(fill="x", pady=(0, 6))

        head = tk.Frame(controls, bg=PANEL)
        head.pack(fill="x", padx=10, pady=(6, 0))
        tk.Label(head, text="SETTINGS", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI Semibold", 8)).pack(side="left")
        tk.Label(head, text="the result updates as you change a value",
                 bg=PANEL, fg=MUTE,
                 font=("Segoe UI", 8)).pack(side="left", padx=8)
        ttk.Button(head, text="What do these mean?", style="G.TButton",
                   command=self.explain_settings).pack(side="left", padx=4)
        ttk.Button(head, text="Reset", style="G.TButton",
                   command=self.reset_settings).pack(side="right")
        ttk.Button(head, text="Open output folder", style="G.TButton",
                   command=self.open_output_folder).pack(side="right", padx=6)
        ttk.Button(head, text="Export PDF", style="G.TButton",
                   command=self.export_pdf).pack(side="right")
        ttk.Button(head, text="Save results", style="A.TButton",
                   command=self.save_results).pack(side="right", padx=6)

        grid = tk.Frame(controls, bg=PANEL)
        grid.pack(fill="x", padx=10, pady=(2, 6))
        for index, spec in enumerate(TUNABLE_CONTROLS):
            self._stepper(grid, spec, index // 3, index % 3)

        self.out_label = tk.Label(controls, text="Output: " + self.out_dir,
                                  bg=PANEL, fg=MUTE, font=("Segoe UI", 8))
        self.out_label.pack(anchor="w", padx=10, pady=(0, 6))

    def _stepper(self, parent, spec, row, column):
        """One setting, adjusted by a minus and a plus button.

        Stepping beats dragging here: every one of these settings moves in
        defined increments - the Gabor kernel must stay odd, the block size
        moves in eights - and a slider cannot express that, nor can it be set
        to an exact value reliably.
        """
        attribute, label, low, high, step, is_int = spec
        holder = tk.Frame(parent, bg=PANEL)
        holder.grid(row=row, column=column, sticky="ew", padx=6, pady=2)
        parent.grid_columnconfigure(column, weight=1)

        tk.Label(holder, text=label, bg=PANEL, fg=MUTE, font=("Segoe UI", 8),
                 width=18, anchor="w").pack(side="left")

        readout = tk.Label(holder, bg=PANEL2, fg=INK, font=("Consolas", 9),
                           width=6, anchor="center")

        def snap(value):
            """Clamp to the range and tidy floating-point drift.

            The value is NOT re-snapped to a multiple of the step. Every range
            starts on its own grid, so stepping from a valid value stays
            valid, and re-snapping fought the odd-kernel rule: rounding 15 to
            the nearest multiple of two gave 16, which the rule then pushed to
            17, so the odd sizes in between were unreachable and the top of
            the range could not be left.
            """
            value = max(low, min(high, value))
            if is_int:
                value = int(round(value))
                if attribute == "gabor_kernel" and value % 2 == 0:
                    value -= 1          # the kernel needs a centre pixel
            else:
                value = round(value, 3)
            return max(low, min(high, value))

        def show(stored):
            readout.config(text="auto" if stored is None else f"{stored:g}")
            minus.config(state=("disabled" if stored is not None
                                and stored <= low else "normal"))
            plus.config(state=("disabled" if stored is not None
                               and stored >= high else "normal"))

        def nudge(direction):
            current = getattr(self._tunables, attribute)
            base = low if current is None else current
            stored = snap(base + direction * step)
            # Zero denoising means "decide from the image", the default.
            if attribute == "denoise_strength" and stored <= low:
                stored = None
            show(stored)
            if getattr(self._tunables, attribute) != stored:
                self._tunables = self._tunables.replace(**{attribute: stored})
                self._schedule_rerun()

        minus = ttk.Button(holder, text="−", width=2, style="G.TButton",
                           command=lambda: nudge(-1))
        plus = ttk.Button(holder, text="+", width=2, style="G.TButton",
                          command=lambda: nudge(+1))
        plus.pack(side="right", padx=(3, 0))
        readout.pack(side="right", padx=3, ipady=1)
        minus.pack(side="right")

        show(getattr(self._tunables, attribute))
        self._sliders[attribute] = (show, spec)

    def _tab_detection(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Object detection")
        self.detection_view = tk.Label(tab, bg=BG)
        self.detection_view.pack(fill="both", expand=True, padx=8, pady=8)
        self.detection_note = tk.Label(tab, text="", bg=BG, fg=MUTE,
                                       font=("Segoe UI", 9), wraplength=1100)
        self.detection_note.pack(pady=4)

    def _tab_video(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Video")
        panel = tk.Frame(tab, bg=PANEL)
        panel.pack(fill="x", padx=8, pady=8)
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x", padx=10, pady=8)

        tk.Label(row, text="Source", bg=PANEL, fg=MUTE,
                 font=("Segoe UI", 9)).pack(side="left")
        self.video_src = tk.StringVar(value="0")
        tk.Entry(row, textvariable=self.video_src, width=38, bg=PANEL2,
                 fg=INK, insertbackground=INK,
                 relief="flat").pack(side="left", padx=8, ipady=4)
        ttk.Button(row, text="Camera", style="G.TButton",
                   command=lambda: self.video_src.set("0")).pack(side="left")
        ttk.Button(row, text="Video file...", style="G.TButton",
                   command=self.pick_video_file).pack(side="left", padx=6)
        ttk.Button(row, text="Image folder...", style="G.TButton",
                   command=self.pick_video_folder).pack(side="left")

        row2 = tk.Frame(panel, bg=PANEL)
        row2.pack(fill="x", padx=10, pady=(0, 8))
        self.video_fast = tk.BooleanVar(value=True)
        tk.Checkbutton(row2, text="Fast mode (reduced resolution)",
                       variable=self.video_fast, bg=PANEL, fg=INK,
                       selectcolor=PANEL2, activebackground=PANEL,
                       activeforeground=INK,
                       font=("Segoe UI", 9)).pack(side="left")
        self.video_btn = ttk.Button(row2, text="Start", style="A.TButton",
                                    command=self.start_video)
        self.video_btn.pack(side="left", padx=10)
        self.video_stop_btn = ttk.Button(row2, text="Stop", style="G.TButton",
                                         command=self.stop_video,
                                         state="disabled")
        self.video_stop_btn.pack(side="left")

        self.video_view = tk.Label(tab, bg=BG)
        self.video_view.pack(fill="both", expand=True, padx=8, pady=6)
        tk.Label(tab, text="A camera index (0) or a video file is a genuine "
                 "stream. An image folder is assembled into a clip as a "
                 "fallback for demonstrating per-frame processing when no "
                 "camera is available. The measured frame rate is drawn on "
                 "each frame.", bg=BG, fg=MUTE, font=("Segoe UI", 9),
                 wraplength=1100).pack(pady=4)

    # -------------------------------------------------------- file loading ---

    def pick_image(self):
        path = filedialog.askopenfilename(
            title="Select a fingerprint image",
            filetypes=[("Images", "*.bmp *.png *.tif *.jpg"), ("All", "*.*")])
        if path:
            self._image_path = path
            self._run()

    def pick_folder(self):
        folder = filedialog.askdirectory(title="Select a folder of images")
        if not folder:
            return
        extensions = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
        found = sorted(os.path.join(directory, name)
                       for directory, _, files in os.walk(folder)
                       for name in files
                       if name.lower().endswith(extensions))
        self._batch = [p for p in found if dataset.is_in_scope(p)]
        skipped = len(found) - len(self._batch)

        self.batch_box["values"] = [os.path.basename(p) for p in self._batch]
        message = f"Loaded {len(self._batch)} noise-degraded images."
        if skipped:
            message += (f" Skipped {skipped} structurally damaged images "
                        "(person15 onward), outside the scope of noise "
                        "enhancement.")
        self.status.set(message)
        if self._batch:
            self.batch_box.current(0)
            self._image_path = self._batch[0]
            self._run()

    def _pick_from_batch(self, _event):
        index = self.batch_box.current()
        if 0 <= index < len(self._batch):
            self._image_path = self._batch[index]
            self._run()

    # ------------------------------------------------------------- running ---

    def _config(self):
        return PipelineConfig(calibration=DEFAULT_CONFIG.calibration,
                              detection=DEFAULT_CONFIG.detection,
                              tunables=self._tunables)

    def _schedule_rerun(self):
        """Re-run shortly after the last adjustment.

        Dragging a slider fires continuously, and one pass of the pipeline
        costs about half a second, so each movement is not run directly.
        The run is deferred until the slider has been still briefly and then
        performed on a worker thread, which keeps the window responsive while
        still reflecting the change without the user having to ask for it.
        """
        if not self._image_path:
            return
        if self._rerun_job is not None:
            self.root.after_cancel(self._rerun_job)
        self._rerun_job = self.root.after(180, self._run_async)

    def _run_async(self):
        self._rerun_job = None
        if not self._image_path:
            return
        if self._busy:
            self._pending = True            # coalesce into the running pass
            return
        self._busy = True
        self.status.set("Updating...")
        path, cfg = self._image_path, self._config()
        threading.Thread(target=self._pipeline_worker, args=(path, cfg),
                         daemon=True).start()

    def _pipeline_worker(self, path, cfg):
        try:
            result = pipeline.run_file(path, cfg, want_stages=True)
            truth = self._ground_truth(path, result["input"].shape)
            scores = (metrics.evaluate(result, truth[0], truth[1], truth[2])
                      if truth else None)
            # The clean reference is shown as well as scored against, so that
            # what the numbers compare to is visible rather than implied.
            reference = truth[2] if truth else None
            self.events.put(("result", (path, result, scores, reference)))
        except Exception as error:
            self.events.put(("run_error", str(error)))

    def _ground_truth(self, path, shape):
        """Ground truth from the clean twin, when one can be located."""
        reference = dataset.find_reference_for(path)
        if reference is None:
            return None
        info = dataset.parse_image_name(path)
        try:
            clean = dataset.read_raw(reference)
        except FileNotFoundError:
            return None
        clean = calibrate(clean, DEFAULT_CONFIG.calibration)["image"]
        if clean.shape != shape:
            clean = cv2.resize(clean, (shape[1], shape[0]))
        level = info.get("level", "Simple")
        mask, ridges = groundtruth.for_level(clean, level)
        rotated = groundtruth.rotate(
            clean, groundtruth.LEVEL_ROTATION.get(level, 0.0),
            border_value=255)
        return mask, ridges, rotated

    def _run(self):
        path = self._image_path
        if not path:
            return
        self.status.set("Running the pipeline...")
        self._run_async()

    def _apply_result(self, path, result, scores, reference=None):
        """Show a finished run. Called on the main thread from the queue."""
        self._result = result
        self._scores = scores
        self._reference = reference
        info = dataset.parse_image_name(path)
        self.info.config(
            text=f"{os.path.basename(path)}   ·   "
                 f"{info.get('level', 'unknown')} level", fg=INK)
        self._render_workspace(result)
        self._render_detection(result)
        self.status.set(f"Done: {os.path.basename(path)}")

    # ----------------------------------------------------------- rendering ---

    # OpenCV colours are BGR, so these are the palette values reversed.
    _BGR_PANEL = (59, 41, 30)          # PANEL  #1E293B
    _BGR_BG = (42, 23, 15)             # BG     #0F172A
    _BGR_INK = (240, 232, 226)         # INK    #E2E8F0
    _BGR_MUTE = (184, 163, 148)        # MUTE   #94A3B8

    def _fit(self, image, size):
        """Resize onto a canvas of the given size, preserving aspect ratio."""
        target_w, target_h = size
        height, width = image.shape[:2]
        scale = min(target_w / width, target_h / height)
        resized = cv2.resize(image, (max(int(width * scale), 1),
                                     max(int(height * scale), 1)),
                             interpolation=cv2.INTER_AREA)
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        canvas = np.full((target_h, target_w, 3), self._BGR_BG,
                         np.uint8)
        y = (target_h - resized.shape[0]) // 2
        x = (target_w - resized.shape[1]) // 2
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        return canvas

    # One size for the two main images, one for every process step, so the
    # panels line up and none of them is cropped.
    _MAIN_PANEL = (235, 275)
    _STEP_PANEL = (150, 175)

    def _captioned(self, image, title, caption=None, size=None):
        size = size or self._STEP_PANEL
        panel = self._fit(image, size)
        bar = 34 if caption else 22
        panel = cv2.copyMakeBorder(panel, 0, bar, 0, 0, cv2.BORDER_CONSTANT,
                                   value=self._BGR_PANEL)
        cv2.putText(panel, title, (6, size[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, self._BGR_INK, 1,
                    cv2.LINE_AA)
        if caption:
            # Truncate by the panel's actual width rather than a fixed count,
            # so a caption is never cut off mid-word by a narrower panel.
            limit = max(int((size[0] - 12) / 5.6), 8)
            text = (caption if len(caption) <= limit
                    else caption[:limit - 1].rstrip() + "...")
            cv2.putText(panel, text, (6, size[1] + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, self._BGR_MUTE, 1,
                        cv2.LINE_AA)
        return cv2.copyMakeBorder(panel, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                                  value=self._BGR_BG)

    def _show(self, label, image, size):
        try:
            from PIL import Image, ImageTk
            picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            picture.thumbnail(size)
            photo = ImageTk.PhotoImage(picture)
            label.configure(image=photo, text="")
            label.image = photo
        except Exception:
            label.configure(text="[preview unavailable]", fg=MUTE)

    def _rows(self, rows):
        """Stack rows of panels, padding short rows so the edges line up."""
        width = max(sum(panel.shape[1] for panel in row) for row in rows)
        stacked = []
        for row in rows:
            band = np.hstack(row)
            if band.shape[1] < width:
                band = cv2.copyMakeBorder(
                    band, 0, 0, 0, width - band.shape[1],
                    cv2.BORDER_CONSTANT, value=self._BGR_BG)
            stacked.append(band)
        return np.vstack(stacked)

    def _render_workspace(self, result):
        size = self._MAIN_PANEL
        # The input sits beside the clean reference, so the degraded capture
        # and what it should look like can be compared directly; the two
        # outputs sit beneath them, against that pair.
        top = [self._captioned(result["input"], "INPUT",
                               "the image as captured", size)]
        if self._reference is not None:
            # Captioned plainly because it is NOT an input to the enhancement:
            # the system never sees it while producing the result, it is only
            # what the result is afterwards measured against.
            top.append(self._captioned(
                self._reference, "CLEAN REFERENCE",
                "scoring only, not used to enhance", size))
        bottom = [
            self._captioned(result["enhanced"], "ENHANCED (GREYSCALE)",
                            "the enhancement, for matching", size),
            self._captioned(result["binary"], "BINARY RIDGE MAP",
                            "ridges isolated, for features", size)]
        top_band = np.hstack(top)
        bottom_band = np.hstack(bottom)
        self._show(self.input_view, top_band,
                   (top_band.shape[1], top_band.shape[0]))
        self._show(self.output_view, bottom_band,
                   (bottom_band.shape[1], bottom_band.shape[0]))

        # The faithfulness check belongs in the application, not only in the
        # exported report; it was appearing in the PDF alone.
        overlay, agreement = pipeline.validation_overlay(result)
        panel = self._captioned(
            overlay, "RIDGE VALIDATION",
            f"{agreement:.0f}% of drawn ridges are supported", size)
        self._show(self.check_view, panel, (panel.shape[1], panel.shape[0]))
        self.check_note.config(
            text=f"Green: the enhanced ridge follows a genuine ridge in the "
                 f"input.   Red: no support in the input.   "
                 f"Supported: {agreement:.0f}%.",
            fg=(GOOD if agreement >= 80 else WARN))

        panels = [self._captioned(image, title, caption, self._STEP_PANEL)
                  for title, image, caption in result["stages"]]
        strip = np.hstack(panels)
        self._show(self.process_view, strip, (strip.shape[1], strip.shape[0]))
        self._render_readings(result)

    def _render_readings(self, result):
        for widget in self.readings.winfo_children():
            widget.destroy()

        stats = result["region_stats"]
        pixel_mm = result["calibration"]["pixel_size_mm"]
        groups = [
            ("Ridge structure", [
                ("Ridge spacing",
                 f"{result['wavelength']:.1f} px "
                 f"({result['wavelength'] * pixel_mm:.2f} mm)", INK),
                ("Measured directly",
                 f"{result['frequency_valid_pct']:.0f}% of blocks", INK),
            ]),
            ("Image quality", [
                ("Noise level",
                 f"sigma {result['noise_sigma']:.1f}", INK),
                ("Impulse repaired",
                 f"{result['impulse_pct']:.1f}% of pixels", INK),
            ]),
            ("Print region", [
                ("Coverage",
                 f"{stats['print_coverage_pct']:.0f}% of frame", INK),
                ("Well-defined",
                 f"{stats['well_defined_pct']:.0f}% of print", GOOD),
                ("Recoverable",
                 f"{stats['recoverable_pct']:.0f}% of print", WARN),
                ("Unrecoverable",
                 f"{stats.get('unrecoverable_pct', 0):.0f}% of print", MUTE),
                ("Verdict",
                 "ACCEPTED" if stats["accepted"] else "REJECTED",
                 GOOD if stats["accepted"] else BAD),
            ]),
        ]
        if self._scores:
            # PSNR and SSIM belong here too. They were being computed and then
            # thrown away, which left the interface silently short of the two
            # measures the report quotes most often.
            psnr = self._scores.get("psnr", float("nan"))
            ssim = self._scores.get("ssim", float("nan"))
            groups.append(("Measured against the clean twin", [
                ("Ridges that are genuine",
                 f"{100 * self._scores['ridge_precision']:.0f}%", GOOD),
                ("Genuine ridges found",
                 f"{100 * self._scores['ridge_recall']:.0f}%", GOOD),
                ("Ridge F1", f"{self._scores['ridge_f1']:.3f}", INK),
                ("Outline agreement",
                 f"{self._scores['segmentation_iou']:.3f} IoU", INK),
                ("PSNR", f"{psnr:.2f} dB", INK),
                ("SSIM", f"{ssim:.3f}", INK),
            ]))
        else:
            # Saying nothing at all reads as a fault in the system; say why
            # the scores are missing and what would make them appear.
            groups.append(("Measured against the clean twin", [
                ("Not available", "no twin found", MUTE),
            ]))

        for title, rows in groups:
            tk.Label(self.readings, text=title, bg=PANEL, fg=ACCENT,
                     font=("Segoe UI Semibold", 9)).pack(anchor="w", padx=10,
                                                         pady=(8, 2))
            if title.startswith("Measured") and not self._scores:
                tk.Label(self.readings, text=self._no_scores_reason(),
                         bg=PANEL, fg=MUTE, font=("Segoe UI", 8),
                         wraplength=240, justify="left").pack(
                             anchor="w", padx=10, pady=(0, 4))
            for entry in rows:
                label, value = entry[0], entry[1]
                colour = entry[2] if len(entry) > 2 else INK
                line = tk.Frame(self.readings, bg=PANEL)
                line.pack(fill="x", padx=10, pady=1)
                tk.Label(line, text=label, bg=PANEL, fg=MUTE, anchor="w",
                         font=("Segoe UI", 8), width=17).pack(side="left")
                tk.Label(line, text=value, bg=PANEL, fg=colour, anchor="w",
                         font=("Consolas", 9)).pack(side="left")

    def _no_scores_reason(self):
        """Why the ground-truth scores are absent for the current image.

        A clean reference image and an unrecognised file are different
        situations, and reporting both as "no twin found" makes the first look
        like a failure when it is simply the nature of the input.
        """
        info = dataset.parse_image_name(self._image_path or "")
        if info.get("kind") == "real":
            return ("This image is already the clean original, so there is "
                    "nothing to measure it against. Open one of its degraded "
                    "copies from Altered/ to see the scores.")
        if not info:
            return ("Scores need the clean original of this print. This file "
                    "is not part of the paired dataset, so no original could "
                    "be identified.")
        return ("The clean original of this print was not found. It is "
                "expected in the dataset's Real/ folder, beside the Altered/ "
                "folder this image came from.")

    def _render_detection(self, result):
        self._foreground = detection.detect_foreground(result["mask"])
        self._objects = detection.detect_ridge_structures(
            result["binary"], DEFAULT_CONFIG.detection)
        canvas = detection.draw_detections(result["enhanced"],
                                           self._foreground, self._objects)
        pair = np.hstack([
            self._captioned(result["input"], "INPUT", None, (330, 380)),
            self._captioned(canvas, "DETECTED REGION AND RIDGES", None,
                            (330, 380))])
        self._show(self.detection_view, pair, (pair.shape[1], pair.shape[0]))

        pixel_mm = result["calibration"]["pixel_size_mm"]
        summary = detection.summarise_objects(self._objects, pixel_mm)
        x, y, width, height = self._foreground["bbox"]
        self.detection_note.config(
            text=f"Print contour in green, bounding box in blue at "
                 f"({x}, {y}), size {width} x {height} px "
                 f"({width * pixel_mm:.1f} x {height * pixel_mm:.1f} mm). "
                 f"{summary['count']} ridge structures detected, mean area "
                 f"{summary['mean_area_mm2']:.3f} mm2.")

    # -------------------------------------------------------------- output ---

    def save_results(self):
        """Write the enhanced images beside whatever else the run produced."""
        if self._result is None:
            messagebox.showwarning("Nothing to save", "Load an image first.")
            return
        name = os.path.splitext(os.path.basename(self._image_path))[0]
        os.makedirs(self.out_dir, exist_ok=True)
        written = []
        for suffix, image in (("_enhanced.png", self._result["enhanced"]),
                              ("_binary.png", self._result["binary"]),
                              ("_regions.png",
                               pipeline.region_overlay(self._result))):
            path = os.path.join(self.out_dir, name + suffix)
            cv2.imwrite(path, image)
            written.append(os.path.basename(path))
        self.status.set(f"Saved {', '.join(written)} to {self.out_dir}")
        messagebox.showinfo("Saved",
                            "Written to:\n" + self.out_dir + "\n\n"
                            + "\n".join(written))

    def open_output_folder(self):
        os.makedirs(self.out_dir, exist_ok=True)
        try:
            os.startfile(self.out_dir)              # Windows
        except AttributeError:
            import subprocess
            import sys
            subprocess.Popen(["open" if sys.platform == "darwin"
                              else "xdg-open", self.out_dir])

    def explain_settings(self):
        """Describe every setting: what it does, its range, and its default."""
        lines = ["Each setting changes a decision the method makes. The "
                 "defaults are the values used for the reported results.", ""]
        for attribute, label, low, high, step, is_int in TUNABLE_CONTROLS:
            default = getattr(DEFAULT_CONFIG.tunables, attribute)
            shown = "automatic" if default is None else f"{default:g}"
            lines.append(f"{label.upper()}")
            lines.append(f"    range {low:g} to {high:g},  step {step:g},  "
                         f"default {shown}")
            for piece in self._wrap_help(_SETTING_HELP[attribute], 68):
                lines.append(f"    {piece}")
            lines.append("")
        messagebox.showinfo("What the settings mean", "\n".join(lines))

    @staticmethod
    def _wrap_help(text, width):
        """Wrap help text, since the message box does not wrap it itself."""
        words, lines, current = text.split(), [], ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > width and current:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def reset_settings(self):
        self._tunables = DEFAULT_CONFIG.tunables
        for attribute, (show, _spec) in self._sliders.items():
            show(getattr(self._tunables, attribute))
        self.status.set("Settings reset to the documented defaults.")
        self._schedule_rerun()

    def export_pdf(self):
        if self._result is None:
            messagebox.showwarning("Nothing to export", "Load an image first.")
            return
        name = os.path.splitext(os.path.basename(self._image_path))[0]
        path = filedialog.asksaveasfilename(
            title="Export PDF report", defaultextension=".pdf",
            initialdir=self.out_dir, initialfile=f"{name}_report.pdf",
            filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        try:
            overlay, agreement = pipeline.validation_overlay(self._result)
            report.export_single(self._result, name, path, overlay, agreement,
                                 self._scores, self._reference)
        except Exception as error:
            messagebox.showerror("Export failed", str(error))
            return
        self.status.set(f"Report written: {path}")

    # --------------------------------------------------------------- video ---

    def pick_video_file(self):
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Video", "*.mp4 *.avi *.mov"), ("All", "*.*")])
        if path:
            self.video_src.set(path)

    def pick_video_folder(self):
        folder = filedialog.askdirectory(
            title="Select an image folder (fallback demo)")
        if folder:
            self.video_src.set("folder:" + folder)

    def start_video(self):
        source = self.video_src.get().strip()
        if not source:
            messagebox.showwarning("No source",
                                   "Enter a camera index, a video file, "
                                   "or choose an image folder.")
            return
        self._video_stop = False
        self.video_btn.config(state="disabled")
        self.video_stop_btn.config(state="normal")
        self.status.set("Processing the video stream...")
        threading.Thread(target=self._video_worker, args=(source,),
                         daemon=True).start()

    def stop_video(self):
        self._video_stop = True
        self.status.set("Stopping...")

    def _video_worker(self, source):
        try:
            from . import video as video_module
            if source.startswith("folder:"):
                source = video_module.build_demo_video(
                    os.path.join(source[len("folder:"):], "*.*"),
                    os.path.join(self.out_dir, "video_in.mp4"))
            out_path = os.path.join(self.out_dir, "video_annotated.mp4")
            summary = video_module.process_stream(
                source, out_path=out_path, show=False, max_frames=600,
                cfg=self._config(), fast=self.video_fast.get(),
                stop=lambda: self._video_stop,
                on_frame=lambda frame: self.events.put(("frame", frame)))
            self.events.put(("video", summary))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _drain(self):
        latest = None
        while not self.events.empty():
            kind, payload = self.events.get()
            if kind == "result":
                self._busy = False
                self._apply_result(*payload)
                if self._pending:
                    self._pending = False
                    self._run_async()
            elif kind == "run_error":
                self._busy = False
                self.status.set("Failed: " + payload)
                messagebox.showerror("Failed", payload)
            elif kind == "error":
                self.video_btn.config(state="normal")
                self.video_stop_btn.config(state="disabled")
                messagebox.showerror("Video failed", payload)
            elif kind == "frame":
                latest = payload
            elif kind == "video":
                self.video_btn.config(state="normal")
                self.video_stop_btn.config(state="disabled")
                self.status.set(
                    f"Video finished: {payload['frames']} frames from "
                    f"{payload['source']} at {payload['mean_fps']:.1f} fps "
                    f"({payload['mode']} mode). Written to "
                    f"{payload['output']}")
        if latest is not None:
            self._show(self.video_view, latest.annotated, (1000, 560))
        self.root.after(80, self._drain)


def main():
    if not TK_AVAILABLE:
        print("Tkinter is not available in this environment.")
        return
    root = tk.Tk()
    PipelineApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
