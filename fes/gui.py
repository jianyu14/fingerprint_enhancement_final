# Mode B GUI - Fingerprint Enhancement System (end-to-end working solution).
"""Desktop interface for the integrated fingerprint enhancement pipeline.

Tabs: Enhance, Pipeline stages, Validation, Object detection, Dashboard,
Video. Bulk ingestion from a folder and PDF export of the results are both
supported. No member names appear in the interface.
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

from common import dataset, detection
from common.calibration import calibrate
from config import DEFAULT_CONFIG
from evaluation import groundtruth, metrics
from pipeline import pipeline
from reporting import pdf_report

BG = "#0F172A"
PANEL = "#1E293B"
PANEL2 = "#273449"
INK = "#E2E8F0"
MUTE = "#94A3B8"
ACCENT = "#38BDF8"
GOOD = "#22C55E"
WARN = "#F97316"


class PipelineApp:
    """The application window and all of its tabs."""

    def __init__(self, root):
        self.root = root
        root.title("Fingerprint Enhancement System - BMDS2133 (Mode B)")
        root.geometry("1180x850")
        root.configure(bg=BG)

        self.status = tk.StringVar(value="Select a fingerprint image to begin.")
        self.out_dir = "outputs"
        os.makedirs(self.out_dir, exist_ok=True)

        self.events = queue.Queue()
        self._image_path = None
        self._result = None
        self._scores = None
        self._batch = []
        self._foreground = None

        self._style()
        self._build()
        root.after(120, self._drain)

    # ------------------------------------------------------------- layout ---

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

    def _build(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(14, 6))
        tk.Label(header, text="Fingerprint Enhancement System", bg=BG, fg=INK,
                 font=("Segoe UI Semibold", 17)).pack(side="left")
        tk.Label(header, text="Hong-Wan-Jain orientation and frequency method"
                 " - Mode B", bg=BG, fg=MUTE,
                 font=("Segoe UI", 10)).pack(side="left", padx=12)

        bar = tk.Frame(self.root, bg=PANEL)
        bar.pack(fill="x", padx=16)
        row = tk.Frame(bar, bg=PANEL)
        row.pack(fill="x", padx=10, pady=8)
        ttk.Button(row, text="Select image", style="A.TButton",
                   command=self.pick_image).pack(side="left")
        ttk.Button(row, text="Bulk: select folder", style="G.TButton",
                   command=self.pick_folder).pack(side="left", padx=8)
        self.batch_box = ttk.Combobox(row, width=26, state="readonly")
        self.batch_box.pack(side="left", padx=6)
        self.batch_box.bind("<<ComboboxSelected>>", self._pick_from_batch)
        ttk.Button(row, text="Export PDF", style="G.TButton",
                   command=self.export_pdf).pack(side="left", padx=8)
        self.info = tk.Label(row, text="No image.", bg=PANEL, fg=MUTE,
                             font=("Segoe UI", 10))
        self.info.pack(side="left", padx=8)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=10)
        self._tab_enhance()
        self._tab_pipeline()
        self._tab_validation()
        self._tab_detection()
        self._tab_dashboard()
        self._tab_video()

        footer = tk.Frame(self.root, bg=PANEL)
        footer.pack(fill="x", side="bottom")
        tk.Label(footer, textvariable=self.status, bg=PANEL, fg=MUTE,
                 anchor="w", font=("Segoe UI", 9)).pack(fill="x", padx=12,
                                                        pady=5)

    def _tab_enhance(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Enhance")
        self.enhance_view = tk.Label(tab, bg=BG)
        self.enhance_view.pack(fill="both", expand=True, padx=8, pady=8)
        self.enhance_note = tk.Label(tab, text="", bg=BG, fg=MUTE,
                                     font=("Segoe UI", 9), wraplength=1080)
        self.enhance_note.pack(pady=4)

    def _tab_pipeline(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Pipeline stages")
        self.pipeline_view = tk.Label(tab, bg=BG)
        self.pipeline_view.pack(fill="both", expand=True, padx=8, pady=8)
        tk.Label(tab, text="M1 denoise and normalise -> M2 orientation field "
                 "-> M3 ridge frequency image -> M4 region mask and Gabor "
                 "filtering -> binary ridge map.", bg=BG, fg=MUTE,
                 font=("Segoe UI", 9), wraplength=1080).pack(pady=4)

    def _tab_validation(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Validation")
        self.validation_view = tk.Label(tab, bg=BG)
        self.validation_view.pack(fill="both", expand=True, padx=8, pady=8)
        self.validation_note = tk.Label(tab, text="", bg=BG, fg=MUTE,
                                        font=("Segoe UI", 10), wraplength=1080)
        self.validation_note.pack(pady=4)
        tk.Label(tab, text="Green: the enhanced ridge follows a genuine ridge. "
                 "Red: no support in the image. When the clean reference twin "
                 "of the print is available it is used as ground truth; "
                 "otherwise the ridges visible in the input are used. This "
                 "verifies the enhancement restores ridges rather than "
                 "inventing them.", bg=BG, fg=MUTE, font=("Segoe UI", 9),
                 wraplength=1080).pack(pady=4)

    def _tab_detection(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Object detection")
        self.detection_view = tk.Label(tab, bg=BG)
        self.detection_view.pack(fill="both", expand=True, padx=8, pady=8)
        self.detection_note = tk.Label(tab, text="", bg=BG, fg=MUTE,
                                       font=("Segoe UI", 9), wraplength=1080)
        self.detection_note.pack(pady=4)

    def _tab_dashboard(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Dashboard")
        self.dashboard = tk.Frame(tab, bg=PANEL)
        self.dashboard.pack(fill="both", expand=True, padx=8, pady=8)
        tk.Label(self.dashboard, text="Run an image to see the summary.",
                 bg=PANEL, fg=MUTE,
                 font=("Segoe UI", 11)).pack(padx=12, pady=12)

    def _tab_video(self):
        tab = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(tab, text="Video")
        panel = tk.Frame(tab, bg=PANEL)
        panel.pack(fill="x", padx=8, pady=8)
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x", padx=10, pady=8)
        ttk.Button(row, text="Select video / folder", style="G.TButton",
                   command=self.pick_video).pack(side="left")
        self.video_src = tk.StringVar()
        tk.Entry(row, textvariable=self.video_src, width=40, bg=PANEL2,
                 fg=INK, insertbackground=INK,
                 relief="flat").pack(side="left", padx=8, ipady=4)
        self.video_btn = ttk.Button(row, text="Process", style="A.TButton",
                                    command=self.start_video)
        self.video_btn.pack(side="left", padx=8)
        self.video_view = tk.Label(tab, bg=BG)
        self.video_view.pack(fill="both", expand=True, padx=8, pady=6)

    # -------------------------------------------------------- file loading ---

    def pick_image(self):
        path = filedialog.askopenfilename(
            title="Select a fingerprint image",
            filetypes=[("Images", "*.bmp *.png *.tif *.jpg"), ("All", "*.*")])
        if path:
            self._image_path = path
            self._run()

    def pick_folder(self):
        folder = filedialog.askdirectory(
            title="Select a folder of fingerprint images")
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
                        "(person15 onward), which are outside the scope of "
                        "noise enhancement.")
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

    # ------------------------------------------------------------ running ---

    def _ground_truth(self, path, shape):
        """Ground truth from the clean twin, if one can be located.

        Returns (mask, ridges, calibrated_clean) or None.
        """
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
        mask, ridges = groundtruth.for_level(clean, info.get("level", "Simple"))
        rotated = groundtruth.rotate(
            clean, groundtruth.LEVEL_ROTATION.get(info.get("level"), 0.0),
            border_value=255)
        return mask, ridges, rotated

    def _run(self):
        path = self._image_path
        if not path:
            return
        self.status.set("Running pipeline...")
        try:
            raw = dataset.read_raw(path)
            calibration = calibrate(raw, DEFAULT_CONFIG.calibration)
            result = pipeline.run(calibration["image"], DEFAULT_CONFIG,
                                  want_stages=True)
            result["calibration"] = calibration
        except Exception as error:
            messagebox.showerror("Failed", str(error))
            self.status.set("Failed.")
            return

        self._result = result
        self._truth = self._ground_truth(path, result["input"].shape)
        self._scores = None
        if self._truth is not None:
            mask, ridges, clean = self._truth
            self._scores = metrics.evaluate(result, mask, ridges, clean)

        info = dataset.parse_image_name(path)
        self.info.config(
            text=f"{os.path.basename(path)}  |  level: "
                 f"{info.get('level', 'unknown')}  |  ridge wavelength: "
                 f"{result['wavelength']:.1f} px", fg=INK)

        self._render_enhance(result)
        self._render_pipeline(result)
        self._render_validation(result)
        self._render_detection(result)
        self._render_dashboard(result, path)
        self.status.set(f"Done: {os.path.basename(path)}")

    # ---------------------------------------------------------- rendering ---

    def _tile(self, images, labels, size=(230, 230), columns=None):
        """Lay images out in a labelled grid."""
        columns = columns or len(images)

        def panel(image, text):
            if image.ndim == 2:
                block = cv2.cvtColor(cv2.resize(image, size),
                                     cv2.COLOR_GRAY2BGR)
            else:
                block = cv2.resize(image, size)
            block = cv2.copyMakeBorder(block, 0, 30, 0, 0,
                                       cv2.BORDER_CONSTANT,
                                       value=(255, 255, 255))
            cv2.rectangle(block, (0, size[1]), (size[0], size[1] + 30),
                          (90, 90, 90), -1)
            cv2.putText(block, text, (6, size[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            return block

        panels = [panel(image, text) for image, text in zip(images, labels)]
        rows = [np.hstack(panels[i:i + columns])
                for i in range(0, len(panels), columns)]
        width = max(row.shape[1] for row in rows)
        rows = [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1],
                                   cv2.BORDER_CONSTANT, value=(255, 255, 255))
                for row in rows]
        return np.vstack(rows)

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

    def _render_enhance(self, result):
        tile = self._tile(
            [result["input"], result["enhanced"], result["binary"]],
            ["Input", "Enhanced (greyscale)", "Binary ridge map"])
        self._show(self.enhance_view, tile, (1080, 460))
        self.enhance_note.config(
            text="Ridge structure is restored by Gabor filtering tuned to the "
                 "local ridge orientation and the local ridge frequency, "
                 "applied only inside the recoverable region.")

    def _render_pipeline(self, result):
        stages = result["stages"]
        self._show(self.pipeline_view,
                   self._tile(list(stages.values()), list(stages.keys()),
                              size=(175, 175), columns=6), (1100, 420))

    def _render_validation(self, result):
        overlay, agreement = pipeline.validation_overlay(result)
        tile = self._tile([result["input"], result["binary"], overlay],
                          ["Input", "Enhanced", "Ridge validation overlay"])
        self._show(self.validation_view, tile, (1010, 440))

        if self._scores:
            text = (f"Against the clean reference twin - ridge precision "
                    f"{100 * self._scores['ridge_precision']:.0f}% (enhanced "
                    f"ridges that are genuine), recall "
                    f"{100 * self._scores['ridge_recall']:.0f}% (genuine "
                    f"ridges recovered), segmentation IoU "
                    f"{self._scores['segmentation_iou']:.2f}.")
            good = self._scores["ridge_f1"] >= 0.85
        else:
            text = (f"Ridge agreement with the input: {agreement:.0f}% of "
                    f"enhanced ridges follow a ridge visible in the image. "
                    f"No clean reference twin was found for this file.")
            good = agreement >= 70
        self.validation_note.config(text=text, fg=(GOOD if good else WARN))

    def _render_detection(self, result):
        self._foreground = detection.detect_foreground(result["mask"])
        objects = detection.detect_ridge_structures(result["binary"],
                                                    DEFAULT_CONFIG.detection)
        self._objects = objects
        canvas = detection.draw_detections(result["enhanced"],
                                           self._foreground, objects)
        self._show(self.detection_view,
                   self._tile([result["input"], canvas],
                              ["Input", "Detected region, bbox and ridges"]),
                   (940, 470))

        pixel_mm = result["calibration"]["pixel_size_mm"]
        summary = detection.summarise_objects(objects, pixel_mm)
        x, y, width, height = self._foreground["bbox"]
        self.detection_note.config(
            text=f"Print contour in green, bounding box in blue at "
                 f"({x}, {y}) size {width} x {height} px. "
                 f"{summary['count']} ridge structures detected, mean area "
                 f"{summary['mean_area_mm2']:.3f} mm2, mean perimeter "
                 f"{summary['mean_perimeter_mm']:.2f} mm.")

    def _render_dashboard(self, result, path):
        for widget in self.dashboard.winfo_children():
            widget.destroy()

        info = dataset.parse_image_name(path)
        stats = result["region_stats"]
        calibration = result["calibration"]
        pixel_mm = calibration["pixel_size_mm"]
        bbox = self._foreground["bbox"] if self._foreground else (0, 0, 0, 0)

        groups = [
            ("Input", [
                ("Image", os.path.basename(path)),
                ("Noise level", info.get("level", "unknown")),
                ("Estimated noise sigma",
                 f"{result['noise_sigma']:.1f} grey levels"),
                ("Impulse pixels repaired", f"{result['impulse_pct']:.2f}%"),
            ]),
            ("Calibration", [
                ("Common grid",
                 f"{calibration['image'].shape[1]} x "
                 f"{calibration['image'].shape[0]} px"),
                ("Scale factor", f"{calibration['scale']:.3f}"),
                ("Pixel size", f"{pixel_mm:.4f} mm"),
            ]),
            ("Ridge structure", [
                ("Ridge wavelength",
                 f"{result['wavelength']:.2f} px "
                 f"({result['wavelength'] * pixel_mm:.3f} mm)"),
                ("Frequency measured directly",
                 f"{result['frequency_valid_pct']:.0f}% of blocks"),
            ]),
            ("Region mask", [
                ("Print coverage",
                 f"{stats['print_coverage_pct']:.1f}% of the frame"),
                ("Well-defined regions",
                 f"{stats['well_defined_pct']:.1f}% of the print"),
                ("Recoverable regions",
                 f"{stats['recoverable_pct']:.1f}% of the print"),
                ("Quality verdict",
                 ("ACCEPTED" if stats["accepted"] else
                  f"REJECTED (below {stats['rejection_threshold']:.0f}%)")),
            ]),
            ("Object detection", [
                ("Bounding box (x, y, w, h)",
                 f"{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}"),
                ("Region area",
                 f"{self._foreground['area_px']:.0f} px "
                 f"({self._foreground['area_px'] * pixel_mm ** 2:.1f} mm2)"),
                ("Ridge structures", f"{len(getattr(self, '_objects', []))}"),
            ]),
        ]
        if self._scores:
            groups.append(("Measured against the clean twin", [
                ("Segmentation IoU",
                 f"{self._scores['segmentation_iou']:.3f}"),
                ("Ridge precision", f"{self._scores['ridge_precision']:.3f}"),
                ("Ridge recall", f"{self._scores['ridge_recall']:.3f}"),
                ("Ridge F1", f"{self._scores['ridge_f1']:.3f}"),
                ("PSNR / SSIM",
                 f"{self._scores.get('psnr', float('nan')):.2f} dB / "
                 f"{self._scores.get('ssim', float('nan')):.3f}"),
            ]))

        canvas = tk.Frame(self.dashboard, bg=PANEL)
        canvas.pack(fill="both", expand=True, padx=6, pady=6)
        for column, (title, rows) in enumerate(groups):
            box = tk.Frame(canvas, bg=PANEL2)
            box.grid(row=column // 3, column=column % 3, sticky="nsew",
                     padx=6, pady=6)
            tk.Label(box, text=title, bg=PANEL2, fg=ACCENT,
                     font=("Segoe UI Semibold", 11)).pack(anchor="w", padx=10,
                                                          pady=(8, 4))
            for key, value in rows:
                line = tk.Frame(box, bg=PANEL2)
                line.pack(fill="x", padx=10, pady=1)
                tk.Label(line, text=key, bg=PANEL2, fg=MUTE, width=24,
                         anchor="w", font=("Segoe UI", 9)).pack(side="left")
                tk.Label(line, text=str(value), bg=PANEL2, fg=INK, anchor="w",
                         font=("Consolas", 10)).pack(side="left")
        for column in range(3):
            canvas.grid_columnconfigure(column, weight=1)

    # ------------------------------------------------------------- export ---

    def export_pdf(self):
        if self._result is None:
            messagebox.showwarning("Nothing to export",
                                   "Enhance an image first.")
            return
        name = os.path.splitext(os.path.basename(self._image_path))[0]
        path = filedialog.asksaveasfilename(
            title="Export PDF report", defaultextension=".pdf",
            initialfile=f"{name}_report.pdf",
            filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        try:
            overlay, agreement = pipeline.validation_overlay(self._result)
            pdf_report.export_single(self._result, name, path, overlay,
                                     agreement, self._scores)
        except Exception as error:
            messagebox.showerror("Export failed", str(error))
            return
        self.status.set(f"Report written: {path}")

    # -------------------------------------------------------------- video ---

    def pick_video(self):
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Video", "*.mp4 *.avi *.mov"), ("All", "*.*")])
        if path:
            self.video_src.set(path)
            return
        folder = filedialog.askdirectory(title="Select image folder for video")
        if folder:
            self.video_src.set("demo:" + os.path.join(folder, "*.*"))

    def start_video(self):
        source = self.video_src.get().strip()
        if not source:
            messagebox.showwarning("No source",
                                   "Select a video or a folder.")
            return
        self.video_btn.config(state="disabled")
        self.status.set("Processing video...")
        threading.Thread(target=self._video_worker, args=(source,),
                         daemon=True).start()

    def _video_worker(self, source):
        try:
            from video import video_processing
            if source.startswith("demo:"):
                source = video_processing.build_demo_video(
                    source[len("demo:"):],
                    os.path.join(self.out_dir, "video_in.mp4"))
            out_path = os.path.join(self.out_dir, "video_annotated.mp4")
            last = {"frame": None}
            summary = video_processing.process_stream(
                source, out_path=out_path, show=False, max_frames=60,
                on_frame=lambda r: last.__setitem__("frame", r.annotated))
            self.events.put(("video", (summary, last["frame"], out_path)))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _drain(self):
        while not self.events.empty():
            kind, payload = self.events.get()
            if kind == "error":
                self.video_btn.config(state="normal")
                messagebox.showerror("Failed", payload)
            elif kind == "video":
                summary, frame, out_path = payload
                self.video_btn.config(state="normal")
                self.status.set(
                    f"Video done: {summary['frames']} frames. {out_path}")
                if frame is not None:
                    self._show(self.video_view, frame, (820, 560))
        self.root.after(120, self._drain)


def main():
    if not TK_AVAILABLE:
        print("Tkinter is not available in this environment.")
        return
    root = tk.Tk()
    PipelineApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
