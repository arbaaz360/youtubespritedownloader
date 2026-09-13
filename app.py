"""Tkinter desktop interface for timeline thumbnails and channel-link exports."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from batch_storyboard_downloader import (
    BatchStoryboardCancelled,
    BatchStoryboardError,
    BatchStoryboardResult,
    download_sprite_sheets_from_list,
)
from channel_exporter import (
    ChannelExportCancelled,
    ChannelExportError,
    ChannelExportResult,
    export_channel_links,
)
from video_downloader import (
    QUALITY_CHOICES,
    QUALITY_LABELS,
    VideoDownloadCancelled,
    VideoDownloadResult,
    download_videos,
)
from storyboard_downloader import (
    DownloadCancelled,
    DownloadResult,
    StoryboardError,
    download_storyboard,
)


APP_NAME = "YouTube Timeline & Channel Tools"
VIDEO_EXAMPLE_URL = "https://www.youtube.com/watch?v=WQm6ZJ921y8"
CHANNEL_EXAMPLE_URL = "https://www.youtube.com/@OpenAI"




DOCKER_IMAGE = "person-video-extractor:local"


def _stop_detection_containers() -> int:
    """Stop any detection container this app started.

    run.ps1 launches `docker run --rm --init` with no --name, and killing the
    pwsh wrapper only kills the docker *client* -- the container keeps running
    on the GPU. Cancelling or closing the app therefore silently orphaned a
    container each time, and three could end up competing for the same GPU.
    Filtering by ancestor image is the only handle we have without a name.
    """

    try:
        found = subprocess.run(
            ["docker", "ps", "--filter", f"ancestor={DOCKER_IMAGE}", "-q"],
            capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.split()
        for container in found:
            subprocess.run(["docker", "stop", "-t", "5", container],
                           capture_output=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return len(found)
    except Exception:
        return 0



def _python_exe() -> str:
    """A console python for subprocesses.

    The desktop shortcut launches us with pythonw.exe, which has no console;
    hand long-running children a python.exe so their output streams normally.
    """

    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        console = exe.with_name("python.exe")
        if console.exists():
            return str(console)
    return str(exe)


def _native_ready(root: Path) -> tuple[bool, str]:
    """Can the detector run on the host, skipping Docker entirely?

    Docker Desktop reads the video through a VM bind mount, measured at ~139
    frames/sec against ~265 natively on the same file. Check rather than
    assume: the host needs cv2, onnxruntime and the person_extractor package.
    """

    if not (root / "tools" / "detect_cleavage_local.py").exists():
        return False, "detect_cleavage_local.py not found"
    try:
        probe = subprocess.run(
            [_python_exe(), "-c", "import cv2, onnxruntime, numpy; import person_extractor.cleavage"],
            cwd=str(root), capture_output=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if probe.returncode != 0:
            tail = probe.stderr.decode("utf-8", "replace").strip().splitlines()
            return False, (tail[-1][:110] if tail else "import failed")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"


def _project_root() -> Path:
    """Directory containing run.ps1 -- the launcher the detection commands call.

    The GUI lives one level below it, and subprocess inherits *our* working
    directory, not the script's. Launched from anywhere but the Extractor root,
    ".\run.ps1" silently fails to resolve and pwsh exits 1 before anything
    runs. Walk up and find it rather than assuming.
    """

    here = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    for candidate in (here, *here.parents):
        if (candidate / "run.ps1").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


class TimelineThumbnailApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_NAME)
        # Over RDP (e.g. Windows App on a Mac) the usable height is often far
        # less than a local monitor, and a tall minsize meant the window could
        # not shrink -- the action buttons fell off the bottom with no way to
        # reach them. Keep the floor low and fit the initial size to the screen.
        self.root.minsize(660, 420)
        usable = max(420, self.root.winfo_screenheight() - 120)
        self.root.geometry(f"760x{min(880, usable)}")

        self.mode_var = tk.StringVar(value="video")
        self.url_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(_default_output_directory()))
        self.keep_sheets_var = tk.BooleanVar(value=False)
        self.include_channel_tabs_var = tk.BooleanVar(value=True)
        self.resume_batch_var = tk.BooleanVar(value=True)
        self.parallel_workers_var = tk.IntVar(value=4)
        
        self.local_threshold_var = tk.DoubleVar(value=0.55)
        self.extract_fps_var = tk.DoubleVar(value=1.0)
        self.time_str_var = tk.StringVar(value="")
        self.subtitle_var = tk.StringVar()
        self.url_label_var = tk.StringVar()
        self.example_var = tk.StringVar()
        self.primary_button_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)

        # Pipeline vars
        self.pipe_fetch_var = tk.BooleanVar(value=True)
        self.pipe_download_var = tk.BooleanVar(value=True)
        self.pipe_detect_var = tk.BooleanVar(value=True)

        # KB vars
        self.kb_init_var = tk.BooleanVar(value=True)
        self.kb_limit_var = tk.IntVar(value=3)

        self._events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_output: Path | None = None
        self._last_link_list: Path | None = None

        self._configure_style()
        self._build_ui()
        self._on_mode_changed()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._drain_events)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        available = style.theme_names()
        if sys.platform == "win32" and "vista" in available:
            style.theme_use("vista")
        elif sys.platform == "darwin" and "aqua" in available:
            style.theme_use("aqua")
        style.configure("Title.TLabel", font=("TkDefaultFont", 18, "bold"))
        style.configure("Subtitle.TLabel", foreground="#555555")

    # Ordered best-first. v3 exists on disk but measured worse than v2 at
    # generalising to unseen videos, so it is deliberately not offered.
    # Best first. v3 = v2's data plus 8 more videos and C=0.01; the stronger
    # regularisation measured +0.044 AP leave-one-video-out, the extra data
    # measured neutral. v1 is kept only for comparison -- it was fitted on
    # 16 positives and fires on ~0.1% of frames.
    # v4 adds 472 reviewed crops from 20 videos of one YouTube channel (13
    # positives). Bootstrapped over videos it measured +0.069 AP on that
    # channel's content and +0.012 [-0.014, +0.037] on the original 12 -- i.e.
    # a domain-local gain, not a general one. v3 stays listed because nothing
    # showed v4 beating it outside the harvested domain.
    AVAILABLE_HEADS = (
        ("v3 - all 12 videos, C=0.01", "models/cleavage_head_v3.json"),
        ("v4 - v3 + 20 YouTube-channel videos", "models/cleavage_head_v4.json"),
        ("v2 - 4 videos, C=0.1", "models/cleavage_head_v2.json"),
        ("v1 - original (16 positives)", "models/cleavage_head.json"),
    )

    def _build_ui(self) -> None:
        self.available_heads = list(self.AVAILABLE_HEADS)
        self.head_var = tk.StringVar()
        self.native_var = tk.BooleanVar(value=True)
        self.top_scenes_var = tk.IntVar(value=60)
        self.dl_quality_var = tk.StringVar(value=QUALITY_LABELS['highest'])
        self.dl_limit_var = tk.IntVar(value=0)
        self.dl_resume_var = tk.BooleanVar(value=True)
        self.dl_workers_var = tk.IntVar(value=12)
        # Buttons are packed to the bottom of the *window*, before the scroller
        # claims the remaining space, so they stay on screen at any height.
        self.action_bar = ttk.Frame(self.root, padding=(24, 10))
        self.action_bar.pack(side="bottom", fill="x")

        canvas = tk.Canvas(self.root, highlightthickness=0)
        vbar = ttk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        outer = ttk.Frame(canvas, padding=24)
        window = canvas.create_window((0, 0), window=outer, anchor="nw")
        outer.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))

        def _wheel(event):
            canvas.yview_scroll(-1 * (event.delta // 120), "units")
        canvas.bind_all("<MouseWheel>", _wheel)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(10, weight=1, minsize=220)

        ttk.Label(outer, text="YouTube Timeline & Channel Tools", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            outer,
            textvariable=self.subtitle_var,
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 22))

        ttk.Label(outer, text="Task").grid(row=2, column=0, sticky="w")
        mode_row = ttk.Frame(outer)
        mode_row.grid(row=3, column=0, sticky="w", pady=(6, 18))
        self.video_mode_button = ttk.Radiobutton(
            mode_row,
            text="Video timeline thumbnails",
            value="video",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.video_mode_button.grid(row=0, column=0, padx=(0, 18))
        self.channel_mode_button = ttk.Radiobutton(
            mode_row,
            text="Channel video links",
            value="channel",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.channel_mode_button.grid(row=0, column=1)
        self.transcript_video_mode_button = ttk.Radiobutton(
            mode_row,
            text="Single video transcripts",
            value="transcript_video",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.transcript_video_mode_button.grid(row=0, column=2, sticky="w", padx=(18, 0))
        self.batch_mode_button = ttk.Radiobutton(
            mode_row,
            text="Sprite sheets from exported list",
            value="batch",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.batch_mode_button.grid(row=1, column=0, sticky="w", pady=(7, 0))
        self.pipeline_mode_button = ttk.Radiobutton(
            mode_row,
            text="Full Extraction Pipeline",
            value="pipeline",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.pipeline_mode_button.grid(row=1, column=1, sticky="w", pady=(7, 0))
        self.kb_mode_button = ttk.Radiobutton(
            mode_row,
            text="Knowledge Base Extraction",
            value="kb",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.kb_mode_button.grid(row=1, column=2, sticky="w", pady=(7, 0), padx=(18, 0))
        self.kb_query_mode_button = ttk.Radiobutton(
            mode_row,
            text="Query Knowledge Base",
            value="kb_query",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.kb_query_mode_button.grid(row=2, column=2, sticky="w", pady=(7, 0), padx=(18, 0))
        self.local_mode_button = ttk.Radiobutton(
            mode_row,
            text="Local Video Detection",
            value="local",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.local_mode_button.grid(row=2, column=0, sticky="w", pady=(7, 0))
        self.download_mode_button = ttk.Radiobutton(
            mode_row,
            text="Download channel / playlist videos",
            value="download",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.download_mode_button.grid(row=2, column=1, sticky="w", pady=(7, 0))
        self.transcript_batch_mode_button = ttk.Radiobutton(
            mode_row,
            text="Transcript batch from exported list",
            value="transcript_batch",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.transcript_batch_mode_button.grid(row=3, column=0, sticky="w", pady=(7, 0))

        ttk.Label(outer, textvariable=self.url_label_var).grid(row=4, column=0, sticky="w")
        input_row = ttk.Frame(outer)
        input_row.grid(row=5, column=0, sticky="ew", pady=(6, 4))
        input_row.columnconfigure(0, weight=1)
        self.url_entry = ttk.Entry(input_row, textvariable=self.url_var)
        self.url_entry.grid(row=0, column=0, sticky="ew")
        self.list_browse_button = ttk.Button(
            input_row, text="Choose List…", command=self._choose_link_list
        )
        self.list_browse_button.grid(row=0, column=1, padx=(8, 0))
        self.url_entry.focus_set()
        self.url_entry.bind("<Return>", lambda _event: self._start_download())
        ttk.Label(outer, textvariable=self.example_var, style="Subtitle.TLabel").grid(
            row=6, column=0, sticky="w", pady=(0, 18)
        )

        ttk.Label(outer, text="Save to").grid(row=7, column=0, sticky="w")
        folder_row = ttk.Frame(outer)
        folder_row.grid(row=8, column=0, sticky="ew", pady=(6, 12))
        folder_row.columnconfigure(0, weight=1)
        self.output_entry = ttk.Entry(folder_row, textvariable=self.output_var)
        self.output_entry.grid(row=0, column=0, sticky="ew")
        self.browse_button = ttk.Button(folder_row, text="Browse…", command=self._choose_folder)
        self.browse_button.grid(row=0, column=1, padx=(8, 0))

        self.keep_sheets_check = ttk.Checkbutton(
            outer,
            text="Also keep the original storyboard sprite sheets",
            variable=self.keep_sheets_var,
        )
        self.keep_sheets_check.grid(row=9, column=0, sticky="w", pady=(0, 18))
        self.include_channel_tabs_check = ttk.Checkbutton(
            outer,
            text="Include Shorts and past/upcoming live streams",
            variable=self.include_channel_tabs_var,
        )
        self.include_channel_tabs_check.grid(row=9, column=0, sticky="w", pady=(0, 18))
        self.batch_options = ttk.Frame(outer)
        self.batch_options.grid(row=9, column=0, sticky="w", pady=(0, 18))
        self.resume_batch_check = ttk.Checkbutton(
            self.batch_options,
            text="Resume previous batch and skip videos already completed",
            variable=self.resume_batch_var,
        )
        self.resume_batch_check.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(self.batch_options, text="Parallel video downloads:").grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        self.parallel_workers_spinbox = ttk.Spinbox(
            self.batch_options,
            from_=1,
            to=8,
            values=tuple(range(1, 9)),
            width=3,
            textvariable=self.parallel_workers_var,
            state="readonly",
        )
        self.parallel_workers_spinbox.grid(row=1, column=1, sticky="w", padx=(7, 7), pady=(8, 0))
        ttk.Label(
            self.batch_options,
            text="4 recommended; reduce if YouTube throttles requests",
            style="Subtitle.TLabel",
        ).grid(row=1, column=2, sticky="w", pady=(8, 0))

        self.pipeline_options = ttk.Frame(outer)
        self.pipeline_options.grid(row=9, column=0, sticky="w", pady=(0, 18))
        self.pipe_fetch_check = ttk.Checkbutton(
            self.pipeline_options,
            text="Fetch video URLs from channel",
            variable=self.pipe_fetch_var,
            command=self._on_pipeline_checks_changed,
        )
        self.pipe_fetch_check.grid(row=0, column=0, sticky="w")
        self.pipe_download_check = ttk.Checkbutton(
            self.pipeline_options,
            text="Download storyboard sprite sheets",
            variable=self.pipe_download_var,
            command=self._on_pipeline_checks_changed,
        )
        self.pipe_download_check.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.pipe_detect_check = ttk.Checkbutton(
            self.pipeline_options,
            text="Detect cleavage & generate HTML gallery (Requires Docker)",
            variable=self.pipe_detect_var,
            command=self._on_pipeline_checks_changed,
        )
        self.pipe_detect_check.grid(row=2, column=0, sticky="w", pady=(4, 0))

        self.download_options = ttk.Frame(outer)
        self.download_options.grid(row=9, column=0, sticky="w", pady=(0, 18))
        ttk.Label(self.download_options, text="Quality:").grid(row=0, column=0, sticky="w")
        self.quality_combo = ttk.Combobox(
            self.download_options, textvariable=self.dl_quality_var, state="readonly",
            width=22, values=[QUALITY_LABELS[q] for q in QUALITY_CHOICES],
        )
        self.quality_combo.grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Label(
            self.download_options,
            text="Picked per video by rank, not by pixel height — if a video offers "
                 "fewer streams than asked for, the nearest available is used.",
            style="Subtitle.TLabel", wraplength=520, justify="left",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Label(self.download_options, text="Stop after N videos:").grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        self.dl_limit_spin = ttk.Spinbox(
            self.download_options, from_=0, to=10000, increment=10,
            textvariable=self.dl_limit_var, width=7)
        self.dl_limit_spin.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        ttk.Label(self.download_options, text="0 = no limit", style="Subtitle.TLabel").grid(
            row=2, column=2, sticky="w", padx=(8, 0), pady=(8, 0))
        ttk.Label(self.download_options, text="Parallel downloads:").grid(
            row=3, column=0, sticky="w", pady=(8, 0))
        self.dl_workers_spin = ttk.Spinbox(
            self.download_options, from_=1, to=16, increment=1,
            textvariable=self.dl_workers_var, width=7, state="readonly")
        self.dl_workers_spin.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        ttk.Label(
            self.download_options,
            text="Measured on one IP, no failures at any setting: 8 workers 27 MB/s, 12 workers 59 MB/s, 16 workers 58 MB/s. 12 saturates the link — more "
                 "connections buy nothing and only add load. No VPN needed.",
            style="Subtitle.TLabel", wraplength=520, justify="left",
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 0))

        self.dl_resume_check = ttk.Checkbutton(
            self.download_options,
            text="Resume: skip videos already downloaded to this folder",
            variable=self.dl_resume_var)
        self.dl_resume_check.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.local_options = ttk.Frame(outer)
        self.local_options.grid(row=9, column=0, sticky="w", pady=(0, 18))
        ttk.Label(
            self.local_options, 
            text="Minimum Detection Score (Default 0.55. Lowering this will increase false positives!):"
        ).grid(row=0, column=0, sticky="w")
        
        slider_frame = ttk.Frame(self.local_options)
        slider_frame.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.threshold_slider = ttk.Scale(
            slider_frame, from_=0.0, to=1.0, variable=self.local_threshold_var, orient="horizontal", length=200
        )
        self.threshold_slider.grid(row=0, column=0, sticky="w")
        self.threshold_label = ttk.Label(slider_frame, text="0.55")
        self.threshold_label.grid(row=0, column=1, padx=(8, 0))
        self.local_threshold_var.trace_add("write", lambda *_: self.threshold_label.config(text=f"{self.local_threshold_var.get():.2f}"))
        
        top_frame = ttk.Frame(self.local_options)
        top_frame.grid(row=6, column=0, sticky="w", pady=(10, 0))
        ttk.Label(top_frame, text="Max results (frames):").grid(row=0, column=0, sticky="w")
        self.top_scenes_spin = ttk.Spinbox(
            top_frame, from_=0, to=500, increment=10, textvariable=self.top_scenes_var, width=6
        )
        self.top_scenes_spin.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(
            top_frame,
            text="Roughly how many frames to return, taken from the best-scoring moments "
                 "and spread across the video. 0 = use the score threshold instead. "
                 "Recommended: the score is not comparable between videos.",
            style="Subtitle.TLabel", wraplength=520, justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        fps_frame = ttk.Frame(self.local_options)
        fps_frame.grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Label(fps_frame, text="Extraction FPS:").grid(row=0, column=0, sticky="w")
        self.extract_fps_spin = ttk.Spinbox(
            fps_frame, from_=0.1, to=60.0, increment=0.1, textvariable=self.extract_fps_var, width=5
        )
        self.extract_fps_spin.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(fps_frame, text="(Default 1.0. Higher = slower but catches quick flashes)").grid(row=0, column=2, padx=(8, 0))
        
        head_frame = ttk.Frame(self.local_options)
        head_frame.grid(row=4, column=0, sticky="w", pady=(10, 0))
        ttk.Label(head_frame, text="Detection model:").grid(row=0, column=0, sticky="w")
        self.head_combo = ttk.Combobox(
            head_frame, textvariable=self.head_var, state="readonly", width=34,
            values=[f"{label}  ({path})" for label, path in self.available_heads],
        )
        self.head_combo.grid(row=0, column=1, padx=(8, 0))
        self.head_combo.current(0)
        self.head_note = ttk.Label(
            head_frame,
            text="v3 is trained on all 12 labelled videos. Leave \"Max scenes\" set rather than tuning the threshold — the score is not comparable between videos.",
            style="Subtitle.TLabel",
        )
        self.head_note.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self.use_llm_var = tk.BooleanVar(value=False)
        self.native_check = ttk.Checkbutton(
            self.local_options,
            text="Run natively without Docker (about 2x faster)",
            variable=self.native_var,
        )
        self.native_check.grid(row=5, column=0, sticky="w", pady=(8, 0))

        self.use_llm_check = ttk.Checkbutton(
            self.local_options,
            text="Use Vision LLM instead of the detection model (slower; requires LM Studio)",
            variable=self.use_llm_var,
            command=self._on_llm_toggled,
        )
        self.use_llm_check.grid(row=3, column=0, sticky="w", pady=(10, 0))

        self._on_llm_toggled()

        self.kb_options = ttk.Frame(outer)
        self.kb_options.grid(row=9, column=0, sticky="w", pady=(0, 18))
        self.kb_init_check = ttk.Checkbutton(
            self.kb_options,
            text="Initialize Database & Discover New Videos",
            variable=self.kb_init_var,
        )
        self.kb_init_check.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(self.kb_options, text="Stop after N videos (0 = no limit):").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        self.kb_limit_spin = ttk.Spinbox(
            self.kb_options, from_=0, to=10000, increment=10,
            textvariable=self.kb_limit_var, width=7)
        self.kb_limit_spin.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(8, 0))

        activity = ttk.LabelFrame(outer, text="Activity", padding=12)
        activity.grid(row=10, column=0, sticky="nsew")
        activity.columnconfigure(0, weight=1)
        activity.rowconfigure(2, weight=1)

        activity_header = ttk.Frame(activity)
        activity_header.grid(row=0, column=0, sticky="ew")
        activity_header.columnconfigure(1, weight=1)
        ttk.Label(activity_header, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        ttk.Label(activity_header, textvariable=self.time_str_var, foreground="#888888").grid(row=0, column=1, sticky="e")
        self.progress = ttk.Progressbar(
            activity,
            variable=self.progress_var,
            maximum=100,
            mode="determinate",
        )
        self.progress.grid(row=1, column=0, sticky="ew", pady=(8, 10))

        log_frame = ttk.Frame(activity)
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(
            log_frame,
            height=8,
            wrap="word",
            state="disabled",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=8,
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        actions = self.action_bar
        actions.columnconfigure(0, weight=1)
        self.open_button = ttk.Button(
            actions, text="Open Output Folder", command=self._open_output, state="disabled"
        )
        self.open_button.grid(row=0, column=1, padx=(0, 8))
        self.cancel_button = ttk.Button(
            actions, text="Cancel", command=self._cancel_download, state="disabled"
        )
        self.cancel_button.grid(row=0, column=2, padx=(0, 8))
        self.download_button = ttk.Button(
            actions, textvariable=self.primary_button_var, command=self._start_download
        )
        self.download_button.grid(row=0, column=3)

    def _on_llm_toggled(self) -> None:
        """The LLM replaces the head rather than augmenting it.

        detect_cleavage_local.py does `head = LLMCleavageHead(...)` when
        --use-llm is set, discarding --head entirely. Leaving both controls
        live made the model dropdown look effective when it was inert.
        """

        using_llm = self.use_llm_var.get()
        self.head_combo.configure(state="disabled" if using_llm else "readonly")
        self.head_note.configure(
            text=("Vision LLM is scoring - the detection model above is ignored. "
                  "Measured worse than v2 on your labels, and much slower.")
            if using_llm else
            "v3 is trained on all 12 labelled videos. Leave \"Max scenes\" set rather than tuning the threshold — the score is not comparable between videos."
        )

    def _on_mode_changed(self) -> None:
        mode = self.mode_var.get()
        if mode == "channel":
            self.subtitle_var.set(
                "Export every public channel video link to de-duplicated TXT and CSV files."
            )
            self.url_label_var.set("YouTube channel URL")
            self.example_var.set(f"Example: {CHANNEL_EXAMPLE_URL}")
            self.primary_button_var.set("Export Channel Links")
            self.keep_sheets_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.include_channel_tabs_check.grid()
            self.list_browse_button.grid_remove()
        elif mode == "batch":
            self.subtitle_var.set(
                "Download the highest-quality original storyboard sheets for every link in an export."
            )
            self.url_label_var.set("Exported video link list")
            self.example_var.set("Choose video_links.txt or video_links.csv from a channel export")
            self.primary_button_var.set("Download Sprite Sheets")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.batch_options.grid()
            self.list_browse_button.grid()
        elif mode == "transcript_batch":
            self.subtitle_var.set(
                "Read an exported video link list and download only English transcripts (.vtt) in parallel."
            )
            self.url_label_var.set("Exported video link list")
            self.example_var.set("Choose video_links.txt or video_links.csv from a channel export")
            self.primary_button_var.set("Download Transcripts")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.batch_options.grid()
            self.list_browse_button.grid()
        elif mode == "pipeline":
            self.subtitle_var.set("Run the full channel extraction, download, and AI detection pipeline.")
            self.primary_button_var.set("Start Pipeline")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.pipeline_options.grid()
            self.list_browse_button.configure(text="Choose List…")
            self._on_pipeline_checks_changed()
        elif mode == "download":
            self.subtitle_var.set(
                "Download the actual video files from a channel, playlist or exported link list."
            )
            self.url_label_var.set("Channel / playlist URL, or an exported link list")
            self.example_var.set(f"Example: {CHANNEL_EXAMPLE_URL}  — or choose a video_links.txt")
            self.primary_button_var.set("Download Videos")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.kb_options.grid_remove()
            self.download_options.grid()
            self.list_browse_button.configure(text="Choose List…")
            self.list_browse_button.grid()
        elif mode == "local":
            self.subtitle_var.set("Run AI cleavage detection on local video files (requires Docker).")
            self.url_label_var.set("Local Video Files")
            self.example_var.set("Choose one or more local video files (.mp4, .mkv, etc.)")
            self.primary_button_var.set("Start Detection")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.local_options.grid()
            self.list_browse_button.grid()
            self.list_browse_button.configure(text="Choose Videos…")
        elif mode == "kb":
            self.subtitle_var.set("Extract knowledge base facts from vlog videos using AI.")
            self.url_label_var.set("Source Video Folder")
            self.example_var.set("Choose the folder containing the raw .mp4 or .mkv videos")
            self.primary_button_var.set("Start Extraction")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid()
            self.list_browse_button.grid()
            self.list_browse_button.configure(text="Choose Folder…")
        elif mode == "kb_query":
            self.subtitle_var.set("Ask questions against your extracted Vlog Knowledge Base.")
            self.url_label_var.set("Your Question")
            self.example_var.set("Example: What does the vlogger like to eat?")
            self.primary_button_var.set("Ask Question")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.list_browse_button.grid_remove()
        elif mode == "video":
            self.subtitle_var.set(
                "Download every timeline preview without scrubbing through the video."
            )
            self.url_label_var.set("YouTube video URL")
            self.example_var.set(f"Example: {VIDEO_EXAMPLE_URL}")
            self.primary_button_var.set("Download Thumbnails")
            self.keep_sheets_check.grid()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.list_browse_button.grid_remove()
            self.list_browse_button.configure(text="Choose List…")
        elif mode == "transcript_video":
            self.subtitle_var.set(
                "Download only the English transcript (.vtt) for a specific YouTube video."
            )
            self.url_label_var.set("YouTube video URL")
            self.example_var.set(f"Example: {VIDEO_EXAMPLE_URL}")
            self.primary_button_var.set("Download Transcript")
            self.keep_sheets_check.grid_remove()
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.download_options.grid_remove()
            self.kb_options.grid_remove()
            self.list_browse_button.grid_remove()
            self.list_browse_button.configure(text="Choose List…")
        else:
            self.subtitle_var.set(
                "Download every timeline preview without scrubbing through the video."
            )
            self.url_label_var.set("YouTube video URL")
            self.example_var.set(f"Example: {VIDEO_EXAMPLE_URL}")
            self.primary_button_var.set("Download Thumbnails")
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.pipeline_options.grid_remove()
            self.local_options.grid_remove()
            self.kb_options.grid_remove()
            self.keep_sheets_check.grid()
            self.list_browse_button.grid_remove()
            self.list_browse_button.configure(text="Choose List…")

    def _on_pipeline_checks_changed(self) -> None:
        if self.mode_var.get() != "pipeline":
            return
        if self.pipe_fetch_var.get():
            self.url_label_var.set("YouTube channel URL")
            self.example_var.set(f"Example: {CHANNEL_EXAMPLE_URL}")
            self.list_browse_button.grid_remove()
        elif self.pipe_download_var.get() or self.pipe_detect_var.get():
            self.url_label_var.set("Channel Workspace Folder")
            self.example_var.set("Choose the folder created by the channel export step (contains video_links)")
            self.list_browse_button.grid()

    def _choose_folder(self) -> None:
        selected = filedialog.askdirectory(
            title="Choose output folder", initialdir=self.output_var.get() or str(Path.home())
        )
        if selected:
            self.output_var.set(selected)

    def _choose_link_list(self) -> None:
        if self.mode_var.get() == "local":
            selected = filedialog.askopenfilenames(
                title="Choose Local Video Files",
                initialdir=self.output_var.get() or str(Path.home()),
                filetypes=[
                    ("Video files", "*.mp4 *.mkv *.webm *.avi *.mov"),
                    ("All files", "*.*"),
                ],
            )
            if selected:
                self.url_var.set("|".join(selected))
            return

        if self.mode_var.get() == "pipeline" and not self.pipe_fetch_var.get():
            selected = filedialog.askdirectory(
                title="Choose Channel Workspace Folder",
                initialdir=self.output_var.get() or str(Path.home())
            )
        elif self.mode_var.get() == "kb":
            selected = filedialog.askdirectory(
                title="Choose Source Video Folder",
                initialdir=self.output_var.get() or str(Path.home())
            )
        else:
            initial_directory = (
                str(self._last_link_list.parent)
                if self._last_link_list and self._last_link_list.exists()
                else self.output_var.get() or str(Path.home())
            )
            selected = filedialog.askopenfilename(
                title="Choose exported YouTube link list",
                initialdir=initial_directory,
                filetypes=[
                    ("YouTube link lists", "*.txt *.csv"),
                    ("Text files", "*.txt"),
                    ("CSV files", "*.csv"),
                    ("All files", "*.*"),
                ],
            )
        if selected:
            self.url_var.set(selected)

    def _start_download(self) -> None:
        if self._worker and self._worker.is_alive():
            return

        url = self.url_var.get().strip()
        output = self.output_var.get().strip()
        if not url:
            mode = self.mode_var.get()
            if mode in ("batch", "transcript_batch"):
                prompt = "Choose an exported video link list first."
            elif mode == "local":
                prompt = "Choose local video files first."
            elif mode == "kb":
                prompt = "Choose a source video folder first."
            elif mode == "kb_query":
                prompt = "Please enter a question first."
            else:
                kind = "channel" if mode == "channel" else "video"
                prompt = f"Paste a YouTube {kind} URL first."
            messagebox.showwarning(APP_NAME, prompt)
            self.url_entry.focus_set()
            return
        if not output:
            messagebox.showwarning(APP_NAME, "Choose an output folder first.")
            return

        self._cancel_event = threading.Event()
        self._last_output = None
        self.progress_var.set(0)
        self.status_var.set("Starting…")
        self._clear_log()
        self._set_running(True)

        mode = self.mode_var.get()
        if mode == "channel":
            self._worker = threading.Thread(
                target=self._run_channel_export,
                args=(url, output, self.include_channel_tabs_var.get()),
                name="channel-export",
                daemon=True,
            )
        elif mode == "batch":
            self._worker = threading.Thread(
                target=self._run_batch_download,
                args=(url, output, self.resume_batch_var.get(), self.parallel_workers_var.get()),
                name="batch-download",
                daemon=True,
            )
        elif mode == "transcript_batch":
            self._worker = threading.Thread(
                target=self._run_transcript_batch,
                args=(url, output, self.resume_batch_var.get(), self.parallel_workers_var.get()),
                name="transcript-batch",
                daemon=True,
            )
        elif mode == "transcript_video":
            self._worker = threading.Thread(
                target=self._run_transcript_video,
                args=(url, output),
                name="transcript-video",
                daemon=True,
            )
        elif mode == "pipeline":
            self._worker = threading.Thread(
                target=self._run_pipeline,
                args=(
                    url,
                    output,
                    self.pipe_fetch_var.get(),
                    self.pipe_download_var.get(),
                    self.pipe_detect_var.get(),
                ),
                name="pipeline",
                daemon=True,
            )
        elif mode == "download":
            self._worker = threading.Thread(
                target=self._run_video_download,
                args=(url, output),
                name="video-download",
                daemon=True,
            )
        elif mode == "local":
            self._worker = threading.Thread(
                target=self._run_local_detection,
                args=(url, output),
                name="local-detection",
                daemon=True,
            )
        elif mode == "kb":
            self._worker = threading.Thread(
                target=self._run_kb_pipeline,
                args=(url, output, self.kb_init_var.get(), self.kb_limit_var.get()),
                name="kb-pipeline",
                daemon=True,
            )
        elif mode == "kb_query":
            self._worker = threading.Thread(
                target=self._run_kb_query,
                args=(url, output),
                name="kb-query",
                daemon=True,
            )
        else:
            self._worker = threading.Thread(
                target=self._run_download,
                args=(url, output, self.keep_sheets_var.get()),
                name="storyboard-download",
                daemon=True,
            )
        self._worker.start()

    def _run_download(self, url: str, output: str, keep_sheets: bool) -> None:
        try:
            result = download_storyboard(
                url,
                output,
                keep_sprite_sheets=keep_sheets,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, message: self._events.put(
                    ("progress", (done, total, message))
                ),
                log_callback=lambda message: self._events.put(("log", message)),
            )
            self._events.put(("storyboard_complete", result))
        except DownloadCancelled as exc:
            self._events.put(("cancelled", str(exc)))
        except StoryboardError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:  # Keep unexpected worker failures inside the GUI.
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_channel_export(
        self, url: str, output: str, include_shorts_and_streams: bool
    ) -> None:
        try:
            result = export_channel_links(
                url,
                output,
                include_shorts_and_streams=include_shorts_and_streams,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, message: self._events.put(
                    ("progress", (done, total, message))
                ),
                log_callback=lambda message: self._events.put(("log", message)),
            )
            self._events.put(("channel_complete", result))
        except ChannelExportCancelled as exc:
            self._events.put(("cancelled", str(exc)))
        except ChannelExportError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_batch_download(
        self, list_file: str, output: str, resume: bool, max_workers: int
    ) -> None:
        try:
            result = download_sprite_sheets_from_list(
                list_file,
                output,
                resume=resume,
                max_workers=max_workers,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, message: self._events.put(
                    ("progress", (done, total, message))
                ),
                log_callback=lambda message: self._events.put(("log", message)),
            )
            self._events.put(("batch_complete", result))
        except BatchStoryboardCancelled as exc:
            self._events.put(("cancelled", str(exc)))
        except BatchStoryboardError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_transcript_video(self, url: str, output: str) -> None:
        from transcript_downloader import download_transcript
        try:
            download_transcript(
                url,
                output,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, message: self._events.put(
                    ("progress", (done, total, message))
                ),
                log_callback=lambda message: self._events.put(("log", message)),
            )
            self._events.put(("download_complete", None))
        except StoryboardError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_transcript_batch(
        self, list_file: str, output: str, resume: bool, max_workers: int
    ) -> None:
        from batch_transcript_downloader import download_transcripts_from_list
        try:
            download_transcripts_from_list(
                list_file,
                output,
                resume=resume,
                workers=max_workers,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, message: self._events.put(
                    ("progress", (done, total, message))
                ),
                log_callback=lambda message: self._events.put(("log", message)),
            )
            self._events.put(("batch_complete", None))
        except StoryboardError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_pipeline(
        self, input_path: str, output: str, do_fetch: bool, do_download: bool, do_detect: bool
    ) -> None:
        try:
            self._events.put(("log", "=== Starting Full Extraction Pipeline ==="))
            
            workspace_folder = Path(output)
            list_file = None
            
            # Step 1: Fetch URLs
            if do_fetch:
                self._events.put(("log", f"Step 1: Fetching video URLs from {input_path}..."))
                result = export_channel_links(
                    input_path, output, include_shorts_and_streams=False,
                    cancel_event=self._cancel_event,
                    progress_callback=lambda done, total, msg: self._events.put(("progress", (done, total, f"[Fetch] {msg}"))),
                    log_callback=lambda msg: self._events.put(("log", msg))
                )
                if not result.text_file or not Path(result.text_file).exists():
                    raise ValueError("Failed to generate video links file.")
                workspace_folder = Path(result.output_directory)
                list_file = str(result.text_file)
                self._events.put(("log", f"Step 1 Complete. Workspace: {workspace_folder}"))
            else:
                workspace_folder = Path(input_path)
                txt_path = workspace_folder / "video_links.txt"
                csv_path = workspace_folder / "video_links.csv"
                if txt_path.exists():
                    list_file = str(txt_path)
                elif csv_path.exists():
                    list_file = str(csv_path)

            # Step 2: Download Sprite Sheets
            frames_csv = None
            if do_download:
                if not list_file:
                    raise ValueError(f"Could not find video_links.txt or .csv in {workspace_folder}")
                self._events.put(("log", f"Step 2: Downloading sprite sheets from {list_file}..."))
                
                batch_result = download_sprite_sheets_from_list(
                    list_file, str(workspace_folder), resume=True, max_workers=4,
                    cancel_event=self._cancel_event,
                    progress_callback=lambda done, total, msg: self._events.put(("progress", (done, total, f"[Download] {msg}"))),
                    log_callback=lambda msg: self._events.put(("log", msg))
                )
                
                # The downloader will have put the sheets in `workspace_folder / {batch_stem}`
                frames_csv = Path(batch_result.output_directory) / "all_frames.csv"
                self._events.put(("log", f"Step 2 Complete. Downloaded: {batch_result.downloaded_count}, CSV: {frames_csv}"))
            elif do_detect and not do_download:
                # Find all_frames.csv recursively in workspace_folder
                found = list(workspace_folder.rglob("all_frames.csv"))
                if not found:
                    raise ValueError(f"Could not find all_frames.csv in {workspace_folder}")
                frames_csv = found[0]

            # Step 3: Run Detection
            if do_detect:
                if not frames_csv or not frames_csv.exists():
                    raise ValueError(f"Required file all_frames.csv not found.")
                
                self._events.put(("log", "Step 3: Running cleavage detection..."))
                self._events.put(("progress", (0, 0, "[Detect] Running detection models in Docker...")))
                
                # Convert paths to be relative to workspace for docker
                # Workspace is typically c:/Users/ASUS/Downloads/AI/Extractor
                workspace_dir = Path(os.getcwd()).resolve()
                try:
                    rel_csv = Path(frames_csv).resolve().relative_to(workspace_dir)
                    # We output the html in workspace_folder / thumbnail_eval
                    rel_out = Path(workspace_folder).resolve().relative_to(workspace_dir)
                except ValueError:
                    raise ValueError("Output directory must be inside the Extractor workspace to use Docker.")

                docker_csv = f"/work/{rel_csv.as_posix()}"
                docker_out = f"/work/{rel_out.as_posix()}/thumbnail_eval"

                # Invoke run.ps1 which runs python in docker
                cmd = [
                    "pwsh", "-Command",
                    f".\\run.ps1 python /work/tools/detect_cleavage.py --csv '{docker_csv}' --output-dir '{docker_out}'"
                ]
                
                self._events.put(("log", f"Executing: {' '.join(cmd)}"))
                
                # We start subprocess manually so we can poll cancel_event
                process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace",
                    universal_newlines=True, cwd=str(_project_root()),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"}
                )
                
                while True:
                    if self._cancel_event.is_set():
                        process.kill()
                        raise BatchStoryboardCancelled("Pipeline cancelled by user.")
                        
                    line = process.stdout.readline() if process.stdout else ""
                    if not line and process.poll() is not None:
                        break
                        
                    if line:
                        self._events.put(("log", line.strip()))
                        
                if process.returncode != 0:
                    raise RuntimeError(f"Detection script failed with code {process.returncode}")
                    
                self._events.put(("log", "Step 3 Complete."))
                self._last_output = workspace_folder / "thumbnail_eval"

            self._events.put(("pipeline_complete", "Full Extraction Pipeline completed successfully!\\n\\nCheck the Activity log for details."))
        except (ChannelExportCancelled, BatchStoryboardCancelled) as exc:
            self._events.put(("cancelled", str(exc)))
        except (ChannelExportError, BatchStoryboardError, ValueError, RuntimeError) as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_kb_pipeline(
        self, source_dir: str, output_dir: str, do_init: bool, limit: int
    ) -> None:
        try:
            self._events.put(("log", "=== Starting Vlog Knowledge Base Pipeline ==="))
            
            src_path = Path(source_dir.strip().strip('"').strip("'"))
            if not src_path.is_dir():
                raise ValueError(f"Source video folder not found: {src_path}")
            
            out_path = Path(output_dir.strip().strip('"').strip("'"))
            out_path.mkdir(parents=True, exist_ok=True)
            
            cmd = [_python_exe(), "-m", "vlog_kb.process"]
            if do_init:
                cmd.append("--init")
                
            if limit <= 0:
                cmd.extend(["--limit", "999999"])
            else:
                cmd.extend(["--limit", str(limit)])
                
            env = os.environ.copy()
            env["VLOG_VIDEOS"] = str(src_path.resolve())
            env["VLOG_WORKSPACE"] = str(out_path.resolve())
            env["PYTHONIOENCODING"] = "utf-8"
            
            self._events.put(("log", f"Source: {src_path}"))
            self._events.put(("log", f"Workspace: {out_path}"))
            self._events.put(("log", f"Executing: {' '.join(cmd)}"))
            self._events.put(("progress", (0, 0, "[KB] Running knowledge extraction...")))
            
            import time
            start_time = time.time()
            
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace",
                universal_newlines=True, cwd=str(Path(__file__).resolve().parent), env=env
            )
            
            while True:
                if self._cancel_event.is_set():
                    process.kill()
                    raise RuntimeError("KB pipeline cancelled by user.")
                    
                line = process.stdout.readline() if process.stdout else ""
                if not line and process.poll() is not None:
                    break
                    
                if line:
                    self._events.put(("log", line.strip()))
                    
                    elapsed = time.time() - start_time
                    elapsed_mins, elapsed_secs = divmod(int(elapsed), 60)
                    time_str = f"Elapsed: {elapsed_mins:02d}:{elapsed_secs:02d}"
                    self._events.put(("time_update", time_str))
                    
            if process.returncode != 0:
                raise RuntimeError(f"KB pipeline failed with code {process.returncode}")
                
            self._events.put(("log", "Vlog Knowledge Base Pipeline Complete."))
            self._last_output = out_path
            self._events.put(("pipeline_complete", "Knowledge Base extraction completed successfully!\n\nCheck the Activity log for details."))
            
        except RuntimeError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_kb_query(self, question: str, workspace_dir: str) -> None:
        try:
            self._events.put(("log", f"=== Asking Knowledge Base ==="))
            
            out_path = Path(workspace_dir.strip().strip('"').strip("'"))
            if not out_path.is_dir():
                raise ValueError(f"Workspace folder not found: {out_path}")
            
            cmd = [_python_exe(), "-m", "vlog_kb.ask", question.strip()]
            
            env = os.environ.copy()
            env["VLOG_WORKSPACE"] = str(out_path.resolve())
            env["PYTHONIOENCODING"] = "utf-8"
            
            self._events.put(("log", f"Workspace: {out_path}"))
            self._events.put(("log", f"Question: {question}"))
            self._events.put(("progress", (0, 0, "[KB] Querying...")))
            
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace",
                universal_newlines=True, cwd=str(Path(__file__).resolve().parent), env=env
            )
            
            full_output = []
            while True:
                if self._cancel_event.is_set():
                    process.kill()
                    raise RuntimeError("KB query cancelled by user.")
                    
                line = process.stdout.readline() if process.stdout else ""
                if not line and process.poll() is not None:
                    break
                    
                if line:
                    self._events.put(("log", line.strip()))
                    full_output.append(line)
                    
            if process.returncode != 0:
                raise RuntimeError(f"KB query failed with code {process.returncode}")
                
            self._events.put(("log", "\nQuery Complete."))
            self._last_output = out_path
            
            # Format output for popup
            out_str = "".join(full_output).strip()
            # Extract just the answer part if possible to make popup cleaner, or just show all
            if "--- Answer ---" in out_str:
                out_str = out_str.split("--- Answer ---")[-1].strip()
                
            self._events.put(("pipeline_complete", f"Query finished!\n\nAnswer:\n{out_str}"))
            
        except RuntimeError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_local_detection(self, input_paths_str: str, output: str) -> None:
        try:
            self._events.put(("log", "=== Starting Local Video Detection ==="))
            # Windows "Copy as path" wraps in double quotes. A quoted string is
            # not an absolute path, so Path(...).resolve() silently prepends the
            # working directory and the file is never found -- the scan then
            # reports success with 0 matches.
            video_files = [v.strip().strip('"').strip("'")
                           for v in input_paths_str.split("|") if v.strip()]
            missing = [v for v in video_files if not Path(v).is_file()]
            if missing:
                raise RuntimeError("Video file not found: " + "; ".join(missing))
            output_dir = Path(output) / "local_eval"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            self._events.put(("log", f"Processing {len(video_files)} local videos..."))
            self._events.put(("progress", (0, 0, "[Detect] Running local detection...")))
            
            threshold = self.local_threshold_var.get()
            extract_fps = self.extract_fps_var.get()
            use_llm = self.use_llm_var.get()
            head = self.available_heads[max(0, self.head_combo.current())][1]
            root = _project_root()
            native = self.native_var.get()
            if native:
                ok, why = _native_ready(root)
                if not ok:
                    self._events.put(("log", f"Native run unavailable ({why}); using Docker."))
                    native = False

            if native:
                # argv list, no shell -- paths with spaces need no quoting
                cmd = [_python_exe(), "tools/detect_cleavage_local.py",
                       "--output", str(output_dir.resolve()),
                       "--threshold", f"{threshold:.2f}",
                       "--extract-fps", f"{extract_fps:.2f}",
                       "--head", head]
                if self.top_scenes_var.get():
                    cmd += ["--top-scenes", str(self.top_scenes_var.get())]
                if use_llm:
                    # host.docker.internal only resolves inside the container
                    cmd += ["--use-llm", "--llm-endpoint",
                            "http://localhost:1234/v1/chat/completions"]
                for vf in video_files:
                    cmd += ["--video", str(Path(vf).resolve())]
            else:
                cmd = [
                    "pwsh", "-Command",
                    f".\run.ps1 python /work/tools/detect_cleavage_local.py"
                    f" --output '{output_dir.resolve()}' --threshold {threshold:.2f}"
                    f" --extract-fps {extract_fps:.2f} --head '/work/{head}'"
                ]
                if self.top_scenes_var.get():
                    cmd[-1] += f" --top-scenes {self.top_scenes_var.get()}"
                if use_llm:
                    cmd[-1] += " --use-llm"
                for vf in video_files:
                    cmd[-1] += f" --video '{Path(vf).resolve()}'"

            self._events.put(("log", f"Executing: {' '.join(cmd)}"))
            
            # Subprocess to run docker
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace",
                universal_newlines=True, cwd=str(_project_root()),
                env={**os.environ, "PYTHONIOENCODING": "utf-8"}
            )
            
            import time
            import re
            start_time = time.time()
            self._events.put(("time_update", "Elapsed: 00:00 | ETA: --:--"))
            
            while True:
                if self._cancel_event.is_set():
                    process.kill()
                    _stop_detection_containers()
                    raise RuntimeError("Detection cancelled by user.")
                    
                line = process.stdout.readline() if process.stdout else ""
                if not line and process.poll() is not None:
                    break
                    
                if line:
                    self._events.put(("log", line.strip()))
                    
                    match = re.search(r"Read (\d+) frames \((\d+)s / (\d+)s\)", line)
                    if match:
                        current_vid_sec = int(match.group(2))
                        total_vid_sec = int(match.group(3))
                        if total_vid_sec > 0:
                            elapsed = time.time() - start_time
                            progress_pct = current_vid_sec / total_vid_sec
                            if progress_pct > 0.01:
                                total_est = elapsed / progress_pct
                                eta = max(0, total_est - elapsed)
                                
                                elapsed_mins, elapsed_secs = divmod(int(elapsed), 60)
                                eta_mins, eta_secs = divmod(int(eta), 60)
                                
                                time_str = f"Elapsed: {elapsed_mins:02d}:{elapsed_secs:02d} | ETA: {eta_mins:02d}:{eta_secs:02d}"
                                self._events.put(("time_update", time_str))
                    
            if process.returncode != 0:
                raise RuntimeError(f"Detection script failed with code {process.returncode}")
                
            self._events.put(("log", "Local Video Detection Complete."))
            self._last_output = output_dir
            self._events.put(("pipeline_complete", "Local video detection completed successfully!\\n\\nCheck the Activity log for details."))
        except RuntimeError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _run_video_download(self, source: str, output: str) -> None:
        """Download real video files from a channel, playlist or link list."""

        try:
            source = source.strip().strip('"').strip("'")
            label_to_key = {v: k for k, v in QUALITY_LABELS.items()}
            quality = label_to_key.get(self.dl_quality_var.get(), "highest")
            limit = self.dl_limit_var.get() or None
            # A local file means the exported link list rather than a URL.
            from_list = Path(source).is_file()
            out_dir = Path(output) / "videos"

            self._events.put(("log", f"Source: {source}"))
            self._events.put(("log",
                f"Quality: {QUALITY_LABELS[quality]}"
                + (f" | stop after {limit}" if limit else " | no limit")
                + f" | {self.dl_workers_var.get()} parallel"
                + (" | resume on" if self.dl_resume_var.get() else " | resume off")))

            result = download_videos(
                source,
                out_dir,
                quality=quality,
                max_videos=limit,
                resume=self.dl_resume_var.get(),
                workers=self.dl_workers_var.get(),
                from_link_list=from_list,
                cancel_event=self._cancel_event,
                progress_callback=lambda done, total, msg:
                    self._events.put(("progress", (done, total, msg))),
                log_callback=lambda msg: self._events.put(("log", msg)),
            )
            self._events.put(("video_download_complete", result))
        except VideoDownloadCancelled as exc:
            self._events.put(("cancelled", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"{type(exc).__name__}: {exc}"))

    def _handle_video_download_complete(self, result: VideoDownloadResult) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress_var.set(100)
        self._last_output = result.output_directory
        self.status_var.set(result.summary)
        self._set_running(False)
        self.open_button.configure(state="normal")
        detail = result.summary
        if result.failed:
            failures = "; ".join(f"{vid}: {err[:80]}" for vid, err in result.failed[:8])
            detail = f"{detail}  |  failed (re-run retries only these): {failures}"
        messagebox.showinfo(APP_NAME, detail + "\n\n" + str(result.output_directory))

    def _cancel_download(self) -> None:
        if self._worker and self._worker.is_alive():
            self._cancel_event.set()
            self.status_var.set("Cancelling…")
            self.cancel_button.configure(state="disabled")
            stopped = _stop_detection_containers()
            if stopped:
                self._append_log(f"Stopped {stopped} running detection container(s).")

    def _drain_events(self) -> None:
        try:
            while True:
                event, payload = self._events.get_nowait()
                if event == "progress":
                    done, total, message = payload  # type: ignore[misc]
                    self.status_var.set(str(message))
                    if total:
                        if str(self.progress["mode"]) != "determinate":
                            self.progress.stop()
                            self.progress.configure(mode="determinate")
                        self.progress_var.set((float(done) / float(total)) * 100)
                    else:
                        if str(self.progress["mode"]) != "indeterminate":
                            self.progress.configure(mode="indeterminate")
                            self.progress.start(12)
                elif event == "log":
                    self._append_log(str(payload))
                elif event == "time_update":
                    self.time_str_var.set(str(payload))
                elif event == "storyboard_complete":
                    self._handle_storyboard_complete(payload)  # type: ignore[arg-type]
                elif event == "channel_complete":
                    self._handle_channel_complete(payload)  # type: ignore[arg-type]
                elif event == "batch_complete":
                    self._handle_batch_complete(payload)  # type: ignore[arg-type]
                elif event == "video_download_complete":
                    self._handle_video_download_complete(payload)  # type: ignore[arg-type]
                elif event == "pipeline_complete":
                    self._handle_pipeline_complete(payload)  # type: ignore[arg-type]
                elif event == "cancelled":
                    self._handle_cancelled(str(payload))
                elif event == "error":
                    self._handle_error(str(payload))
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._drain_events)

    def _handle_storyboard_complete(self, result: DownloadResult) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress_var.set(100)
        self._last_output = result.output_directory
        interval = f" every {result.interval_seconds:.1f}s" if result.interval_seconds else ""
        self.status_var.set(f"Saved {result.thumbnail_count} thumbnails{interval}")
        self._set_running(False)
        self.open_button.configure(state="normal")
        messagebox.showinfo(
            APP_NAME,
            f"Saved {result.thumbnail_count} timeline thumbnails at "
            f"{result.width}×{result.height}.\n\n{result.output_directory}",
        )

    def _handle_channel_complete(self, result: ChannelExportResult) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress_var.set(100)
        self._last_output = result.output_directory
        self._last_link_list = result.text_file
        self.status_var.set(f"Exported {result.link_count} unique channel links")
        self._set_running(False)
        self.open_button.configure(state="normal")
        messagebox.showinfo(
            APP_NAME,
            f"Exported {result.link_count} unique links from {result.channel_name}.\n\n"
            f"Created video_links.txt and video_links.csv in:\n{result.output_directory}",
        )

    def _handle_batch_complete(self, result: BatchStoryboardResult) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress_var.set(100)
        self._last_output = result.output_directory
        self.status_var.set(
            f"Finished — {result.downloaded_count} downloaded, "
            f"{result.skipped_count} skipped, {result.failed_count} failed"
        )
        self._set_running(False)
        self.open_button.configure(state="normal")
        messagebox.showinfo(
            APP_NAME,
            f"Sprite-sheet batch finished.\n\n"
            f"Downloaded: {result.downloaded_count}\n"
            f"Skipped (already complete): {result.skipped_count}\n"
            f"Failed: {result.failed_count}\n"
            f"Total sheets: {result.total_sheet_count}\n\n"
            f"Frame timestamps and video links: all_frames.csv\n\n"
            f"{result.output_directory}",
        )

    def _handle_pipeline_complete(self, result_msg: str) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress_var.set(100)
        self.status_var.set("Pipeline finished")
        self._set_running(False)
        self.open_button.configure(state="normal")
        messagebox.showinfo(APP_NAME, result_msg)

    def _handle_cancelled(self, message: str) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.status_var.set("Cancelled")
        self._append_log(message)
        self._set_running(False)

    def _handle_error(self, message: str) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.status_var.set("Operation failed")
        self._append_log(message)
        self._set_running(False)
        messagebox.showerror(APP_NAME, message)

    def _set_running(self, running: bool) -> None:
        normal_or_disabled = "disabled" if running else "normal"
        self.url_entry.configure(state=normal_or_disabled)
        self.output_entry.configure(state=normal_or_disabled)
        self.browse_button.configure(state=normal_or_disabled)
        self.keep_sheets_check.configure(state=normal_or_disabled)
        self.include_channel_tabs_check.configure(state=normal_or_disabled)
        self.resume_batch_check.configure(state=normal_or_disabled)
        self.pipe_fetch_check.configure(state=normal_or_disabled)
        self.pipe_download_check.configure(state=normal_or_disabled)
        self.pipe_detect_check.configure(state=normal_or_disabled)
        self.kb_init_check.configure(state=normal_or_disabled)
        self.kb_limit_spin.configure(state="disabled" if running else "normal")
        self.parallel_workers_spinbox.configure(
            state="disabled" if running else "readonly"
        )
        self.list_browse_button.configure(state=normal_or_disabled)
        self.video_mode_button.configure(state=normal_or_disabled)
        self.channel_mode_button.configure(state=normal_or_disabled)
        self.batch_mode_button.configure(state=normal_or_disabled)
        self.pipeline_mode_button.configure(state=normal_or_disabled)
        self.local_mode_button.configure(state=normal_or_disabled)
        self.kb_mode_button.configure(state=normal_or_disabled)
        self.kb_query_mode_button.configure(state=normal_or_disabled)
        self.download_button.configure(state=normal_or_disabled)
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.open_button.configure(state="disabled")

    def _append_log(self, message: str) -> None:
        if not message:
            return
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _open_output(self) -> None:
        if not self._last_output or not self._last_output.exists():
            return
        try:
            if sys.platform == "win32":
                os.startfile(self._last_output)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self._last_output)])
            else:
                subprocess.Popen(["xdg-open", str(self._last_output)])
        except OSError as exc:
            messagebox.showerror(APP_NAME, f"Could not open the output folder: {exc}")

    def _on_close(self) -> None:
        if self._worker and self._worker.is_alive():
            should_close = messagebox.askyesno(
                APP_NAME, "An operation is still running. Cancel it and close the app?"
            )
            if not should_close:
                return
            self._cancel_event.set()
            _stop_detection_containers()
        self.root.destroy()


def _default_output_directory() -> Path:
    downloads = Path.home() / "Downloads"
    base = downloads if downloads.is_dir() else Path.home()
    return base / "YouTube Timeline Thumbnails"


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def main() -> None:
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    TimelineThumbnailApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
