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
from storyboard_downloader import (
    DownloadCancelled,
    DownloadResult,
    StoryboardError,
    download_storyboard,
)


APP_NAME = "YouTube Timeline & Channel Tools"
VIDEO_EXAMPLE_URL = "https://www.youtube.com/watch?v=WQm6ZJ921y8"
CHANNEL_EXAMPLE_URL = "https://www.youtube.com/@OpenAI"


class TimelineThumbnailApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_NAME)
        self.root.minsize(680, 600)
        self.root.geometry("760x680")

        self.mode_var = tk.StringVar(value="video")
        self.url_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(_default_output_directory()))
        self.keep_sheets_var = tk.BooleanVar(value=False)
        self.include_channel_tabs_var = tk.BooleanVar(value=True)
        self.resume_batch_var = tk.BooleanVar(value=True)
        self.parallel_workers_var = tk.IntVar(value=4)
        self.subtitle_var = tk.StringVar()
        self.url_label_var = tk.StringVar()
        self.example_var = tk.StringVar()
        self.primary_button_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)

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

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=24)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(10, weight=1)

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
        self.batch_mode_button = ttk.Radiobutton(
            mode_row,
            text="Sprite sheets from exported list",
            value="batch",
            variable=self.mode_var,
            command=self._on_mode_changed,
        )
        self.batch_mode_button.grid(row=1, column=0, columnspan=2, sticky="w", pady=(7, 0))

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

        activity = ttk.LabelFrame(outer, text="Activity", padding=12)
        activity.grid(row=10, column=0, sticky="nsew")
        activity.columnconfigure(0, weight=1)
        activity.rowconfigure(2, weight=1)

        ttk.Label(activity, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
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

        actions = ttk.Frame(outer)
        actions.grid(row=11, column=0, sticky="ew", pady=(18, 0))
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
            self.batch_options.grid()
            self.list_browse_button.grid()
        else:
            self.subtitle_var.set(
                "Download every timeline preview without scrubbing through the video."
            )
            self.url_label_var.set("YouTube video URL")
            self.example_var.set(f"Example: {VIDEO_EXAMPLE_URL}")
            self.primary_button_var.set("Download Thumbnails")
            self.include_channel_tabs_check.grid_remove()
            self.batch_options.grid_remove()
            self.keep_sheets_check.grid()
            self.list_browse_button.grid_remove()

    def _choose_folder(self) -> None:
        selected = filedialog.askdirectory(
            title="Choose output folder", initialdir=self.output_var.get() or str(Path.home())
        )
        if selected:
            self.output_var.set(selected)

    def _choose_link_list(self) -> None:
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
            if mode == "batch":
                prompt = "Choose an exported video link list first."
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
                name="channel-link-export",
                daemon=True,
            )
        elif mode == "batch":
            self._worker = threading.Thread(
                target=self._run_batch_download,
                args=(
                    url,
                    output,
                    self.resume_batch_var.get(),
                    self.parallel_workers_var.get(),
                ),
                name="batch-storyboard-download",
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

    def _cancel_download(self) -> None:
        if self._worker and self._worker.is_alive():
            self._cancel_event.set()
            self.status_var.set("Cancelling…")
            self.cancel_button.configure(state="disabled")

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
                elif event == "storyboard_complete":
                    self._handle_storyboard_complete(payload)  # type: ignore[arg-type]
                elif event == "channel_complete":
                    self._handle_channel_complete(payload)  # type: ignore[arg-type]
                elif event == "batch_complete":
                    self._handle_batch_complete(payload)  # type: ignore[arg-type]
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
        self.parallel_workers_spinbox.configure(
            state="disabled" if running else "readonly"
        )
        self.list_browse_button.configure(state=normal_or_disabled)
        self.video_mode_button.configure(state=normal_or_disabled)
        self.channel_mode_button.configure(state=normal_or_disabled)
        self.batch_mode_button.configure(state=normal_or_disabled)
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
