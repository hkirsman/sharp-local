"""Qt (PySide6) UI — works with Homebrew Python without system Tcl/Tk."""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Mapping

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sharp_local_batch.batch_runner import WatchController, scan_jobs
from sharp_local_batch.gui_settings import (
    clear_saved_batch_gui_settings,
    default_batch_gui_settings,
    load_batch_gui_settings,
    save_batch_gui_settings,
)
from sharp_local_batch.core import (
    DEFAULT_DECIMATION_METHOD,
    DEFAULT_SHARP_SIZE,
    DEFAULT_SPZ_VERSION,
    PHOTOS_LIBRARY_MIRROR_HELP,
    SPZ_VERSIONS,
    PlySidecarResult,
    default_macos_photos_library_path,
    format_elapsed_for_log,
    is_photos_library_bundle,
    output_ply_path_for_job,
    sidecar_ply_path,
    update_ply_sidecar,
)
from sharp_local_batch.gpu_decimate import fast_available
from sharp_local_batch.gui_text import (
    FAST_UNAVAILABLE_NOTE,
    METHOD_LABELS,
    METHOD_TOOLTIP,
    SPZ_ONLY_LABEL,
    SIZE_LABELS,
    SIZE_TOOLTIP,
    SPZ_ONLY_TOOLTIP,
    method_for_label,
    method_label,
    size_for_label,
    size_label,
)
from sharp_local_batch.network import server_status

# Left margin for the options that belong to the checkbox above them (#64):
# about a checkbox indicator and its gap, so they line up with its label.
_SUB_INDENT = 24
# Extra space between groups of options.
_GROUP_GAP = 6


def _sub_row(parent: QVBoxLayout) -> QHBoxLayout:
    """An indented row in ``parent`` for the options under a checkbox."""
    row = QHBoxLayout()
    row.setContentsMargins(_SUB_INDENT, 0, 0, 0)
    parent.addLayout(row)
    return row


class _Bridge(QObject):
    """Cross-thread signals (Qt delivers slots on the GUI thread)."""

    job_finished = Signal(object)
    watch_enqueue = Signal(object)
    server_log = Signal(str)
    model_status = Signal(object)


class SharpBatchQtWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        from sharp_local_batch._version import __version__

        self.setWindowTitle(f"Sharp Local batch {__version__}")
        self.resize(720, 540)

        self._job_q: queue.Queue[Path] = queue.Queue()
        self._quit_app = threading.Event()
        self._opts_lock = threading.Lock()
        self._snap_lim = False
        self._snap_max: int | None = None
        self._snap_method = DEFAULT_DECIMATION_METHOD
        self._snap_sharp_size = DEFAULT_SHARP_SIZE
        self._snap_skip = True
        self._snap_spz = True
        self._snap_spz_only = False
        self._snap_spz_version = DEFAULT_SPZ_VERSION
        self._snap_remove_ply_after_spz = False
        self._batch_total = 0
        self._batch_done = 0
        self._batch_start_time = 0.0
        self._watch: WatchController | None = None
        self._processed_session = 0
        self._snap_mirror_output: Path | None = None
        self._snap_input_root: Path | None = None
        self._model_state = "idle"
        self._model_busy_download = False
        self._model_busy_cancel = False

        self._bridge = _Bridge()
        self._bridge.job_finished.connect(self._on_job_done, Qt.QueuedConnection)
        self._bridge.watch_enqueue.connect(self._on_watch_enqueue, Qt.QueuedConnection)
        self._bridge.server_log.connect(self._on_server_log, Qt.QueuedConnection)
        self._bridge.model_status.connect(self._on_model_status, Qt.QueuedConnection)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        model_box = QGroupBox("SHARP model")
        model_layout = QVBoxLayout(model_box)
        model_layout.setContentsMargins(8, 10, 8, 8)
        self._model_status_label = QLabel("Checking SHARP model…")
        self._model_status_label.setWordWrap(True)
        model_layout.addWidget(self._model_status_label)
        self._model_progress = QProgressBar()
        self._model_progress.setRange(0, 100)
        self._model_progress.setValue(0)
        self._model_progress.setVisible(False)
        model_layout.addWidget(self._model_progress)
        model_btns = QHBoxLayout()
        self._model_download_btn = QPushButton("Download")
        self._model_download_btn.setToolTip(
            "Download the Apple SHARP checkpoint (~2.6 GB) into the local torch cache."
        )
        self._model_download_btn.clicked.connect(self._on_model_download)
        model_btns.addWidget(self._model_download_btn)
        self._model_cancel_btn = QPushButton("Cancel")
        self._model_cancel_btn.setToolTip(
            "Stop the download. Progress is discarded; you can start again later."
        )
        self._model_cancel_btn.clicked.connect(self._on_model_cancel)
        self._model_cancel_btn.setVisible(False)
        model_btns.addWidget(self._model_cancel_btn)
        self._model_remove_btn = QPushButton("Remove")
        self._model_remove_btn.setToolTip(
            "Delete the cached checkpoint to free disk space. Download again when needed."
        )
        self._model_remove_btn.clicked.connect(self._on_model_remove)
        model_btns.addWidget(self._model_remove_btn)
        model_btns.addStretch()
        model_layout.addLayout(model_btns)
        layout.addWidget(model_box)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Folder"))
        self._folder_edit = QLineEdit()
        row1.addWidget(self._folder_edit, stretch=1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row1.addWidget(browse)
        layout.addLayout(row1)

        self._photos_lib_chk: QCheckBox | None = None
        if sys.platform == "darwin":
            self._photos_lib_chk = QCheckBox(
                "Use system Photos library as source folder "
                "(Photos Library.photoslibrary; mirror required)"
            )
            self._photos_lib_chk.toggled.connect(self._on_photos_lib_toggled)
            layout.addWidget(self._photos_lib_chk)
            _photos_hint = QLabel(
                "Fills the Folder field above — one source only, not an extra path. "
                "Uncheck to browse your own folder."
            )
            _photos_hint.setWordWrap(True)
            _photos_hint.setStyleSheet("color: #666; margin-left: 22px;")
            layout.addWidget(_photos_hint)

        self._mirror_chk = QCheckBox("Mirror PLY output (same subfolders under target)")
        self._mirror_chk.toggled.connect(self._sync_mirror_widgets)
        layout.addWidget(self._mirror_chk)
        mirror_hint = QLabel(
            "Example: ~/Photos/source/folder1/example.jpg → "
            "target_mirror/Photos/source/folder1/example.ply "
            "(path under the mirror target repeats from your home folder)."
        )
        mirror_hint.setWordWrap(True)
        mirror_hint.setStyleSheet("color: #666;")
        mirror_hint.setContentsMargins(_SUB_INDENT, 0, 0, 0)
        layout.addWidget(mirror_hint)

        mirror_target_row = _sub_row(layout)
        self._mirror_target_label = QLabel("Target folder")
        mirror_target_row.addWidget(self._mirror_target_label)
        self._output_mirror_edit = QLineEdit()
        mirror_target_row.addWidget(self._output_mirror_edit, stretch=1)
        self._mirror_browse_btn = QPushButton("Browse…")
        self._mirror_browse_btn.clicked.connect(self._browse_mirror)
        mirror_target_row.addWidget(self._mirror_browse_btn)
        self._sync_mirror_widgets(False)

        # Which photos a run picks up. Off, up-to-date PLY files are skipped, also
        # when Watch folder sees a file change; one switch, like --force-all.
        layout.addSpacing(_GROUP_GAP)
        photos_row = QHBoxLayout()
        photos_row.setSpacing(16)
        self._recursive_chk = QCheckBox("Include subfolders")
        self._recursive_chk.setChecked(True)
        photos_row.addWidget(self._recursive_chk)
        self._force_all_chk = QCheckBox("Reprocess all (ignore PLY freshness)")
        self._force_all_chk.setToolTip(
            "Make every photo again, even when its PLY or .spz is up to date. "
            "Off: only new and changed photos are processed."
        )
        photos_row.addWidget(self._force_all_chk)
        photos_row.addStretch()
        layout.addLayout(photos_row)

        layout.addSpacing(_GROUP_GAP)
        size_row = QHBoxLayout()
        size_label = QLabel("SHARP size")
        size_label.setToolTip(SIZE_TOOLTIP)
        size_row.addWidget(size_label)
        self._size_combo = QComboBox()
        self._size_combo.addItems(list(SIZE_LABELS))
        self._size_combo.setToolTip(SIZE_TOOLTIP)
        size_row.addWidget(self._size_combo)
        size_row.addStretch()
        layout.addLayout(size_row)

        layout.addSpacing(_GROUP_GAP)
        self._limit_chk = QCheckBox("Limit splat count")
        self._limit_chk.setToolTip(
            "After SHARP, reduce the splat count with the chosen Method: "
            "PlayCanvas splat-transform for Uniform and Adaptive, a GPU merge "
            "for Fast.\nhttps://github.com/playcanvas/splat-transform"
        )
        layout.addWidget(self._limit_chk)
        limit_row = _sub_row(layout)
        self._max_label = QLabel("Max splats")
        limit_row.addWidget(self._max_label)
        self._max_edit = QLineEdit("500000")
        self._max_edit.setMinimumWidth(120)
        self._max_edit.setFixedWidth(132)
        limit_row.addWidget(self._max_edit)
        limit_row.addSpacing(12)
        self._method_label = QLabel("Method")
        limit_row.addWidget(self._method_label)
        self._method_combo = QComboBox()
        self._method_combo.addItems(list(METHOD_LABELS))
        self._method_combo.setToolTip(METHOD_TOOLTIP)
        limit_row.addWidget(self._method_combo)
        limit_row.addStretch()
        note_row = _sub_row(layout)
        self._fast_note = QLabel(FAST_UNAVAILABLE_NOTE)
        self._fast_note.setWordWrap(True)
        self._fast_note.hide()
        note_row.addWidget(self._fast_note)
        self._method_combo.currentTextChanged.connect(self._sync_fast_note)

        layout.addSpacing(_GROUP_GAP)
        self._spz_chk = QCheckBox("Export SPZ")
        self._spz_chk.setChecked(True)
        layout.addWidget(self._spz_chk)
        spz_row = _sub_row(layout)
        self._spz_version_label = QLabel("Version")
        spz_row.addWidget(self._spz_version_label)
        self._spz_version_combo = QComboBox()
        self._spz_version_combo.addItems([str(v) for v in SPZ_VERSIONS])
        self._spz_version_combo.setCurrentIndex(SPZ_VERSIONS.index(DEFAULT_SPZ_VERSION))
        self._spz_version_combo.setToolTip(
            "SPZ format version. 3 is the default. 2 is for viewers that read only "
            "version 2, such as the Meta Spatial SDK. Version 4, the newest, "
            "is not offered yet.\n"
            "A .spz in the other version is written again; when its PLY was "
            "removed, it is rewritten from the .spz itself, with no new render."
        )
        spz_row.addWidget(self._spz_version_combo)
        spz_row.addSpacing(12)
        self._remove_ply_chk = QCheckBox("Remove PLY after successful SPZ")
        self._remove_ply_chk.setChecked(True)
        self._remove_ply_chk.setToolTip(
            "Deletes the .ply only after .spz is written successfully. "
            "The web preview tool is unchanged; batch only. "
            "Without a PLY, the next batch run will run SHARP again for that image."
        )
        spz_row.addWidget(self._remove_ply_chk)
        spz_row.addStretch()

        # A mode rather than an SPZ option: ticking it turns Export SPZ on and locks it.
        layout.addSpacing(_GROUP_GAP)
        self._spz_only_chk = QCheckBox(SPZ_ONLY_LABEL)
        self._spz_only_chk.setToolTip(SPZ_ONLY_TOOLTIP)
        layout.addWidget(self._spz_only_chk)
        self._limit_chk.toggled.connect(self._sync_limit_widgets)
        self._spz_chk.toggled.connect(self._sync_remove_ply_widgets)
        self._spz_only_chk.toggled.connect(self._on_spz_only_toggled)
        self._sync_limit_widgets()
        self._on_spz_only_toggled(self._spz_only_chk.isChecked())
        self._sync_remove_ply_widgets()

        row4 = QHBoxLayout()
        self._scan_btn = QPushButton("Start batch")
        self._scan_btn.clicked.connect(self._on_scan)
        row4.addWidget(self._scan_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setToolTip("Clear the photos still waiting. The one in progress finishes.")
        self._stop_btn.clicked.connect(self._on_stop)
        self._stop_btn.setEnabled(False)
        row4.addWidget(self._stop_btn)
        reset_btn = QPushButton("Reset settings")
        reset_btn.setToolTip("Restore defaults and clear saved preferences for next launch.")
        reset_btn.clicked.connect(self._on_reset_settings)
        row4.addWidget(reset_btn)
        self._watch_chk = QCheckBox("Watch folder (new / changed images)")
        self._watch_chk.toggled.connect(self._on_watch_toggled)
        row4.addWidget(self._watch_chk)
        layout.addLayout(row4)

        # Server mode row
        srv_row = QHBoxLayout()
        self._srv_btn = QPushButton("Start server")
        self._srv_btn.setToolTip(
            "Start a local HTTP server. Other apps can POST images to /transform "
            "and receive splat files. See docs/http-api.md."
        )
        self._srv_btn.clicked.connect(self._on_toggle_server)
        srv_row.addWidget(self._srv_btn)
        self._lan_chk = QCheckBox("Allow other devices on this network")
        self._lan_chk.setToolTip(
            "On: phones and other computers on this network can use the server. "
            "Off: only apps on this computer can."
        )
        srv_row.addWidget(self._lan_chk)
        self._srv_label = QLabel("Server stopped")
        self._srv_label.setStyleSheet("color: #666;")
        # Selectable, so the address can be copied into another device's settings.
        self._srv_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        srv_row.addWidget(self._srv_label, stretch=1)
        layout.addLayout(srv_row)
        self._srv_thread: threading.Thread | None = None
        self._srv_httpd: object | None = None
        self._srv_running = False
        # A network setting applied while the server runs (Reset settings), held for the
        # next start: the greyed-out switch keeps showing how the running server is bound.
        self._lan_after_stop: bool | None = None

        # The batch's state sits on the heading's line, empty until a batch runs.
        progress_head = QHBoxLayout()
        progress_head.addWidget(QLabel("Batch progress"))
        progress_head.addStretch()
        self._progress_label = QLabel("")
        self._progress_label.setStyleSheet("color: #666;")
        progress_head.addWidget(self._progress_label)
        layout.addLayout(progress_head)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        layout.addWidget(self._progress)

        log_box = QGroupBox("Log")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(8, 10, 8, 12)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        # Grows with the window; small enough that the window fits a 13" laptop.
        self._log.setMinimumHeight(120)
        self._log.setStyleSheet(
            "QTextEdit {"
            "  border: 1px solid #a8a8a8;"
            "  border-radius: 4px;"
            "  background-color: #ffffff;"
            "  padding: 2px;"
            "}"
        )
        log_layout.addWidget(self._log)
        layout.addWidget(log_box, stretch=1)

        hint = (
            "PLY next to each image when mirror output is off; with mirror on, PLY goes "
            "under the target folder for mirror. Optional Limit splat count uses "
            'PlayCanvas <a href="https://github.com/playcanvas/splat-transform">'
            "splat-transform</a> (Uniform, Adaptive) or a GPU merge (Fast)."
        )
        foot = QLabel(hint)
        foot.setTextFormat(Qt.TextFormat.RichText)
        foot.setOpenExternalLinks(True)
        foot.setWordWrap(True)
        foot.setStyleSheet("color: #666;")
        foot.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        fm = foot.fontMetrics()
        foot.setMinimumHeight(fm.height() * 4 + fm.leading() + 4)
        layout.addSpacing(8)
        layout.addWidget(foot)

        threading.Thread(target=self._worker_loop, daemon=True).start()

        self._apply_persisted_settings(load_batch_gui_settings())
        self._model_timer = QTimer(self)
        self._model_timer.setInterval(1000)
        self._model_timer.timeout.connect(self._poll_model_status)
        self._model_timer.start()
        self._poll_model_status()
        # The worker thread empties the queue, so poll rather than signal.
        self._stop_timer = QTimer(self)
        self._stop_timer.setInterval(300)
        self._stop_timer.timeout.connect(self._sync_stop_btn)
        self._stop_timer.start()

    def _collect_persisted_settings(self) -> dict[str, object]:
        use_pl = (
            bool(self._photos_lib_chk.isChecked())
            if self._photos_lib_chk is not None
            else False
        )
        return {
            "folder": self._folder_edit.text().strip(),
            "recursive": self._recursive_chk.isChecked(),
            "force_all": self._force_all_chk.isChecked(),
            "limit_splats": self._limit_chk.isChecked(),
            "max_splats": self._max_edit.text().strip() or "500000",
            "decimation_method": self._decimation_method(),
            "sharp_size": self._sharp_size(),
            "export_spz": self._spz_chk.isChecked(),
            "spz_version": self._spz_version(),
            "spz_only": self._spz_only_chk.isChecked(),
            "remove_ply_after_spz": self._remove_ply_chk.isChecked(),
            "mirror": self._mirror_chk.isChecked(),
            "output_mirror": self._output_mirror_edit.text().strip(),
            "use_photos_library": use_pl,
            "allow_network": self._allow_network_setting(),
        }

    def _allow_network_setting(self) -> bool:
        if self._lan_after_stop is not None:
            return self._lan_after_stop
        return bool(self._lan_chk.isChecked())

    def _set_allow_network(self, value: bool) -> None:
        if self._srv_running:
            self._lan_after_stop = value
        else:
            self._lan_chk.setChecked(value)
            self._lan_after_stop = None

    def _apply_persisted_settings(self, d: Mapping[str, object]) -> None:
        self._set_allow_network(bool(d.get("allow_network", False)))
        self._recursive_chk.setChecked(bool(d.get("recursive", True)))
        self._force_all_chk.setChecked(bool(d.get("force_all", False)))
        self._limit_chk.setChecked(bool(d.get("limit_splats", False)))
        self._max_edit.setText(str(d.get("max_splats", "500000")))
        method = str(d.get("decimation_method", DEFAULT_DECIMATION_METHOD))
        self._method_combo.setCurrentText(method_label(method))
        self._size_combo.setCurrentText(size_label(d.get("sharp_size", DEFAULT_SHARP_SIZE)))
        self._spz_chk.setChecked(bool(d.get("export_spz", True)))
        version = d.get("spz_version", DEFAULT_SPZ_VERSION)
        self._spz_version_combo.setCurrentIndex(
            SPZ_VERSIONS.index(version if version in SPZ_VERSIONS else DEFAULT_SPZ_VERSION)
        )
        self._spz_only_chk.setChecked(bool(d.get("spz_only", False)))
        self._remove_ply_chk.setChecked(bool(d.get("remove_ply_after_spz", True)))
        self._output_mirror_edit.setText(str(d.get("output_mirror", "")))

        use_pl = bool(d.get("use_photos_library", False)) and sys.platform == "darwin"
        lib_ok = False
        if use_pl and self._photos_lib_chk is not None:
            lib = default_macos_photos_library_path()
            lib_ok = lib.is_dir()

        if use_pl and lib_ok and self._photos_lib_chk is not None:
            self._photos_lib_chk.setChecked(True)
        else:
            if self._photos_lib_chk is not None:
                self._photos_lib_chk.setChecked(False)
            self._folder_edit.setText(str(d.get("folder", "")))
            self._mirror_chk.setChecked(bool(d.get("mirror", False)))

        self._sync_limit_widgets()
        self._on_spz_only_toggled(self._spz_only_chk.isChecked())
        self._sync_remove_ply_widgets()
        self._sync_mirror_widgets(self._mirror_chk.isChecked())

    # save_batch_gui_settings removes gui_settings.json when merged values match defaults.
    def _persist_gui_settings(self) -> None:
        try:
            save_batch_gui_settings(self._collect_persisted_settings())
        except OSError:
            pass

    @Slot()
    def _on_reset_settings(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset settings",
            "Restore all options to defaults and forget saved preferences?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        clear_saved_batch_gui_settings()
        self._apply_persisted_settings(default_batch_gui_settings())
        self._log_line("--- Settings reset to defaults (saved preferences cleared) ---")

    def _sync_limit_widgets(self) -> None:
        on = self._limit_chk.isChecked()
        for w in (self._max_label, self._max_edit, self._method_label, self._method_combo):
            w.setEnabled(on)
        self._sync_fast_note()

    def _sync_fast_note(self, _label: str = "") -> None:
        fast = self._limit_chk.isChecked() and self._decimation_method() == "fast"
        self._fast_note.setVisible(fast and not fast_available())

    def _decimation_method(self) -> str:
        return method_for_label(self._method_combo.currentText())

    def _spz_version(self) -> int:
        return SPZ_VERSIONS[self._spz_version_combo.currentIndex()]

    def _sharp_size(self) -> int:
        return size_for_label(self._size_combo.currentText())

    @Slot(bool)
    def _on_spz_only_toggled(self, checked: bool) -> None:
        if checked:
            self._spz_chk.setChecked(True)
            self._spz_chk.setEnabled(False)
        else:
            self._spz_chk.setEnabled(True)
        self._sync_limit_widgets()
        self._sync_remove_ply_widgets()

    @Slot(bool)
    def _sync_remove_ply_widgets(self, _checked: bool = False) -> None:
        spz_on = self._spz_chk.isChecked()
        self._spz_version_label.setEnabled(spz_on)
        self._spz_version_combo.setEnabled(spz_on)
        if spz_on:
            self._remove_ply_chk.setEnabled(True)
        else:
            self._remove_ply_chk.setChecked(False)
            self._remove_ply_chk.setEnabled(False)

    def _sync_mirror_widgets(self, _checked: bool) -> None:
        on = self._mirror_chk.isChecked()
        self._mirror_target_label.setEnabled(on)
        self._output_mirror_edit.setEnabled(on)
        self._mirror_browse_btn.setEnabled(on)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select folder")
        if d:
            self._folder_edit.setText(d)

    def _browse_mirror(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select target folder for mirror")
        if d:
            self._output_mirror_edit.setText(d)

    @Slot(bool)
    def _on_photos_lib_toggled(self, checked: bool) -> None:
        if not checked:
            self._mirror_chk.setEnabled(True)
            return
        lib = default_macos_photos_library_path()
        if not lib.is_dir():
            QMessageBox.warning(
                self,
                "Apple Photos library",
                f"Photos Library.photoslibrary not found:\n{lib}",
            )
            self._photos_lib_chk.setChecked(False)
            return
        self._folder_edit.setText(str(lib))
        self._mirror_chk.setChecked(True)
        self._mirror_chk.setEnabled(False)

    def _apple_photos_bundle_mode(self) -> bool:
        return (
            sys.platform == "darwin"
            and self._photos_lib_chk is not None
            and self._photos_lib_chk.isChecked()
        )

    def _snapshot_opts(self) -> None:
        lim = self._limit_chk.isChecked()
        mx = self._parse_max_splats() if lim else None
        if lim and mx is None:
            mx = 500_000
        skip = not self._force_all_chk.isChecked()
        mirror = self._mirror_chk.isChecked()
        m_out: Path | None = None
        i_root: Path | None = None
        if mirror:
            mor = self._output_mirror_edit.text().strip()
            if mor:
                m_out = Path(mor).expanduser().resolve()
            if self._apple_photos_bundle_mode():
                lib = default_macos_photos_library_path().expanduser().resolve()
                if lib.is_dir():
                    i_root = lib
            else:
                fr = self._folder_edit.text().strip()
                if fr:
                    i_root = Path(fr).expanduser().resolve()
        spz = self._spz_chk.isChecked()
        spz_only = self._spz_only_chk.isChecked()
        rm_ply = self._remove_ply_chk.isChecked()
        with self._opts_lock:
            self._snap_lim = bool(lim)
            self._snap_max = mx if lim else None
            self._snap_method = self._decimation_method()
            self._snap_sharp_size = self._sharp_size()
            self._snap_skip = skip
            self._snap_spz = spz
            self._snap_spz_only = spz_only
            self._snap_spz_version = self._spz_version()
            self._snap_remove_ply_after_spz = rm_ply
            self._snap_mirror_output = m_out
            self._snap_input_root = i_root

    def _parse_max_splats(self) -> int | None:
        if not self._limit_chk.isChecked():
            return None
        raw = self._max_edit.text().strip()
        try:
            n = int(raw, 10)
        except ValueError:
            return None
        if n < 1:
            return None
        return min(n, 10_000_000)

    def _limit_options_valid(self) -> bool:
        if not self._limit_chk.isChecked():
            return True
        if self._parse_max_splats() is None:
            QMessageBox.critical(
                self,
                "Invalid max splats",
                "Enter a positive integer for max splats when limit is enabled.",
            )
            return False
        return True

    @staticmethod
    def _format_model_bytes(n: int) -> str:
        if n <= 0:
            return "-"
        mb = n / (1024 * 1024)
        if mb >= 1024:
            gb = mb / 1024
            return f"{round(gb) if gb >= 10 else f'{gb:.1f}'} GB"
        if mb < 100:
            return f"{mb:.1f} MB"
        return f"{round(mb)} MB"

    def _jobs_busy(self) -> bool:
        if self._batch_total > 0 and self._batch_done < self._batch_total:
            return True
        if not self._job_q.empty():
            return True
        from sharp_local_batch.core import PREDICT_LOCK

        return PREDICT_LOCK.locked()

    def _sync_stop_btn(self) -> None:
        """Stop clears the queue, so it is on only while photos wait in it."""
        waiting = not self._job_q.empty()
        if self._stop_btn.isEnabled() != waiting:
            self._stop_btn.setEnabled(waiting)

    def _sync_model_gated_widgets(self) -> None:
        ready = self._model_state == "ready"
        downloading = self._model_state == "downloading" or self._model_busy_download
        busy = self._jobs_busy()
        self._scan_btn.setEnabled(ready)
        # The next step stands out: Download until the model is there, then Start batch.
        self._model_download_btn.setDefault(not ready)
        self._scan_btn.setDefault(ready)
        # Allow unchecking watch even when not ready; only block enabling.
        if not ready and self._watch_chk.isChecked():
            self._watch_chk.blockSignals(True)
            self._watch_chk.setChecked(False)
            self._watch_chk.blockSignals(False)
            if self._watch is not None:
                self._watch.stop()
                self._watch = None
        self._watch_chk.setEnabled(ready or self._watch_chk.isChecked())
        if not self._srv_running:
            self._srv_btn.setEnabled(ready)
        self._model_download_btn.setEnabled(
            self._model_state in ("idle", "error") and not downloading
        )
        self._model_remove_btn.setEnabled(ready and not busy and not downloading)
        if self._model_state == "ready":
            self._model_download_btn.setVisible(False)
            self._model_cancel_btn.setVisible(False)
            self._model_remove_btn.setVisible(True)
        elif downloading:
            self._model_download_btn.setVisible(False)
            self._model_cancel_btn.setVisible(True)
            self._model_cancel_btn.setEnabled(not self._model_busy_cancel)
            self._model_remove_btn.setVisible(False)
        else:
            self._model_download_btn.setVisible(True)
            self._model_cancel_btn.setVisible(False)
            self._model_download_btn.setText(
                "Retry" if self._model_state == "error" else "Download"
            )
            self._model_remove_btn.setVisible(False)

    @Slot()
    def _poll_model_status(self) -> None:
        try:
            from sharp_local_batch.model_download import get_download_manager

            status = get_download_manager().status_dict()
        except Exception as exc:
            self._model_status_label.setText(f"Model status unavailable: {exc}")
            return
        self._on_model_status(status)

    @Slot(object)
    def _on_model_status(self, status: object) -> None:
        if not isinstance(status, dict):
            return
        state = str(status.get("state") or "idle")
        self._model_state = state
        self._model_busy_download = state == "downloading"
        if state != "downloading":
            self._model_busy_cancel = False
        total = int(status.get("bytes_total") or 0)
        done = int(status.get("bytes_downloaded") or 0)
        percent = int(status.get("percent") or 0)
        size_exact = bool(status.get("size_exact"))
        size_label = (
            self._format_model_bytes(total)
            if total > 0
            else "~2.6 GB"
        )
        if total > 0 and not size_exact and state != "ready":
            size_label = f"~{size_label}"

        if state == "ready":
            self._model_status_label.setText(f"SHARP model ready · {size_label}")
            self._model_progress.setVisible(False)
        elif state == "downloading":
            msg = str(status.get("message") or "")
            if "cancel" in msg.lower():
                self._model_status_label.setText(msg)
            else:
                left = (
                    f"{self._format_model_bytes(done)} / {self._format_model_bytes(total)}"
                    if total > 0
                    else self._format_model_bytes(done)
                )
                self._model_status_label.setText(
                    f"Downloading SHARP model… {percent}% · {left}"
                )
            self._model_progress.setVisible(True)
            self._model_progress.setValue(max(0, min(100, percent)))
        elif state == "error":
            err = status.get("error") or "unknown error"
            self._model_status_label.setText(f"Download failed: {err}")
            self._model_progress.setVisible(False)
        else:
            self._model_status_label.setText(
                f"Download the SHARP model ({size_label}) before batch or server work."
            )
            self._model_progress.setVisible(False)
        self._sync_model_gated_widgets()

    @Slot()
    def _on_model_download(self) -> None:
        from sharp_local_batch.model_download import get_download_manager

        self._model_busy_download = True
        self._model_download_btn.setEnabled(False)
        self._model_status_label.setText("Starting SHARP model download…")
        mgr = get_download_manager()
        mgr.ensure_download_async()
        self._on_model_status(mgr.status_dict())

    @Slot()
    def _on_model_cancel(self) -> None:
        from sharp_local_batch.model_download import get_download_manager

        self._model_busy_cancel = True
        self._model_cancel_btn.setEnabled(False)
        self._model_status_label.setText("Cancelling download…")
        mgr = get_download_manager()
        mgr.cancel_download()
        self._log_line("--- SHARP model download cancelled ---")
        self._on_model_status(mgr.status_dict())

    @Slot()
    def _on_model_remove(self) -> None:
        reply = QMessageBox.question(
            self,
            "Remove SHARP model?",
            "Delete the downloaded SHARP checkpoint from this computer?\n\n"
            "You can download it again later. Batch and server generation "
            "will be blocked until then.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        from sharp_local_batch.model_download import get_download_manager

        try:
            result = get_download_manager().delete_checkpoint()
        except RuntimeError as exc:
            QMessageBox.warning(self, "Remove model", str(exc))
            return
        freed = int(result.get("deleted_bytes") or 0)
        note = (
            f" Freed {self._format_model_bytes(freed)}."
            if freed > 0
            else ""
        )
        self._log_line(f"--- SHARP model removed.{note} ---")
        self._poll_model_status()

    @Slot()
    def _on_scan(self) -> None:
        if self._model_state != "ready":
            QMessageBox.warning(
                self,
                "SHARP model",
                "Download the SHARP model first (see the SHARP model section above).",
            )
            return
        if not self._limit_options_valid():
            return
        if self._apple_photos_bundle_mode():
            root = default_macos_photos_library_path().expanduser().resolve()
            if not root.is_dir():
                QMessageBox.critical(
                    self,
                    "Apple Photos library",
                    f"Photos Library.photoslibrary not found:\n{root}",
                )
                return
            self._folder_edit.setText(str(root))
        else:
            raw = self._folder_edit.text().strip()
            if not raw:
                QMessageBox.warning(self, "Folder", "Choose a folder first.")
                return
            root = Path(raw).expanduser().resolve()
            if not root.is_dir():
                QMessageBox.critical(self, "Folder", f"Not a directory: {root}")
                return

        mirror_out: Path | None = None
        if self._mirror_chk.isChecked():
            mor = self._output_mirror_edit.text().strip()
            if not mor:
                QMessageBox.warning(
                    self,
                    "Mirror output",
                    "Choose a target folder for mirror, or disable mirroring.",
                )
                return
            mirror_out = Path(mor).expanduser().resolve()
            if mirror_out == root:
                QMessageBox.critical(
                    self,
                    "Mirror output",
                    "Target folder for mirror must differ from the source folder.",
                )
                return
            mirror_out.mkdir(parents=True, exist_ok=True)

        if is_photos_library_bundle(root) and mirror_out is None:
            QMessageBox.critical(self, "Apple Photos library", PHOTOS_LIBRARY_MIRROR_HELP)
            return

        jobs, total_found = scan_jobs(
            root,
            self._recursive_chk.isChecked(),
            force_all=self._force_all_chk.isChecked(),
            mirror_output_root=mirror_out,
            export_spz=self._spz_chk.isChecked(),
            spz_only=self._spz_only_chk.isChecked(),
            spz_version=self._spz_version(),
        )
        if not jobs:
            if total_found == 0:
                QMessageBox.information(
                    self,
                    "Scan",
                    "No supported images were found in the scan folder.\n\n"
                    "If you use iCloud Photos, originals may not be on disk yet — "
                    "open a photo in Photos to download it, or enable "
                    "Photos → Settings → iCloud → Download Originals to this Mac.",
                )
            else:
                if self._spz_only_chk.isChecked() and self._spz_chk.isChecked():
                    QMessageBox.information(
                        self,
                        "Scan",
                        "No work found: every image already has an .spz that is up "
                        "to date with its PLY. Turn on Reprocess all to refresh .spz "
                        "files anyway.",
                    )
                else:
                    QMessageBox.information(
                        self,
                        "Scan",
                        "No images need processing (PLY already up to date).",
                    )
            return

        self._snapshot_opts()
        self._batch_total = len(jobs)
        self._batch_done = 0
        self._batch_start_time = time.perf_counter()
        self._progress.setMaximum(self._batch_total)
        self._progress.setValue(0)
        self._progress_label.setText(f"Queued {len(jobs)} job(s)…")
        self._log_line(f"--- Batch started: {len(jobs)} job(s) ---")
        for p in jobs:
            self._job_q.put(p)
        self._sync_stop_btn()

    @Slot()
    def _on_stop(self) -> None:
        try:
            while True:
                self._job_q.get_nowait()
        except queue.Empty:
            pass
        self._batch_total = 0
        self._batch_done = 0
        self._progress.setValue(0)
        self._progress.setMaximum(100)
        self._progress_label.setText("Stopped")
        self._log_line("--- Stop: queue cleared ---")
        self._sync_stop_btn()

    def _stop_http_server(self, *, update_ui: bool = True) -> None:
        from app import set_gui_log_sink

        httpd = self._srv_httpd
        t = self._srv_thread
        self._srv_httpd = None
        self._srv_thread = None
        # shutdown() returns once serve_forever() sees the request (one
        # 0.5 s poll at most), but blocks forever if serve_forever() is not
        # running, so only call it while the server thread is alive.
        if httpd is not None and t is not None and t.is_alive():
            shutdown = getattr(httpd, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
            t.join(timeout=2.0)
        if httpd is not None:
            close = getattr(httpd, "server_close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        set_gui_log_sink(None)
        self._srv_running = False
        if self._lan_after_stop is not None:
            self._set_allow_network(self._lan_after_stop)
        if update_ui:
            self._lan_chk.setEnabled(True)
            self._srv_btn.setText("Start server")
            self._srv_label.setText("Server stopped")
            self._srv_label.setStyleSheet("color: #666;")
            self._log_line("--- Server stopped ---")
            self._sync_model_gated_widgets()

    def _on_toggle_server(self) -> None:
        if self._srv_running:
            self._stop_http_server()
            return
        if self._model_state != "ready":
            QMessageBox.warning(
                self,
                "SHARP model",
                "Download the SHARP model first before starting the HTTP server.",
            )
            return

        from app import (
            OUTPUTS_DIR,
            app,
            create_wsgi_server,
            set_gui_log_sink,
            _suppress_flask_startup_noise,
        )

        port = 8765
        host, status = server_status(port, self._lan_chk.isChecked())
        limit_default = self._limit_chk.isChecked()
        method_default = self._decimation_method()
        max_s: int | None = None
        try:
            n = int(self._max_edit.text().strip())
            if n >= 1:
                max_s = n
        except ValueError:
            max_s = None

        _suppress_flask_startup_noise()
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        app.config["DEFAULT_LIMIT_SPLATS"] = limit_default
        app.config["DEFAULT_MAX_SPLATS"] = max_s
        app.config["DEFAULT_DECIMATION_METHOD"] = method_default
        app.config["DEFAULT_SHARP_SIZE"] = self._sharp_size()
        try:
            httpd = create_wsgi_server(host, port)
        except OSError as exc:
            QMessageBox.critical(
                self,
                "Server",
                f"Could not start server on {host}:{port}:\n{exc}",
            )
            return

        self._srv_httpd = httpd
        self._srv_running = True
        self._srv_btn.setText("Stop server")
        # Bound to one address until Stop server.
        self._lan_chk.setEnabled(False)
        self._srv_label.setText(status)
        self._srv_label.setStyleSheet("color: #2a2;")
        for line in status.splitlines():
            self._log_line(f"--- {line} ---")
        if limit_default and max_s is not None:
            self._log_line(f"Splat limit: {max_s:,} ({method_default})")

        def _run() -> None:
            set_gui_log_sink(self._bridge.server_log.emit)
            try:
                httpd.serve_forever()
            finally:
                set_gui_log_sink(None)

        self._srv_thread = threading.Thread(target=_run, name="sharp-http-server", daemon=True)
        self._srv_thread.start()

    @Slot(str)
    def _on_server_log(self, text: str) -> None:
        self._log_line(text)

    @Slot(bool)
    def _on_watch_toggled(self, checked: bool) -> None:
        if checked:
            if self._model_state != "ready":
                QMessageBox.warning(
                    self,
                    "SHARP model",
                    "Download the SHARP model first before watching a folder.",
                )
                self._watch_chk.blockSignals(True)
                self._watch_chk.setChecked(False)
                self._watch_chk.blockSignals(False)
                return
            self._start_watch()
        else:
            self._stop_watch()

    def _start_watch(self) -> None:
        if not self._limit_options_valid():
            self._watch_chk.setChecked(False)
            return
        if self._apple_photos_bundle_mode():
            root = default_macos_photos_library_path().expanduser().resolve()
            if not root.is_dir():
                QMessageBox.critical(
                    self,
                    "Apple Photos library",
                    f"Photos Library.photoslibrary not found:\n{root}",
                )
                self._watch_chk.setChecked(False)
                return
            self._folder_edit.setText(str(root))
        else:
            raw = self._folder_edit.text().strip()
            if not raw:
                QMessageBox.warning(self, "Watch", "Choose a folder first.")
                self._watch_chk.setChecked(False)
                return
            root = Path(raw).expanduser().resolve()
            if not root.is_dir():
                QMessageBox.critical(self, "Watch", f"Not a directory: {root}")
                self._watch_chk.setChecked(False)
                return
        if self._mirror_chk.isChecked():
            mor = self._output_mirror_edit.text().strip()
            if not mor:
                QMessageBox.warning(
                    self,
                    "Watch",
                    "Choose a target folder for mirror, or disable mirroring.",
                )
                self._watch_chk.setChecked(False)
                return
            if Path(mor).expanduser().resolve() == root:
                QMessageBox.critical(
                    self,
                    "Watch",
                    "Target folder for mirror must differ from the watched folder.",
                )
                self._watch_chk.setChecked(False)
                return

        mirror_out_watch: Path | None = None
        if self._mirror_chk.isChecked():
            mor_w = self._output_mirror_edit.text().strip()
            if mor_w:
                mirror_out_watch = Path(mor_w).expanduser().resolve()
        if is_photos_library_bundle(root) and mirror_out_watch is None:
            QMessageBox.critical(self, "Watch", PHOTOS_LIBRARY_MIRROR_HELP)
            self._watch_chk.setChecked(False)
            return

        if self._watch is not None:
            return

        if is_photos_library_bundle(root):
            QMessageBox.information(
                self,
                "Watch",
                "Watching Photos Library.photoslibrary can fire often while the Photos "
                "app updates its database. Exporting to a normal folder is gentler if "
                "you hit issues.",
            )

        self._snapshot_opts()

        def enqueue(p: Path) -> None:
            if self._quit_app.is_set():
                return
            self._bridge.watch_enqueue.emit(p.resolve())

        self._watch = WatchController(
            root,
            enqueue,
            debounce_sec=0.6,
            recursive=self._recursive_chk.isChecked(),
        )
        self._watch.start()
        self._log_line(f"--- Watch started: {root} ---")

    def _stop_watch(self) -> None:
        if self._watch is not None:
            self._watch.stop()
            self._watch = None
            self._log_line("--- Watch stopped ---")

    @Slot(object)
    def _on_watch_enqueue(self, p: object) -> None:
        if self._quit_app.is_set():
            return
        if not isinstance(p, Path):
            p = Path(p)
        self._snapshot_opts()
        self._job_q.put(p.resolve())

    def _worker_loop(self) -> None:
        while not self._quit_app.is_set():
            try:
                item = self._job_q.get(timeout=0.35)
            except queue.Empty:
                continue
            with self._opts_lock:
                lim = self._snap_lim
                max_s = self._snap_max
                method = self._snap_method
                sharp_size = self._snap_sharp_size
                skip = self._snap_skip
                spz = self._snap_spz
                spz_only = self._snap_spz_only
                spz_version = self._snap_spz_version
                rm_ply = self._snap_remove_ply_after_spz
                m_out = self._snap_mirror_output
                i_root = self._snap_input_root
            try:
                ply_target = output_ply_path_for_job(
                    item,
                    mirror_output_root=m_out,
                    mirror_input_root=i_root,
                )
            except ValueError as e:
                r = PlySidecarResult(
                    ok=False,
                    image_path=item,
                    ply_path=sidecar_ply_path(item),
                    message=str(e),
                )
                if self._quit_app.is_set():
                    break
                self._bridge.job_finished.emit(r)
                continue
            r = update_ply_sidecar(
                item,
                skip_up_to_date=skip,
                limit_splats=lim,
                max_splats=max_s if lim else None,
                decimation_method=method,
                sharp_size=sharp_size,
                ply_output_path=ply_target,
                export_spz=spz,
                spz_only=spz_only,
                remove_ply_after_spz=rm_ply,
                spz_version=spz_version,
            )
            if self._quit_app.is_set():
                break
            self._bridge.job_finished.emit(r)

    @Slot(object)
    def _on_job_done(self, r: object) -> None:
        if self._quit_app.is_set():
            return
        if not isinstance(r, PlySidecarResult):
            return
        t_note = (
            f" ({format_elapsed_for_log(r.elapsed_seconds)})"
            if r.elapsed_seconds is not None
            else ""
        )
        if r.skipped:
            self._log_line(f"[skip] {r.image_path.name} — {r.message}{t_note}")
        elif r.ok:
            self._processed_session += 1
            self._log_line(f"[ok] {r.image_path.name} — {r.message}{t_note}")
        else:
            self._log_line(f"[err] {r.image_path.name} — {r.message}{t_note}")

        if self._batch_total > 0:
            self._batch_done += 1
            self._progress.setValue(self._batch_done)
            self._progress_label.setText(
                f"{self._batch_done} / {self._batch_total} files"
            )
            if self._batch_done >= self._batch_total:
                n_jobs = self._batch_total
                batch_elapsed = time.perf_counter() - self._batch_start_time
                self._batch_total = 0
                self._batch_done = 0
                self._progress.setValue(0)
                self._progress.setMaximum(100)
                self._progress_label.setText(
                    (
                        f"Batch done in {format_elapsed_for_log(batch_elapsed, decimals=1)} · "
                        f"session processed: {self._processed_session}"
                    )
                )
                self._log_line(
                    f"--- Batch finished: {n_jobs} job(s) in "
                    f"{format_elapsed_for_log(batch_elapsed)} ---"
                )

    def _log_line(self, text: str) -> None:
        self._log.append(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._persist_gui_settings()
        self._stop_watch()
        self._stop_http_server(update_ui=False)
        self._quit_app.set()
        event.accept()


def main() -> None:
    import logging
    import os
    import subprocess
    import sys
    import traceback

    from sharp_local_batch.logging_config import batch_log_path, ensure_stderr_info_logging

    log_path = ensure_stderr_info_logging(log_file_name="sharp-batch.log") or batch_log_path()
    app = QApplication(sys.argv)
    app.setApplicationName("Sharp Local batch")
    app.setOrganizationName("SharpLocal")

    try:
        win = SharpBatchQtWindow()
        win.show()
        win.raise_()
        win.activateWindow()
        if sys.platform == "darwin":
            # Finder-launched .app bundles often start behind other windows.
            try:
                from AppKit import NSApp, NSApplicationActivationPolicyRegular

                NSApp.setActivationPolicy_(NSApplicationActivationPolicyRegular)
                NSApp.activateIgnoringOtherApps_(True)
            except ImportError:
                try:
                    subprocess.Popen(
                        [
                            "osascript",
                            "-e",
                            "tell application \"System Events\" to set frontmost of "
                            f"first process whose unix id is {os.getpid()} to true",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError:
                    pass
        sys.exit(app.exec())
    except Exception as exc:
        logging.exception("SharpBatch GUI failed to start")
        detail = traceback.format_exc()
        detail = f"{detail}\n\nLog file:\n{log_path}"
        try:
            QMessageBox.critical(
                None,
                "Sharp Local batch",
                f"Failed to start:\n{exc}\n\n{detail[-1500:]}",
            )
        except Exception:
            pass
        raise SystemExit(1) from exc
