from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import codecs_audio, codecs_data, codecs_image, container
from .models import (
    PSNR_MIN,
    SSIM_MIN,
    TARGET_REDUCTION,
    SearchConfig,
    SearchReport,
    candidate_ok,
    quality_ok,
)
from .profiler import Profile, profile_file
from .report import format_summary, save_report
from .utils import run_command


PREVIEW_WIDTH = 360
PREVIEW_HEIGHT = 200


def _format_size(size: int) -> str:
    value = float(size)
    for unit in ("o", "Ko", "Mo", "Go"):
        if value < 1024.0 or unit == "Go":
            return f"{value:.0f} {unit}" if unit == "o" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size} o"


def _scale_pixmap(pixmap: QPixmap) -> QPixmap:
    return pixmap.scaled(
        PREVIEW_WIDTH,
        PREVIEW_HEIGHT,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _array_to_pixmap(array: np.ndarray) -> QPixmap | None:
    data = np.ascontiguousarray(array)
    if data.ndim == 2:
        image = QImage(data.data, data.shape[1], data.shape[0], data.shape[1], QImage.Format.Format_Grayscale8)
    elif data.ndim == 3 and data.shape[2] == 3:
        image = QImage(data.data, data.shape[1], data.shape[0], data.shape[1] * 3, QImage.Format.Format_RGB888)
    elif data.ndim == 3 and data.shape[2] == 4:
        image = QImage(data.data, data.shape[1], data.shape[0], data.shape[1] * 4, QImage.Format.Format_RGBA8888)
    else:
        return None
    return _scale_pixmap(QPixmap.fromImage(image.copy()))


def _waveform_pixmap(samples: np.ndarray) -> QPixmap | None:
    if samples.size == 0:
        return None
    mono = np.max(np.abs(samples), axis=1) if samples.ndim == 2 else np.abs(samples)
    width, height = PREVIEW_WIDTH, PREVIEW_HEIGHT
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#000000").rgb())
    step = max(1, len(mono) // width)
    values = [float(np.max(mono[index : index + step])) for index in range(0, len(mono), step)][:width]
    peak = max(values) or 1.0
    painter = QPainter(image)
    painter.setPen(QColor("#58a6ff"))
    middle = height // 2
    for x, value in enumerate(values):
        half = max(1, int(value / peak * (middle - 4)))
        painter.drawLine(x, middle - half, x, middle + half)
    painter.end()
    return _scale_pixmap(QPixmap.fromImage(image))


def _video_frame_array(source: str | Path | bytes, extension: str = ".mp4") -> np.ndarray | None:
    if isinstance(source, bytes):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"preview{extension}"
            path.write_bytes(source)
            return _video_frame_array(path, extension)
    command = [
        "ffmpeg", "-v", "error", "-i", str(source),
        "-frames:v", "1", "-vf", f"scale={PREVIEW_WIDTH}:-2",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]
    payload = run_command(command, timeout=120)
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def _text_preview(data: bytes) -> str:
    sample = data[:240]
    text = sample.decode("utf-8", errors="replace")
    visible = "".join(character if character.isprintable() else "." for character in text)
    return visible or sample.hex()


class SearchWorker(QThread):
    progressed = pyqtSignal(str, int)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path: str, config: SearchConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = path
        self._config = config

    def run(self) -> None:
        from .evaluator import run_search

        def report_progress(message: str, percent: int) -> None:
            self.progressed.emit(message, percent)

        try:
            report = run_search(self._path, self._config, report_progress)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__} : {exc}")
            return
        self.succeeded.emit(report)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("COMP2 — Optimiseur multi-formats")
        self.resize(1280, 820)
        self._report: SearchReport | None = None
        self._profile: Profile | None = None
        self._worker: SearchWorker | None = None
        self._build_interface()

    def _build_interface(self) -> None:
        self.setStyleSheet(
            """
            QWidget { font-family: "Segoe UI", "DejaVu Sans"; font-size: 12px; color: #ffffff; background: #000000; }
            QGroupBox {
                font-weight: 600;
                border: 1px solid #1f6feb;
                border-radius: 6px;
                margin-top: 10px;
                padding: 10px;
                background: #000000;
                color: #ffffff;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #58a6ff; }
            QPushButton { padding: 6px 10px; border: 1px solid #1f6feb; border-radius: 5px; background: #000000; color: #ffffff; }
            QPushButton:hover { background: #0d2742; border-color: #58a6ff; }
            QPushButton:disabled { color: #6e7d8c; background: #000000; border-color: #23303d; }
            QLineEdit, QDoubleSpinBox { padding: 5px; border: 1px solid #1f6feb; border-radius: 5px; background: #000000; color: #ffffff; }
            QCheckBox { spacing: 6px; color: #ffffff; }
            QTableWidget { gridline-color: #123256; background: #000000; alternate-background-color: #050d16; color: #ffffff; selection-background-color: #0d2742; }
            QHeaderView::section { background: #000000; color: #58a6ff; padding: 5px; border: 0; border-bottom: 1px solid #1f6feb; }
            QLabel#appTitle { font-size: 20px; font-weight: 700; color: #58a6ff; }
            QLabel#resultsTitle { font-size: 16px; font-weight: 700; color: #58a6ff; }
            QTextEdit, QPlainTextEdit { background: #000000; color: #ffffff; border: 1px solid #1f6feb; border-radius: 5px; }
            QProgressBar { border: 1px solid #1f6feb; border-radius: 5px; text-align: center; color: #ffffff; background: #000000; }
            QProgressBar::chunk { background: #1f6feb; border-radius: 4px; }
            QTabWidget::pane { border: 1px solid #1f6feb; border-radius: 5px; background: #000000; }
            QTabBar::tab { padding: 6px 14px; background: #000000; color: #ffffff; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #0d2742; color: #58a6ff; font-weight: 600; }
            QSplitter::handle { background: #1f6feb; }
            """
        )
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        left.setStyleSheet("background: #000000;")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 10, 6)
        left_layout.setSpacing(10)

        title = QLabel("COMP2")
        title.setObjectName("appTitle")
        subtitle = QLabel("Optimiseur multi-formats")
        subtitle.setStyleSheet("color: #58a6ff;")
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)

        file_box = QGroupBox("Fichier à analyser")
        file_layout = QVBoxLayout(file_box)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Données, image, audio ou vidéo")
        file_buttons = QHBoxLayout()
        browse_button = QPushButton("Parcourir…")
        browse_button.clicked.connect(self._browse)
        self.profile_button = QPushButton("Profiler")
        self.profile_button.clicked.connect(self._show_profile)
        file_buttons.addWidget(browse_button)
        file_buttons.addWidget(self.profile_button)
        file_layout.addWidget(self.path_edit)
        file_layout.addLayout(file_buttons)
        left_layout.addWidget(file_box)

        settings_box = QGroupBox("Contraintes et recherche")
        settings_layout = QVBoxLayout(settings_box)
        sampling = QFormLayout()
        self.audio_seconds = QDoubleSpinBox()
        self.audio_seconds.setRange(1.0, 600.0)
        self.audio_seconds.setValue(20.0)
        self.video_seconds = QDoubleSpinBox()
        self.video_seconds.setRange(1.0, 120.0)
        self.video_seconds.setValue(8.0)
        self.video_frames = QDoubleSpinBox()
        self.video_frames.setRange(1.0, 120.0)
        self.video_frames.setValue(12.0)
        sampling.addRow("Audio (s)", self.audio_seconds)
        sampling.addRow("Vidéo (s)", self.video_seconds)
        sampling.addRow("Vidéo (images max)", self.video_frames)
        settings_layout.addLayout(sampling)
        options = QVBoxLayout()
        self.exhaustive_check = QCheckBox("Explorer toutes les combinaisons")
        self.exhaustive_check.setChecked(False)
        self.preserve_format_check = QCheckBox("Conserver le format d'origine")
        self.preserve_format_check.setChecked(False)
        self.show_all_check = QCheckBox("Afficher les candidats écartés (diagnostic)")
        self.show_all_check.setChecked(False)
        self.show_all_check.stateChanged.connect(self._on_show_all_changed)
        options.addWidget(self.exhaustive_check)
        options.addWidget(self.preserve_format_check)
        options.addWidget(self.show_all_check)
        options.addWidget(QLabel("La qualité prime toujours sur l'objectif de taille."))
        settings_layout.addLayout(options)
        left_layout.addWidget(settings_box)

        actions_box = QGroupBox("Actions")
        actions = QVBoxLayout(actions_box)
        self.search_button = QPushButton("Lancer la recherche")
        self.search_button.clicked.connect(self._start_search)
        self.container_button = QPushButton("Enregistrer le .bin")
        self.container_button.clicked.connect(self._save_container)
        self.restore_button = QPushButton("Restaurer…")
        self.restore_button.clicked.connect(self._restore)
        self.report_button = QPushButton("Exporter le rapport")
        self.report_button.clicked.connect(self._export_report)
        for button in (
            self.search_button,
            self.container_button,
            self.restore_button,
            self.report_button,
        ):
            actions.addWidget(button)
        self.container_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        self.report_button.setEnabled(False)
        left_layout.addWidget(actions_box)

        left_layout.addWidget(QLabel("Progression"))
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        left_layout.addWidget(self.progress)
        left_layout.addStretch(1)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setWidget(left)
        left_scroll.setMinimumWidth(290)
        left_scroll.setMaximumWidth(400)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 4, 4)
        right_layout.setSpacing(10)

        results_header = QHBoxLayout()
        results_title = QLabel("Résultats")
        results_title.setObjectName("resultsTitle")
        self.show_all_button = QPushButton("Afficher toutes les techniques")
        self.show_all_button.setCheckable(True)
        self.show_all_button.clicked.connect(self._toggle_all_results)
        results_header.addWidget(results_title)
        results_header.addStretch(1)
        results_header.addWidget(self.show_all_button)
        right_layout.addLayout(results_header)

        self.visible_label = QLabel("")
        self.visible_label.setWordWrap(True)
        right_layout.addWidget(self.visible_label)

        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(
            [
                "Candidat", "Mode", "Taille", "Réduction", "PSNR (dB)", "SSIM",
                "MAE", "MSE", "Qualité", "Statut",
            ]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._on_table_selection)
        right_layout.addWidget(self.table, 3)

        preview_box = QGroupBox("Aperçu avant / après compression")
        preview_outer = QVBoxLayout(preview_box)
        preview_pair = QHBoxLayout()
        self.before_view, self.before_size, before_column = self._preview_column("Avant compression")
        self.after_view, self.after_size, after_column = self._preview_column("Après compression")
        preview_pair.addLayout(before_column)
        preview_pair.addLayout(after_column)
        preview_outer.addLayout(preview_pair)
        self.preview_note = QLabel("Sélectionnez une ligne du tableau pour voir son aperçu.")
        self.preview_note.setWordWrap(True)
        preview_outer.addWidget(self.preview_note)
        right_layout.addWidget(preview_box, 2)

        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFont("monospace"))
        self.summary.setPlaceholderText("Le profil et la décision s'afficheront ici.")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        tabs = QTabWidget()
        tabs.addTab(self.summary, "Synthèse")
        tabs.addTab(self.log, "Journal")
        right_layout.addWidget(tabs, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 900])
        self.statusBar().showMessage("Prêt")

    def _preview_column(self, title: str) -> tuple[QLabel, QLabel, QVBoxLayout]:
        column = QVBoxLayout()
        heading = QLabel(title)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view = QLabel("—")
        view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view.setMinimumSize(PREVIEW_WIDTH, PREVIEW_HEIGHT)
        view.setStyleSheet("border: 1px solid #1f6feb; background: #000000; color: #ffffff;")
        size = QLabel("Taille : —")
        column.addWidget(heading)
        column.addWidget(view, 1)
        column.addWidget(size)
        return view, size, column

    def _clear_preview(self) -> None:
        self.before_view.setPixmap(QPixmap())
        self.after_view.setPixmap(QPixmap())
        self.before_view.setText("—")
        self.after_view.setText("—")
        self.before_size.setText("Taille : —")
        self.after_size.setText("Taille : —")
        self.preview_note.setText("Sélectionnez une ligne du tableau pour voir son aperçu.")

    def _set_preview(self, view: QLabel, pixmap: QPixmap | None, text: str) -> None:
        if pixmap is not None:
            view.setPixmap(pixmap)
        else:
            view.setPixmap(QPixmap())
            view.setText(text)

    def _show_original_preview(self, path: str | Path, profile: Profile | None = None) -> None:
        source = Path(path)
        family = profile.family if profile is not None else profile_file(source).family
        size = profile.size if profile is not None else source.stat().st_size
        self.before_size.setText(f"Avant : {_format_size(size)} ({size} octets)")
        try:
            if family == "image":
                array, _ = codecs_image.load_image(source)
                self._set_preview(self.before_view, _array_to_pixmap(array), "Aperçu indisponible")
            elif family == "video":
                array = _video_frame_array(source, source.suffix or ".mp4")
                self._set_preview(self.before_view, _array_to_pixmap(array), "Aperçu vidéo indisponible")
            elif family == "audio":
                samples = codecs_audio.read_audio(source, 5.0)
                self._set_preview(self.before_view, _waveform_pixmap(samples), "Forme d'onde indisponible")
            else:
                self._set_preview(self.before_view, None, _text_preview(source.read_bytes()))
        except Exception as exc:
            self._set_preview(self.before_view, None, f"Aperçu indisponible : {exc}")

    def _preview_result(self, result: object) -> None:
        if self._report is None or result is None:
            self.after_view.setPixmap(QPixmap())
            self.after_view.setText("—")
            self.after_size.setText("Taille : —")
            return
        profile = self._report.profile
        config = self._report.config
        after = result.effective_size
        suffix = " estimés" if result.estimated_size is not None else ""
        self.after_size.setText(
            f"Après : {_format_size(after)} ({after} octets{suffix}) — {result.reduction:.1f} %"
        )
        self.before_size.setText(
            f"Avant : {_format_size(profile.size)} ({profile.size} octets)"
        )
        try:
            if profile.family == "image":
                array = codecs_image.decode_image(result.payload, result.params)
                self._set_preview(self.after_view, _array_to_pixmap(array), "Aperçu indisponible")
            elif profile.family == "video":
                array = _video_frame_array(result.payload, result.params.get("ext", ".mp4"))
                self._set_preview(self.after_view, _array_to_pixmap(array), "Aperçu vidéo indisponible")
            elif profile.family == "audio":
                samples = codecs_audio.decode_audio(result.payload, min(config.max_audio_seconds, 5.0))
                self._set_preview(self.after_view, _waveform_pixmap(samples), "Forme d'onde indisponible")
            else:
                recovered = codecs_data.decompress_data(result.payload, result.params)
                self._set_preview(self.after_view, None, _text_preview(recovered))
        except Exception as exc:
            self._set_preview(self.after_view, None, f"Aperçu indisponible : {exc}")
        self.preview_note.setText(
            f"{result.id} — {result.mode} — qualité : "
            f"{'oui' if quality_ok(result, config) else 'non'} — "
            f"objectif : {'atteint' if result.reduction >= config.target_reduction else 'non atteint'}"
        )

    def _on_table_selection(self) -> None:
        if self._report is None or not hasattr(self, "_shown_results"):
            return
        row = self.table.currentRow()
        if 0 <= row < len(self._shown_results):
            self._preview_result(self._shown_results[row])

    def _toggle_all_results(self, checked: bool) -> None:
        self.show_all_check.setChecked(checked)

    def _on_show_all_changed(self, state: int) -> None:
        checked = bool(state)
        if self.show_all_button.isChecked() != checked:
            self.show_all_button.setChecked(checked)
        self.show_all_button.setText(
            "Masquer les techniques écartées" if checked else "Afficher toutes les techniques"
        )
        self._populate_table()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choisir un fichier")
        if path:
            self.path_edit.setText(path)
            try:
                self._profile = profile_file(path)
                self.summary.setText(self._profile_text(self._profile))
                self._clear_preview()
                self._show_original_preview(path, self._profile)
            except Exception as exc:
                QMessageBox.warning(self, "Profilage", str(exc))

    def _show_profile(self) -> None:
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.information(self, "Profilage", "Choisissez d'abord un fichier.")
            return
        try:
            self._profile = profile_file(path)
            self.summary.setText(self._profile_text(self._profile))
            self._clear_preview()
            self._show_original_preview(path, self._profile)
            self.statusBar().showMessage(f"Famille détectée : {self._profile.family}")
        except Exception as exc:
            QMessageBox.warning(self, "Profilage", str(exc))

    def _profile_text(self, profile: Profile) -> str:
        lines = [
            "PROFIL",
            f"Fichier      : {profile.path}",
            f"Famille      : {profile.family}",
            f"Taille       : {profile.size} octets",
            f"Entropie     : {profile.entropy:.3f} bits/octet",
        ]
        for key, value in profile.details.items():
            lines.append(f"{key:<13}: {value}")
        for warning in profile.warnings:
            lines.append(f"Attention    : {warning}")
        return "\n".join(lines)

    def _config(self) -> SearchConfig:
        return SearchConfig(
            target_reduction=TARGET_REDUCTION,
            psnr_min=PSNR_MIN,
            ssim_min=SSIM_MIN,
            exhaustive=self.exhaustive_check.isChecked(),
            preserve_format=self.preserve_format_check.isChecked(),
            max_audio_seconds=self.audio_seconds.value(),
            max_video_seconds=self.video_seconds.value(),
            video_fps_cap=2.0,
            video_max_frames=int(self.video_frames.value()),
        )

    def _start_search(self) -> None:
        path = self.path_edit.text().strip()
        if not path or not Path(path).is_file():
            QMessageBox.information(self, "Recherche", "Choisissez un fichier existant.")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self._report = None
        self.table.setRowCount(0)
        self.visible_label.clear()
        self.log.clear()
        self._clear_preview()
        self.progress.setValue(0)
        self._set_busy(True)
        self._append_log(f"Recherche lancée sur {path}")
        self._worker = SearchWorker(path, self._config(), self)
        self._worker.progressed.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.start()

    def _set_busy(self, busy: bool) -> None:
        self.search_button.setEnabled(not busy)
        self.profile_button.setEnabled(not busy)
        self.path_edit.setEnabled(not busy)
        self.container_button.setEnabled(not busy and self._report is not None)
        self.report_button.setEnabled(not busy and self._report is not None)
        self.restore_button.setEnabled(not busy)

    def _append_log(self, message: str) -> None:
        self.log.appendPlainText(message)

    def _on_progress(self, message: str, percent: int) -> None:
        if message.startswith(("Profilage", "Arrêt", "Recherche")):
            self._append_log(message)
        self.progress.setValue(percent)

    def _on_failure(self, message: str) -> None:
        self._set_busy(False)
        self.statusBar().showMessage("Échec de la recherche")
        QMessageBox.critical(self, "Recherche", message)

    def _on_success(self, report: object) -> None:
        self._report = report if isinstance(report, SearchReport) else None
        if self._report is None:
            self._on_failure("Rapport inattendu.")
            return
        self._populate_table()
        self._show_original_preview(self._report.profile.path, self._report.profile)
        self._preview_result(self._selected_result())
        self.summary.setText(format_summary(self._report))
        self._set_busy(False)
        self.container_button.setEnabled(self._selected_result() is not None)
        self.statusBar().showMessage(
            "Sélection : " + (self._report.decision.selected_id or "aucun candidat valide")
        )

    def _populate_table(self) -> None:
        if self._report is None:
            return
        assert self._report is not None
        config = self._report.config
        show_all = self.show_all_check.isChecked()
        shown = [
            result
            for result in self._report.results
            if show_all or candidate_ok(result, config)
        ]
        self._shown_results = shown
        total = len(self._report.results)
        if show_all:
            self.visible_label.setText(f"Tous les candidats affichés : {total}.")
        else:
            if shown:
                self.visible_label.setText(
                    f"Techniques atteignant l'objectif : {len(shown)} sur {total} "
                    f"(qualité conforme et réduction >= {config.target_reduction:.0f} %)."
                )
            else:
                self.visible_label.setText(
                    f"Aucune technique n'atteint l'objectif ({total} testées) ; "
                    "le meilleur compromis conforme est indiqué dans la décision."
                )
        self.table.setRowCount(len(shown))
        selected = self._report.decision.selected_id
        for row, result in enumerate(shown):
            metrics = result.metrics
            values = [
                result.id,
                result.mode,
                str(result.size) + (f" (~{result.estimated_size})" if result.estimated_size else ""),
                f"{result.reduction:.1f} %",
                self._format(metrics.psnr),
                self._format(metrics.ssim, 4),
                self._format(metrics.mae, 4),
                self._format(metrics.mse, 6),
                "oui" if quality_ok(result, config) else "non",
                "OK" if result.error is None else result.error[:80],
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if result.id == selected:
                    item.setBackground(QColor("#0d2742"))
                self.table.setItem(row, column, item)
        if selected:
            for row, result in enumerate(shown):
                if result.id == selected:
                    self.table.setCurrentCell(row, 0)
                    break
        self.table.resizeColumnsToContents()
        if not show_all:
            self._append_log(f"Affichage filtré : {len(shown)} technique(s) sur {total}.")

    def _format(self, value: float | None, digits: int = 2) -> str:
        if value is None:
            return "n/a"
        if value == float("inf"):
            return "inf"
        return f"{value:.{digits}f}"

    def _selected_result(self):
        if self._report is None or self._report.decision.selected_id is None:
            return None
        return next(
            (r for r in self._report.results if r.id == self._report.decision.selected_id),
            None,
        )

    def _save_container(self) -> None:
        result = self._selected_result()
        if self._report is None or result is None:
            QMessageBox.information(self, "Conteneur", "Aucun candidat gagnant à enregistrer.")
            return
        default = str(Path(self._report.profile.path).with_suffix(".bin"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer le fichier compressé", default, "Fichier compressé (*.bin)"
        )
        if not path:
            return
        blob = container.pack(result, self._report.profile.path, self._report.config, self._report.decision.reason)
        Path(path).write_bytes(blob)
        self.statusBar().showMessage(f"Fichier .bin écrit : {path} ({len(blob)} octets)")

    def _restore(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Fichier compressé à restaurer", "", "Fichier compressé (*.bin);;Ancien conteneur (*.comp2)"
        )
        if not path:
            return
        try:
            header, _ = container.unpack(Path(path).read_bytes())
            suggested = header.get("original_name", "restaure.bin")
            if header["family"] != "data":
                extension = header.get("params", {}).get("ext")
                if extension:
                    suggested = str(Path(suggested).with_suffix(extension))
            output, _ = QFileDialog.getSaveFileName(self, "Fichier de sortie", suggested)
            if not output:
                return
            restored = container.restore(Path(path).read_bytes(), output)
            QMessageBox.information(self, "Restauration", f"Fichier restauré : {restored}")
        except Exception as exc:
            QMessageBox.critical(self, "Restauration", f"{type(exc).__name__} : {exc}")

    def _export_report(self) -> None:
        if self._report is None:
            return
        default = str(Path(self._report.profile.path).with_suffix(".rapport.json"))
        path, _ = QFileDialog.getSaveFileName(self, "Exporter le rapport", default, "JSON (*.json)")
        if not path:
            return
        save_report(self._report, path)
        count = len(self._report.results)
        self.statusBar().showMessage(
            f"Rapport écrit : {path} ({count} candidats, y compris les écartés)"
        )


def launch() -> None:
    application = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    application.exec()
