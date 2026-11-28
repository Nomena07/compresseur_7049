from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import container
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
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        file_box = QGroupBox("Fichier à analyser")
        file_layout = QHBoxLayout(file_box)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Sélectionnez un fichier de données, image, audio ou vidéo")
        browse_button = QPushButton("Parcourir…")
        browse_button.clicked.connect(self._browse)
        self.profile_button = QPushButton("Profiler")
        self.profile_button.clicked.connect(self._show_profile)
        file_layout.addWidget(self.path_edit, 1)
        file_layout.addWidget(browse_button)
        file_layout.addWidget(self.profile_button)
        layout.addWidget(file_box)

        settings_box = QGroupBox("Contraintes et recherche")
        settings_layout = QHBoxLayout(settings_box)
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
        self.show_all_check = QCheckBox("Afficher les candidats écartés (diagnostic)")
        self.show_all_check.setChecked(False)
        self.show_all_check.stateChanged.connect(lambda _: self._populate_table())
        options.addWidget(self.exhaustive_check)
        options.addWidget(self.show_all_check)
        options.addWidget(QLabel("La qualité prime toujours sur l'objectif de taille."))
        settings_layout.addLayout(options)
        layout.addWidget(settings_box)

        actions = QHBoxLayout()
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
        layout.addLayout(actions)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)

        self.visible_label = QLabel("")
        layout.addWidget(self.visible_label)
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
        layout.addWidget(self.table, 2)

        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFont("monospace"))
        self.summary.setPlaceholderText("Le profil et la décision s'afficheront ici.")
        layout.addWidget(self.summary, 1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        layout.addWidget(self.log)
        self.statusBar().showMessage("Prêt")

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choisir un fichier")
        if path:
            self.path_edit.setText(path)
            try:
                self._profile = profile_file(path)
                self.summary.setText(self._profile_text(self._profile))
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
                    item.setBackground(QColor("#d9f2d9"))
                self.table.setItem(row, column, item)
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
