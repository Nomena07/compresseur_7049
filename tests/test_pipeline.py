from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class TestMetrics(unittest.TestCase):
    def test_identical_images(self) -> None:
        from comp2.metrics import metrics_from_arrays

        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        metrics = metrics_from_arrays(image, image)
        self.assertTrue(metrics.exact)
        self.assertEqual(metrics.mse, 0.0)
        self.assertEqual(metrics.psnr, math.inf)
        self.assertAlmostEqual(metrics.ssim or 0.0, 1.0, places=5)

    def test_degraded_image(self) -> None:
        from comp2.metrics import metrics_from_arrays

        rng = np.random.default_rng(12)
        image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        noisy = np.clip(image.astype(np.int16) + rng.integers(-20, 21, image.shape), 0, 255).astype(np.uint8)
        metrics = metrics_from_arrays(image, noisy)
        self.assertGreater(metrics.mae or 0.0, 0.0)
        self.assertLess(metrics.psnr or 0.0, 40.0)
        self.assertLess(metrics.ssim or 1.0, 1.0)

    def test_audio_statistics(self) -> None:
        from comp2.metrics import metrics_from_audio

        t = np.linspace(0.0, 1.0, 48000, endpoint=False)
        reference = np.column_stack((np.sin(2 * np.pi * 440 * t), np.cos(2 * np.pi * 220 * t)))
        reconstructed = reference + 0.001
        metrics = metrics_from_audio(reference, reconstructed)
        self.assertGreater(metrics.psnr or 0.0, 35.0)
        self.assertGreater(metrics.snr_db or 0.0, 0.0)
        self.assertGreater(metrics.dynamic_range_db or 0.0, 0.0)


class TestDataPipelines(unittest.TestCase):
    def test_roundtrip_all_algorithms(self) -> None:
        from comp2.codecs_data import compress_data, data_candidates, decompress_data

        payload = (b"Compression multi-formats. " * 500) + bytes(range(256))
        for spec in data_candidates(len(payload)):
            with self.subTest(spec=spec["id"]):
                compressed = compress_data(payload, spec)
                self.assertEqual(decompress_data(compressed, spec), payload)


class TestImagePipelines(unittest.TestCase):
    def test_encoders(self) -> None:
        from comp2.codecs_image import decode_image, encode_image, image_candidates

        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        for spec in image_candidates():
            with self.subTest(spec=spec["id"]):
                encoded = encode_image(image, "RGB", spec)
                self.assertGreater(len(encoded), 0)
                decoded = decode_image(encoded, spec)
                self.assertEqual(decoded.shape, image.shape)
                if spec["mode"] == "lossless":
                    self.assertTrue(np.array_equal(decoded, image))


class TestAudioPipelines(unittest.TestCase):
    def test_flac_and_opus(self) -> None:
        from comp2.codecs_audio import decode_audio, encode_audio, read_audio

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tone.wav"
            sample_rate = 48000
            t = np.arange(sample_rate * 2, dtype=np.float64) / sample_rate
            samples = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sample_rate)
                handle.writeframes((samples * 32767).astype("<i2").tobytes())
            reference = read_audio(path, 2.0)
            for candidate_id in ("flac-5", "opus-128"):
                with self.subTest(candidate=candidate_id):
                    spec = {
                        "id": candidate_id,
                        "codec": "flac" if candidate_id.startswith("flac") else "opus",
                        "mode": "lossless" if candidate_id.startswith("flac") else "lossy",
                        "ext": ".flac" if candidate_id.startswith("flac") else ".opus",
                        "level": "5" if candidate_id.startswith("flac") else None,
                        "bitrate": None if candidate_id.startswith("flac") else "128k",
                    }
                    encoded = encode_audio(path, spec)
                    self.assertGreater(len(encoded), 0)
                    decoded = decode_audio(encoded, 2.0)
                    self.assertGreater(len(decoded), 0)
                    self.assertEqual(decoded.shape[1], reference.shape[1])


class TestVideoPipelines(unittest.TestCase):
    def test_x264_and_ffv1(self) -> None:
        from comp2.codecs_video import encode_video, read_frames, scaled_size, video_candidates

        from comp2.models import SearchConfig
        from comp2.utils import run_command

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.mp4"
            run_command(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
                ]
            )
            config = SearchConfig(max_video_seconds=1.0, video_fps_cap=2.0, video_max_frames=4)
            size = scaled_size(320, 240, config.video_max_width)
            reference = read_frames(path, config, size)
            self.assertGreater(reference.shape[0], 1)
            for spec in video_candidates():
                if spec["id"] not in ("x264-crf28", "ffv1-lossless"):
                    continue
                with self.subTest(candidate=spec["id"]):
                    encoded = encode_video(path, spec, config, size)
                    self.assertGreater(len(encoded), 0)
                    sample = Path(folder) / f"out{spec['ext']}"
                    sample.write_bytes(encoded)
                    decoded = read_frames(sample, config, size)
                    self.assertGreater(decoded.shape[0], 1)
                    from comp2.metrics import metrics_from_frame_sets

                    metrics = metrics_from_frame_sets(reference, decoded)
                    if spec["mode"] == "lossless":
                        self.assertGreater(metrics.psnr or 0.0, 40.0)
                    else:
                        self.assertGreater(metrics.psnr or 0.0, 35.0)


class TestFormatPreservation(unittest.TestCase):
    def test_preserve_specs_keep_source_extension(self) -> None:
        from comp2.formats import canonical_extension, preserve_specs

        cases = [
            ("image", ".jpg", ".jpg"),
            ("image", ".jpeg", ".jpg"),
            ("image", ".bmp", ".bmp"),
            ("audio", ".wav", ".wav"),
            ("audio", ".opus", ".ogg"),
            ("audio", ".aif", ".aiff"),
            ("video", ".mp4", ".mp4"),
            ("video", ".m4v", ".mp4"),
            ("video", ".mpeg", ".mpg"),
        ]
        for family, extension, canonical in cases:
            with self.subTest(family=family, extension=extension):
                specs = preserve_specs(family, extension)
                self.assertTrue(specs)
                self.assertTrue(all(spec["ext"] == extension for spec in specs))
                self.assertTrue(
                    all(canonical_extension(spec["ext"]) == canonical for spec in specs)
                )

    def test_every_extension_has_a_decodable_candidate(self) -> None:
        from PIL import Image

        from comp2 import codecs_audio, codecs_image, codecs_video
        from comp2.formats import preserve_specs
        from comp2.models import SearchConfig
        from comp2.profiler import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
        from comp2.utils import run_command

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_path = root / "source.png"
            image = np.random.default_rng(5).integers(0, 256, (48, 64, 3), dtype=np.uint8)
            Image.fromarray(image).save(image_path)
            reference_image, mode = codecs_image.load_image(image_path)

            audio_path = root / "source.wav"
            t = np.arange(9600, dtype=np.float64) / 48000
            samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            with wave.open(str(audio_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(48000)
                handle.writeframes((samples * 32767).astype("<i2").tobytes())

            video_path = root / "source.mp4"
            run_command(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
                ]
            )
            config = SearchConfig(
                max_video_seconds=0.5, video_fps_cap=2.0, video_max_frames=3,
                video_max_width=160,
            )
            size = codecs_video.scaled_size(160, 120, config.video_max_width)

            for extension in sorted(IMAGE_EXTENSIONS):
                with self.subTest(family="image", extension=extension):
                    spec = preserve_specs("image", extension)[0]
                    payload = codecs_image.encode_image(reference_image, mode, spec)
                    self.assertEqual(codecs_image.decode_image(payload, spec).shape, reference_image.shape)

            for extension in sorted(AUDIO_EXTENSIONS):
                with self.subTest(family="audio", extension=extension):
                    spec = preserve_specs("audio", extension)[0]
                    payload = codecs_audio.encode_audio(audio_path, spec)
                    self.assertGreater(len(codecs_audio.decode_audio(payload, 0.5)), 0)

            for extension in sorted(VIDEO_EXTENSIONS):
                with self.subTest(family="video", extension=extension):
                    spec = preserve_specs("video", extension)[0]
                    payload = codecs_video.encode_video(video_path, spec, config, size)
                    sample = root / f"out{extension}"
                    sample.write_bytes(payload)
                    self.assertGreater(len(codecs_video.read_frames(sample, config, size)), 0)

    def test_search_preserves_lossy_and_lossless_extensions(self) -> None:
        from PIL import Image

        from comp2.container import pack, unpack
        from comp2.evaluator import run_search
        from comp2.models import SearchConfig
        from comp2.utils import run_command

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_path = root / "image.jpg"
            gradient = np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))
            Image.fromarray(gradient).save(image_path, quality=90)

            audio_path = root / "tone.wav"
            t = np.arange(24000, dtype=np.float64) / 48000
            samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            with wave.open(str(audio_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(48000)
                handle.writeframes((samples * 32767).astype("<i2").tobytes())

            video_path = root / "video.mp4"
            run_command(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
                ]
            )

            config = SearchConfig(
                exhaustive=True,
                preserve_format=True,
                max_audio_seconds=0.5,
                max_video_seconds=1.0,
                video_fps_cap=2.0,
                video_max_frames=3,
                video_max_width=160,
            )
            for path in (image_path, audio_path, video_path):
                with self.subTest(path=path.name):
                    report = run_search(path, config)
                    self.assertTrue(any(result.error is None for result in report.results))
                    self.assertTrue(
                        all(result.params.get("ext") == path.suffix for result in report.results)
                    )
                    self.assertIn(
                        f"Format d'origine conservé : {path.suffix}", report.method_note
                    )
                    if path == audio_path:
                        self.assertTrue(
                            any(result.error is None and result.metrics.exact for result in report.results)
                        )
                    if path == video_path:
                        self.assertTrue(
                            any(result.error is None and result.mode == "lossless" for result in report.results)
                        )
                    header, _ = unpack(pack(report.results[0], path, config, report.decision.reason))
                    self.assertTrue(header["preserve_format"])


class TestSelector(unittest.TestCase):
    def test_quality_gate_overrides_size(self) -> None:
        from comp2.models import CandidateResult, Metrics, SearchConfig
        from comp2.selector import select

        config = SearchConfig()
        bad = CandidateResult(
            id="jpeg-q10", family="image", mode="lossy", params={}, payload=b"x" * 10,
            original_size=1000, metrics=Metrics(mae=40.0, mse=1600.0, psnr=12.0, ssim=0.4),
            duration_s=0.1,
        )
        good = CandidateResult(
            id="avif-q95", family="image", mode="lossy", params={}, payload=b"x" * 500,
            original_size=1000, metrics=Metrics(mae=3.0, mse=9.0, psnr=38.0, ssim=0.99),
            duration_s=0.1,
        )
        decision = select([bad, good], config)
        self.assertEqual(decision.selected_id, "avif-q95")
        self.assertFalse(decision.target_reached)


class TestEndToEnd(unittest.TestCase):
    def test_data_search_and_container(self) -> None:
        from comp2.container import pack, restore, unpack
        from comp2.evaluator import run_search
        from comp2.models import SearchConfig

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "repeat.bin"
            path.write_bytes("Donnees repetitives et structurees. ".encode() * 2000)
            report = run_search(path, SearchConfig(exhaustive=False))
            self.assertGreater(len(report.results), 0)
            self.assertIsNotNone(report.decision.selected_id)
            winner = next(r for r in report.results if r.id == report.decision.selected_id)
            blob = pack(winner, path, report.config, report.decision.reason)
            header, payload = unpack(blob)
            self.assertEqual(header["candidate_id"], winner.id)
            self.assertFalse(header["preserve_format"])
            self.assertEqual(len(payload), winner.size)
            output = Path(folder) / "restored.bin"
            restore(blob, output)
            self.assertEqual(output.read_bytes(), path.read_bytes())

    def test_media_search(self) -> None:
        from comp2.evaluator import run_search
        from comp2.models import SearchConfig, quality_ok
        from comp2.utils import run_command

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_path = root / "image.png"
            gradient = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
            from PIL import Image

            Image.fromarray(gradient).save(image_path)

            audio_path = root / "tone.wav"
            t = np.arange(48000, dtype=np.float64) / 48000
            samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            with wave.open(str(audio_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(48000)
                handle.writeframes((samples * 32767).astype("<i2").tobytes())

            video_path = root / "video.mp4"
            run_command(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
                ]
            )

            config = SearchConfig(
                exhaustive=True,
                max_audio_seconds=1.0,
                max_video_seconds=1.0,
                video_fps_cap=2.0,
                video_max_frames=3,
            )
            for path in (image_path, audio_path, video_path):
                with self.subTest(path=path.name):
                    report = run_search(path, config)
                    self.assertGreater(len(report.results), 0)
                    self.assertTrue(any(r.error is None for r in report.results))
                    self.assertTrue(any(quality_ok(r, config) for r in report.results))
                    self.assertIsNotNone(report.decision.selected_id)


class TestUIFilter(unittest.TestCase):
    def test_only_candidates_reaching_goal_are_visible(self) -> None:
        import os
        import tempfile

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        from comp2.models import CandidateResult, Metrics, SearchConfig
        from comp2.selector import select
        from comp2.ui import MainWindow

        application = QApplication.instance() or QApplication([])
        config = SearchConfig()
        reaching = CandidateResult(
            id="ok-70", family="data", mode="lossless", params={}, payload=b"x" * 30,
            original_size=100, metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
        )
        discarded = CandidateResult(
            id="too-big", family="data", mode="lossless", params={}, payload=b"x" * 80,
            original_size=100, metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
        )
        report = SimpleNamespace(
            profile=SimpleNamespace(path="/tmp/f.bin", family="data", size=100, extension=".bin", entropy=1.0, details={}, warnings=[]),
            config=config,
            results=[reaching, discarded],
            decision=select([reaching, discarded], config),
            method_note="",
        )
        window = MainWindow()
        self.assertFalse(hasattr(window, "target_spin"))
        self.assertEqual(window._config().target_reduction, 70.0)
        self.assertFalse(window.exhaustive_check.isChecked())
        self.assertFalse(window.preserve_format_check.isChecked())
        window.preserve_format_check.setChecked(True)
        self.assertTrue(window._config().preserve_format)
        window.preserve_format_check.setChecked(False)
        window._report = report
        window._populate_table()
        self.assertEqual(window.table.rowCount(), 1)
        self.assertEqual(window.table.item(0, 0).text(), "ok-70")
        self.assertIn("1 sur 2", window.visible_label.text())
        window.show_all_check.setChecked(True)
        self.assertEqual(window.table.rowCount(), 2)
        self.assertTrue(window.show_all_button.isChecked())
        self.assertIn("Masquer", window.show_all_button.text())
        window.show_all_button.click()
        self.assertFalse(window.show_all_check.isChecked())
        self.assertEqual(window.table.rowCount(), 1)
        window.show_all_button.click()
        self.assertEqual(window.table.rowCount(), 2)
        application.quit()

    def test_save_container_uses_bin_extension(self) -> None:
        import os
        import tempfile
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication, QFileDialog

        from comp2.codecs_data import compress_data
        from comp2.models import CandidateResult, Metrics, SearchConfig
        from comp2.selector import select
        from comp2.ui import MainWindow

        application = QApplication.instance() or QApplication([])
        config = SearchConfig()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_bytes(b"donnees repetitives " * 100)
            spec = {"id": "zlib-9", "mode": "lossless", "algo": "zlib", "level": 9, "transform": "none"}
            payload = compress_data(source.read_bytes(), spec)
            winner = CandidateResult(
                id="zlib-9", family="data", mode="lossless", params=spec, payload=payload,
                original_size=source.stat().st_size,
                metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
            )
            report = SimpleNamespace(
                profile=SimpleNamespace(
                    path=str(source), family="data", size=source.stat().st_size,
                    extension=".txt", entropy=3.0, details={}, warnings=[],
                ),
                config=config,
                results=[winner],
                decision=select([winner], config),
                method_note="",
            )
            window = MainWindow()
            window._report = report
            target = Path(folder) / "resultat.bin"
            captured: dict[str, str] = {}

            def fake_save(parent: object, title: str, default: str, file_filter: str) -> tuple[str, str]:
                captured["default"] = default
                captured["filter"] = file_filter
                return str(target), file_filter

            with patch.object(QFileDialog, "getSaveFileName", side_effect=fake_save):
                window._save_container()
            self.assertTrue(captured["default"].endswith(".bin"))
            self.assertIn("*.bin", captured["filter"])
            self.assertTrue(target.is_file())
            self.assertIn(".bin", window.statusBar().currentMessage())
        application.quit()


class TestReportExport(unittest.TestCase):
    def test_all_candidates_are_exported_with_their_status(self) -> None:
        import json

        from comp2.models import CandidateResult, Decision, Metrics, Profile, SearchConfig, SearchReport
        from comp2.report import save_report

        config = SearchConfig()
        profile = Profile(path="/tmp/source.bin", family="data", size=1000, extension=".bin", entropy=3.0)
        reaching = CandidateResult(
            id="zlib-9", family="data", mode="lossless", params={}, payload=b"x" * 100,
            original_size=1000, metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
        )
        below_target = CandidateResult(
            id="gzip-1", family="data", mode="lossless", params={}, payload=b"x" * 500,
            original_size=1000, metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
        )
        broken = CandidateResult(
            id="defectueux", family="data", mode="lossless", params={}, payload=b"",
            original_size=1000, metrics=Metrics(), duration_s=0.1, error="boom",
        )
        report = SearchReport(
            profile=profile,
            config=config,
            results=[reaching, below_target, broken],
            decision=Decision(selected_id="zlib-9", reason="ok", target_reached=True),
            method_note="test",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rapport.json"
            save_report(report, path)
            raw = path.read_text(encoding="utf-8")
            json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            data = json.loads(raw)

        self.assertEqual([item["id"] for item in data["candidates"]], ["zlib-9", "gzip-1", "defectueux"])
        self.assertEqual(data["counts"]["total"], 3)
        self.assertEqual(data["counts"]["quality_ok"], 2)
        self.assertEqual(data["counts"]["target_reached"], 1)
        self.assertEqual(data["counts"]["quality_ok_below_target"], 1)
        self.assertEqual(data["counts"]["errors"], 1)
        self.assertTrue(data["summary"])
        statuses = {item["id"]: item for item in data["candidates"]}
        self.assertTrue(statuses["zlib-9"]["selected"])
        self.assertFalse(statuses["gzip-1"]["target_reached"])
        self.assertIn("objectif non atteint", statuses["gzip-1"]["status"])
        self.assertEqual(statuses["defectueux"]["status"], "erreur technique")
        self.assertEqual(statuses["zlib-9"]["metrics"]["psnr"], "Infinity")


class TestPreview(unittest.TestCase):
    def test_data_sizes_and_preview_are_displayed(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        from comp2.codecs_data import compress_data
        from comp2.models import CandidateResult, Decision, Metrics, Profile, SearchConfig, SearchReport
        from comp2.ui import MainWindow

        application = QApplication.instance() or QApplication([])
        window = MainWindow()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_bytes(b"donnees repetitives " * 20)
            spec = {"id": "zlib-9", "mode": "lossless", "algo": "zlib", "level": 9, "transform": "none"}
            payload = compress_data(source.read_bytes(), spec)
            winner = CandidateResult(
                id="zlib-9", family="data", mode="lossless", params=spec, payload=payload,
                original_size=source.stat().st_size, metrics=Metrics(psnr=math.inf, exact=True),
                duration_s=0.1,
            )
            report = SearchReport(
                profile=Profile(
                    path=str(source), family="data", size=source.stat().st_size,
                    extension=".txt", entropy=3.0, details={}, warnings=[],
                ),
                config=SearchConfig(),
                results=[winner],
                decision=Decision(selected_id="zlib-9", reason="ok", target_reached=True),
            )
            window._on_success(report)
            self.assertIn(f"{source.stat().st_size} octets", window.before_size.text())
            self.assertIn(f"{len(payload)} octets", window.after_size.text())
            self.assertIn("%", window.after_size.text())
            self.assertIn("donnees repetitives", window.after_view.text())
        application.quit()

    def test_image_previews_are_displayed(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PIL import Image
        from PyQt6.QtWidgets import QApplication

        from comp2.codecs_image import encode_image
        from comp2.models import CandidateResult, Decision, Metrics, Profile, SearchConfig, SearchReport
        from comp2.ui import MainWindow

        application = QApplication.instance() or QApplication([])
        window = MainWindow()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "image.png"
            gradient = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
            Image.fromarray(gradient).save(source)
            spec = {"id": "png-opt", "codec": "png", "mode": "lossless", "quality": None}
            payload = encode_image(gradient, "L", spec)
            winner = CandidateResult(
                id="png-opt", family="image", mode="lossless", params=spec, payload=payload,
                original_size=source.stat().st_size,
                metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
            )
            report = SearchReport(
                profile=Profile(
                    path=str(source), family="image", size=source.stat().st_size,
                    extension=".png", entropy=3.0, details={}, warnings=[],
                ),
                config=SearchConfig(),
                results=[winner],
                decision=Decision(selected_id="png-opt", reason="ok", target_reached=True),
            )
            window._on_success(report)
            self.assertFalse(window.before_view.pixmap().isNull())
            self.assertFalse(window.after_view.pixmap().isNull())
        application.quit()


    def test_audio_and_video_previews_are_displayed(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        from comp2.codecs_audio import encode_audio
        from comp2.codecs_video import encode_video
        from comp2.models import CandidateResult, Decision, Metrics, Profile, SearchConfig, SearchReport
        from comp2.ui import MainWindow
        from comp2.utils import run_command

        application = QApplication.instance() or QApplication([])
        window = MainWindow()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio_path = root / "tone.wav"
            t = np.arange(48000, dtype=np.float64) / 48000
            samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            with wave.open(str(audio_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(48000)
                handle.writeframes((samples * 32767).astype("<i2").tobytes())
            audio_spec = {"id": "flac-5", "codec": "flac", "mode": "lossless", "ext": ".flac", "level": "5"}
            audio_payload = encode_audio(audio_path, audio_spec)
            audio_winner = CandidateResult(
                id="flac-5", family="audio", mode="lossless", params=audio_spec,
                payload=audio_payload, original_size=audio_path.stat().st_size,
                metrics=Metrics(psnr=math.inf, exact=True), duration_s=0.1,
            )
            audio_report = SearchReport(
                profile=Profile(
                    path=str(audio_path), family="audio", size=audio_path.stat().st_size,
                    extension=".wav", entropy=3.0, details={"duration_s": 1.0}, warnings=[],
                ),
                config=SearchConfig(),
                results=[audio_winner],
                decision=Decision(selected_id="flac-5", reason="ok", target_reached=True),
            )
            window._on_success(audio_report)
            self.assertFalse(window.before_view.pixmap().isNull())
            self.assertFalse(window.after_view.pixmap().isNull())

            video_path = root / "video.mp4"
            run_command(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
                ]
            )
            config = SearchConfig(max_video_seconds=1.0, video_fps_cap=2.0, video_max_frames=3)
            size = (160, 120)
            video_spec = {"id": "x264-crf28", "codec": "libx264", "mode": "lossy", "ext": ".mp4", "crf": 28}
            video_payload = encode_video(video_path, video_spec, config, size)
            video_winner = CandidateResult(
                id="x264-crf28", family="video", mode="lossy", params=video_spec,
                payload=video_payload, original_size=video_path.stat().st_size,
                metrics=Metrics(psnr=40.0, ssim=0.98), duration_s=0.1,
            )
            video_report = SearchReport(
                profile=Profile(
                    path=str(video_path), family="video", size=video_path.stat().st_size,
                    extension=".mp4", entropy=3.0,
                    details={"width": 160, "height": 120, "duration_s": 1.0}, warnings=[],
                ),
                config=config,
                results=[video_winner],
                decision=Decision(selected_id="x264-crf28", reason="ok", target_reached=True),
            )
            window._on_success(video_report)
            self.assertFalse(window.before_view.pixmap().isNull())
            self.assertFalse(window.after_view.pixmap().isNull())
        application.quit()


if __name__ == "__main__":
    unittest.main()
