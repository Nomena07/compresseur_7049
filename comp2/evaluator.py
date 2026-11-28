from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import codecs_audio, codecs_data, codecs_image, codecs_video, formats
from .metrics import (
    lossless_metrics,
    metrics_from_arrays,
    metrics_from_audio,
    metrics_from_frame_sets,
)
from .models import CandidateResult, Metrics, ProgressCallback, SearchConfig, SearchReport, candidate_ok
from .profiler import profile_file
from .selector import select

METHOD_NOTES = {
    "data": "Compression sans perte : intégrité vérifiée par round-trip octet à octet.",
    "image": "Images : qualité mesurée en PSNR et SSIM sur l'image reconstruite.",
    "audio": "Audio : PSNR calculé avec une crête normalisée à 1,0 ; RMS, dynamique et SNR fournis.",
    "video": "Vidéo : évaluation sur des images consécutives et une résolution réduite ; taille estimée au prorata de la durée.",
}


def run_search(
    path: str | Path, config: SearchConfig | None = None, callback: ProgressCallback = None
) -> SearchReport:
    settings = config or SearchConfig()
    profile = profile_file(path)
    family = profile.family
    rounds: list[list[dict[str, Any]]] = []
    reference: Any = None
    extra: dict[str, Any] = {}
    preserve_extension = settings.preserve_format and profile.extension

    if callback:
        callback("Profilage terminé : famille " + family, 5)

    if family == "data":
        reference = Path(profile.path).read_bytes()
        rounds = codecs_data.data_candidate_rounds(len(reference))
    elif family == "image":
        reference, extra["mode"] = codecs_image.load_image(profile.path)
        rounds = codecs_image.image_candidate_rounds()
    elif family == "audio":
        reference = codecs_audio.read_audio(profile.path, settings.max_audio_seconds)
        rounds = codecs_audio.audio_candidate_rounds()
    elif family == "video":
        width = int(profile.details.get("width", 0))
        height = int(profile.details.get("height", 0))
        if width <= 0 or height <= 0:
            raise RuntimeError("Dimensions vidéo introuvables via ffprobe.")
        extra["size"] = codecs_video.scaled_size(width, height, settings.video_max_width)
        reference = codecs_video.read_frames(profile.path, settings, extra["size"])
        rounds = codecs_video.video_candidate_rounds()
    else:
        raise ValueError(f"Famille non prise en charge : {family}")

    if preserve_extension and family in ("image", "audio", "video"):
        extension = str(preserve_extension)
        rounds = [formats.preserve_specs(family, extension)]

    duration = float(profile.details.get("duration_s", 0.0))
    window = settings.max_video_seconds
    encode_settings = settings
    factor = max(1.0, duration / window) if window > 0 else 1.0
    note = METHOD_NOTES[family]
    if family == "video" and 0.0 < duration <= window * 1.5:
        encode_settings = replace(settings, max_video_seconds=max(duration, 0.1))
        factor = 1.0
        note = "Vidéo courte : encodage intégral, métriques calculées sur un échantillon de images."
    if settings.preserve_format:
        note += f" Format d'origine conservé : {profile.extension or 'extension inconnue'}."
    results: list[CandidateResult] = []
    total = sum(len(group) for group in rounds)
    evaluated = 0

    found = False
    for round_index, group in enumerate(rounds):
        if callback and round_index > 0:
            callback(f"Recherche approfondie : étape {round_index + 1}/{len(rounds)}", 5)
        for spec in group:
            started = time.perf_counter()
            payload = b""
            metrics = Metrics()
            estimated: int | None = None
            error: str | None = None
            try:
                if spec.get("copy"):
                    payload = Path(profile.path).read_bytes()
                    metrics = lossless_metrics()
                elif family == "data":
                    payload = codecs_data.compress_data(reference, spec)
                    if codecs_data.decompress_data(payload, spec) != reference:
                        raise RuntimeError("Le round-trip ne restitue pas les octets d'origine.")
                    metrics = lossless_metrics()
                elif family == "image":
                    payload = codecs_image.encode_image(reference, extra["mode"], spec)
                    reconstructed = codecs_image.decode_image(payload, spec)
                    source = reference
                    if spec["mode"] == "lossy" and source.ndim == 3 and source.shape[2] == 4:
                        source = source[..., :3]
                    metrics = metrics_from_arrays(source, reconstructed)
                elif family == "audio":
                    payload = codecs_audio.encode_audio(profile.path, spec)
                    reconstructed = codecs_audio.decode_audio(payload, settings.max_audio_seconds)
                    metrics = metrics_from_audio(reference, reconstructed)
                else:
                    payload = codecs_video.encode_video(profile.path, spec, encode_settings, extra["size"])
                    estimated = int(len(payload) * factor)
                    with tempfile.TemporaryDirectory() as folder:
                        sample = Path(folder) / f"encoded{spec['ext']}"
                        sample.write_bytes(payload)
                        reconstructed = codecs_video.read_frames(sample, settings, extra["size"])
                    metrics = metrics_from_frame_sets(reference, reconstructed)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            result = CandidateResult(
                id=spec["id"],
                family=family,
                mode=spec["mode"],
                params=spec,
                payload=payload,
                original_size=profile.size,
                metrics=metrics,
                duration_s=time.perf_counter() - started,
                estimated_size=estimated,
                error=error,
            )
            results.append(result)
            evaluated += 1
            if callback:
                state = "OK" if error is None else "échec"
                callback(
                    f"{spec['id']} : {state} ({result.reduction:.1f} %)",
                    5 + int(90 * evaluated / max(1, total)),
                )
            if settings.early_stop and candidate_ok(result, settings):
                found = True
                if callback:
                    callback(f"Arrêt anticipé : {spec['id']} satisfait qualité et objectif.", 95)
                break
        if found:
            break

    if callback:
        callback("Recherche terminée.", 100)
    return SearchReport(
        profile=profile,
        config=settings,
        results=results,
        decision=select(results, settings),
        method_note=note,
    )
