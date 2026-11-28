from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import SearchReport, quality_ok, target_ok


def _number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if value == float("inf"):
        return "inf"
    return f"{value:.{digits}f}"


def _candidate_status(result: Any, report: SearchReport) -> str:
    if result.error is not None:
        return "erreur technique"
    if not quality_ok(result, report.config):
        return "rejete : qualite"
    if not target_ok(result, report.config):
        return "conserve : objectif non atteint"
    if result.id == report.decision.selected_id:
        return "selectionne"
    return "alternatif valide"


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        if value != value:
            return "NaN"
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def report_to_dict(report: SearchReport) -> dict[str, Any]:
    valid = [result for result in report.results if quality_ok(result, report.config)]
    reached = [result for result in valid if target_ok(result, report.config)]
    return {
        "profile": {
            "path": report.profile.path,
            "family": report.profile.family,
            "size": report.profile.size,
            "extension": report.profile.extension,
            "entropy_bits_per_byte": report.profile.entropy,
            "details": report.profile.details,
            "warnings": report.profile.warnings,
        },
        "config": report.config.__dict__,
        "method_note": report.method_note,
        "decision": report.decision.__dict__,
        "summary": format_summary(report),
        "counts": {
            "total": len(report.results),
            "quality_ok": len(valid),
            "target_reached": len(reached),
            "quality_ok_below_target": len(valid) - len(reached),
            "errors": sum(1 for result in report.results if result.error is not None),
            "selected": 1 if report.decision.selected_id else 0,
        },
        "candidates": [
            {
                "id": result.id,
                "family": result.family,
                "mode": result.mode,
                "params": result.params,
                "compressed_size": result.size,
                "estimated_size": result.estimated_size,
                "reduction_percent": result.reduction,
                "duration_s": result.duration_s,
                "quality_ok": quality_ok(result, report.config),
                "target_reached": target_ok(result, report.config),
                "selected": result.id == report.decision.selected_id,
                "status": _candidate_status(result, report),
                "metrics": result.metrics.__dict__,
                "error": result.error,
            }
            for result in report.results
        ],
    }


def save_report(report: SearchReport, path: str | Path) -> None:
    data = json.dumps(
        _json_safe(report_to_dict(report)), ensure_ascii=False, indent=2, allow_nan=False, default=str
    )
    Path(path).write_text(data, encoding="utf-8")


def format_summary(report: SearchReport) -> str:
    profile = report.profile
    decision = report.decision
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
    lines += ["", "DÉCISION", decision.reason or "Aucune décision."]
    if decision.alternatives:
        lines.append("Alternatives : " + ", ".join(decision.alternatives))
    lines += ["", "MÉTHODE", report.method_note]
    winner = next((r for r in report.results if r.id == decision.selected_id), None)
    if winner:
        metrics = winner.metrics
        lines += [
            "",
            "GAGNANT",
            f"Candidat     : {winner.id} ({winner.mode})",
            f"Paramètres   : {winner.params}",
            f"Taille       : {winner.size} octets" + (
                f" (estimée {winner.estimated_size})" if winner.estimated_size else ""
            ),
            f"Réduction    : {winner.reduction:.2f} %",
            f"PSNR         : {_number(metrics.psnr)} dB",
            f"SSIM         : {_number(metrics.ssim, 4)}",
            f"MAE          : {_number(metrics.mae, 4)}",
            f"MSE          : {_number(metrics.mse, 6)}",
            f"RMS original : {_number(metrics.rms_original, 5)}",
            f"RMS obtenu   : {_number(metrics.rms_reconstructed, 5)}",
            f"Dynamique    : {_number(metrics.dynamic_range_db)} dB",
            f"SNR          : {_number(metrics.snr_db)} dB",
            f"Intégrité    : {'exacte' if metrics.exact else 'avec perte'}",
        ]
    return "\n".join(lines)
