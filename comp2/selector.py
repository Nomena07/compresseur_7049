from __future__ import annotations

from .models import CandidateResult, Decision, SearchConfig, quality_ok, target_ok


def _sort_key(result: CandidateResult, config: SearchConfig) -> tuple[float, float, float, float]:
    metrics = result.metrics
    psnr = metrics.psnr if metrics.psnr is not None and metrics.psnr != float("inf") else 1000.0
    ssim = metrics.ssim if metrics.ssim is not None else 0.0
    return (result.reduction, psnr, ssim, -result.duration_s)


def select(results: list[CandidateResult], config: SearchConfig) -> Decision:
    valid = [r for r in results if quality_ok(r, config)]
    if not valid:
        failed = sum(1 for r in results if r.error is not None)
        quality_failed = len(results) - failed
        reason = (
            f"Aucun candidat ne respecte les contraintes : {failed} erreur(s) technique(s), "
            f"{quality_failed} candidat(s) hors seuil PSNR {config.psnr_min:.1f} dB / "
            f"SSIM {config.ssim_min:.2f} ou intégrité imparfaite."
        )
        return Decision(selected_id=None, reason=reason, target_reached=False)

    reached = [r for r in valid if target_ok(r, config)]
    if reached:
        ordered = sorted(reached, key=lambda r: _sort_key(r, config), reverse=True)
        chosen = ordered[0]
        reason = (
            f"Objectif de {config.target_reduction:.0f} % atteint avec quality gate respected : "
            f"{chosen.id} offre {chosen.reduction:.1f} % de réduction, PSNR "
            f"{_format(chosen.metrics.psnr)} dB et SSIM {_format(chosen.metrics.ssim)}."
        )
        target_reached = True
    else:
        ordered = sorted(valid, key=lambda r: _sort_key(r, config), reverse=True)
        chosen = ordered[0]
        reason = (
            f"Aucun candidat valide n'atteint {config.target_reduction:.0f} % sans dégrader la "
            f"qualité sous les seuils. Solution retenue : {chosen.id} à "
            f"{chosen.reduction:.1f} % de réduction, point le plus compressé conforme."
        )
        target_reached = False

    alternatives = [r.id for r in ordered[1:4]]
    return Decision(
        selected_id=chosen.id,
        reason=reason,
        target_reached=target_reached,
        alternatives=alternatives,
    )


def _format(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == float("inf"):
        return "inf"
    return f"{value:.2f}"
