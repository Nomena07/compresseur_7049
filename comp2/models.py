from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

ProgressCallback = Callable[[str, int], None] | None

TARGET_REDUCTION = 70.0
PSNR_MIN = 35.0
SSIM_MIN = 0.95


@dataclass
class Profile:
    path: str
    family: str
    size: int
    extension: str
    entropy: float
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Metrics:
    mae: float | None = None
    mse: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    rms_original: float | None = None
    rms_reconstructed: float | None = None
    dynamic_range_db: float | None = None
    snr_db: float | None = None
    exact: bool = False


@dataclass
class CandidateResult:
    id: str
    family: str
    mode: str
    params: dict[str, Any]
    payload: bytes
    original_size: int
    metrics: Metrics
    duration_s: float
    estimated_size: int | None = None
    error: str | None = None

    @property
    def size(self) -> int:
        return len(self.payload)

    @property
    def effective_size(self) -> int:
        return self.estimated_size if self.estimated_size is not None else self.size

    @property
    def reduction(self) -> float:
        if self.original_size <= 0:
            return 0.0
        return 100.0 * (1.0 - self.effective_size / self.original_size)


@dataclass
class SearchConfig:
    target_reduction: float = TARGET_REDUCTION
    psnr_min: float = PSNR_MIN
    ssim_min: float = SSIM_MIN
    exhaustive: bool = False
    preserve_format: bool = False
    max_audio_seconds: float = 20.0
    max_video_seconds: float = 8.0
    video_fps_cap: float = 2.0
    video_max_frames: int = 12
    video_max_width: int = 480

    @property
    def early_stop(self) -> bool:
        return not self.exhaustive


@dataclass
class Decision:
    selected_id: str | None
    reason: str
    target_reached: bool
    alternatives: list[str] = field(default_factory=list)


@dataclass
class SearchReport:
    profile: Profile
    config: SearchConfig
    results: list[CandidateResult]
    decision: Decision
    method_note: str = ""


def quality_ok(result: CandidateResult, config: SearchConfig) -> bool:
    if result.error is not None or not result.payload:
        return False
    metrics = result.metrics
    if result.mode == "lossless":
        return metrics.exact
    if metrics.psnr is not None and metrics.psnr < config.psnr_min:
        return False
    if result.family in ("image", "video"):
        if metrics.ssim is None or metrics.ssim < config.ssim_min:
            return False
    return metrics.mse is not None


def target_ok(result: CandidateResult, config: SearchConfig) -> bool:
    return result.reduction >= config.target_reduction


def candidate_ok(result: CandidateResult, config: SearchConfig) -> bool:
    return quality_ok(result, config) and target_ok(result, config)
