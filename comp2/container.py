from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any

from .codecs_data import decompress_data
from .metrics import sha256
from .models import CandidateResult, SearchConfig

MAGIC = b"COMP2\x01"


def _serializable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(k): _serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(v) for v in value]
    return str(value)


def pack(
    result: CandidateResult,
    source_path: str | Path,
    config: SearchConfig,
    decision_reason: str = "",
) -> bytes:
    source = Path(source_path)
    metadata = {
        "format": "COMP2",
        "version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "preserve_format": config.preserve_format,
        "candidate_id": result.id,
        "family": result.family,
        "mode": result.mode,
        "params": _serializable(result.params),
        "original_name": source.name,
        "original_size": result.original_size,
        "original_sha256": sha256(source.read_bytes()),
        "compressed_size": result.size,
        "estimated_size": result.estimated_size,
        "reduction_percent": result.reduction,
        "metrics": _serializable(result.metrics.__dict__),
        "thresholds": {
            "target_reduction": config.target_reduction,
            "psnr_min": config.psnr_min,
            "ssim_min": config.ssim_min,
        },
        "decision_reason": decision_reason,
    }
    header = json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return MAGIC + struct.pack(">I", len(header)) + header + result.payload


def unpack(blob: bytes) -> tuple[dict[str, Any], bytes]:
    if not blob.startswith(MAGIC):
        raise ValueError("En-tête COMP2 absent : fichier non reconnu.")
    offset = len(MAGIC)
    length = struct.unpack(">I", blob[offset : offset + 4])[0]
    offset += 4
    header = json.loads(blob[offset : offset + length].decode("utf-8"))
    payload = blob[offset + length :]
    if len(payload) != int(header.get("compressed_size", len(payload))):
        raise ValueError("Taille du contenu incohérente avec l'en-tête.")
    return header, payload


def restore(blob: bytes, output_path: str | Path) -> Path:
    header, payload = unpack(blob)
    output = Path(output_path)
    if header["family"] == "data":
        recovered = decompress_data(payload, header["params"])
        if sha256(recovered) != header["original_sha256"]:
            raise RuntimeError("Échec du contrôle d'intégrité après décompression.")
        output.write_bytes(recovered)
    else:
        output.write_bytes(payload)
    return output
