from __future__ import annotations

import bz2
import gzip
import lzma
import zlib
from typing import Any

import brotli
import lz4.frame
import numpy as np
import zopfli
import zstandard


def apply_transform(data: bytes, transform: str) -> bytes:
    if transform == "none":
        return data
    if transform == "delta":
        values = np.frombuffer(data, dtype=np.uint8).astype(np.int16)
        if len(values) == 0:
            return data
        delta = (values[1:] - values[:-1]) % 256
        return bytes([int(values[0])]) + delta.astype(np.uint8).tobytes()
    raise ValueError(f"Transformation inconnue : {transform}")


def undo_transform(data: bytes, transform: str) -> bytes:
    if transform == "none":
        return data
    if transform == "delta":
        if len(data) == 0:
            return data
        first = int(data[0])
        deltas = np.frombuffer(data[1:], dtype=np.uint8).astype(np.uint32)
        restored = (np.cumsum(deltas) + first) % 256
        return bytes([first]) + restored.astype(np.uint8).tobytes()
    raise ValueError(f"Transformation inconnue : {transform}")


def compress_data(data: bytes, spec: dict[str, Any]) -> bytes:
    algorithm = spec["algo"]
    level = int(spec.get("level", 6))
    payload = apply_transform(data, spec.get("transform", "none"))
    if algorithm == "zlib":
        return zlib.compress(payload, level)
    if algorithm == "gzip":
        return gzip.compress(payload, compresslevel=level, mtime=0)
    if algorithm == "bz2":
        return bz2.compress(payload, compresslevel=level)
    if algorithm == "lzma":
        return lzma.compress(payload, preset=level)
    if algorithm == "brotli":
        return brotli.compress(payload, quality=level, lgwin=22)
    if algorithm == "lz4":
        return lz4.frame.compress(payload, compression_level=level)
    if algorithm == "zstd":
        return zstandard.ZstdCompressor(level=level).compress(payload)
    if algorithm == "zopfli":
        from zopfli.zlib import compress as zopfli_compress

        return zopfli_compress(payload, numiterations=level)
    raise ValueError(f"Algorithme inconnu : {algorithm}")


def decompress_data(payload: bytes, spec: dict[str, Any]) -> bytes:
    algorithm = spec["algo"]
    if algorithm == "zlib":
        raw = zlib.decompress(payload)
    elif algorithm == "gzip":
        raw = gzip.decompress(payload)
    elif algorithm == "bz2":
        raw = bz2.decompress(payload)
    elif algorithm == "lzma":
        raw = lzma.decompress(payload)
    elif algorithm == "brotli":
        raw = brotli.decompress(payload)
    elif algorithm == "lz4":
        raw = lz4.frame.decompress(payload)
    elif algorithm == "zstd":
        raw = zstandard.ZstdDecompressor().decompress(payload)
    elif algorithm == "zopfli":
        raw = zlib.decompress(payload)
    else:
        raise ValueError(f"Algorithme inconnu : {algorithm}")
    return undo_transform(raw, spec.get("transform", "none"))


def data_candidates(size: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"id": "zlib-9", "mode": "lossless", "algo": "zlib", "level": 9, "transform": "none"},
        {"id": "gzip-9", "mode": "lossless", "algo": "gzip", "level": 9, "transform": "none"},
        {"id": "bz2-9", "mode": "lossless", "algo": "bz2", "level": 9, "transform": "none"},
        {"id": "lzma-9", "mode": "lossless", "algo": "lzma", "level": 9, "transform": "none"},
        {"id": "brotli-11", "mode": "lossless", "algo": "brotli", "level": 11, "transform": "none"},
        {"id": "lz4-12", "mode": "lossless", "algo": "lz4", "level": 12, "transform": "none"},
        {"id": "zstd-22", "mode": "lossless", "algo": "zstd", "level": 22, "transform": "none"},
        {"id": "delta-lzma-9", "mode": "lossless", "algo": "lzma", "level": 9, "transform": "delta"},
        {"id": "delta-zstd-22", "mode": "lossless", "algo": "zstd", "level": 22, "transform": "delta"},
        {"id": "delta-brotli-11", "mode": "lossless", "algo": "brotli", "level": 11, "transform": "delta"},
    ]
    if size <= 1_000_000:
        specs.append(
            {"id": "zopfli-1", "mode": "lossless", "algo": "zopfli", "level": 1, "transform": "none"}
        )
    return specs


def data_candidate_rounds(size: int) -> list[list[dict[str, Any]]]:
    return [data_candidates(size)]
