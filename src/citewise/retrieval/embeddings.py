"""Embedding providers.

``HashingEmbedder`` is a deterministic, dependency-free feature-hashing embedder (unigrams,
bigrams and character trigrams with signed hashing). It is not a neural model, but it gives the
dense half of hybrid retrieval real fuzzy-matching behaviour (morphology, word order) with zero
network calls, which keeps tests and CI hermetic. ``OpenAIEmbedder`` talks to any
OpenAI-compatible ``/embeddings`` endpoint.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from typing import Protocol

import httpx

from citewise.text.tokenize import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
    return h % dim, (1.0 if (h >> 63) & 1 else -1.0)


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        toks = tokenize(text)
        feats: list[tuple[str, float]] = [(f"u:{t}", 1.0) for t in toks]
        feats += [(f"b:{a}_{b}", 0.7) for a, b in itertools.pairwise(toks)]
        for t in toks:
            padded = f"#{t}#"
            feats += [(f"c:{padded[i : i + 3]}", 0.25) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat, weight in self._features(text):
                idx, sign = _bucket(feat, self.dim)
                vec[idx] += sign * weight
            out.append(normalize(vec))
        return out


class OpenAIEmbedder:
    name = "openai"

    def __init__(
        self, api_key: str, base_url: str, model: str, dim: int, client: httpx.Client | None = None
    ) -> None:
        self.dim = dim
        self.model = model
        self._client = client or httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        resp = self._client.post(
            "/embeddings", json={"model": self.model, "input": list(texts), "dimensions": self.dim}
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [normalize([float(x) for x in d["embedding"]]) for d in data]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    # Vectors are stored L2-normalised, so the dot product is the cosine.
    return sum(x * y for x, y in zip(a, b, strict=False))
