"""Embedders — Ollama when present, deterministic hashing otherwise.

The hashing embedder is not a toy placeholder: bag-of-features over word
unigrams + bigrams hashed into a fixed vector gives genuinely useful
lexical similarity ("filter coffee" recalls "coffee preference"). It just
won't catch synonyms the way a real model does. The point is that memory
*works* with zero external services, and silently gets smarter when
Ollama is running.
"""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise

import httpx

from astra.observability.logging import get_logger

_log = get_logger(__name__)


class OllamaEmbedder:
    """nomic-embed-text (768-dim) via the local Ollama server."""

    def __init__(self, *, base_url: str, model: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = 768
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))

    async def embed(self, text: str) -> list[float]:
        response = await self._client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
        )
        response.raise_for_status()
        embedding: list[float] = response.json()["embedding"]
        return embedding

    async def aclose(self) -> None:
        await self._client.aclose()


class HashEmbedder:
    """Feature-hashed unigrams + bigrams, L2-normalised. No dependencies."""

    def __init__(self, *, dim: int = 256) -> None:
        self.dim = dim

    async def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [w for w in text.lower().split() if w]
        features = words + [f"{a}_{b}" for a, b in pairwise(words)]
        for feature in features:
            digest = hashlib.md5(feature.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)
