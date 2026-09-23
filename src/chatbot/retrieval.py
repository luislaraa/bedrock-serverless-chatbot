"""FAQ retrieval with two interchangeable back ends, selected by the RetrievalMode parameter.

* ``s3-embeddings`` (default, cheapest): Markdown FAQ files in S3 are chunked and
  embedded by the indexer Lambda into a single JSON index. At query time the
  question is embedded and ranked by cosine similarity in memory. No always-on
  vector database, so it costs close to nothing at rest.
* ``knowledge-base``: delegates to an existing Amazon Bedrock Knowledge Base via
  the ``Retrieve`` API. Managed chunking, sync, hybrid search and metadata
  filtering, but it needs a vector store that you pay for while it exists.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

from chatbot.observability import logger, tracer


@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "source": self.source, "score": round(self.score, 4)}


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> list[Passage]: ...


class Embedder(Protocol):
    model_id: str

    def embed(self, text: str) -> list[float]: ...


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2 through ``InvokeModel``."""

    def __init__(self, bedrock_runtime: Any, model_id: str, dimensions: int = 512) -> None:
        self._client = bedrock_runtime
        self.model_id = model_id
        self._dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text, "dimensions": self._dimensions, "normalize": True})
        resp = self._client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        return json.loads(resp["body"].read())["embedding"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class S3EmbeddingsRetriever:
    """Brute-force cosine search over a small JSON index stored in S3.

    Fine for hundreds to low thousands of chunks. The index is cached in the
    Lambda execution environment and re-checked (by ETag) every few minutes.
    """

    def __init__(
        self,
        s3: Any,
        bucket: str,
        index_key: str,
        embedder: Embedder,
        refresh_seconds: int = 300,
    ) -> None:
        self._s3 = s3
        self._bucket = bucket
        self._key = index_key
        self._embedder = embedder
        self._refresh = refresh_seconds
        self._chunks: list[dict[str, Any]] = []
        self._etag: str | None = None
        self._checked_at = 0.0

    def _load_index(self) -> list[dict[str, Any]]:
        if self._etag and time.monotonic() - self._checked_at < self._refresh:
            return self._chunks
        head = self._s3.head_object(Bucket=self._bucket, Key=self._key)
        if head["ETag"] != self._etag:
            obj = self._s3.get_object(Bucket=self._bucket, Key=self._key)
            index = json.loads(obj["Body"].read())
            if index.get("embedding_model_id") != self._embedder.model_id:
                raise RuntimeError("FAQ index was built with a different embedding model; re-run the indexer.")
            self._chunks = index["chunks"]
            self._etag = head["ETag"]
            logger.info("Loaded FAQ index", extra={"chunks": len(self._chunks)})
        self._checked_at = time.monotonic()
        return self._chunks

    @tracer.capture_method
    def search(self, query: str, top_k: int) -> list[Passage]:
        chunks = self._load_index()
        if not chunks:
            return []
        q = self._embedder.embed(query)
        scored = sorted(
            (Passage(text=c["text"], source=c["source"], score=cosine(q, c["embedding"])) for c in chunks),
            key=lambda p: p.score,
            reverse=True,
        )
        return scored[:top_k]


class KnowledgeBaseRetriever:
    def __init__(self, agent_runtime: Any, knowledge_base_id: str) -> None:
        self._client = agent_runtime
        self._kb_id = knowledge_base_id

    @tracer.capture_method
    def search(self, query: str, top_k: int) -> list[Passage]:
        resp = self._client.retrieve(
            knowledgeBaseId=self._kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": top_k}},
        )
        passages = []
        for result in resp.get("retrievalResults", []):
            location = result.get("location", {})
            source = location.get("s3Location", {}).get("uri") or location.get("type", "knowledge-base")
            passages.append(
                Passage(text=result["content"]["text"], source=source, score=float(result.get("score", 0.0)))
            )
        return passages
