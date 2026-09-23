"""FAQ indexer for the ``s3-embeddings`` retrieval mode.

Triggered when a Markdown file lands under ``docs/`` in the knowledge bucket.
It re-chunks and re-embeds every document and writes one JSON index file.
Re-embedding everything keeps the code trivial and is cheap for a help centre
of a few dozen pages (Titan V2 embeddings cost fractions of a cent here).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import boto3
from aws_lambda_powertools.utilities.typing import LambdaContext

from chatbot.observability import logger, tracer
from chatbot.retrieval import Embedder, TitanEmbedder

DOCS_PREFIX = "docs/"
MAX_CHUNK_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def chunk_markdown(source: str, markdown: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split on ``##`` headings; each chunk keeps the document title and its section heading."""
    title_match = re.search(r"^#\s+(.+)$", markdown, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else source
    sections = re.split(r"^(?=##\s)", markdown, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    for section in sections:
        body = section.strip()
        if not body or re.fullmatch(r"#\s+.+", body):
            continue
        heading_match = re.match(r"##\s+(.+)", body)
        heading = heading_match.group(1).strip() if heading_match else title
        text = f"{title} - {body}" if heading_match else body
        for start in range(0, len(text), max_chars):
            chunks.append(Chunk(source=source, heading=heading, text=text[start : start + max_chars]))
    return chunks


def build_index(s3: Any, bucket: str, embedder: Embedder, prefix: str = DOCS_PREFIX) -> dict[str, Any]:
    chunks: list[Chunk] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith(".md"):
                continue
            body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read().decode("utf-8")
            chunks.extend(chunk_markdown(obj["Key"].removeprefix(prefix), body))
    return {
        "embedding_model_id": embedder.model_id,
        "built_at": datetime.now(UTC).isoformat(),
        "chunks": [
            {"source": c.source, "heading": c.heading, "text": c.text, "embedding": embedder.embed(c.text)}
            for c in chunks
        ],
    }


@logger.inject_lambda_context
@tracer.capture_lambda_handler
def lambda_handler(event: dict[str, Any], context: LambdaContext) -> dict[str, Any]:
    bucket = os.environ["KNOWLEDGE_BUCKET"]
    index_key = os.environ.get("INDEX_KEY", "index/embeddings.json")
    embedder = TitanEmbedder(boto3.client("bedrock-runtime"), os.environ["EMBEDDING_MODEL_ID"])
    s3 = boto3.client("s3")
    index = build_index(s3, bucket, embedder)
    s3.put_object(
        Bucket=bucket,
        Key=index_key,
        Body=json.dumps(index).encode("utf-8"),
        ContentType="application/json",
    )
    logger.info("FAQ index written", extra={"chunks": len(index["chunks"]), "key": index_key})
    return {"chunks": len(index["chunks"])}
