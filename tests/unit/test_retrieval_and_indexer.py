import io
import json
from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber

from chatbot.indexer import build_index, chunk_markdown
from chatbot.retrieval import KnowledgeBaseRetriever, S3EmbeddingsRetriever, TitanEmbedder, cosine

BUCKET = "test-faq-bucket"
FAQ_DIR = Path(__file__).resolve().parents[2] / "data" / "faq"


class BagOfWordsEmbedder:
    """Deterministic stand-in for Titan: counts a tiny fixed vocabulary."""

    model_id = "fake-embedder"
    VOCAB = ("pass", "price", "day", "helmet", "age", "lost", "accident", "reservation")

    def embed(self, text):
        words = text.lower().replace(".", " ").split()
        return [float(sum(w.startswith(v) for w in words)) + 0.01 for v in self.VOCAB]


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_chunk_markdown_splits_on_sections():
    md = "# Prices\n\nIntro.\n\n## Day pass\nSix euros.\n\n## Annual\nForty-five euros.\n"
    chunks = chunk_markdown("prices.md", md)
    assert [c.heading for c in chunks] == ["Prices", "Day pass", "Annual"]
    assert chunks[1].text.startswith("Prices - ## Day pass")


def test_chunk_markdown_splits_long_sections():
    chunks = chunk_markdown("long.md", "# T\n\n## S\n" + "a" * 3200, max_chars=1500)
    assert len(chunks) == 3


@pytest.fixture
def s3(aws):
    client = boto3.client("s3", region_name="eu-west-1")
    client.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
    for name in ["prices-and-passes.md", "riding-rules.md", "damage-and-accidents.md"]:
        with open(FAQ_DIR / name, "rb") as fh:
            client.put_object(Bucket=BUCKET, Key=f"docs/{name}", Body=fh.read())
    client.put_object(Bucket=BUCKET, Key="docs/ignore-me.txt", Body=b"not markdown")
    return client


def test_index_build_and_search(s3):
    embedder = BagOfWordsEmbedder()
    index = build_index(s3, BUCKET, embedder)
    assert index["embedding_model_id"] == "fake-embedder"
    assert {c["source"] for c in index["chunks"]} == {
        "prices-and-passes.md",
        "riding-rules.md",
        "damage-and-accidents.md",
    }
    s3.put_object(Bucket=BUCKET, Key="index/embeddings.json", Body=json.dumps(index).encode())

    retriever = S3EmbeddingsRetriever(s3, BUCKET, "index/embeddings.json", embedder)
    top = retriever.search("day pass price", top_k=2)
    assert top[0].source == "prices-and-passes.md"
    assert "Day pass" in top[0].text

    lost = retriever.search("lost items accident", top_k=1)
    assert lost[0].source == "damage-and-accidents.md"


def test_index_built_with_other_model_is_rejected(s3):
    s3.put_object(
        Bucket=BUCKET,
        Key="index/embeddings.json",
        Body=json.dumps({"embedding_model_id": "other", "chunks": []}).encode(),
    )
    with pytest.raises(RuntimeError, match="different embedding model"):
        S3EmbeddingsRetriever(s3, BUCKET, "index/embeddings.json", BagOfWordsEmbedder()).search("x", 1)


def test_titan_embedder_request_shape():
    client = boto3.client("bedrock-runtime", region_name="eu-west-1")
    with Stubber(client) as stubber:
        stubber.add_response(
            "invoke_model",
            {"body": io.BytesIO(json.dumps({"embedding": [0.1, 0.2]}).encode()), "contentType": "application/json"},
            {
                "modelId": "amazon.titan-embed-text-v2:0",
                "body": json.dumps({"inputText": "hello", "dimensions": 512, "normalize": True}),
                "contentType": "application/json",
                "accept": "application/json",
            },
        )
        assert TitanEmbedder(client, "amazon.titan-embed-text-v2:0").embed("hello") == [0.1, 0.2]


def test_knowledge_base_retriever():
    client = boto3.client("bedrock-agent-runtime", region_name="eu-west-1")
    with Stubber(client) as stubber:
        stubber.add_response(
            "retrieve",
            {
                "retrievalResults": [
                    {
                        "content": {"text": "The day pass costs 6 EUR."},
                        "location": {"type": "S3", "s3Location": {"uri": "s3://kb-docs/prices.md"}},
                        "score": 0.87,
                    }
                ]
            },
            {
                "knowledgeBaseId": "KB12345678",
                "retrievalQuery": {"text": "day pass"},
                "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": 3}},
            },
        )
        passages = KnowledgeBaseRetriever(client, "KB12345678").search("day pass", 3)
    assert passages[0].source == "s3://kb-docs/prices.md"
    assert passages[0].score == pytest.approx(0.87)
