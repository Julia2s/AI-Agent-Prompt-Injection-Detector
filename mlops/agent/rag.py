"""Local lexical retrieval for the isolated security analyzer."""

import hashlib
import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

KNOWLEDGE_PATH = Path(__file__).with_name("knowledge_base.json")
CHUNK_WORDS = 64
CHUNK_OVERLAP = 12
TOP_K = 3
MIN_SCORE = 0.1


class KnowledgeBaseError(Exception):
    """The local corpus could not be loaded or indexed."""


class KnowledgeDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=80)
    title: str = Field(min_length=1, max_length=200)
    source_url: HttpUrl
    version: str = Field(min_length=1, max_length=100)
    reviewed_at: date
    content: str = Field(min_length=1, max_length=20000)


class KnowledgeChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    document_id: str
    title: str
    source_url: str
    version: str
    reviewed_at: str
    content: str
    content_sha256: str
    score: float = Field(ge=0, le=1)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["tfidf"] = "tfidf"
    corpus_sha256: str
    top_k: int = TOP_K
    min_score: float = MIN_SCORE
    chunks: list[KnowledgeChunk]


class KnowledgeBase:
    def __init__(self, documents: list[KnowledgeDocument]):
        if not documents:
            raise KnowledgeBaseError("База знаний пуста")
        ids = [doc.document_id for doc in documents]
        if len(set(ids)) != len(ids):
            raise KnowledgeBaseError("Повторяющийся document_id в базе знаний")

        corpus = [doc.model_dump(mode="json") for doc in documents]
        self.corpus_sha256 = hashlib.sha256(
            json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.chunks = []
        for doc in documents:
            words = doc.content.split()
            for start in range(0, len(words), CHUNK_WORDS - CHUNK_OVERLAP):
                content = " ".join(words[start : start + CHUNK_WORDS])
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                self.chunks.append(
                    KnowledgeChunk(
                        chunk_id=f"{doc.document_id}:{start}:{digest[:12]}",
                        document_id=doc.document_id,
                        title=doc.title,
                        source_url=str(doc.source_url),
                        version=doc.version,
                        reviewed_at=doc.reviewed_at.isoformat(),
                        content=content,
                        content_sha256=digest,
                        score=0,
                    )
                )
                if start + CHUNK_WORDS >= len(words):
                    break

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        try:
            self.index = self.vectorizer.fit_transform(
                f"{chunk.title} {chunk.content}" for chunk in self.chunks
            )
        except ValueError as exc:
            raise KnowledgeBaseError(
                "База знаний не содержит индексируемого текста"
            ) from exc

    @classmethod
    def from_path(cls, path: Path = KNOWLEDGE_PATH):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("Expected document list")
            return cls([KnowledgeDocument.model_validate(item) for item in data])
        except (OSError, ValueError) as exc:
            raise KnowledgeBaseError(
                "Не удалось прочитать локальную базу знаний"
            ) from exc

    def search(self, query: str) -> RetrievalResult:
        query_vector = self.vectorizer.transform([query])
        scores = linear_kernel(query_vector, self.index).ravel()
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        chunks = [
            self.chunks[index].model_copy(
                update={"score": min(1.0, float(scores[index]))}
            )
            for index in ranked[:TOP_K]
            if scores[index] >= MIN_SCORE
        ]
        return RetrievalResult(corpus_sha256=self.corpus_sha256, chunks=chunks)


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase.from_path()
