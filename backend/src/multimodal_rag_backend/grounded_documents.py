from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from math import sqrt
import mimetypes
from pathlib import Path
import re
import shutil
import sqlite3
from time import perf_counter
import uuid
import zlib

import httpx
from pypdf import PdfReader


@dataclass(frozen=True)
class ImportedDocument:
    asset_id: str
    filename: str
    managed_path: Path
    segment_count: int
    ingestion: dict[str, object] | None = None


@dataclass(frozen=True)
class Citation:
    label: str
    asset_id: str
    segment_id: str
    snippet: str


@dataclass(frozen=True)
class EvidenceItem:
    segment_id: str
    asset_id: str
    label: str
    snippet: str
    score: float


@dataclass(frozen=True)
class EvidencePack:
    question: str
    items: tuple[EvidenceItem, ...]


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    grounded: bool
    citations: tuple[Citation, ...]


@dataclass(frozen=True)
class AnswerStreamEvent:
    event: str
    delta: str = ""
    grounded: bool | None = None
    citations: tuple[Citation, ...] = ()


@dataclass(frozen=True)
class _StoredSegment:
    segment_id: str
    asset_id: str
    filename: str
    segment_index: int
    text: str


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HashingEmbeddingProvider:
    def __init__(self, dimensions: int = 64):
        self._dimensions = dimensions

    def embed(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        del task_type
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dimensions
            for token in _tokenize(text):
                vector[hash(token) % self._dimensions] += 1.0
            vectors.append(vector)
        return vectors


class GeminiEmbeddingProvider:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        model: str = "gemini-embedding-2",
        output_dimensionality: int | None = 1536,
        fallback_provider: HashingEmbeddingProvider | None = None,
        timeout: float = 10.0,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._output_dimensionality = output_dimensionality
        self._fallback_provider = fallback_provider
        self._timeout = timeout

    def embed(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            content_text = self._format_text_for_task(text, task_type)
            payload: dict[str, object] = {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": content_text}]},
            }
            if self._uses_legacy_task_type():
                payload["taskType"] = task_type
            if self._output_dimensionality is not None:
                payload["outputDimensionality"] = self._output_dimensionality

            try:
                response = httpx.post(
                    f"{self._base_url}/v1beta/models/{self._model}:embedContent",
                    json=payload,
                    headers={"x-goog-api-key": self._api_key},
                    timeout=self._timeout,
                )
                response.raise_for_status()
                vectors.append(list(response.json()["embedding"]["values"]))
            except (httpx.HTTPError, KeyError, ValueError, TypeError):
                if self._fallback_provider is None:
                    raise
                vectors.extend(
                    self._fallback_provider.embed([text], task_type=task_type)
                )
        return vectors

    def _uses_legacy_task_type(self) -> bool:
        return self._model != "gemini-embedding-2"

    def _format_text_for_task(self, text: str, task_type: str) -> str:
        if self._uses_legacy_task_type():
            return text
        if task_type == "RETRIEVAL_QUERY":
            return f"task: question answering | query: {text}"
        if task_type == "RETRIEVAL_DOCUMENT":
            return f"title: none | text: {text}"
        return text


class InMemoryVectorIndex:
    def __init__(self):
        self._entries: dict[str, tuple[list[float], _StoredSegment]] = {}

    def upsert(self, items: list[tuple[list[float], _StoredSegment]]) -> None:
        for vector, segment in items:
            self._entries[segment.segment_id] = (vector, segment)

    def search(
        self, query_text: str, query_vector: list[float], limit: int = 3
    ) -> list[EvidenceItem]:
        scored_items: list[EvidenceItem] = []
        for vector, segment in self._entries.values():
            lexical_score = _lexical_overlap_score(query_text, segment.text)
            if lexical_score <= 0:
                continue
            score = _cosine_similarity(query_vector, vector) + lexical_score
            scored_items.append(
                EvidenceItem(
                    segment_id=segment.segment_id,
                    asset_id=segment.asset_id,
                    label=f"{segment.filename} segment {segment.segment_index + 1}",
                    snippet=segment.text,
                    score=score,
                )
            )

        scored_items.sort(key=lambda item: item.score, reverse=True)
        return scored_items[:limit]


class QdrantVectorIndex:
    def __init__(
        self,
        *,
        base_url: str,
        collection_name: str = "document_segments",
        timeout: float = 5.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._collection_name = collection_name
        self._timeout = timeout

    def upsert(self, items: list[tuple[list[float], _StoredSegment]]) -> None:
        payload = {
            "points": [
                {
                    "id": segment.segment_id,
                    "vector": vector,
                    "payload": {
                        "asset_id": segment.asset_id,
                        "filename": segment.filename,
                        "segment_index": segment.segment_index,
                        "text": segment.text,
                    },
                }
                for vector, segment in items
            ]
        }
        response = httpx.put(
            f"{self._base_url}/collections/{self._collection_name}/points",
            json=payload,
            timeout=self._timeout,
        )
        response.raise_for_status()

    def search(
        self, query_text: str, query_vector: list[float], limit: int = 3
    ) -> list[EvidenceItem]:
        del query_text
        response = httpx.post(
            f"{self._base_url}/collections/{self._collection_name}/points/query",
            json={
                "query": query_vector,
                "limit": limit,
                "with_payload": True,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()

        points = response.json().get("result", {}).get("points", [])
        items: list[EvidenceItem] = []
        for point in points:
            payload = point.get("payload", {})
            filename = str(payload.get("filename", "document"))
            segment_index = int(payload.get("segment_index", 0))
            items.append(
                EvidenceItem(
                    segment_id=str(point["id"]),
                    asset_id=str(payload["asset_id"]),
                    label=f"{filename} segment {segment_index + 1}",
                    snippet=str(payload["text"]),
                    score=float(point.get("score", 0.0)),
                )
            )
        return items


class ExtractiveAnswerGenerator:
    def answer(self, question: str, evidence: EvidencePack) -> str:
        del question
        if not evidence.items:
            return "I can't answer from the retrieved library evidence."
        return evidence.items[0].snippet

    def stream_answer(self, question: str, evidence: EvidencePack):
        yield self.answer(question, evidence)


class OllamaAnswerGenerator:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        fallback_generator: ExtractiveAnswerGenerator | None = None,
        timeout: float = 10.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._fallback_generator = fallback_generator
        self._timeout = timeout

    def answer(self, question: str, evidence: EvidencePack) -> str:
        if not evidence.items:
            return "I can't answer from the retrieved library evidence."

        prompt = _build_grounded_prompt(question, evidence)
        try:
            response = httpx.post(
                f"{self._base_url}/api/generate",
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return str(response.json()["response"]).strip()
        except (httpx.HTTPError, KeyError, ValueError):
            if self._fallback_generator is not None:
                return self._fallback_generator.answer(question, evidence)
            raise

    def stream_answer(self, question: str, evidence: EvidencePack):
        if not evidence.items:
            yield "I can't answer from the retrieved library evidence."
            return

        prompt = _build_grounded_prompt(question, evidence)
        try:
            with httpx.stream(
                "POST",
                f"{self._base_url}/api/generate",
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "stream": True,
                },
                timeout=self._timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = line if isinstance(line, str) else line.decode("utf-8")
                    payload = httpx.Response(200, content=chunk).json()
                    delta = str(payload.get("response", ""))
                    if delta:
                        yield delta
        except (httpx.HTTPError, KeyError, ValueError):
            if self._fallback_generator is not None:
                yield from self._fallback_generator.stream_answer(question, evidence)
                return
            raise


class SqliteDocumentLibrary:
    def __init__(self, app_data_root: Path):
        self._app_data_root = app_data_root
        self._assets_root = app_data_root / "assets"
        self._database_path = app_data_root / "library.db"
        self._assets_root.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def store_document(self, source_path: Path, text: str) -> tuple[ImportedDocument, list[_StoredSegment]]:
        asset_id = str(uuid.uuid4())
        managed_name = f"{asset_id}-{source_path.name}"
        managed_path = self._assets_root / managed_name
        shutil.copy2(source_path, managed_path)

        segments = [
            _StoredSegment(
                segment_id=str(uuid.uuid4()),
                asset_id=asset_id,
                filename=source_path.name,
                segment_index=index,
                text=segment_text,
            )
            for index, segment_text in enumerate(_segment_text(text))
        ]

        with sqlite3.connect(self._database_path) as connection:
            connection.execute(
                """
                insert into assets (id, filename, managed_path, checksum)
                values (?, ?, ?, ?)
                """,
                (
                    asset_id,
                    source_path.name,
                    str(managed_path),
                    sha256(text.encode("utf-8")).hexdigest(),
                ),
            )
            connection.executemany(
                """
                insert into segments (id, asset_id, segment_index, text)
                values (?, ?, ?, ?)
                """,
                [
                    (
                        segment.segment_id,
                        segment.asset_id,
                        segment.segment_index,
                        segment.text,
                    )
                    for segment in segments
                ],
            )

        return (
            ImportedDocument(
                asset_id=asset_id,
                filename=source_path.name,
                managed_path=managed_path,
                segment_count=len(segments),
            ),
            segments,
        )

    def _init_db(self) -> None:
        self._app_data_root.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._database_path) as connection:
            connection.execute(
                """
                create table if not exists assets (
                    id text primary key,
                    filename text not null,
                    managed_path text not null,
                    checksum text not null
                )
                """
            )
            connection.execute(
                """
                create table if not exists segments (
                    id text primary key,
                    asset_id text not null,
                    segment_index integer not null,
                    text text not null,
                    foreign key(asset_id) references assets(id)
                )
                """
            )
            connection.execute(
                """
                create table if not exists ingestion_runs (
                    asset_id text primary key,
                    started_at text not null,
                    completed_at text not null,
                    duration_ms integer not null,
                    fast_ready_target_ms integer not null,
                    within_fast_ready integer not null,
                    foreign key(asset_id) references assets(id)
                )
                """
            )

    def record_ingestion(self, asset_id: str, ingestion: dict[str, object]) -> None:
        with sqlite3.connect(self._database_path) as connection:
            connection.execute(
                """
                insert or replace into ingestion_runs (
                    asset_id,
                    started_at,
                    completed_at,
                    duration_ms,
                    fast_ready_target_ms,
                    within_fast_ready
                ) values (?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    str(ingestion["started_at"]),
                    str(ingestion["completed_at"]),
                    int(ingestion["duration_ms"]),
                    int(ingestion["fast_ready_target_ms"]),
                    1 if ingestion["within_fast_ready"] else 0,
                ),
            )


class GroundedDocumentService:
    def __init__(
        self,
        *,
        library: SqliteDocumentLibrary,
        embedding_provider: HashingEmbeddingProvider | GeminiEmbeddingProvider,
        vector_index: InMemoryVectorIndex | QdrantVectorIndex,
        answer_generator: ExtractiveAnswerGenerator | OllamaAnswerGenerator,
    ):
        self._library = library
        self._embedding_provider = embedding_provider
        self._vector_index = vector_index
        self._answer_generator = answer_generator

    def import_document(self, source_path: Path) -> ImportedDocument:
        started_at = datetime.now(timezone.utc)
        started_timer = perf_counter()
        text = _read_document_text(source_path)
        imported, segments = self._library.store_document(source_path, text)
        embeddings = self._embedding_provider.embed(
            [segment.text for segment in segments],
            task_type="RETRIEVAL_DOCUMENT",
        )
        self._vector_index.upsert(list(zip(embeddings, segments, strict=True)))
        duration_ms = int((perf_counter() - started_timer) * 1000)
        completed_at = datetime.now(timezone.utc)
        ingestion = {
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_ms": duration_ms,
            "fast_ready_target_ms": 10000,
            "within_fast_ready": duration_ms <= 10000,
        }
        self._library.record_ingestion(imported.asset_id, ingestion)
        return replace(imported, ingestion=ingestion)

    def retrieve_evidence(self, question: str, *, top_k: int = 3) -> EvidencePack:
        query_vector = self._embedding_provider.embed(
            [question], task_type="RETRIEVAL_QUERY"
        )[0]
        return EvidencePack(
            question=question,
            items=tuple(self._vector_index.search(question, query_vector, limit=top_k)),
        )

    def answer_question(self, question: str, *, top_k: int = 3) -> GroundedAnswer:
        evidence = self.retrieve_evidence(question, top_k=top_k)
        if not evidence.items:
            return GroundedAnswer(
                text="I can't answer from the retrieved library evidence.",
                grounded=False,
                citations=(),
            )

        return GroundedAnswer(
            text=self._answer_generator.answer(question, evidence),
            grounded=True,
            citations=tuple(
                Citation(
                    label=item.label,
                    asset_id=item.asset_id,
                    segment_id=item.segment_id,
                    snippet=item.snippet,
                )
                for item in evidence.items[:1]
            ),
        )

    def stream_answer_question(self, question: str, *, top_k: int = 3):
        evidence = self.retrieve_evidence(question, top_k=top_k)
        if not evidence.items:
            yield AnswerStreamEvent(
                event="done",
                grounded=False,
                citations=(),
            )
            return

        citations = tuple(
            Citation(
                label=item.label,
                asset_id=item.asset_id,
                segment_id=item.segment_id,
                snippet=item.snippet,
            )
            for item in evidence.items[:1]
        )
        for delta in self._answer_generator.stream_answer(question, evidence):
            yield AnswerStreamEvent(event="token", delta=delta)
        yield AnswerStreamEvent(
            event="done",
            grounded=True,
            citations=citations,
        )


def _segment_text(text: str) -> list[str]:
    segments: list[str] = []
    for segment in re.split(r"\n\s*\n", text):
        cleaned = segment.strip()
        if not cleaned:
            continue
        segments.extend(_chunk_text(cleaned))
    return segments


def _chunk_text(text: str, *, max_chars: int = 900) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        split_at = remaining.rfind(" ", 0, max_chars)
        if split_at < max_chars // 2:
            split_at = max_chars
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return [chunk for chunk in chunks if chunk]


def _read_document_text(source_path: Path) -> str:
    if source_path.suffix.lower() == ".pdf":
        return _extract_pdf_text(source_path)
    return source_path.read_text(encoding="utf-8")


def _extract_pdf_text(source_path: Path) -> str:
    try:
        reader = PdfReader(str(source_path))
        extracted_pages = [
            (page.extract_text() or "").strip()
            for page in reader.pages
        ]
        extracted_pages = [page for page in extracted_pages if page]
        if extracted_pages:
            return "\n\n".join(extracted_pages)
    except Exception:
        pass

    pdf_bytes = source_path.read_bytes()
    text_fragments: list[str] = []
    stream_pattern = re.compile(
        rb"<<(?P<dict>.*?)>>\s*stream\r?\n(?P<stream>.*?)\r?\nendstream",
        flags=re.DOTALL,
    )
    for match in stream_pattern.finditer(pdf_bytes):
        stream_bytes = match.group("stream")
        if b"/FlateDecode" in match.group("dict"):
            try:
                stream_bytes = zlib.decompress(stream_bytes)
            except zlib.error:
                continue
        text_fragments.extend(
            _extract_pdf_text_fragments(stream_bytes.decode("latin-1", errors="ignore"))
        )

    if not text_fragments:
        text_fragments.extend(
            _extract_pdf_text_fragments(pdf_bytes.decode("latin-1", errors="ignore"))
        )

    return "\n\n".join(fragment for fragment in text_fragments if fragment.strip())


def _extract_pdf_text_fragments(content: str) -> list[str]:
    fragments: list[str] = []
    fragments.extend(
        _decode_pdf_literal(match)
        for match in re.findall(r"\((.*?)\)\s*Tj", content, flags=re.DOTALL)
    )
    for array_content in re.findall(r"\[(.*?)\]\s*TJ", content, flags=re.DOTALL):
        parts = [
            decoded
            for decoded in (
                _decode_pdf_literal(match)
                for match in re.findall(r"\((.*?)\)", array_content, flags=re.DOTALL)
            )
            if decoded.strip()
        ]
        if parts:
            fragments.append("".join(parts).strip())
    return [fragment.strip() for fragment in fragments if fragment.strip()]


def _decode_pdf_literal(text: str) -> str:
    return (
        text.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\n", "\n")
        .replace(r"\r", "\r")
        .replace(r"\t", "\t")
        .replace(r"\\", "\\")
    )


def _build_grounded_prompt(question: str, evidence: EvidencePack) -> str:
    evidence_lines = "\n\n".join(
        f"[{item.label}]\n{item.snippet}" for item in evidence.items
    )
    return (
        "Answer using only the grounded evidence below. "
        "If the evidence is insufficient, say so explicitly.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence_lines}"
    )


@dataclass(frozen=True)
class AssetImportRequest:
    source_path: Path
    display_name: str | None = None


@dataclass(frozen=True)
class ImportedAsset:
    asset_id: str
    display_name: str
    managed_path: Path
    mime_type: str
    segment_count: int
    ingestion: dict[str, object] | None = None


@dataclass(frozen=True)
class RetrieveEvidenceRequest:
    question: str
    asset_ids: tuple[str, ...] = ()
    limit: int = 3


@dataclass(frozen=True)
class GroundedEvidenceItem:
    asset_id: str
    segment_id: str
    citation_id: str
    citation_label: str
    content: str
    score: float


@dataclass(frozen=True)
class GroundedEvidencePack:
    question: str
    items: tuple[GroundedEvidenceItem, ...]


@dataclass(frozen=True)
class GroundedCitation:
    asset_id: str
    segment_id: str
    citation_id: str
    citation_label: str


@dataclass(frozen=True)
class GroundedAnswerRequest:
    question: str
    asset_ids: tuple[str, ...] = ()
    evidence_limit: int = 3


@dataclass(frozen=True)
class GroundedModuleAnswer:
    answer_text: str
    citations: tuple[GroundedCitation, ...]
    evidence_pack: GroundedEvidencePack


class GroundedDocumentModule:
    def __init__(self, app_data_root: Path):
        self._service = GroundedDocumentService(
            library=SqliteDocumentLibrary(app_data_root),
            embedding_provider=HashingEmbeddingProvider(),
            vector_index=InMemoryVectorIndex(),
            answer_generator=ExtractiveAnswerGenerator(),
        )

    @classmethod
    def from_service(cls, service: GroundedDocumentService) -> GroundedDocumentModule:
        module = cls.__new__(cls)
        module._service = service
        return module

    def import_asset(self, request: AssetImportRequest) -> ImportedAsset:
        imported = self._service.import_document(request.source_path)
        return ImportedAsset(
            asset_id=imported.asset_id,
            display_name=request.display_name or imported.filename,
            managed_path=imported.managed_path,
            mime_type=mimetypes.guess_type(imported.filename)[0] or "text/plain",
            segment_count=imported.segment_count,
            ingestion=imported.ingestion,
        )

    def retrieve_evidence(self, request: RetrieveEvidenceRequest) -> GroundedEvidencePack:
        retrieved = self._service.retrieve_evidence(request.question, top_k=request.limit)
        items = tuple(
            GroundedEvidenceItem(
                asset_id=item.asset_id,
                segment_id=item.segment_id,
                citation_id=f"{item.asset_id}:{self._segment_number(item.label)}",
                citation_label=f"paragraph {self._segment_number(item.label)}",
                content=item.snippet,
                score=item.score,
            )
            for item in retrieved.items
            if not request.asset_ids or item.asset_id in request.asset_ids
        )
        return GroundedEvidencePack(question=request.question, items=items)

    def answer_question(self, request: GroundedAnswerRequest) -> GroundedModuleAnswer:
        evidence_pack = self.retrieve_evidence(
            RetrieveEvidenceRequest(
                question=request.question,
                asset_ids=request.asset_ids,
                limit=request.evidence_limit,
            )
        )
        if not evidence_pack.items:
            return GroundedModuleAnswer(
                answer_text=(
                    "I could not answer from the retrieved library evidence for this question."
                ),
                citations=(),
                evidence_pack=evidence_pack,
            )

        lead_item = evidence_pack.items[0]
        citations = tuple(
            GroundedCitation(
                asset_id=item.asset_id,
                segment_id=item.segment_id,
                citation_id=item.citation_id,
                citation_label=item.citation_label,
            )
            for item in evidence_pack.items
        )
        return GroundedModuleAnswer(
            answer_text=(
                "Based on the retrieved evidence, "
                f"{lead_item.content} [{lead_item.citation_label}]"
            ),
            citations=citations,
            evidence_pack=evidence_pack,
        )

    def _segment_number(self, label: str) -> int:
        match = re.search(r"segment\s+(\d+)$", label)
        if match is None:
            return 1
        return int(match.group(1))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_magnitude = sqrt(sum(value * value for value in left))
    right_magnitude = sqrt(sum(value * value for value in right))
    if left_magnitude == 0 or right_magnitude == 0:
        return 0.0
    return numerator / (left_magnitude * right_magnitude)


def _lexical_overlap_score(query_text: str, segment_text: str) -> float:
    stopwords = {"what", "does", "the", "for", "and", "with", "that", "this"}
    query_tokens = [
        token for token in _tokenize(query_text) if len(token) >= 4 and token not in stopwords
    ]
    segment_tokens = [
        token for token in _tokenize(segment_text) if len(token) >= 4 and token not in stopwords
    ]
    matches = 0
    for query_token in query_tokens:
        if any(
            segment_token == query_token
            or (
                segment_token.startswith(query_token)
                or query_token.startswith(segment_token)
            )
            for segment_token in segment_tokens
        ):
            matches += 1
    return float(matches)
