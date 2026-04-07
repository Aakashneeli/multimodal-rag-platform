# Plan: Local-First Multimodal RAG Platform V1

> Source PRD: [docs/prd-multimodal-rag-v1.md](../docs/prd-multimodal-rag-v1.md)

## Architectural decisions

Durable decisions that apply across all phases:

- **Tech stack**: Next.js frontend; Python + FastAPI backend; SQLite metadata store; Qdrant vector index; Ollama with `gemma4:E4B` as the primary local model; Gemini Embedding 2 via the Gemini Developer API for embeddings; Groq-hosted Llama as explicit fallback generation; FFmpeg, faster-whisper or equivalent, and one local OCR engine for local enrichment.
- **App shape**: A local-first web application with a Next.js frontend and a FastAPI backend. The product is single-user, library-grounded, and Windows 11 + NVIDIA GPU is the first-class runtime target. WSL is development-only.
- **Authentication**: No user accounts or application-level auth in v1 beyond local machine access.
- **Frontend routes**: Use a small durable route surface centered on `library/chat`, `thread detail`, `asset detail`, `settings`, and `debug/health`.
- **API routes**: Use domain-based endpoints rather than worker-based endpoints, organized around `health`, `settings`, `assets`, `ingestion`, `search`, `threads`, `chat`, `summaries`, and `comparisons`.
- **Storage model**: Files are copied into an app-managed library root. Imported copies are the durable library assets. The app data root is configurable and contains managed assets, derived artifacts, database data, logs, and vector index data.
- **Schema**: SQLite is the canonical source of truth. Durable relational entities include `Asset`, `Segment`, `IngestionBatch`, `IngestionJob`, `Thread`, `Message`, `PinnedContext`, `Tag`, `Collection`, and `ProviderSetting`, with versioning metadata for segment and embedding evolution.
- **Vector index**: Qdrant stores embeddings plus retrieval-oriented payloads. It is an index, not the primary source of truth.
- **Key models**: `Asset` owns imported media and file metadata; `Segment` is the retrieval unit; `IngestionJob` tracks staged processing state; `Thread` and `Message` hold scoped conversational state; `PinnedContext` binds evidence to a thread; `DerivedArtifact`-style metadata is stored in SQLite for transcripts, OCR text, keyframes, and previews.
- **Third-party boundaries**: Gemini Embedding 2 via the Gemini Developer API is the only v1 embedding provider. Ollama-hosted `gemma4:E4B` is the primary generator. Groq-hosted Llama is an explicit fallback generator only. Local enrichment uses FFmpeg, faster-whisper or equivalent, and one OCR engine behind stable interfaces.
- **Retrieval strategy**: Hybrid retrieval is mandatory: dense search in Qdrant plus lexical search over derived text, followed by local/heuristic reranking and evidence-pack assembly.
- **Grounding contract**: Chat remains library-grounded only in v1. Answers must rely on retrieved evidence and carry citations. When evidence is weak or conflicting, the assistant must say so.
- **Response delivery**: Chat responses stream incrementally to the UI. Citation attachment may be end-loaded or progressively rendered as long as the grounding contract stays clear.
- **Prompting contract**: Prompt and orchestration behavior is versioned in code. User-editable prompts are out of scope for v1.
- **Operational model**: API and worker responsibilities are separated logically even if they initially run in one local service. Long-running ingestion must not share the request path with interactive chat.

---

## Phase 1: Runtime Bootstrap And Local Setup

**User stories**: 41, 42, 43, 48, 54

### What to build

Create the thinnest runnable local app that can start the frontend and backend, read backend-only configuration, validate required local/runtime dependencies, and expose clear health and setup diagnostics. The user should be able to configure provider keys and local model settings without exposing secrets to the browser.

### Acceptance criteria

- [ ] The app can start locally with a defined app-data root and backend-managed environment configuration.
- [ ] Health and setup surfaces report whether Ollama, the configured local model, Gemini credentials, and local binary dependencies are available.
- [ ] Missing dependencies produce actionable setup guidance rather than silent failure.
- [ ] The browser never receives raw provider secrets.
- [ ] The prototype has a documented manual setup path for required local dependencies and provider configuration.

---

## Phase 2: First Grounded Text/Document Chat

**User stories**: 2, 5, 6, 9, 19, 20, 23, 30, 31, 32, 36, 37, 49, 51, 52, 55, 56

### What to build

Deliver the first complete end-to-end slice for one text or PDF asset. A user imports a supported document, the system copies it into managed storage, creates segments, generates embeddings, indexes the segments, and answers one library-grounded chat question with citations. This phase proves the core storage, retrieval, evidence-pack, and answer path before mixed-media complexity is added.

### Acceptance criteria

- [ ] A supported text or PDF asset can be imported into managed storage and represented in SQLite and Qdrant.
- [ ] The system can segment the document into retrievable units with stable citation metadata.
- [ ] A library-grounded chat request over the imported asset returns a citation-backed streamed answer.
- [ ] The answer path uses the primary local generation model and refuses to answer beyond retrieved evidence.
- [ ] The slice includes a small non-sensitive seed dataset and smoke/regression path for this first grounded document flow.
- [ ] The slice is instrumented against the fast-readiness target for document ingestion so text/PDF import performance can be evaluated early.

---

## Phase 3: Batch Import, Statuses, And Duplicate Handling

**User stories**: 1, 3, 4, 7, 8, 11, 12, 13, 14, 15

### What to build

Expand from one-file ingestion to mixed-format batch import with independent per-file outcomes. Users should be able to upload multiple files at once, see simplified statuses, and recover from transient failures without re-uploading managed copies. Duplicate detection must be content-based rather than filename-based.

### Acceptance criteria

- [ ] A mixed batch can accept supported files while rejecting unsupported files individually with clear reasons.
- [ ] Each asset in a batch tracks backend ingestion state and exposes a simplified user-facing status.
- [ ] Partially ready files can enter retrieval before all enrichment has completed.
- [ ] Duplicate uploads are detected by checksum and the user can choose a duplicate-handling path.
- [ ] Failed or cancelled items can be retried without requiring the file to be uploaded again.

---

## Phase 4: Image Ingestion And Visual Evidence

**User stories**: 1, 2, 17, 19, 20, 22, 31, 32, 33, 38

### What to build

Add image ingestion as a complete vertical slice, including import, optional OCR/text extraction, embedding, retrieval, citation rendering, and preview support. The answering path should be able to use structured evidence by default and attach retrieved visual context when a question is explicitly visual.

### Acceptance criteria

- [ ] Supported image assets can be imported, indexed, and retrieved as first-class evidence items.
- [ ] OCR or equivalent text extraction is applied only when useful and persisted as canonical derived text.
- [ ] Citation output can point back to image assets and open an image preview.
- [ ] Visual questions can use top retrieved image evidence without breaking the library-grounded contract.
- [ ] The slice is instrumented against the fast-readiness target for image ingestion so image import performance can be evaluated early.

---

## Phase 5: Audio And Video Ingestion

**User stories**: 1, 2, 10, 16, 17, 18, 19, 20, 22, 31, 32, 33, 39

### What to build

Add local-first processing for audio and video through a staged ingestion path that extracts transcripts, timestamps, and visual references. The user should be able to upload short media, query over timestamped transcript evidence, and inspect citations at the relevant moment. Longer media should become partially usable before all enrichment is complete.

### Acceptance criteria

- [ ] Supported audio and video assets can be imported and processed into timestamped segments with transcript-derived evidence.
- [ ] Video processing produces retrievable transcript segments and visual references such as keyframes or frame metadata.
- [ ] Citation output can point to specific timestamps and preview the relevant audio or video location.
- [ ] Media assets can become partially ready and searchable before all enrichment is complete.
- [ ] The slice is instrumented against the prototype readiness targets for short audio and short video ingestion.

---

## Phase 6: Whole-Library Hybrid Retrieval And Threads

**User stories**: 21, 22, 23, 24, 25, 26, 27, 28, 29, 34, 35

### What to build

Turn isolated asset querying into a real research workflow. Default chat should search the whole library, support lightweight filters, persist thread-scoped conversational context, resolve follow-up references, and expose grounded weak-evidence behavior. Retrieval must combine dense and lexical signals, then produce a curated multimodal evidence pack.

### Acceptance criteria

- [ ] Chat defaults to whole-library retrieval with optional filters for media type, source file, upload date, tags, or collections.
- [ ] Hybrid retrieval combines vector and lexical evidence and reranks results into a curated evidence pack.
- [ ] Threads persist scoped memory, recent turns, and rolling summaries without leaking memory globally.
- [ ] Follow-up questions can resolve references to earlier cited assets or pinned evidence inside the thread.
- [ ] Weak, incomplete, or conflicting evidence produces explicit grounded behavior rather than fabricated certainty.

---

## Phase 7: Summaries, Comparisons, And File-Scoped Workflows

**User stories**: 44, 45, 46, 47

### What to build

Add the narrow v1 operations that sit on top of retrieval: summary of a selected asset, summary of the current evidence set, and explicit comparison between selected files or result sets. When the user is already in an asset-focused surface, retrieval should default to that asset first while still allowing an override back to whole-library scope.

### Acceptance criteria

- [ ] A user can request a citation-backed summary of one selected asset.
- [ ] A user can request a citation-backed summary of the evidence retrieved for the current question.
- [ ] A user can compare explicitly selected assets or result sets with citation-backed output.
- [ ] Asset-scoped views default retrieval to the active asset unless the user explicitly broadens the scope.

---

## Phase 8: Reliability, Lifecycle, And Debug Operations

**User stories**: 15, 42, 48, 50, 53, 54

### What to build

Harden the local product with cancellation, reprocessing, deletion, structured logs, per-asset event history, and a debug/admin surface. This slice should make the app operable when ingestion fails, provider configuration changes, or data needs to be reprocessed after pipeline evolution.

### Acceptance criteria

- [ ] Users can cancel active ingestion at the file or batch level without corrupting normal retrieval.
- [ ] Users can reprocess an asset and the system can version or replace derived retrieval data safely.
- [ ] Deleting from the library removes managed metadata, vectors, and derived artifacts while preserving the default policy for original external files.
- [ ] The app exposes structured logs, ingestion event history, and a debug surface suitable for local troubleshooting.

---

## Phase 9: Explicit Groq Fallback And Privacy Controls

**User stories**: 40, 41, 43, 48, 49

### What to build

Add the explicit cloud-generation fallback path without changing the product’s default local-first identity. Users should be able to enable fallback in settings, invoke it intentionally when the local model is unavailable or insufficient, and see clear provider labeling whenever library evidence is sent to Groq for generation.

### Acceptance criteria

- [ ] Groq fallback can be enabled or disabled from settings and remains off by default from a privacy perspective.
- [ ] When fallback is used, the UI clearly indicates that generation is being performed via Groq.
- [ ] Local library management remains usable even when the primary local model is unavailable.
- [ ] Fallback behavior respects backend-only secret handling and does not silently trigger without user-configured consent.
