# PRD: Local-First Multimodal RAG Platform V1

## Problem Statement

An individual researcher, creator, or similar power user has knowledge spread across text documents, PDFs, images, audio clips, and video clips, but their tools do not let them search and chat over that mixed-media library in a grounded, inspectable way. Existing tools often force tradeoffs between privacy, modality coverage, local control, and answer quality. The user wants one platform where they can upload mixed media, query across the whole library, inspect evidence, and get citation-backed answers and summaries without building a team product, a generic chatbot, or a cloud-first workflow.

The core problem is not just storage. It is reliable multimodal retrieval. The user needs the system to convert mixed media into a searchable evidence layer, retrieve the right segments across modalities, and answer only from cited evidence. The first version must be local-first, single-user, grounded in the user library, and practical to run on Windows 11 with an NVIDIA GPU, while using Google Gemini Embedding 2 for embeddings and a local Gemma 4 model in Ollama for generation.

## Solution

Build a local-first multimodal RAG application for a single user. The product will allow mixed-format batch uploads of images, text documents, PDFs, audio, and video. Files will be copied into an app-managed library, processed through a staged ingestion pipeline, segmented into retrievable units, enriched locally with transcripts, OCR, and media metadata, embedded via Gemini Embedding 2, and indexed in Qdrant with SQLite as the canonical metadata store.

The user experience will center on persistent library-grounded chat threads. By default, chat searches the entire library with optional filters, retrieves evidence across modalities using hybrid retrieval, reranks results, and builds a curated evidence pack for the answering model. Answers must be grounded in retrieved evidence and cite the original asset and precise segment. The product will also support citation-backed asset summaries, evidence summaries, and narrow comparison workflows. Ollama-hosted `gemma4:E4B` is the primary local answering model. Groq-hosted Llama is an explicit opt-in fallback for generation only, never a silent default.

## User Stories

1. As an individual researcher, I want to upload PDFs, text files, images, audio, and video in the same batch, so that I can build a mixed-media library quickly.
2. As an individual creator, I want the system to accept common file formats without manual conversion, so that ingestion fits my normal workflow.
3. As a user, I want supported files in a mixed batch to succeed even if unsupported files are present, so that one bad file does not block the batch.
4. As a user, I want unsupported files to be rejected with a clear reason, so that I understand what needs to change.
5. As a user, I want uploaded files copied into an app-managed library, so that later file moves or deletes outside the app do not break my library.
6. As a user, I want the app to preserve the original uploaded file unchanged, so that imported content remains trustworthy.
7. As a user, I want duplicate files detected by content hash, so that accidental re-uploads do not silently pollute my library.
8. As a user, I want the app to offer duplicate handling options, so that I can skip, keep, or reprocess intentionally.
9. As a user, I want text and images to become usable quickly, so that the product feels responsive for common inputs.
10. As a user, I want short audio and short video to become queryable before all enrichment finishes, so that I do not wait unnecessarily.
11. As a user, I want long-running ingestion to continue in the background, so that I can keep using the app while files process.
12. As a user, I want ingestion failures to be isolated per file, so that one broken asset does not poison the entire batch.
13. As a user, I want lightweight visible statuses like Uploading, Ready, Enhancing, or Needs attention, so that I understand the state of my library without seeing internal backend complexity.
14. As a user, I want partially processed files to become searchable once core indexing is complete, so that I can query sooner.
15. As a user, I want failed or cancelled files to be retryable without re-uploading, so that transient issues are easy to recover from.
16. As a user, I want the app to extract transcripts from audio and video locally, so that derived evidence is available without adding unnecessary cloud services.
17. As a user, I want OCR and local text extraction where useful, so that scanned documents and image-heavy assets can still contribute evidence.
18. As a user, I want keyframes and media metadata extracted from videos, so that visual evidence can be referenced in answers.
19. As a user, I want the app to store segment-level data rather than only whole-file data, so that retrieval can point to the precise place where the evidence lives.
20. As a user, I want the system to use one multimodal embedding space for all supported media, so that related evidence can be found across formats.
21. As a user, I want hybrid retrieval over vectors and derived text, so that semantic matches and exact-term matches both work.
22. As a user, I want the retriever to bias by query intent, so that visual questions favor images and frames while quote-finding favors transcript segments.
23. As a user, I want the system to search the entire library by default, so that I do not need to pre-organize my content before asking a question.
24. As a user, I want optional filters by media type, upload date, source file, tags, or collections, so that I can narrow retrieval when needed.
25. As a user, I want persistent chat threads, so that I can refine questions over time within the same investigation.
26. As a user, I want thread memory to stay scoped to the thread, so that answers remain interpretable and do not leak across conversations.
27. As a user, I want the system to resolve follow-ups like "compare that with the PDF" or "show me the clip," so that chat feels coherent.
28. As a user, I want to pin files or citations into a thread, so that important context stays available while I continue exploring.
29. As a user, I want a rolling thread summary instead of the full transcript jammed into every prompt, so that conversations remain fast and focused.
30. As a user, I want the app to build a curated evidence pack before generation, so that the model sees organized, citable context instead of a noisy retrieval dump.
31. As a user, I want every answer to cite the source asset and exact location, so that I can verify claims.
32. As a user, I want citations that point to pages, timestamps, snippets, or images, so that I can inspect the evidence directly.
33. As a user, I want previews that open to the cited location, so that checking evidence is fast.
34. As a user, I want the assistant to say when evidence is weak, incomplete, or conflicting, so that I can trust the product more.
35. As a user, I want the assistant to ask clarifying questions or suggest filters when retrieval is ambiguous, so that I can refine the query.
36. As a user, I want the assistant to remain library-grounded in v1, so that I know answers are based on my data rather than generic world knowledge.
37. As a user, I want the local Gemma model to be the primary answer path, so that the product remains local-first.
38. As a user, I want optional direct image context in answers for visual questions, so that the multimodal model can inspect top retrieved images or keyframes when needed.
39. As a user, I want transcript-based answering to remain the default for audio-heavy queries, so that the system stays efficient and citable.
40. As a user, I want Groq fallback to be opt-in and visibly labeled, so that I know when retrieved library evidence is leaving the local machine for generation.
41. As a privacy-conscious user, I want provider API keys stored only in the backend environment, so that secrets are never exposed to the browser.
42. As a user, I want a health/setup flow that detects whether Ollama and the required local model are available, so that startup failures are understandable.
43. As a user, I want the app to stay usable even if Ollama is unavailable, so that I can still manage the library and use cloud fallback explicitly if desired.
44. As a user, I want citation-backed summaries of selected files, so that I can understand individual assets quickly.
45. As a user, I want citation-backed summaries of retrieved evidence for a question, so that I can compress findings without losing grounding.
46. As a user, I want narrow comparison workflows between selected files or result sets, so that I can compare evidence deliberately.
47. As a user, I want file-view questions to default to that file first, so that "summarize this" and similar actions behave intuitively.
48. As a user, I want the app to show only the settings I actually need, so that local setup is manageable.
49. As a developer, I want clean provider abstractions for embeddings and generation, so that future swaps do not require rewriting the whole system.
50. As a developer, I want embeddings and segments versioned, so that reprocessing and schema evolution are safe.
51. As a developer, I want canonical metadata and derived text in SQLite, so that the app has a reliable source of truth.
52. As a developer, I want Qdrant used as the retrieval index rather than the canonical document store, so that storage responsibilities stay clear.
53. As a developer, I want the backend split into API and worker roles even if they start in one service, so that ingestion and request handling stay decoupled.
54. As a developer, I want structured logs, ingestion event history, and a debug surface, so that multimodal failures are diagnosable.
55. As a developer, I want a small bundled seed dataset for regression and development, so that the prototype is reproducible without private data.
56. As a developer, I want the first vertical slice to prove upload, indexing, chat, citations, and summarization end to end, so that the core product is validated before UI polish.

## Implementation Decisions

- Product scope is a single-user, local-first multimodal RAG prototype for Windows 11 with an NVIDIA GPU. WSL is a development environment only and is not part of the shipped runtime model.
- The primary user is an individual researcher, creator, or similar power user. Multi-user features, workspaces, permissions, hosted sync, and team collaboration are excluded from v1.
- The primary product action is library-grounded chat. The only additional v1 operations are evidence retrieval, citation-backed summarization, and narrow comparison workflows.
- The application will be a local web app. The frontend will use Next.js. The backend will use Python with FastAPI. The runtime will include SQLite, Qdrant, Ollama, FFmpeg, a local speech-to-text engine, and a local OCR engine.
- Files are imported by copying them into an app-managed library root. The app-managed copy becomes the durable library asset. The original external path may be stored as metadata but is not required for future use.
- The app data root will be configurable and will contain separated storage concerns for imported assets, derived artifacts, database files, logs, and vector index data.
- Supported v1 formats are: PNG and JPEG for images; TXT, MD, HTML, and DOCX for text; PDF for documents; MP3, WAV, and M4A for audio; MP4 and MOV for video.
- Latency promises are scoped. Text and images should become usable in roughly 10 seconds. Audio should meet the one-minute target only up to about 10 minutes of source audio. Video should meet the two-minute target only up to about 5 minutes of source video. Larger assets are accepted but treated as asynchronous without the fast-readiness guarantee.
- Mixed-format batch upload is a first-class capability. Files in the same batch are processed independently, become queryable independently, and fail independently.
- Ingestion is a staged pipeline. Representative backend states include queued, processing, partially ready, ready, failed, and cancelled. The UI will expose a simplified status model and hide most internal complexity unless the user opens details.
- Partially processed files become searchable as soon as core segmentation and indexing complete. Later enrichment improves quality but does not block basic retrieval.
- Audio and video transcription, OCR, and media extraction will be local-first. The ingestion stack will use specialized tools such as FFmpeg for extraction, faster-whisper or equivalent for speech-to-text, and one local OCR engine behind a swappable interface. Gemma 4 is reserved for answer generation rather than preprocessing.
- Gemini Embedding 2 is the initial embedding provider. The intended v1 access path is the Gemini Developer API using a Google AI Studio Gemini API key stored only in the backend.
- Embeddings will be wrapped behind an `EmbeddingProvider` abstraction. Segment metadata will persist embedding provider, model, dimension, timestamp, and segment version to support future migration and re-embedding.
- The target embedding size is 1536 dimensions if the selected Gemini Embedding 2 API path supports output dimensionality control. Otherwise, the system will store the provider default and treat dimension choice as part of embedding metadata.
- Segment-level indexing is required. Text and PDFs are chunked into passages with page references. Audio is chunked into timestamped transcript segments. Video is chunked into timestamped segments with keyframe references and transcript support. Images are retrievable as full-image units in v1.
- The canonical source of truth is SQLite. It stores assets, segments, derived text, ingestion status, thread state, chat history, checksums, tags, collections, and versioning data. Qdrant stores vectors plus retrieval-oriented payloads and filters.
- The minimum segment metadata model includes stable identifiers, asset relationships, modality, mime type, source path, timestamps or page references where applicable, derived text when available, embedding metadata, tags, collection membership, ingestion status, checksums, and versioning fields.
- Retrieval uses a hybrid strategy: dense vector search in Qdrant plus lexical search over derived text, fused before reranking. Reranking is local and heuristic in v1 rather than another cloud dependency.
- Retrieval will be intent-aware. Visual questions will favor images and keyframes. Quote-finding and speech-oriented questions will favor transcript segments. Document-oriented questions will favor text and PDF passages. Cross-modal fallback remains available when the primary modality signal is weak.
- Evidence packing is explicit. The system retrieves a broader candidate set, reranks it, and builds a smaller curated evidence pack with modality-aware formatting and stable citation identifiers. One long transcript must not dominate the final prompt by accident.
- Persistent chat threads are required. Each thread has scoped memory, optional filters, optional pinned files or citations, and a rolling summary plus recent turns. Thread memory is kept separate from freshly retrieved library evidence.
- Follow-up resolution inside a thread is required. References like "that file," "the clip," or "compare this with the PDF" should resolve against the current thread context.
- The answering path is library-grounded only in v1. The system should not freely mix in uncited world knowledge. If evidence is weak or conflicting, the assistant must say so explicitly and may ask clarifying questions or suggest filters.
- Ollama-hosted `gemma4:E4B` is the primary local generation model. The answer pipeline is hybrid: most answers are generated from the curated text evidence pack, but top retrieved images or keyframes may be attached directly for explicitly visual questions.
- Groq-hosted Llama is a fallback generation provider only. It is opt-in, visibly indicated, and disabled by default from a privacy perspective. It may receive retrieved evidence only when the user has enabled fallback and explicitly or implicitly invoked it under that setting.
- All third-party provider calls remain backend-only. Secrets such as `GEMINI_API_KEY` and `GROQ_API_KEY` live in the backend `.env` or an equivalent local configuration mechanism and must never be exposed to the browser.
- API boundaries should be domain-based rather than worker-based. Core service areas are assets, ingestion, search, chat, threads, summaries, comparisons, settings, and health.
- Streaming generation is required for chat responses. Citations may be attached at the end or progressively when the implementation remains clean and deterministic.
- Settings remain intentionally constrained. The initial settings surface should include app data root, backend provider keys, Ollama base URL, primary model selection, Groq fallback model, concurrency knobs, optional transcription language hints, retrieval defaults, and the Groq fallback privacy toggle.
- User-editable prompts are excluded from v1. Prompt and orchestration behavior will be versioned in code first to keep the system debuggable.
- Deletion defaults to removing an asset from the library while keeping the original external file untouched. Deleting from the library removes metadata, vectors, and derived artifacts tied to that asset. Deleting the imported managed copy from disk should be an explicit choice, not the default.
- Folder import is desirable but secondary to manual upload. If implemented in v1, it should be explicit and conservative about recursion and unsupported file noise.
- The prototype scale target is modest: a few hundred to low-thousands of assets and tens of gigabytes rather than a hard enterprise-scale promise. The architecture should degrade gracefully beyond that, but v1 will not promise enterprise throughput.
- Dependency installation for the prototype is manual and documented rather than fully bundled. The app must perform startup checks for Ollama availability, model presence, provider configuration, and required local binaries, then surface actionable guidance.
- The first vertical slice is fixed: upload one PDF, one image, one audio clip, and one short video; process them into segments; persist metadata in SQLite; persist vectors in Qdrant; answer one library-grounded question with citations; and summarize one selected file.

## Testing Decisions

- Good tests will verify observable behavior, stable contracts, and grounded outputs rather than internal implementation details or prompt wording that is likely to churn.
- The test strategy should emphasize deep, stable modules with simple interfaces rather than shallow UI wrappers. This is especially important in a multimodal system where orchestration complexity can otherwise leak across the codebase.
- The highest-priority test targets are:
  - ingestion state-machine behavior, including partial readiness, failure isolation, cancellation, and retry
  - duplicate detection and re-upload handling
  - segmentation and versioning logic across supported modalities
  - embedding-provider abstractions and metadata persistence
  - hybrid retrieval fusion, filter handling, and modality-aware reranking
  - evidence pack construction and citation formatting
  - thread memory behavior, including rolling summaries, pinned evidence, and follow-up reference resolution
  - provider fallback rules, including explicit Groq opt-in behavior
  - deletion and reprocessing behavior for assets and derived artifacts
- Integration tests should cover the first vertical slice end to end using a small bundled seed dataset with known expected evidence targets.
- Retrieval and answer tests should prefer assertions like "the returned evidence includes the expected asset or segment" and "the answer cites the expected source" rather than brittle exact-output matching.
- Since the repository is currently greenfield, there is no prior art for tests inside the codebase. The test suite should therefore establish the project standard from the start: unit tests for deep modules, contract tests for provider interfaces, and a thin set of end-to-end tests for the vertical slice.
- UI tests should remain minimal in the first backend-focused milestone. The main requirement is that the UI can exercise the upload, chat, citation, summary, and error surfaces without hiding backend problems.
- Formal offline retrieval evaluation was intentionally deferred during discovery. That is acceptable for the prototype, but the project should add a small gold-set evaluation corpus after the first vertical slice proves basic correctness.

## Out of Scope

- Accounts, sign-in, and authentication beyond local machine access
- Multi-user collaboration, permissions, workspaces, or hosted teams
- Hosted cloud storage as the primary library system of record
- Cross-platform packaging guarantees for macOS or Linux in v1
- Rich design work or polished UI as a first milestone priority
- User-editable prompts or a prompt playground
- Agentic retrieval loops or autonomous research agents
- Silent fallback between multiple embedding providers
- Global "summarize my whole library" workflows
- Automatic destructive actions on the library or original files
- Advanced analytics dashboards or full production observability stacks
- Full DAM-style media management features
- Runtime dependence on WSL for end users

## Further Notes

- The recommended first backend milestone should prove the retrieval core before any heavy UI iteration.
- Qdrant plus SQLite is the intended storage split: Qdrant for vector search and retrieval payloads, SQLite for canonical relational truth.
- The app should present a clean, moderate UI rather than either a sparse prototype shell or a dashboard-heavy control panel. However, UI polish is explicitly secondary to retrieval and ingestion quality in the first phase.
- Groq fallback changes the privacy model because retrieved evidence may leave the local machine for generation. This must remain explicit and user-controllable.
- The exact OCR engine can remain an implementation choice as long as it is local-first, backend-managed, and isolated behind a stable interface.
- The architecture should be prepared for later additions such as folder import improvements, broader comparison workflows, re-ranking refinement, agentic retrieval experiments, and more advanced library organization, but none of those should distort the v1 scope.
