# AI Video Assistant — Semantic–Temporal Graph RAG

A Python application for summarizing and asking questions about lecture and meeting videos using their spoken transcripts. The repository began as the **IT897 minor project** at NITK Surathkal (AI Video Assistant) and was extended for the **IT898 major project** (Semantic–Temporal Graph Enhanced Retrieval for Video Question Answering).

The current implementation combines dense retrieval with an intra-video occurrence graph to investigate questions where the order, timing or properties of entities matter.

## Project evolution

| Stage | Scope |
| --- | --- |
| Minor project (IT897) | Audio ingestion, English/Hinglish transcription, summarization, action items, decisions, questions, semantic RAG and chunking experiments |
| Major project (IT898) | Timestamp-aware chunking, typed occurrence graph, query-adaptive retrieval, LLM-free routing and preliminary evaluation |

The [original minor-project implementation](https://github.com/jaypandya0117-dotcom/AI-Video-Assistant/tree/2ad17205782ada7c50cb2469c7e98b942b99fc5d) is retained in the commit history. The graph extension has been merged into main; ongoing major-project development continues on [feature/major-project-2](https://github.com/jaypandya0117-dotcom/AI-Video-Assistant/tree/feature/major-project-2).

## Architecture

```mermaid
flowchart TD
    A["YouTube URL or local media path"] --> B["Audio extraction: yt-dlp / FFmpeg"]
    B --> C["ASR: Whisper or Sarvam"]
    C --> D["Timestamped transcript"]
    D --> E["Title, summary, action items, decisions and questions"]
    D --> F["Timestamp-aware chunks"]
    F --> G["MiniLM embeddings / ChromaDB"]
    D --> H["LLM entity extraction + word alignment"]
    F --> I["Typed occurrence graph (NetworkX)"]
    H --> I
    Q["User question"] --> R["LLM-free query router"]
    I --> R
    R --> S["Semantic retrieval"]
    R --> T["Temporal retrieval"]
    R --> U["Attribute retrieval"]
    G --> S
    I --> T
    I --> U
    T -. "Graph miss" .-> S
    U -. "Graph miss" .-> S
    S --> V["Retrieved transcript context"]
    T --> V
    U --> V
    V --> W["LLM-generated answer"]
```

### Implemented retrieval methods

- **Semantic:** top-k dense retrieval over timestamped transcript chunks using Hugging Face MiniLM embeddings and ChromaDB. Video-specific collections are reset on rebuild.
- **Temporal:** resolve a mention by ordinal, co-occurring entities or embedding similarity, then retrieve passages around, before or after its timestamp.
- **Attribute:** identify matching entities through category/property intersections and retrieve supporting chunks.
- **Routing:** graph-term masking, embedding-based logistic regression and structured slot extraction select the retrieval branch. Routing does not call an LLM; entity extraction and answer generation do.
- **Fallback:** if word timestamps are unavailable, graph construction fails or a graph query cannot be resolved, semantic retrieval is used instead.

### Occurrence graph

The typed NetworkX multigraph separates canonical entities from individual mentions. The LLM extracts names, verbatim mentions, concepts and properties; alignment obtains timestamps from Whisper words. Extraction is cached independently of retrieval chunk size.

```mermaid
flowchart LR
    O["Occurrence (word-level start/end)"] -->|INSTANCE_OF| E["CanonicalEntity"]
    O -->|MENTIONED_IN| C["Chunk"]
    O -->|FOLLOWED_BY| N["Next occurrence"]
    O -->|CO_OCCURS_WITH| X["Co-occurring entity"]
    E -->|IS_A| K["Concept"]
    E -->|HAS_PROPERTY| P["Attribute"]
```

## Experimental results

### Minor project — chunking sweep

One fixed transcript and 25 evaluation questions were used across 18 configuration runs (including repeated configurations across sweeps). Hit@4 indicates whether any expected concept appears in the top four chunks; MRR uses the rank of the first chunk containing an expected concept. These measure retrieval proxies, not answer correctness.

| Selected configuration (characters) | Hit@4 | MRR |
| --- | ---: | ---: |
| 200 / 50 (size sweep) | 0.44 | 0.3400 |
| 750 / 50 (size sweep) | 0.64 | 0.5133 |
| 750 / 75 (combined sweep) | 0.64 | 0.5333 |
| 1000 / 200 (combined sweep) | 0.64 | 0.5533 |

The maximum recorded Hit@4 is 0.64 and MRR is 0.5533; the results are specific to this transcript and question set.

[Experiment script](experiments/chunking_experiment.py) · [Evaluation questions](experiments/evaluation_questions.json) · [Recorded CSV](experiments/results/all_results.csv)

### Major project — query-routing comparison

Recorded results on a 45-question, single-lecture development set (15 questions per route):

| Router | Route accuracy | Mean routing latency |
| --- | ---: | ---: |
| Cue-word rules | 86.67% | 1.65 ms |
| Nearest example (unmasked) | 66.67% | 11.82 ms |
| Nearest example (masked) | 93.33% | 13.18 ms |
| Logistic regression (unmasked) | 91.11% | 12.04 ms |
| Logistic regression (masked) | 95.56% (43/45) | 16.80 ms |

The integrated system uses masked logistic regression. These are preliminary routing scores, not question-answering accuracy or total inference latency.

[Evaluation script](scripts/eval_router.py) · [Recorded results](experiments/results/router_comparison.json)

### Major project — worked retrieval comparison

Seven questions with reference evidence spans on a single neural-network lecture were evaluated. A hit means at least one retrieved chunk overlaps the reference time span.

| Retrieval method | Evidence-span hits |
| --- | ---: |
| Plain semantic RAG | 5/7 |
| Temporal-aware RAG approximation | 5/7 |
| Temporal-aware approximation with reference-derived (oracle) window | 5/7 |
| Semantic–temporal graph RAG | 7/7 |

The baseline is a text-only approximation of the referenced paper with locally chosen retrieval settings and no visual features. The oracle uses the reference evidence span, not an independently predicted window. This small worked example illustrates potential benefits; it does not establish general superiority or factual answer accuracy.

[Comparison script](experiments/worked_example/run.py) · [Baseline implementation](experiments/baseline_tarag.py) · [Recorded retrieval results](experiments/results/worked_example_retrieval.json)

## Running locally

### Prerequisites

- Python compatible with the pinned dependencies (graph code uses Python 3.11+ APIs).
- FFmpeg installed and available on PATH; internet access for model downloads, YouTube ingestion and configured APIs.
- Credentials for your configured LLM provider; Sarvam API key for Hinglish transcription. Whisper can use CPU or an available CUDA device.

```bash
git clone https://github.com/jaypandya0117-dotcom/AI-Video-Assistant.git
cd AI-Video-Assistant
python -m venv .venv
# Activate the environment for your OS first
python -m pip install -r requirements.txt
```

Copy [`.env.example`](.env.example) to `.env`. Configure `LLM_PROVIDER`, `LLM_MODEL` and the matching API key (e.g. `GOOGLE_API_KEY` for the current default Google provider). Set `SARVAM_API_KEY` for Hinglish transcription. Update the machine-specific FFmpeg paths in `utils/audio_processor.py`, `main.py` and `app.py` for your own installation, or remove the hardcoded overrides and use PATH. Never commit API keys.

**Streamlit application**

```bash
streamlit run app.py
```

**Command line**

```bash
python main.py
```

Enter a YouTube URL or local media path and choose English or Hinglish. The Whisper path provides word timestamps; the Sarvam path provides coarser segments and falls back to semantic-only retrieval.

### Tests and experiments

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python experiments/chunking_experiment.py
python scripts/build_graph.py "path/to/lecture.mp4" --chunk-size 500 --chunk-overlap 50
```

The router evaluation requires a matching saved graph; see `python scripts/eval_router.py --help`. The worked comparison requires its lecture and configured API credentials; `python experiments/worked_example/run.py --no-answers` scores retrieval only (graph extraction may still call the LLM on a cold cache).

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` / `main.py` | Streamlit UI and CLI |
| `utils/audio_processor.py` | Audio ingestion and conversion |
| `core/transcriber.py` / `core/transcript.py` | ASR, typed transcripts and caching |
| `core/chunking.py` / `core/vector_store.py` | Timestamp-aware chunks and vector indexing |
| `core/graph/` | Entity extraction, alignment, canonicalization, graph building and queries |
| `core/routing/` | Classifiers, entity masking and slot extraction |
| `core/graph_retriever.py` / `core/rag_engine.py` | Retrieval branches, fallback and answer generation |
| `core/llm.py` | Configurable LangChain chat-model factory |
| `experiments/`, `scripts/`, `tests/` | Evaluation artifacts, inspection commands and tests |

## Current scope and limitations

- Academic research prototype; broader evaluation across lectures and independent questions remains ongoing.
- Retrieval uses spoken transcripts, not visual frames or diagrams in the video.
- Graph quality depends on transcription, extraction and entity alignment; routing and retrieval can make errors.
- API quotas, model availability and local FFmpeg setup affect execution. Installation and full end-to-end runs should be validated in the local environment.

## Reference

Research baseline: [Intra-Video Temporal-Aware RAG (Shafiq et al., CMC, 2026)](https://www.techscience.com/cmc/v88n2/67662/html). This repository implements a documented text-only approximation for preliminary comparison.
