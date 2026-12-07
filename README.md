# DocAgent

DocAgent is a Streamlit app that reads a PDF (scanned or not), an Excel or CSV
file, an audio file or a YouTube video, then classifies it, summarises it, fills
a table of key fields for financial, legal, healthcare and research documents,
and answers questions about it with citations to the page or sheet. It is for
anyone who needs the gist of a long document and a way to check it against the
source. Every input runs through the same pipeline of small skills, with
Groq-hosted models for the language and speech steps. The accuracy figures below
come from eval sets committed in this repository, and the known failure modes
are documented beside them.

**Live demo:** [llm-docagent.streamlit.app](https://llm-docagent.streamlit.app). It
runs on Streamlit Community Cloud and may take a minute to wake.

[![Tests](https://github.com/aakrisht-26/docagent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/aakrisht-26/docagent/actions/workflows/tests.yml)
![Powered By Groq](https://img.shields.io/badge/Powered%20By-Groq%20Cloud-f59e0b)
![Python 3.11 or 3.12](https://img.shields.io/badge/Python-3.11%20or%203.12-06B6D4)
![License](https://img.shields.io/badge/License-MIT-green)

![DocAgent analysing a document](docs/screenshots/after-dark-04-results-summary.png)

A run reports itself stage by stage, then collapses to a single line when it is
done. The interface works in light mode as well as dark:

| A run in progress | Light mode |
|---|---|
| ![Stage checklist during a run](docs/screenshots/after-dark-03-status-midrun.png) | ![The same results page in light mode](docs/screenshots/after-light-04-results-summary.png) |

More, including before-and-after comparisons of every surface in both themes:
**[docs/ui-before-after.md](docs/ui-before-after.md)**.

---

## Key Features

- **Multi-Format Input**: Processes PDF, Excel (.xlsx and legacy .xls), CSV, audio files (MP3, WAV, M4A, FLAC, OGG, WebM), and YouTube video URLs in one pipeline.
- **Audio & YouTube Transcription**: Downloads audio from any YouTube link via yt-dlp, transcribes it using Groq's Whisper-large-v3 API, then runs the full analysis pipeline on the transcript.
- **Domain-Aware Summarisation**: Automatically detects the document domain (Technical, Financial, Legal, Educational) and adopts a specialist analyst persona for summaries with inline page citations.
- **Audience-Tuned Output**: Produces summaries at four tones (Expert, Professional, General, Student) and four lengths (Concise → Exhaustive), all configurable from the UI.
- **Hybrid Document Classification**: Combines 19 weighted regex signals with an LLM call to classify documents as questionnaire/form or normal document, with confidence score and domain label.
- **Structured Extraction**: Fills a domain schema (Financial, Legal, Healthcare, Research) shown as a "Key fields" table, then drops any figure the document does not contain and withholds patient identifiers. Measured limits are [below](#structured-extraction-can-invent-a-figure-and-that-is-a-real-limitation).
- **Multi-Key API Resilience**: Round-robin rotation across multiple Groq API keys with automatic rate-limit (HTTP 429) recovery and retry logic.
- **Adaptive OCR**: OpenCV preprocessing (Gaussian blur, adaptive thresholding, deskewing) before Tesseract, for scanned or photographed PDFs with poor lighting.
- **Table Extraction**: PaddleOCR PP-Structure V3 for domain-targeted (Technical, Financial, Research, Scientific) document table extraction as structured HTML, preventing garbled text from complex layouts. It needs a CUDA GPU and is skipped without one, which includes the hosted deployment.
- **Multi-Turn Document Chat**: Semantic Q&A over overlapping ~100-word passages, retrieved by embedding similarity (`all-MiniLM-L6-v2`, local, no API) with numpy cosine scoring and no vector database. Citations still resolve to the original page or sheet. Falls back to keyword overlap when the model is unavailable. Measured **33/33 retrieved, 32/33 with the required sources leading the ranking** on the eval set ([details](docs/retrieval-sub-chunking.md)).
- **Natural Language Document Editing**: Describe edits in plain English; the LLM rewrites the document or applies structured JSON operations to Excel sheets.
- **Cross-Document Chat**: Ask one question of everything in history, with citations that name the document as well as the page. Retrieval keys on `(document, page)`, so two files with a page 3 stay distinct. Capped at 25 documents, and the cap is about answer quality rather than resources. Cross-corpus retrieval is measurably harder than single-document (mean rank 2.15 vs 1.18), and the limits, including a case that answers from the wrong document with a correct citation, are in [docs/multi-document-chat.md](docs/multi-document-chat.md).
- **Retrieval limits are measured, not assumed**: the one case that still ranks its answer 4th was traced to *competition* (a page about the subject outranking the page stating the fact), not to mixed-topic dilution. A purpose-built fixture refuted the dilution reading: heterogeneity correlates with rank at −0.084 and both its losses were on the least-mixed page. Re-chunking cannot address it; details and a re-runnable probe in [docs/dilution-probe.md](docs/dilution-probe.md).
- **Says when it cannot answer**: Asked something the loaded documents do not cover, chat declines rather than improvising: 39/39 across three runs on a set of questions with no answer in the corpus. The prompt also forbids computing a figure from unrelated numbers or substituting a similar fact from a different document, which cut fabrication on the hardest case from 5/5 to roughly 1 in 12. What is still not guaranteed is documented in [docs/multi-document-chat.md](docs/multi-document-chat.md).
- **Form Filling**: Paste answers to extracted questions; DocAgent compiles the completed form as a downloadable PDF.
- **Web UI**: Streamlit-based UI with real-time pipeline progress, tabbed results, light/dark mode, and one-click PDF/Markdown/JSON/CSV export.

---

## Measured results and limits

### Document chat retrieval

The Chat tab answers questions over one document. Which chunks reach the model is
decided here.

| | |
|---|---|
| **Model** | `all-MiniLM-L6-v2` via `sentence-transformers`, 384 dimensions |
| **Runs** | Locally, on CPU. Groq has no embeddings endpoint, so there is nothing to call |
| **Scoring** | numpy cosine over an L2-normalised matrix, with **no vector database** |
| **Where vectors live** | `history.db`, column `content_embeddings_b64` (base64 float32), alongside `embedding_model` |
| **Fallback** | Keyword overlap, used whenever the model cannot be imported or loaded |
| **Loading** | Lazy: on first use, never at import |

**Persistence.** Vectors are computed once, when a document is saved to history,
and stored with the model name that produced them. A document reloaded from
history is queryable without re-embedding. Vectors written by a *different*
model are ignored rather than compared, since they are not comparable.

**Fallback.** If `sentence-transformers` is missing or the weights cannot be
downloaded, chat keeps working on keyword overlap. Every query logs which path
served it:

```
Chunk retrieval via embedding: selected [17, 18, 15] from 20 chunk(s) (top score 0.510)
Chunk retrieval via keyword_overlap: selected [9, 13, 18] from 20 chunk(s) (top score 3.000)
```

#### Measured retrieval accuracy

**Current numbers, 33 meaningful cases.** Retrieval ranks over overlapping
~100-word passages rather than whole pages; see
[`docs/retrieval-sub-chunking.md`](docs/retrieval-sub-chunking.md) for the
parameter sweep, the per-case flips and the costs.

| Method | chunking | retrieved | worst-rank #1 *(ceiling 28/33)* | mean worst rank |
|---|---|---|---|---|
| **Embeddings (current)** | **passages** | **33/33** | **28/33** | **1.18** |
| Embeddings | whole pages | 33/33 | 25/33 | 1.27 |
| Keyword fallback | passages | 27/33 | 17/33 | 3.09 |
| Keyword fallback | whole pages | 29/33 | 16/33 | 3.06 |

Every figure in this table is produced without an API call, so it measures the
embedding model and the chunking, not the Groq model, and does not move when
that changes. The LLM-dependent figures (answer and citation correctness) are
**33/33 answers, 27/27 correct prose citations with 0 wrong**, measured on
`openai/gpt-oss-120b`.

Sub-chunking improves **ranking, not recall**: page-level chunking already put
the answer in the context on every case. Three cases moved from rank 2 to rank 1
and none regressed. It also fixes a silent truncation bug: the embedding model
cuts input at 256 tokens, and 5 of the 8 pages in the dense fixture exceeded
that, so whole-page embedding was ranking them from a lossy copy.

#### The earlier embeddings-versus-keyword experiment

The table below is the earlier **embeddings-versus-keyword** experiment, on the
18-case set as it stood at the time. It is kept because it answers a different
question (whether embeddings were worth adopting at all) and because the
tokenizer finding in it still matters. Full method and per-case results in
[`tests/e2e/rag_eval/RESULTS.md`](tests/e2e/rag_eval/RESULTS.md).

| Method | ranked | PDF | Workbook |
|---|---|---|---|
| Keyword overlap, as originally shipped | 10/18 | 9/12 | 1/6 |
| Keyword overlap, tokenizer bug fixed | 13/18 | 9/12 | 4/6 |
| **Embeddings (current)** | **18/18** | **12/12** | **6/6** |

| Category | keyword (orig) | tokenizer-fixed | embeddings |
|---|---|---|---|
| `direct` | 4/4 | 4/4 | 4/4 |
| `vocab_overlap` | 4/6 | 6/6 | 6/6 |
| `cross_boundary` | 2/3 | 3/3 | 3/3 |
| `synonym` | 0/4 | 0/4 | **4/4** |
| `adversarial_sibling` | 0/1 | 0/1 | **1/1** |

**Not all of that gain belongs to embeddings.** Three of the eight improvements
over the original baseline were a tokenizer bug, not the retrieval method:
`_tokenize` matched `[a-z]{3,}` and so never saw `Q1` or `Q3`, which made every
quarterly sheet in a workbook score identically. Fixing that regex alone takes
keyword overlap from **10/18 to 13/18**, and it has been fixed independently
because the fallback path deserves to work.

The genuine embedding win is the **five cases no regex reaches**: the four
`synonym` questions, which share no content word with the chunk that answers
them, and the adversarial sibling case, which asks about "the second quarter"
without ever writing `Q2`.

Run either path yourself:

```bash
python tests/e2e/rag_eval/run_eval.py            # embeddings
python tests/e2e/rag_eval/run_eval.py --keyword  # the fallback, scored alone
```

### Summaries can state figures the document does not

Chat citations are 27/27 correct. **Summaries carry no equivalent guarantee.**
Measured on 85 recorded summaries, 42 (49%) state at least one false figure
about their document:

- a year it never gives: 21 of 45 summaries of undated documents, 0 of 40 dated
- wrong arithmetic: 27 of 85
- a number with no basis: 8 of 85

Totals the model computes are usually right (19 summaries with a right one, 8
with a wrong one), but they read as if the document stated them.

**Invented years are flagged.** A summary that gives a year appearing nowhere in
the document carries a warning naming it. Nothing else is checked, so the
absence of a warning does not mean a figure was verified. Method, every verdict,
and why the other options were not taken:
[tests/e2e/summary_eval/RESULTS.md](tests/e2e/summary_eval/RESULTS.md).

### Structured extraction can invent a figure, and that is a real limitation

Chat citations are 27/27 correct with 0 wrong. **Structured extraction carries
no equivalent guarantee, and the failure is worse in kind:** asked to fill a
Financial schema from a sales spreadsheet whose Revenue column has no totals
row, the model computed the column sum (**2,379,900, a figure that appears
nowhere in the document**) and returned it as an extracted fact.

The prompt already forbids this: it says to extract only what is explicitly
stated. Measured, that instruction is not reliably followed. Two documents
differing by **one line** produced 0/20 and 20/20 fabrication rates
(non-overlapping 95% intervals), and an A/B showed **both** perturbations in
that line independently cause it: removing a 60-character separator, or adding
two characters to a sheet name. Only the exact original refuses. So the refusal
is an accident of one input, not a safeguard, and no untested document can be
assumed safe.

**What is done about it.** A number presented as extracted is checked against
the source text and **dropped if it is not there**, with a warning naming the
figure. Prose can be paraphrased legitimately; a figure cannot. Across 45 fields
from 8 documents the check flagged 2 and both were genuine fabrications (the
column sum, and an invented year), with **zero false positives**, which is why
it drops rather than merely flags. Disable with `DOCAGENT_EXTRACTION_VERIFY=false`.

**Patient identifiers are withheld after extraction, not just requested.** The
Healthcare schema tells the model its `patient_id` field is withheld, and that
measured no leak in 100 draws on the two eval documents, but a sheet with the
column headed `Patient ID` instead of `MRN` put all three MRNs into another field
in 1 of 16 draws. So any identifier the document labels, in a line or as a
column, is removed from every extracted field however it is punctuated, and the
warning names the fields without repeating the identifier.

**What remains.** The figure check is numbers only: a fabricated *name*, date
range or claim carrying no digits would pass it. An identifier the document does
not label is not caught. Medications are told to leave out stopped drugs, and
nothing checks that they did. Treat extracted fields as a lead to verify, not as
a citation.
Full method in [tests/e2e/extraction_eval/RESULTS.md](tests/e2e/extraction_eval/RESULTS.md).

---

## Getting Started

Follow these five steps in order on a fresh clone. Step 3 is the one people skip,
and it is the one that breaks audio and YouTube.

### 1. Clone and install Python dependencies

Requires **Python 3.11 or 3.12**; 3.12 is recommended, since the hosted app and
the evals run on it. The pinned `numpy==1.26.4` publishes no wheel for 3.13 or
newer, and the tests import `tomllib`, which arrived in 3.11.
[DEPLOYMENT.md](DEPLOYMENT.md#why-312-and-not-something-newer) explains the pins.

```bash
git clone https://github.com/aakrisht-26/docagent.git
cd docagent
pip install -r requirements.txt
```

### 2. Add your Groq API key

Get one from the [Groq Cloud Console](https://console.groq.com/keys), then:

```bash
cp .env.example .env
```

On Windows use `copy .env.example .env` (cmd) or `Copy-Item .env.example .env`
(PowerShell). Open `.env` and replace the placeholder keys with real ones.

`.env.example` documents the common variables, and the
[environment variable reference](#environment-variable-reference) lists all of
them with their defaults. Only the API key is required; every other variable has
a working default.

> **Multiple keys must be quoted if split across lines.** DocAgent rotates
> round-robin across keys and fails over on rate limits (429) and invalid keys
> (401). If you write the value unquoted across several lines, python-dotenv
> stops at the first newline, silently loads only the first key, and logs
> `Python-dotenv could not parse statement starting at line N`.

**Without a key:** the app still runs. Classification falls back to heuristics,
summarisation to extractive mode, and question extraction to its regex patterns;
chat, structured extraction and audio transcription are unavailable.

### 3. Install the system binaries

These are **external programs, not pip packages**. `pip install ffmpeg-python`
does *not* give you ffmpeg.

| Binary | Needed for | Without it |
|---|---|---|
| **ffmpeg** + **ffprobe** | Audio and YouTube | YouTube downloads the stream, then fails in postprocessing with `ffprobe and ffmpeg not found`. Local audio files fail to convert. PDF, Excel and CSV are unaffected. |
| **tesseract** | OCR fallback for scanned PDFs | Scanned or photographed PDFs with no text layer produce an empty document. PDFs with a text layer are unaffected, since pdfplumber and PyMuPDF handle those first. |

```bash
# Windows (winget); ffmpeg ships ffprobe alongside it
winget install --id Gyan.FFmpeg -e
winget install --id UB-Mannheim.TesseractOCR -e

# macOS
brew install ffmpeg tesseract

# Ubuntu / Debian
sudo apt-get install ffmpeg tesseract-ocr
```

Verify all three are visible before continuing. On Windows you may need a new
terminal after installing, since PATH changes do not reach already-running
processes:

```bash
ffmpeg -version && ffprobe -version && tesseract --version
```

### 4. Verify the install end to end

This runs the real pipeline against committed fixtures and the live Groq API:
a text-layer PDF, a scanned image-only PDF (which forces the Tesseract OCR
tier), an Excel workbook, an audio file, a YouTube video, and a two-turn RAG
exchange:

```bash
python tests/e2e/e2e.py all
```

Exit code 0 with eight `PASS` rows means the install is good. Run a single
stage with `python tests/e2e/e2e.py pdf` (or `scanned`, `excel`, `audio`,
`youtube`, `rag`, `questionnaire`, `empty`).

| exit | meaning |
|---|---|
| `0` | every stage passed |
| `1` | a stage failed: something is wrong in the code or the install |
| `2` | bad arguments |
| `3` | **a stage was blocked externally and did not run.** Nothing failed, but the suite is incomplete |

The `scanned` stage is the one that proves Tesseract is wired up correctly: it
asserts the OCR engine actually ran, so it fails loudly rather than silently
falling back if `tesseract` is missing from PATH.

**Exit code 3 is almost always the YouTube stage being rate-limited** (see
[YouTube downloads and bot checks](#youtube-downloads-and-bot-checks)). It is
deliberately neither a pass nor a failure: the stage verified nothing, so
calling it green would be a lie, and calling it red would train you to ignore
red.

> **First run downloads the embedding model.** The first document you analyse
> pulls `all-MiniLM-L6-v2` (**87 MB**) into `~/.cache/huggingface` and takes
> **roughly 30–55 seconds** depending on network and disk; every run after that
> is ~0.03 s. The UI shows a spinner during it. See [Document chat retrieval](#document-chat-retrieval).

Retrieval quality can be scored on its own, with no API calls and no network:

```bash
python tests/e2e/rag_eval/run_eval.py
```

Unit tests, which need no API key or network:

```bash
pytest tests/ -v
```

### 5. Run the app

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser.

### Deploying it publicly

**[DEPLOYMENT.md](DEPLOYMENT.md)** covers Streamlit Community Cloud end to end:
the setup steps, what goes in secrets, what `packages.txt` is for, why
`requirements.txt` pins a CPU-only torch on Linux only, the measured memory
limits and what happens when they are hit, and how to redeploy after a push.

Hosted runs differ from local in three ways, all behind `is_hosted()`: history
is scoped per browser session rather than shared, uploads are capped at 10 MB,
and OCR is capped at 25 pages. Local development is unchanged.

The deployment is open to anyone, which has consequences worth reading once:
[docs/OPEN-DEPLOYMENT-RISKS.md](docs/OPEN-DEPLOYMENT-RISKS.md) sizes them
against this app's own measurements.

---

## Configuration

### Groq rate limits: read this before you debug a stalled run

Groq enforces **four** separate limits. Two are reported in response headers,
two are not, and **the one that stopped this pipeline on the previous default model (TPD) is invisible**.

| Limit | Meaning | Free-tier value | Visible in headers? |
|---|---|---|---|
| **RPM** | requests per minute | not recorded | no |
| **RPD** | requests per **day** | 1,000 | yes, `x-ratelimit-*-requests` |
| **TPM** | tokens per **minute** | 8,000 on `openai/gpt-oss-120b` | yes, `x-ratelimit-*-tokens` |
| **TPD** | tokens per **day** | **100,000** (measured on `llama-3.3-70b-versatile`; check the Groq console for the current model) | **no** |

**The header names are asymmetric. Do not assume they pair up:**

```
x-ratelimit-limit-requests  ->  requests per DAY      (RPD)
x-ratelimit-limit-tokens    ->  tokens   per MINUTE   (TPM)
```

They look symmetric and describe different windows. The `reset` fields follow
their own metric, so `reset-requests` may read `1h12m` while `reset-tokens`
reads `3.6s` on the same response.

**TPD was the binding constraint for this pipeline on the previous default
model**, `llama-3.3-70b-versatile`, where a single document run cost roughly
2,000–3,000 tokens across classification, summarisation and structured
extraction. Whisper transcription is billed per second of audio and does not
draw on TPD.

The trap: TPD appears in no header, so a key can report healthy headroom
(`requests/day 988/1000`, `tokens/min 11453/12000`, recorded on the previous
default model) and still be refused on the very next call. The limit is only
ever stated in the body of a 429 (this example is from the previous model too):

```
Rate limit reached for model `llama-3.3-70b-versatile` in organization
`org_...` service tier `on_demand` on tokens per day (TPD):
Limit 100000, Used 99682, Requested 2267. Please try again in 28m3.936s.
```

**Limits are enforced per API key, not pooled across an organisation.** This was
verified by observing two keys refused in the same run at different consumption
levels (99,654/100,000 and 98,412/100,000). Configuring several keys in `GROQ_API_KEYS`
therefore multiplies your daily budget, and `LLMClient` rotates automatically.

How the client responds:

- A **short** 429 (per-minute limits, seconds) → back off and retry.
- A **long** 429 (per-day limits, minutes or hours) → **park that key** until its
  window elapses and switch to the next key immediately. Parking expires by
  itself; it is not the permanent retirement applied to a 401.
- TPD figures scraped from a refusal are cached per key and reported as
  **derived from the last refusal, not live**. A key that has never been refused
  reports `unknown` rather than a guess; no request is ever sent purely to
  discover a limit.

To see per-key headroom:

```bash
DOCAGENT_LOG_LEVEL=DEBUG python tests/e2e/e2e.py pdf
```

To inspect limits directly, `tests/e2e/ratelimit_probe.py` reads the header
counters and `tests/e2e/ratelimit_scope_check.py` reports which keys are
currently accepting requests.

### Environment variable reference

This table lists every setting the app reads from the environment. A variable
takes precedence over the same setting in `configs/default.yaml`, except API
keys, which are combined from both. `.env.example` annotates the common ones.

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEYS` / `GROQ_API_KEY` | Groq API key(s), comma-separated | none |
| `DOCAGENT_MAX_FILE_MB` | Max upload size in MB | 50 |
| `DOCAGENT_LOG_LEVEL` | Logging verbosity | INFO |
| `DOCAGENT_LOG_FILE` | Log file path | logs/docagent.log |
| `DOCAGENT_DEBUG` | Re-raise pipeline errors instead of catching them | false |
| `DOCAGENT_GROQ_ENABLED` | Set false to disable all LLM calls | true |
| `DOCAGENT_GROQ_URL` | OpenAI-compatible endpoint | `https://api.groq.com/openai/v1` |
| `DOCAGENT_GROQ_MODEL` | LLM model name | openai/gpt-oss-120b |
| `DOCAGENT_GROQ_TIMEOUT` | Per-request timeout in seconds | 180 |
| `DOCAGENT_HOSTED` | Set true or false to force the hosted limits (history per browser session, 10 MB uploads, 25 OCR pages) on or off | detected: on when the app runs from Community Cloud's `/mount/src` checkout |
| `DOCAGENT_EXTRACTION_VERIFY` | Set false to keep extracted figures that the document does not contain | true |
| `DOCAGENT_EXTRACT_GENERAL` | Set true to run structured extraction on documents whose domain resolves to the General schema | false |
| `DOCAGENT_PASSAGE_WORDS` | Words per retrieval passage | 100 |
| `DOCAGENT_PASSAGE_OVERLAP` | Words shared by neighbouring passages | 20 |

---

## Supported Inputs

| Type | Extensions / Format |
|---|---|
| PDF | `.pdf` |
| Excel | `.xlsx`, `.xls` (the file's contents, not its name, decide how it is read) |
| CSV | `.csv` |
| Audio | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.webm` |
| YouTube | Any `youtube.com/watch?v=` or `youtu.be/` URL |

Maximum file size: **50 MB** (configurable via `DOCAGENT_MAX_FILE_MB`).

### YouTube downloads and bot checks

**Known external limitation. Expected behaviour, not a defect.**

YouTube sometimes answers a download with an interstitial instead of the video:

```
Sign in to confirm you're not a bot. This helps protect our community.
```

When that happens the analysis stops and the app reports it. There is nothing
to fix in DocAgent, and nothing about the video or the URL is wrong: the same
link usually works minutes later, and works immediately from a different
network. It was observed on a home connection moments after the same video
downloaded successfully.

**What triggers it is the address you are calling from, not the request.**
YouTube rate-limits and challenges by IP reputation. Addresses shared by many
users are challenged far more often than residential ones:

- cloud hosts, **including Streamlit Community Cloud** (see `DEPLOYMENT.md`)
- CI runners
- VPNs and Tor exits
- office, campus and carrier-grade NAT

**What to do**

| | |
|---|---|
| Running locally | Wait and retry, or use a different network. Upgrading yt-dlp (`pip install -U yt-dlp`) fixes the *other* class of download failure and is worth doing first if the error is not a bot check |
| Running hosted | Expect this regularly. The file-upload paths (PDF, Excel, CSV, audio) are unaffected |
| Running the e2e suite | The `youtube` stage reports `BLOCKED` and the run exits **3**, distinct from both pass and fail |

The message names which of these it is (a bot check, an unavailable video, a
missing ffmpeg, or an unrecognised error) rather than reporting every download
problem as the same sentence.

---

## Pipeline Overview

Every input, regardless of type, flows through the same pipeline. Steps 3.5, 4, 5 and 5.5 are gated by `PipelinePlanner`:

```
Input (file / YouTube URL)
    │
    ▼
1. Parse ──────── PDFReaderSkill  (pdfplumber → PyMuPDF → Tesseract)
                  ExcelReaderSkill (openpyxl + pandas)
                  AudioReaderSkill (yt-dlp download → Groq Whisper)
    │
    ▼
2. Clean ─────── TextCleanerSkill  (ftfy + regex normalisation)
    │
    ▼
3. Classify ──── DocumentClassifierSkill  (heuristic + LLM hybrid)
    │
    ▼
3.5 Structure ── StructureRecognitionSkill  (PP-Structure; Technical/Financial/Research/Scientific, CUDA GPU only)
    │
    ▼
4. Summarise ──── SummarizationSkill  (map-reduce LLM; extractive fallback)
    │
    ▼
5. Questions ──── QuestionExtractionSkill  (regex + LLM; Jaccard dedup; questionnaires only)
    │
    ▼
5.5 Key fields ── StructuredExtractionSkill  (domain schema; figures verified, identifiers withheld)
    │
    ▼
6. Assemble ───── PipelineResult  (summary, questions, key fields, tables, citations, timings, metadata)
```

---

## Architecture

DocAgent is built on a strict **Agent-Skill separation**:

- **Skills** (`skills/`): Stateless, atomic units. Each inherits `BaseSkill` and implements `execute(SkillInput) → SkillOutput`. Skills never call other skills.
- **Agents** (`agents/`): Orchestrators that sequence skills. `DocumentAgent` runs the pipeline above and routes by file type; `PipelinePlanner` decides which gated steps run.
- **SkillRegistry** (`core/skill_registry.py`): Singleton that auto-discovers all `BaseSkill` subclasses at import time. Adding a new skill requires zero changes to any other file.
- **Typed Data Models** (`core/models.py`): `SkillInput`, `SkillOutput`, `ParsedDocument`, `ClassificationResult` define strict contracts between every component.

### Directory Structure

```
docagent/
├── agents/
│   ├── base_agent.py          # Abstract BaseAgent interface
│   ├── document_agent.py      # Main orchestrator + run_youtube()
│   └── planner.py             # Decides which gated steps run
├── core/
│   ├── models.py              # DocumentChunk, ParsedDocument, SkillInput/Output
│   ├── pipeline_result.py     # Final typed output (to_markdown, to_dict)
│   └── skill_registry.py      # Singleton auto-discovery registry
├── skills/
│   ├── base_skill.py          # Abstract BaseSkill (validate + safe_execute)
│   ├── pdf_reader_skill.py    # 3-tier PDF engine (pdfplumber→fitz→OCR)
│   ├── excel_reader_skill.py  # Excel/CSV parser (openpyxl, xlrd, pandas)
│   ├── audio_reader_skill.py  # Audio/YouTube transcription (yt-dlp + Whisper)
│   ├── text_cleaner_skill.py  # Text normalisation (ftfy + regex)
│   ├── document_classifier_skill.py  # Heuristic + LLM classification
│   ├── structure_recognition_skill.py # PP-Structure table extraction
│   ├── summarization_skill.py # Map-reduce LLM summarisation
│   ├── question_extraction_skill.py  # Regex + LLM question extraction
│   ├── structured_extraction_skill.py # Domain key fields + post-extraction checks
│   ├── document_chat_skill.py # Multi-turn Q&A (embedding retrieval)
│   ├── document_editor_skill.py # NL document editing
│   └── form_filling_skill.py  # Form compilation
├── utils/
│   ├── config.py              # Typed config (YAML + env vars), is_hosted()
│   ├── llm_client.py          # Groq Cloud client: key rotation, usage totals
│   ├── llm_cache.py           # In-process LRU for LLM replies
│   ├── embeddings.py          # Local sentence-transformers model
│   ├── chunking.py            # Retrieval passages
│   ├── document_store.py      # SQLite history: results, text, vectors
│   ├── youtube_errors.py      # Sorts download failures by cause
│   ├── file_handler.py        # File validation + temp management
│   └── logger.py              # Centralised Rich logging
├── ui/
│   ├── app.py                 # Streamlit entry point
│   ├── streamlit_compat.py    # The one place Streamlit internals are imported
│   ├── styles/
│   │   └── custom.css         # Design tokens and element rules
│   └── components/
│       ├── results_view.py    # Tabbed results + PDF/MD/JSON/CSV export
│       └── pdf_fonts.py       # Fonts for the PDF export
├── configs/
│   └── default.yaml           # Default configuration
├── assets/fonts/              # DejaVu fonts for the PDF export, with their license
├── docs/                      # Measurement write-ups and UI screenshots
└── tests/
    ├── test_*.py              # Unit tests, one file per concern
    └── e2e/                   # e2e.py harness, samples/, rag_eval/, extraction_eval/
```

---

## Development

```bash
# Run all tests
pytest tests/ -v

# Run a specific test class
pytest tests/test_skills.py::TestDocumentClassifierSkill -v

# Editable install of the library packages (agents, core, skills, utils).
# On Linux, also pass --extra-index-url https://download.pytorch.org/whl/cpu:
# requirements.txt pins torch==2.7.1+cpu on Linux, a build published on that
# index and not on PyPI.
pip install -e .
```

There is no `docagent` console command. The app is started with
`streamlit run ui/app.py` (see [Run the app](#5-run-the-app)).

### Adding a New Skill

1. Create `skills/my_skill.py` inheriting `BaseSkill`
2. Set `name`, `description`, `required_inputs`
3. Implement `execute(inputs: SkillInput) → SkillOutput`
4. That's it: `SkillRegistry` discovers it automatically at startup

```python
from skills.base_skill import BaseSkill
from core.models import SkillInput, SkillOutput

class MySkill(BaseSkill):
    name = "my_skill"
    description = "Does something useful."
    required_inputs = ["text"]

    def execute(self, inputs: SkillInput) -> SkillOutput:
        result = process(inputs.data["text"])
        return SkillOutput(success=True, data=result)
```

---

## Technical Stack

| Component | Technology |
|---|---|
| LLM / Chat | Groq Cloud (openai/gpt-oss-120b) |
| Transcription | Groq Whisper (whisper-large-v3) |
| Chat retrieval | sentence-transformers (all-MiniLM-L6-v2, run locally), cosine similarity in numpy, no vector database |
| History | SQLite (`~/.docagent/history.db` locally, one file per browser session when hosted) |
| YouTube Download | yt-dlp |
| Audio Conversion | ffmpeg (system binary, or the one bundled in imageio-ffmpeg), run by yt-dlp |
| PDF Parsing | pdfplumber, PyMuPDF |
| Table Extraction | PaddleOCR PP-Structure V3 |
| OCR | Tesseract + OpenCV + numpy |
| Excel / CSV | openpyxl, xlrd, pandas |
| Text Repair | ftfy |
| UI | Streamlit |
| PDF Export | ReportLab |
| Config | PyYAML + dataclasses |
| Logging | Rich |

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
