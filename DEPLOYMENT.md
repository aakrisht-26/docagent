# Deploying DocAgent to Streamlit Community Cloud

How this app gets to a public URL, what it needs there, and why several things
are set the way they are. Written to be followed cold — if you are reading this
having forgotten the whole project, start at [Deploy it](#deploy-it) and come
back for the reasoning.

**Nothing here changes local development.** Every hosted behaviour is behind
`is_hosted()` in `utils/config.py`, and the one dependency difference is scoped
by a platform marker. Running `streamlit run ui/app.py` on your machine behaves
exactly as it always has.

---

## Deploy it

### 1. Push the branch and merge it

Community Cloud deploys from a GitHub branch. It needs the repo to be readable
by your account — it already is.

### 2. Create the app

1. Go to <https://share.streamlit.io> and sign in with the GitHub account that
   owns `aakrisht-26/docagent`.
2. **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository**: `aakrisht-26/docagent`
   - **Branch**: `main`
   - **Main file path**: `ui/app.py`  ← not `app.py`, and not the repo root
4. Before clicking Deploy, open **Advanced settings** and do step 3.

### 3. Set the secrets

In **Advanced settings → Secrets**, paste TOML. This is the same content a
local `.streamlit/secrets.toml` would hold, and it is *not* a file in the repo
(`.gitignore` excludes it deliberately).

```toml
# Tells the app it is hosted. Drives per-visitor history, the upload cap and
# the OCR page cap. See "What hosted mode changes" below.
DOCAGENT_HOSTED = "true"

# One key, or several comma-separated for round-robin failover.
GROQ_API_KEY = "gsk_your_key_here"
# GROQ_API_KEYS = "gsk_one,gsk_two"
```

> **Use a key that is not in your local `.env`.** The deployment is open, so a
> stranger can burn its daily quota. A separate key means that stops the demo,
> not your own work. See [docs/OPEN-DEPLOYMENT-RISKS.md](docs/OPEN-DEPLOYMENT-RISKS.md).

### 4. Deploy, then watch the first build

The first build takes several minutes — it installs `packages.txt` with apt,
then the whole of `requirements.txt`, which includes torch. Open **Manage app**
in the lower right to watch the log. It is normal for it to sit quietly on the
torch download for a while.

### 5. Check it came up correctly

In the app: upload `tests/e2e/samples/sample_report.pdf`. You should get a
multi-paragraph summary with page citations, and the method badge above the
summary should read **AI summary**; hovering it shows `llm_single_groq`.

**Check the method, not the confidence.** An earlier version of this step said
to expect "a confidence around 96%". That fixture actually classifies as
`normal_document` at confidence 0.00, and does so with the LLM disabled too, so
the number was never evidence the deploy worked. The summary method is: it is
`extractive` whenever the LLM did not run, which is exactly the failure this
step needs to catch.

In the log (**Manage app**), confirm three lines:

```
Runtime: hosted (Community Cloud)          <- DOCAGENT_HOSTED was read
Loaded N value(s) from Streamlit secrets.  <- secrets reached the app
USAGE | session=... | event=analyze:file   <- usage logging is live
```

If the summary looks thin and generic, the Groq key did not arrive — see
[Troubleshooting](#troubleshooting).

---

## The two files that make it work

### `requirements.txt`

Standard, with one deployment-specific block:

```
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.7.1+cpu ; sys_platform == "linux"
```

**Why.** The default PyPI `torch` wheel for Linux is a **CUDA** build: 527 MB
itself, plus `nvidia-cudnn`, `nvidia-nccl`, `nvidia-cusparselt`,
`nvidia-nvshmem` and `triton` as hard dependencies — about **1.5 GB downloaded,
3 GB unpacked**, none of it usable on a CPU-only container. Those dependencies
carry a `platform_system == "Linux"` marker, which is exactly why a Windows or
macOS install never sees them and why this is invisible until you deploy.

**Why the marker.** `sys_platform == "linux"` means the line is skipped on your
machine, where torch keeps arriving as a plain transitive dependency of
`sentence-transformers`. Verified by diffing `pip install --dry-run` output
before and after: byte-identical locally.

**Why `+cpu` and not just a version.** `+cpu` is a local version that exists
only on the PyTorch index, so pip is forced to take it from there. An
`--extra-index-url` on its own would leave the choice between the two indexes
ambiguous.

**Why 2.7.1 specifically.** It matches the version used locally. The retrieval
eval scores 33/33 retrieved and 32/33 leading the ranking, and four of its margins sit
between 0.028 and 0.047 — narrow enough that numerical drift across releases
could flip a case silently. Newer wheels exist; parity is worth more than
novelty here. If you ever change this line, re-run the eval (below) — it is
free.

### `paddlepaddle` and `paddleocr` are excluded from the deployment

Both lines carry `; sys_platform != "linux"`, so **neither is installed on
Community Cloud.** That is deliberate, and it costs the deployment nothing.

`StructureRecognitionSkill` gates on a CUDA GPU *before* importing anything
paddle-shaped: `_cuda_driver_present()` returns False on a GPU-less host, so
`_detect_gpu()` short-circuits without `import paddle`, and `execute()` returns
the document untouched long before `_get_engine()` — the only `paddleocr`
import site — is reached. Community Cloud has no GPU, so PP-Structure was never
going to run there. Basic table extraction from the parser is unaffected; it
does not use paddle.

What it saves is not trivial, and it was measured rather than estimated by
resolving the hosted set both ways against cp312:

| | packages | wheels |
|---|---|---|
| with paddle | 130 | ~788 MB |
| without | 100 | ~503 MB |
| **saved** | **30** | **~285 MB** |

That is into a **~1 GB container** where out-of-memory kills are already a
documented failure mode (see below).

**It also removes a second OpenCV from the deployment, which matters more than
the megabytes.** `paddleocr` pulls `paddlex[ocr-core]`, which depends on
**`opencv-contrib-python==4.10.0.84`** — installed alongside this project's
pinned `opencv-python-headless==4.8.1.78`. Two OpenCV distributions at two
versions, in the environment that runs the OCR path.

`DEPENDENCIES.md` section 1 documents exactly this hazard and records it as
resolved locally on 2026-07-29: *"Reinstalling any of the three silently changes
the OpenCV that the OCR path executes against, with no import error to signal
it"*, and `minAreaRect`'s angle convention changed across the 4.x line while the
deskew step branches on that angle. **The fix was applied locally and the hosted
build was quietly reintroducing the problem** — on a deployment that installs
`tesseract-ocr` and runs scanned PDFs. Excluding paddle leaves one OpenCV, the
pinned one.

**The marker is a proxy, and an imperfect one.** pip has no marker for "has a
GPU", so `sys_platform != "linux"` stands in for it. The cost is that a *Linux*
developer with a GPU stops getting paddle automatically and must install it by
hand. That path is not supported today regardless — `GPU_SETUP.md` is written
for Windows and the installer is a `.bat` file.

**They are excluded, not deleted, and that is load-bearing.**
`install_gpu_paddle.py` refuses to run when the CPU wheel is missing (*"paddlepaddle
is not installed in THIS Python environment"*), so dropping the lines outright
would break the documented GPU upgrade path on the machine that actually uses
it. Local installs on Windows and macOS are unchanged.

### `packages.txt`

The whole file, and it must stay this literal:

```
ffmpeg
tesseract-ocr
```

> **⚠️ Bare package names only. No comments, ever.**
>
> **Community Cloud pipes every line of this file to `apt-get install`. It does
> not strip comments, and it does not skip blank-looking lines that start with
> `#`.** A `#` line is read as a package name, and the build dies:
>
> ```
> E: Unable to locate package #
> ```
>
> This is not hypothetical — an earlier version of this file carried the
> explanatory comments that now make up the rest of this section, and it broke
> the deploy. The content lives here precisely because it **cannot** live in the
> file it describes.
>
> Only the leading-`#` case is confirmed, because that is what broke the build.
> An inline trailing comment (`ffmpeg  # for yt-dlp`) has not been tested and
> there is no reason to find out: keep the file to bare package names, one per
> line, and the question never arises.
>
> `requirements.txt` is the opposite — pip *does* honour `#`, which is why that
> file is heavily annotated and this one cannot be. Do not reason from one to
> the other.

Community Cloud runs `apt-get install` on each line before installing Python
packages, at build time. Both entries are **system binaries that no pip package
can supply**. The file does nothing locally.

**`ffmpeg`** — yt-dlp needs it to convert the downloaded stream to MP3 before
transcription, and it brings `ffprobe` along, which yt-dlp also requires.
Without it the YouTube path still works but takes the slower route:
`AudioReaderSkill._find_ffmpeg()` falls through to the `imageio-ffmpeg` wheel
bundled via `requirements.txt`. With it, the faster PATH branch is used.
Uploads are unaffected either way.

**`tesseract-ocr`** — the OCR engine behind `pytesseract`, used by the PDF
reader's third-tier fallback for scanned pages with no text layer. Without it a
scanned PDF yields no text at all. On Linux, `PDFReaderSkill` leaves
`tesseract_cmd` unset and `pytesseract` finds this on PATH; the hardcoded
Windows path in that skill sits inside a platform guard and never runs here.

---

## The Python version — pin it to 3.12, in the deploy dialog

**This is not set by any file in this repository.** Community Cloud takes it
from the **Python version** dropdown in the **Advanced settings** modal when you
deploy. There is no `runtime.txt` or `.python-version` support — if you skip the
dropdown you get the platform default, and the default is not stable over time.

> **It cannot be changed after deployment.** Streamlit's own documentation is
> explicit: *"Python itself can't be changed after deployment."* Changing it
> means deleting the app and redeploying — so note the subdomain, the GitHub
> coordinates and the secrets first, and restore the secrets afterwards.

### Why 3.12 and not something newer

**`numpy==1.26.4` is the binding constraint. Its last manylinux wheel is
`cp312`.** Everything else in the file reaches further — `torch==2.7.1+cpu`
publishes cp39–cp313, `paddlepaddle` cp39–cp313 — so the intersection of the
current pins is **cp39 through cp312**, and 3.12 is the top of it.

3.12 is also **exactly the local development version (3.12.7)**, which matters
more than it looks. The whole reason `torch` is pinned at all (see
`requirements.txt`) is that four retrieval-eval margins sit between 0.028 and
0.047, narrow enough that numerical drift could flip a scored case with no
visible symptom — so the measured environment and the deployed environment are
supposed to match. Pinning Python to 3.12 preserves that. Pinning it to 3.11
would also build, but it would introduce a *new* mismatch against the machine
the eval was measured on, for no benefit.

### What happened on 3.14

The build got Python 3.14.7 and pip failed on three of the pins at once:

| pin | what 3.14 did |
|---|---|
| `torch==2.7.1+cpu` | no wheel with a matching ABI tag — 2.7.1 stops at cp313 |
| `numpy==1.26.4` | no cp314 wheel, so pip fell back to building from source |
| `paddlepaddle>=2.6.2` | `from versions: none` — no cp314 Linux wheel exists at all |

apt succeeded; `ffmpeg` and `tesseract-ocr` installed fine. This was entirely a
Python-version problem, and **no change to the pins was needed to fix it.**

### This pin has an expiry date

Community Cloud supports released Python versions that still receive security
updates, and **force-upgrades apps whose version falls out of support**, which
may break them. Python 3.12 receives security fixes until **October 2028**.

Before then — or sooner, if you want a newer Python — the move is to raise
`numpy` first, since it is the constraint, then re-run
`tests/e2e/rag_eval/run_eval.py` to confirm the retrieval numbers still hold.
Do not raise the Python version and the pins in the same change; you will not
know which one moved a score.

### Verifying a pin change before you deploy

A six-minute build is a slow way to discover a missing wheel. Resolve it
locally first, for the target interpreter and platform:

```bash
pip install --dry-run --ignore-installed --only-binary=:all: --python-version 3.12 --implementation cp --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 -r requirements.txt
```

Two traps, both of which produced false results while writing this:

- **Pass `manylinux_2_28_x86_64`.** `torch` 2.7+ ships only that tag, so a
  resolve restricted to `manylinux2014` reports the pin as unsatisfiable when
  it is fine.
- **`--platform` does not affect marker evaluation.** pip evaluates
  `sys_platform` against the machine you are on, so on Windows the `torch`
  line is skipped and the `paddle` lines are *included* — the opposite of the
  hosted install both times. To check the real hosted set, evaluate the markers
  against `sys_platform == "linux"` yourself and resolve the resulting list.

---

## What hosted mode changes

All of it keys off `is_hosted()`, which is true when `DOCAGENT_HOSTED` is set,
or (as a backstop) when the app is running from `/mount/src`, where Community
Cloud checks the repo out.

| | Local | Hosted | Why |
|---|---|---|---|
| History database | Shared `~/.docagent/history.db`, persistent | One SQLite file **per browser session**, in the container temp dir | Community Cloud runs **one container for every visitor**. A shared database would show one stranger's document, its text and chat, to the next stranger. |
| Upload cap | 50 MB | 10 MB, enforced in the **browser** | Bounds what a single visitor can push into a ~1 GB container. |
| OCR page cap | 500 pages | 25 pages | This, not the upload cap, is what actually bounds memory — see below. |
| Groq keys | `.env` | `st.secrets` | No `.env` exists on Cloud. |
| YouTube downloads | Usually work | **Frequently blocked** | Community Cloud egress IPs are shared by every app on the platform and are heavily rate-limited by YouTube. See below. |

### YouTube is unreliable when hosted, by design of the platform

**Expect this. It is an external limitation, not a bug, and there is no fix
available from inside this repository.**

YouTube challenges downloads by IP reputation. Streamlit Community Cloud runs
every app from a small pool of **shared** egress addresses, which are therefore
seen by YouTube as high-volume, unattributable traffic and are challenged far
more aggressively than a residential connection. The response looks like this:

```
Sign in to confirm you're not a bot. This helps protect our community.
```

The app surfaces it as a download failure that names the cause, so a hosted
user is told the network was refused rather than being left to think the video
or the app is broken.

**How often** is not something this project can promise a number for — it
depends on the platform's address pool and on YouTube's current thresholds,
both of which change without notice. Treat a hosted YouTube URL as best-effort.
It was already observed failing on a *home* connection minutes after the same
video succeeded, so a shared cloud IP is strictly worse.

**What is unaffected.** Everything else: PDF, Excel, CSV and direct audio
uploads never touch YouTube. Only the URL path is exposed to this.

**What would fix it**, none of which is currently done or recommended lightly:

| approach | why it is not in place |
|---|---|
| Cookies from a signed-in account | Puts a real account's credentials in the deployment's secrets, and YouTube bans accounts used this way. A hosted app shared with strangers makes it worse — a single visitor's URL is downloaded on that account's behalf |
| A proxy with residential IPs | A paid dependency and a new failure mode, for a secondary input path |
| Dropping the YouTube feature when hosted | Reasonable if it proves more confusing than useful; the input path is already isolated enough to gate on `is_hosted()` |

Until one of those is chosen, the honest position is the one taken here:
**let it fail, say clearly why, and make sure the failure cannot be mistaken
for something the user did wrong.**

### The upload cap is layered, not airtight

Streamlit enforces upload size in two places and only one is reachable from
application code:

- **tornado's `max_buffer_size`** is fixed when the process binds, from
  `.streamlit/config.toml`. Community Cloud gives you no way to set an
  environment variable or CLI flag before startup — secrets only become env
  vars once something reads `st.secrets`, long after the server is listening —
  and `config.toml` is one committed file serving both environments. **So the
  hard ceiling stays at 50 MB.**
- **the file-uploader widget's limit** is read from config on *every render* and
  sent to the browser. `ui/app.py` sets it to 10 MB when hosted, so a normal
  browser refuses a larger file and never starts the upload.

Net: 10 MB for real traffic, 50 MB hard ceiling for a handcrafted request,
`validate_file()` rejecting anything past both.

### Memory, and what happens at the limit

Measured, not estimated:

| | RSS |
|---|---|
| App with a document, no embeddings | ~168 MB |
| torch + sentence-transformers + model + 40 encodes | ~528 MB |
| **Together, steady state** | **~643 MB** |
| Peak during OCR of a 25-page scan | ~+250 MB |

The embedding model is a **process-level singleton**, so concurrent visitors
share one copy rather than each paying 475 MB. Extra visitors add only their
own document state.

The important finding: **peak memory tracks page count, not file size.** A
50 MB / 40-page scan peaked at 446 MB and a 10 MB / 40-page scan at 447 MB —
essentially identical, because the cost is rendering each page to a bitmap for
Tesseract (~315 MB fixed, ~2.4 MB per page). A 10 MB PDF can carry hundreds of
pages, so capping bytes alone leaves the spike unbounded. Hence the page cap.

**At the limit, the container is killed.** An out-of-memory kill is a SIGKILL:
no traceback, no fallback, nothing in the log explaining it. Community Cloud
restarts the app and every concurrent visitor loses their session and their
per-session history. The `try/except` around the embedding load cannot catch
this — it is not an exception.

Symptom to recognise: the app becomes unresponsive, then comes back empty, with
the log showing a fresh startup and no error before it.

---

## Redeploying after a push

**Normal changes** — Python, CSS, docs: Community Cloud watches the branch and
redeploys automatically within a minute or two of the push. Nothing to do.

**Changes to `requirements.txt` or `packages.txt`**: these only take effect on
a full rebuild. Use **Manage app → ⋮ → Reboot app**. Expect several minutes.

**Changes to secrets**: edit them in **Manage app → Settings → Secrets**. Saving
restarts the app. Secrets are *not* in the repo, so they survive a rebuild and
are not affected by a push.

**If a deploy seems stuck**, open the log first — the torch download genuinely
takes a while on a cold build and looks like a hang.

---

## Verifying a deployment

Free and worth doing after any dependency change:

```bash
# Retrieval quality — no API calls, prints the headline number.
python tests/e2e/rag_eval/run_eval.py
```

Expect **33/33 retrieved, 32/33 leading the ranking** on the meaningful
fixtures (the worst-rank diagnostic reads 28/33, which is ITS ceiling — see
`docs/retrieval-sub-chunking.md`).
These are LLM-independent — the eval makes no API call, so they do not move when
the Groq model changes, and a drop means the embedding path really did change. If
either has dropped, the torch pin is the first suspect: embedding values can
shift across releases and four margins sit between 0.028 and 0.047. Running it
against whatever Cloud actually installed is the only way to see the real
number.

```bash
# Everything else, locally.
python -m pytest tests/ -q          # roughly five minutes
python tests/e2e/e2e.py all         # 8 stages, needs a Groq key
```

---

## Reading the usage logs

Every analysis and every chat query emits one line to stdout, which is what
**Manage app** shows:

```
USAGE | session=893baa76 | event=analyze:file | session: 1 op(s), 3 call(s),
2,225 tok | process: 3 call(s), 0 transcription(s), 2,225 tok, 0 cache hit(s)
in 0.01h | rate n/a (<10m uptime)
```

- **`session=`** — random per-browser-session id, for correlating one visitor's
  activity. Not a user identity; nothing personal is logged.
- **`event=`** — `analyze:file`, `analyze:youtube`, or `chat`. Chat is counted
  separately because a visitor can ask one document a hundred questions without
  ever triggering a second analysis.
- **`session:`** — best-effort attribution, by diffing process totals around the
  operation. Overlapping runs can cross-attribute.
- **`process:`** — exact, since the container started. **This is the figure to
  watch against a daily key limit.**
- **rate** — withheld below ten minutes of uptime, because one document in the
  first thirty seconds extrapolates to an absurd figure.

The line is deliberately one physical line with a fixed prefix, so it survives
`grep` and does not interleave when several visitors are active.

**What to watch for.** On the previous default model, `llama-3.3-70b-versatile`,
free-tier Groq allowed **100,000 tokens per day** per key and a run cost
~2,000–3,000 tokens. Neither figure has been measured on the current default,
`openai/gpt-oss-120b`, so check the Groq console for its daily limit.
If the process total approaches that, the demo is about to start silently
degrading to extractive summaries. Nothing caps it — see
[docs/OPEN-DEPLOYMENT-RISKS.md](docs/OPEN-DEPLOYMENT-RISKS.md) for what a cap
would cost to add.

---

## Troubleshooting

**Summaries are generic and there are no page citations.**
The Groq key did not arrive. Check the sidebar for a configuration warning, and
the log for `Loaded N value(s) from Streamlit secrets.` — if N is 0 or the line
is missing, the secret name is wrong. It must be exactly `GROQ_API_KEY` (or
`GROQ_API_KEYS`) at the **top level** of the TOML, not nested in a section.

**A YouTube URL fails with "Sign in to confirm you're not a bot".**
Expected on Community Cloud — the platform's egress IPs are shared and heavily
rate-limited by YouTube. Nothing is misconfigured, and retrying the same URL
later sometimes works. File uploads are unaffected. See *YouTube is unreliable
when hosted* above for why, and for the options that would change it.

**The e2e suite exits 3.**
At least one stage was blocked externally and did not run — in practice the
`youtube` stage being rate-limited. Nothing failed, but the run is incomplete,
which is why it is neither 0 nor 1. The summary names the blocked stages.

**The sidebar shows other people's documents.**
`DOCAGENT_HOSTED` is not set and the `/mount/src` backstop did not fire. Set it
in secrets. Confirm with `Runtime: hosted (Community Cloud)` in the log.

**Everything is slower than it used to be.**
Expected. `openai/gpt-oss-120b` reasons before it answers and is roughly **4x
slower per call** than the retired `llama-3.3-70b-versatile`. Measured:

| | 70b | gpt-oss-120b |
|---|---|---|
| a typical summary | ~2s | **12-18s** |
| `e2e.py pdf`, end to end | — | 11s |
| a 20-page report, end to end | — | 91s (61s in summarisation) |

Free-tier keys also carry an **8,000 tokens-per-minute** limit alongside the
daily one, and a large document now brushes against it. The client parks a
throttled key and rotates to the next, so this surfaces as `tokens/min headroom
low` warnings rather than failures — but with a single key it would be a stall.
Until September 2026 it did not rotate in practice: the OpenAI SDK retried each
429 itself, on the same key, and the rotation never saw it. See "An analysis
sits on one stage for a minute" below.
Configure several keys via `GROQ_API_KEYS` for anything beyond casual use.

**A summary falls back to extractive with a "per-minute token limit" warning.**
The tier refused the request size on every key. This is the free tier's rolling
per-minute allowance, not a broken model — the same request often succeeds a
minute later. Pick a shorter summary length, or add more keys via
`GROQ_API_KEYS` so rotation has somewhere to go. The log distinguishes this
from a model failure explicitly, and says so in those words.

**The "Exhaustive" summary length falls back to extractive.**
**Fixed** — Exhaustive is now 6000 rather than 8000, and a 413 rotates to
another key instead of ending the call. Both were needed for different reasons.

The rotation is the substantive fix: a 413 is the tier declining a request
against its ROLLING per-minute allowance, so it describes one key at one moment
and another key will usually serve it. Previously a single refusal returned
None and the summary dropped to extractive silently.

The lower value is cleanup: Exhaustive never used 8000. Measured across three
documents its longest output was 3783 tokens. 6000 keeps it the largest budget
with ~2200 tokens of headroom while shrinking the request by 976.

**Neither makes acceptance certain.** The window is time-varying, so a large
document at a long summary length can still be refused on every key at a busy
moment. It will now say so plainly rather than quietly shortening your summary.

**Measured since, on the live keys: 413s are not what makes Exhaustive slow.**
All eight keys report an 8,000 tokens-per-minute limit, and Groq still accepted
a 10,672-token Exhaustive request (3,648 prompt + 7,024 `max_tokens`). Five live
runs made 35 HTTP attempts between them and none was a 413. What there were
was 429s — see the next entry.

**An analysis sits on one stage for a minute with nothing changing.**
**Fixed.** Two defects, and neither was specific to Exhaustive: Standard hung
the same way.

The OpenAI SDK retries a 429 itself, twice, **on the same key**, sleeping the
retry-after first — and the rotation never saw it, so it never moved to another
key and logged nothing. Measured on `sample_large_report.pdf`: Exhaustive spent
34s asleep on key 1 (14s + 11s + 9s) and Standard 30s, and in every run every
request went to key 1 while seven keys sat at full budget. `LLMClient` now
builds its SDK clients with `max_retries=0`, so a 429 reaches the rotation and
costs a tenth of a second and a key change. On the same document Exhaustive
went from 53.1s to 23.5s and Standard from 49.2s to 19.6s — one run each
side, and the window varies, so trust the mechanism rather than the ratio.

The progress panel described the past. Its caption was written when a stage
FINISHED, in that stage's "-ing" form, beside an elapsed figure that never
moved: "Stage 3.5/6 · Recognising structure… (3s elapsed)" stood for 27s over a
stage that had taken 0.0s, while summarisation ran beneath it. The caption now
says a stage finished and when, and a live line under the checklist says what
is happening: which key a request is waiting on, a key change and why, a wait
and when it ends. One slow model call still shows a single unchanging line for
as long as the call takes (9.3s was the longest measured). That line says when
the request went out, which is true, rather than showing a counter that is not.

**Summaries are short and flat, and the method reads `extractive`.**
The LLM is not running. Two causes, and they need different fixes. If the log
shows `No API key found`, the secret did not arrive — see above. If it shows
`404 ... model_not_found`, the key is fine and the **model** is gone: Groq
retires models on notice, and it retired the previous default,
`llama-3.3-70b-versatile`, on 17 June 2026. Nothing raises when this happens.
Every stage falls back to extractive and the app keeps serving, which is right
for a visitor and means a dead model can sit in a deployment unnoticed for as
long as nobody reads a summary closely.

Check <https://console.groq.com/docs/deprecations>, then set `groq.model` in
`configs/default.yaml` or add `DOCAGENT_GROQ_MODEL` to the secrets.
`python tests/e2e/e2e.py pdf` refuses to start against an unreachable model, so
run it before redeploying.

**The build fails with `E: Unable to locate package #`.**
`packages.txt` has comments in it. Community Cloud passes every line to
`apt-get install` without stripping them, so `#` becomes a package name. Strip
it back to bare package names — see [`packages.txt`](#packagestxt) above, where
the explanation lives because it cannot live in the file.

**Scanned PDFs produce no text.**
`tesseract-ocr` missing from `packages.txt`, or the file was edited without a
rebuild. Reboot the app.

**YouTube links fail but uploads work.**
`ffmpeg` missing from `packages.txt` — same fix. Note YouTube also rate-limits
datacentre IP addresses, so a download can fail for reasons that are nothing to
do with this app; the log distinguishes the two.

**Chat answers got noticeably worse.**
Check the caption above the chat box. If it says *keyword overlap*, the
embedding model is not loading — either `sentence-transformers` failed to
install, or the container ran out of memory during the load. The app says which
retrieval method is live precisely so this is visible rather than silent.

**The app restarts by itself, losing session history.**
Almost certainly an out-of-memory kill. See
[Memory, and what happens at the limit](#memory-and-what-happens-at-the-limit).
If it is reproducible, the document that triggers it is the thing to look at —
page count first, not file size.
