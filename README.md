# StudyRag

StudyRag is a local desktop app for studying English, German and Persian PDFs.
It extracts text, tables and formulas, searches your library, and answers questions
through Ollama with PDF and page references. You can continue a conversation,
ask for an explanation, compare topics or generate a quiz.

Version 0.1.0 is an early release for Windows and Python 3.12.

![StudyRag desktop showing a follow-up conversation and PDF sources](docs/images/studyrag.png)

## Setup

For the full app, use Windows x64, [Python 3.12 x64](https://www.python.org/downloads/windows/),
[Git](https://git-scm.com/download/win), [Ollama](https://docs.ollama.com/windows),
and an NVIDIA GPU and driver compatible with
[PaddlePaddle's Windows CUDA 12.6 build](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/windows-pip_en.html).
The OCR pipeline was designed for a 12 GB GPU. OCR runs only on pages that need
recognition. The Python install includes CUDA runtime wheels. Budget about 20 GB
for dependencies, download caches and models, including roughly 7 GB for
[Qwen](https://ollama.com/library/qwen3.5:9b).

Clone into a writable folder and install the app in its own virtual environment:

```powershell
git clone https://github.com/SinaAc02/StudyRag.git
cd StudyRag
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-windows.txt -e .
.\.venv\Scripts\python.exe -m pip check
```

If you downloaded a source archive, extract it and start at `py -3.12 -m venv .venv`
inside the extracted `StudyRag` folder.

If `py -3.12` cannot find your installation, run `python --version`. If it shows
Python 3.12, use `python -m venv .venv`. When upgrading from an existing setup,
rename the old `.venv` before creating the new one. Keep your `data`, `material`
and `models` folders to retain the library, chats, PDFs and OCR cache.
If a native dependency reports missing Visual C++ DLLs, install the x64
[Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

Start Ollama, then download the models and check the installation:

```powershell
ollama pull qwen3.5:9b
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; from studyrag.settings import DEFAULT_EMBEDDING_MODEL; SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device='cpu')"
.\StudyRag.cmd --check
.\.venv\Scripts\python.exe -m studyrag check-setup
```

`check-setup` tests SQLite FTS5, encodes a query using the cached embedding model,
runs a small Paddle calculation on the GPU, and checks whether the local Ollama
server lists the chat model. First use of OCR downloads its own weights to
`models/paddlex/` or the location set by `PADDLE_PDX_CACHE_HOME`. To verify the
full workflow on the new PC, index a small PDF and send a question. Use a scanned
page as well if your library needs OCR.

The Windows Paddle wheel can report that it was compiled with cuDNN 9.9 while
its own dependency supplies 9.5. GPU OCR completed on the reference RTX 4070 Ti
despite this warning. [PaddlePaddle issue #79388](https://github.com/PaddlePaddle/Paddle/issues/79388)
tracks the warning for the Windows wheels.

## Using the app

1. Double-click `StudyRag.cmd`.
2. Select a folder containing your PDFs and click **Update library**.
3. Choose a study mode, type a question and press **Send**.
4. Continue with follow-ups, or use **New chat** to start another conversation.

The conversation selector reopens saved chats. Each answer has its own sources;
double-click a source to open its PDF. The cited page is shown in the source list.
Persian messages use right-to-left text direction.

The PySide6 window runs OCR, indexing and generation in child processes so it
stays responsive. Closing it stops its workers. After study requests, the app
attempts to unload the configured generation model. The shared Ollama service
continues running.
**Updating the library unloads all loaded Ollama models before OCR** to free GPU
memory, which can affect other applications using that service.

Completed answers and their sources are saved in `data/chats.sqlite`. Cancelled
or failed drafts are discarded. Chats belong to the selected library and survive
index updates. A follow-up retrieves fresh passages and includes up to four
recent completed turns, within a 10,000-character history budget. Older messages
remain saved but may fall outside the model's context.

For a console with diagnostics:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B -m studyrag desktop
```

Launcher errors and worker diagnostics go to `data/desktop.log`.
`StudyRag.cmd --check` checks the desktop imports.

## Extraction and retrieval

PyMuPDF reads pages with a usable text layer. Sparse text, substantial images or
vector graphics, and detected mathematical content trigger full-page
PP-StructureV3 OCR. Native text is retained alongside the OCR result.

The OCR pipeline uses mobile text detection and Latin/Arabic recognizers,
PP-FormulaNet_plus-L for formulas, and separate table structure and cell models.
It keeps formula LaTeX and table HTML in the index. Text lines are recognized in
both scripts, with confidence used to select a result. Chart interpretation is
disabled. Routing and script selection use heuristics and can make mistakes.

Images are limited to a 2,000-pixel longest side, text detection to 1,536 pixels,
and inference batches to one. Paddle defaults to a 6,144 MB allocation budget;
CUDA and driver allocations sit outside that budget. GPU inference errors stop
the operation and appear in the app.

Unchanged PDFs reuse extracted pages, blocks and chunks when their hashes,
paths and processing settings match. Unchanged chunks reuse embeddings for the
same model. Interrupted updates keep completed documents for the next attempt;
the unfinished document starts again. Removing a PDF from the selected folder
removes its index entries. Source PDFs stay in their original location.

Retrieval combines `intfloat/multilingual-e5-small` embeddings with SQLite FTS5
keyword search. Answers use `qwen3.5:9b` by default. The models are pretrained;
indexing supplies passages from your PDFs as context for each question.

An update builds `data/studyrag.building.sqlite`, validates it, and activates it
as `data/studyrag.sqlite`. The preceding library is kept as
`data/studyrag.previous.sqlite`. The active library stays available while its
replacement is being built. Changes to the extraction policy, schema or OCR
model require another **Update library** before new results take effect.

See [SPEC.md](SPEC.md) for the design constraints and
`src/studyrag/settings.py` for defaults. Source checkouts store local data beside
the source. Installed wheels use `%LOCALAPPDATA%\StudyRag` on Windows or XDG user
data storage on Unix. Set `STUDYRAG_HOME` to choose another writable location.

## Quality limits

Check important numbers and formulas against the PDF. Persian digits, word
boundaries and formula symbols can be misread, and full-page OCR can be less
accurate than a page's native text. The Plus L formula recognizer still needs a
benchmark on representative documents.

Answers stream as drafts, then pass a citation-marker check. Sources help you
verify the answer against the PDF; the model can still make unsupported claims.
Follow-up topic detection uses a heuristic and can miss ambiguous references.

Offline tests cover the backend, streaming and Qt interactions using simulated
models. OCR speed, VRAM use and live multi-turn Qwen quality need separate
measurement with the installed models.

## Command line

These commands use the same library defaults as the desktop app:

```powershell
.\.venv\Scripts\python.exe -m studyrag scan .\material
.\.venv\Scripts\python.exe -m studyrag ingest .\material
.\.venv\Scripts\python.exe -m studyrag index
.\.venv\Scripts\python.exe -m studyrag search "What is correlation?" --top-k 5
.\.venv\Scripts\python.exe -m studyrag ask "Explain correlation" --mode explain
```

The CLI buffers the final answer; the desktop streams it. `desktop` accepts
`--database` and `--material` for alternate paths. For source runs, use an editable
installation or set `PYTHONPATH=src` before running the commands.

## Development

The offline suite uses a separate environment with the test and UI dependencies:

```powershell
py -3.12 -m venv .test-venv
.\.test-venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.test-venv\Scripts\python.exe -m pip install --no-deps -e .
$env:QT_QPA_PLATFORM = "offscreen"
New-Item -ItemType Directory -Force work
.\.test-venv\Scripts\python.exe -m ruff check src scripts
.\.test-venv\Scripts\python.exe -m ruff format --check src scripts tests
.\.test-venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp work/pytest
.\.test-venv\Scripts\python.exe -m build
.\.test-venv\Scripts\python.exe scripts/check_release.py
```

GitHub Actions runs the offline checks on Windows and Ubuntu with Python 3.12.

The Python package is split into `desktop/`, `ingestion/`, `retrieval/` and
`study/`. `preparation.py` coordinates library updates. Tests live in `tests/`.

To evaluate retrieval on your own material, copy
`docs/retrieval-cases.example.json` to `work/`, replace its queries and expected
filename fragments, then run:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py --database data/studyrag.sqlite --cases work/my-cases.json
```

The report shows whether each query retrieves the expected document. Answer
quality can be evaluated separately against those passages.

## Source releases

Run `python scripts/check_release.py` before staging files. It audits the public
source set, checks for tracked private files, and looks for common credential
formats. Findings show the file, line and credential type. The check uses a
limited set of patterns, so review the staged files before publishing.

To export a new source archive:

```powershell
.\.venv\Scripts\python.exe scripts/check_release.py --archive dist/StudyRag-source-v0.1.0.zip
```

Choose a new filename for each archive. The export contains the public source
and documentation. Git ignore rules and the export filter keep PDFs, databases,
chats, logs, model weights, environments, backups and working files local.

No project license has been assigned. Dependency and model terms still apply;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
