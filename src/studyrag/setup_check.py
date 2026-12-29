import json
from contextlib import closing
import sqlite3
import sys
from urllib.request import urlopen

import numpy as np

from studyrag.ingestion.ocr import PaddleStructureEngine
from studyrag.retrieval import E5Embedder
from studyrag.settings import DEFAULT_EMBEDDING_MODEL, DEFAULT_GENERATION_MODEL, OLLAMA_BASE_URL


def _check_sqlite() -> None:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE VIRTUAL TABLE setup_check USING fts5(text)")


def _check_embeddings() -> None:
    model = E5Embedder(DEFAULT_EMBEDDING_MODEL)
    vector = model.encode_query("StudyRag setup check")
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise RuntimeError("The embedding model produced an invalid vector.")


def _check_ocr_runtime() -> None:
    engine = PaddleStructureEngine()
    engine.validate(("eng",))
    import paddle

    paddle.set_device(engine.device)
    result = paddle.to_tensor([1.0]) + 1.0
    if not result.place.is_gpu_place() or result.item() != 2.0:
        raise RuntimeError("The Paddle OCR runtime did not complete the calculation on the GPU.")


def _check_ollama_model() -> None:
    with urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=5) as response:
        payload = json.load(response)
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise RuntimeError("The Ollama server returned an invalid model list.")
    if not any(isinstance(model, dict) and model.get("name") == DEFAULT_GENERATION_MODEL for model in models):
        raise RuntimeError(f"Ollama does not list {DEFAULT_GENERATION_MODEL}.")


def check_setup() -> int:
    checks = (
        ("SQLite FTS5", _check_sqlite, "Use the Python 3.12 build from python.org."),
        ("Paddle OCR GPU runtime", _check_ocr_runtime, "Check the Windows dependencies and NVIDIA driver."),
        ("Embedding model", _check_embeddings, "Run the embedding download command from README.md."),
        (
            "Ollama model",
            _check_ollama_model,
            f"Start Ollama and run ollama pull {DEFAULT_GENERATION_MODEL}.",
        ),
    )
    failures = 0
    for label, check, advice in checks:
        print(f"Checking {label}...", flush=True)
        try:
            check()
        except Exception as error:
            failures += 1
            print(f"[ERROR] {label}: {error}\n{advice}", file=sys.stderr, flush=True)
        else:
            print(f"[OK] {label}", flush=True)
    return int(failures > 0)
