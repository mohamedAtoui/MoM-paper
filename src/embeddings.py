"""Compute and cache text embeddings for SWE-bench problem statements.

Supported encoders
------------------
* **Sentence-transformer** — ``all-MiniLM-L6-v2`` (384-d, generic text)
* **Transformer (mean-pool)** — ``microsoft/codebert-base`` (768-d, code-aware)
* **Transformer (mean-pool)** — ``microsoft/unixcoder-base`` (768-d, code-aware)
* **TF-IDF** — sparse bag-of-words baseline

All embeddings are L2-normalised before caching.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

from src.utils import EMBEDDINGS_DIR, load_config

logger = logging.getLogger(__name__)


# ── Sentence-transformer encoder ─────────────────────────────────────────
def _encode_sentence_transformer(
    texts: list[str],
    model_name: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode texts using a ``sentence-transformers`` model."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading sentence-transformer model: %s", model_name)
    model = SentenceTransformer(model_name)
    logger.info("Encoding %d texts (batch_size=%d)…", len(texts), batch_size)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


# ── HuggingFace transformer encoder (mean-pool) ─────────────────────────
def _encode_transformer(
    texts: list[str],
    model_name: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode texts using a HuggingFace transformer with mean-pooling."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    logger.info("Loading transformer model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    all_embeddings: list[np.ndarray] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=f"Encoding ({model_name})"):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded)

        # Mean-pool over non-padding tokens
        hidden = outputs.last_hidden_state  # (B, T, D)
        mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        all_embeddings.append(pooled.cpu().numpy())

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    return normalize(embeddings, norm="l2")


# ── TF-IDF encoder ───────────────────────────────────────────────────────
def _encode_tfidf(
    texts: list[str],
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
) -> tuple[np.ndarray, TfidfVectorizer]:
    """Compute TF-IDF vectors and return both the matrix and the fitted vectoriser."""
    logger.info("Computing TF-IDF (max_features=%d, ngrams=%s)…", max_features, ngram_range)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    X = normalize(X, norm="l2")
    return X, vectorizer


# ── Public API ────────────────────────────────────────────────────────────
def compute_embeddings(
    texts: list[str],
    model_name: str,
    model_type: str,
    batch_size: int = 32,
    cache_dir: Path | None = None,
    force: bool = False,
    tfidf_cfg: dict | None = None,
) -> np.ndarray:
    """Compute (or load cached) embeddings for a list of texts.

    Parameters
    ----------
    texts : list[str]
        Problem statements to encode.
    model_name : str
        HuggingFace model identifier or ``"tfidf"``.
    model_type : str
        One of ``"sentence-transformer"``, ``"transformer"``, ``"tfidf"``.
    batch_size : int
        Encoding batch size.
    cache_dir : Path, optional
        Where to save ``.npy`` files (default: ``data/embeddings/``).
    force : bool
        Recompute even if cache exists.
    tfidf_cfg : dict, optional
        Extra TF-IDF params (``max_features``, ``ngram_range``).

    Returns
    -------
    np.ndarray of shape ``(n_texts, dim)``
    """
    out_dir = cache_dir or EMBEDDINGS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_name = model_name.replace("/", "__")
    cache_path = out_dir / f"{safe_name}.npy"

    if not force and cache_path.exists():
        logger.info("Loading cached embeddings from %s", cache_path)
        return np.load(cache_path)

    if model_type == "sentence-transformer":
        emb = _encode_sentence_transformer(texts, model_name, batch_size)
    elif model_type == "transformer":
        emb = _encode_transformer(texts, model_name, batch_size)
    elif model_type == "tfidf":
        cfg = tfidf_cfg or {}
        emb, _ = _encode_tfidf(
            texts,
            max_features=cfg.get("max_features", 5000),
            ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    np.save(cache_path, emb)
    logger.info("Saved embeddings → %s  (shape %s)", cache_path, emb.shape)
    return emb


def compute_all_embeddings(
    texts: list[str],
    config: dict | None = None,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Compute embeddings for every encoder listed in the config.

    Returns
    -------
    dict mapping ``model_name`` → ``np.ndarray (n, d)``.
    """
    cfg = config or load_config()
    emb_cfg = cfg.get("embeddings", {})
    batch_size = emb_cfg.get("batch_size", 32)

    results: dict[str, np.ndarray] = {}

    # Neural encoders
    for spec in emb_cfg.get("models", []):
        name = spec["name"]
        mtype = spec["type"]
        results[name] = compute_embeddings(
            texts, name, mtype, batch_size=batch_size, force=force,
        )

    # TF-IDF baseline
    tfidf_cfg = emb_cfg.get("tfidf", {})
    results["tfidf"] = compute_embeddings(
        texts, "tfidf", "tfidf", tfidf_cfg=tfidf_cfg, force=force,
    )

    return results


def embedding_label(model_name: str, config: dict | None = None) -> str:
    """Return the human-readable label for an embedding model."""
    cfg = config or load_config()
    for spec in cfg.get("embeddings", {}).get("models", []):
        if spec["name"] == model_name:
            return spec.get("label", model_name)
    if model_name == "tfidf":
        return "TF-IDF"
    return model_name
