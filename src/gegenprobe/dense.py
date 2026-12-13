"""Embedding search: every passage becomes a vector, closest vectors to the query win.

DenseIndex does the search (cosine similarity, exact). The encoders turn text into
vectors with a pretrained model; they import their libraries only when used.
"""
import hashlib
from pathlib import Path

import numpy as np


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product equals cosine similarity."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


class DenseIndex:
    def __init__(self):
        self._ids: list[int] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, pids: list[int], vectors) -> None:
        vectors = _unit(np.asarray(vectors, dtype=np.float32))
        self._ids += list(pids)
        self._matrix = vectors if self._matrix.size == 0 else np.vstack([self._matrix, vectors])

    def search(self, vector, k: int = 5) -> list[tuple[int, float]]:
        if not self._ids:
            return []
        query = _unit(np.asarray(vector, dtype=np.float32)[None, :])[0]
        scores = self._matrix @ query
        order = np.argsort(-scores, kind="stable")[:k]      # stable: ties keep insertion order
        return [(self._ids[i], float(scores[i])) for i in order]


def cached(folder: str | Path, label: str, texts: list, compute) -> np.ndarray:
    """Return compute(texts), reusing a saved copy while the model label and texts are unchanged."""
    key = hashlib.sha256((label + "\x00" + "\x00".join(map(str, texts))).encode()).hexdigest()
    path = Path(folder) / f"{key[:24]}.npy"
    if path.exists():
        return np.load(path)
    vectors = np.asarray(compute(texts), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def cached_each(folder: str | Path, label: str, texts: list[str], compute) -> np.ndarray:
    """Like cached, but remembers every text on its own, so new texts only cost their own encoding."""
    safe = hashlib.sha256(label.encode()).hexdigest()[:24]
    path = Path(folder) / f"each_{safe}.npz"
    known: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            known = dict(zip(saved["texts"].tolist(), saved["vectors"]))
    missing = [t for t in dict.fromkeys(texts) if t not in known]
    if missing:
        known.update(zip(missing, np.asarray(compute(missing), dtype=np.float32)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, texts=np.array(list(known)), vectors=np.vstack(list(known.values())))
    return np.vstack([known[t] for t in texts])


class SentenceEncoder:
    """Any model that works with the sentence-transformers library."""

    def __init__(self, name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        self.name, self.query_prefix = name, query_prefix
        self._model = SentenceTransformer(name, device="cpu")

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._model.encode([self.query_prefix + t for t in texts], show_progress_bar=False)

    def passages(self, items: list[tuple[str, str]], with_heading: bool) -> np.ndarray:
        texts = [f"{h}: {t}" if with_heading and h else t for h, t in items]
        return self._model.encode(texts, batch_size=32, show_progress_bar=False)


class MedCPTEncoder:
    """MedCPT has one model for queries and another for articles. Article input is (title, text)."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.name = "ncbi/MedCPT"
        self._torch = torch
        self._query_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").eval()
        self._query_tokens = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self._article_model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").eval()
        self._article_tokens = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")

    def _encode(self, model, tokens, inputs, max_length: int) -> np.ndarray:
        out = []
        with self._torch.no_grad():
            for start in range(0, len(inputs), 16):
                batch = tokens(inputs[start:start + 16], truncation=True, padding=True,
                               return_tensors="pt", max_length=max_length)
                out.append(model(**batch).last_hidden_state[:, 0, :].numpy())   # first token = CLS
        return np.vstack(out)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(self._query_model, self._query_tokens, texts, 64)

    def passages(self, items: list[tuple[str, str]], with_heading: bool) -> np.ndarray:
        inputs = [[h, t] if with_heading and h else t for h, t in items]
        return self._encode(self._article_model, self._article_tokens, inputs, 512)


MODELS = {
    "bge-small": lambda: SentenceEncoder("BAAI/bge-small-en-v1.5"),
    "bge-base": lambda: SentenceEncoder("BAAI/bge-base-en-v1.5"),
    "medembed-small": lambda: SentenceEncoder("abhinand/MedEmbed-small-v0.1"),
    "pubmedbert": lambda: SentenceEncoder("NeuML/pubmedbert-base-embeddings"),
    "medcpt": MedCPTEncoder,
}

# Names used in saved-vector labels, so cached results can be reused without loading the model.
LABELS = {"bge-small": "BAAI/bge-small-en-v1.5", "bge-base": "BAAI/bge-base-en-v1.5", "medembed-small": "abhinand/MedEmbed-small-v0.1",
          "pubmedbert": "NeuML/pubmedbert-base-embeddings", "medcpt": "ncbi/MedCPT"}
