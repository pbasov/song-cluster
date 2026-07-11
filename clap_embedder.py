"""CLAP-based audio+text embedding pipeline.

Complements MERT: MERT encodes what a track SOUNDS like (acoustic similarity);
CLAP is trained against text, so its space bends toward what a track would be
DESCRIBED as (mood/semantics) — and it can score audio directly against text
prompts ("vibe-checks") with no labels at all.
"""

import hashlib
import pickle
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor


class CLAPEmbedder:
    """Embed audio files and text prompts into CLAP's shared 512-dim space."""

    # NOTE: laion/larger_clap_music would be preferable (music-tuned) but its
    # HF conversion produces degenerate near-constant embeddings on both towers
    # with transformers 4.57/5.13 (unrelated texts at cosine 0.999). The
    # reference checkpoint works correctly.
    MODEL_NAME = "laion/clap-htsat-unfused"
    SAMPLE_RATE = 48000  # CLAP's native rate (MERT uses 24k)
    CHUNK_DURATION = 10.0  # seconds — CLAP/HTSAT's native window
    # Bump when the chunking or pooling scheme changes (see MERTEmbedder).
    POOLING_VERSION = "clap-v1-chunkmean"

    def __init__(self, cache_dir: Path | str = "embeddings_cache", device: str | None = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self.model = None
        self.processor = None

    def _load_model(self):
        """Lazy-load the CLAP model."""
        if self.model is None:
            print(f"Loading CLAP model on {self.device}...")
            self.processor = ClapProcessor.from_pretrained(self.MODEL_NAME)
            self.model = ClapModel.from_pretrained(self.MODEL_NAME).to(self.device)
            self.model.eval()
            print("Model loaded.")

    def _cache_key(self, audio_path: Path) -> str:
        """Cache key from file identity + embedding scheme (model-namespaced,
        so MERT and CLAP can share one cache directory without collisions)."""
        stat = audio_path.stat()
        key_str = (
            f"{audio_path.resolve()}:{stat.st_mtime}:{stat.st_size}"
            f":{self.MODEL_NAME}:{self.SAMPLE_RATE}:{self.CHUNK_DURATION}"
            f":{self.POOLING_VERSION}"
        )
        return hashlib.md5(key_str.encode()).hexdigest()

    def _load_cached(self, cache_key: str) -> np.ndarray | None:
        cache_path = self.cache_dir / f"{cache_key}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        return None

    def _save_cached(self, cache_key: str, embedding: np.ndarray):
        with open(self.cache_dir / f"{cache_key}.pkl", "wb") as f:
            pickle.dump(embedding, f)

    def load_audio(self, audio_path: Path) -> np.ndarray:
        """Load audio file and convert to 48kHz mono."""
        audio, _ = librosa.load(audio_path, sr=self.SAMPLE_RATE, mono=True)
        return audio

    def chunk_audio(self, audio: np.ndarray) -> list[np.ndarray]:
        """Split audio into 10-second chunks (no overlap); drop tails under 2s."""
        chunk_samples = int(self.CHUNK_DURATION * self.SAMPLE_RATE)
        min_samples = 2 * self.SAMPLE_RATE
        chunks = []
        for start in range(0, len(audio), chunk_samples):
            chunk = audio[start : start + chunk_samples]
            if len(chunk) >= min_samples:
                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
                chunks.append(chunk)
        return chunks

    def embed_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Embed one 10s chunk into CLAP audio space: unnormalized (512,)."""
        self._load_model()
        inputs = self.processor(
            audio=chunk,
            sampling_rate=self.SAMPLE_RATE,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.get_audio_features(**inputs)
        # transformers 4.x returns the projected tensor directly; 5.x wraps it
        # in a ModelOutput whose pooler_output is the projected embedding
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        return feats.squeeze(0).cpu().numpy()

    def embed_song(self, audio_path: Path, use_cache: bool = True) -> np.ndarray:
        """Embed a whole song to one L2-normalized (512,) vector.

        Chunks are mean-pooled (unnormalized, matching the MERT song path),
        then the pooled vector is normalized.
        """
        audio_path = Path(audio_path)

        if use_cache:
            cache_key = self._cache_key(audio_path)
            cached = self._load_cached(cache_key)
            if cached is not None:
                print(f"  [cached] {audio_path.name}")
                return cached / (np.linalg.norm(cached) + 1e-8)

        print(f"  Embedding {audio_path.name}...")
        audio = self.load_audio(audio_path)
        chunks = self.chunk_audio(audio)
        if not chunks:
            raise ValueError(f"Audio too short: {audio_path}")

        pooled = np.mean([self.embed_chunk(c) for c in chunks], axis=0)

        if use_cache:
            self._save_cached(cache_key, pooled)

        return pooled / (np.linalg.norm(pooled) + 1e-8)

    def embed_songs(self, audio_paths: list[Path], use_cache: bool = True) -> np.ndarray:
        """Embed multiple songs, returning (n_songs, 512), L2-normalized rows."""
        return np.array([self.embed_song(p, use_cache=use_cache) for p in audio_paths])

    def embed_text(self, prompts: list[str]) -> np.ndarray:
        """Embed text prompts into the shared space: (n_prompts, 512), normalized.

        Cosine(audio_vec, text_vec) is then a direct 'does this track match
        this description' score — the vibe-check primitive.
        """
        self._load_model()
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        vecs = feats.cpu().numpy()
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        embedder = CLAPEmbedder()
        for path in sys.argv[1:]:
            emb = embedder.embed_song(Path(path))
            print(f"{path}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")
