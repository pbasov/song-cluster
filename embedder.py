"""MERT-based audio embedding pipeline."""

import hashlib
import pickle
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor


class MERTEmbedder:
    """Embed audio files using MERT model."""

    MODEL_NAME = "m-a-p/MERT-v1-330M"
    SAMPLE_RATE = 24000
    CHUNK_DURATION = 5.0  # seconds
    NUM_LAYERS = 25  # 1 CNN/embedding output + 24 transformer layers
    # Bump when the chunking or time-pooling scheme changes, so cached vectors
    # produced by an older scheme are not silently reused. Layer choice is NOT
    # part of the cache key: we cache all 25 layers, so a layer sweep is a
    # cache hit rather than 25x recompute.
    POOLING_VERSION = "v2-alllayers-timemean"

    def __init__(
        self,
        cache_dir: Path | str = "embeddings_cache",
        device: str | None = None,
        layer: int = 23,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if not 0 <= layer < self.NUM_LAYERS:
            raise ValueError(f"layer must be in [0, {self.NUM_LAYERS - 1}], got {layer}")
        # Which MERT hidden layer to read. Layer quality is TASK-DEPENDENT —
        # sweep with the metric you'll actually use (--sweep) rather than
        # trusting a heuristic. On this catalog (Chill vs Beat, n=155) layers
        # 19-24 won under all three metrics (K-means ARI, kNN@5, triplet), with
        # 22-23 the most stable pick; mid-stack layers still carry usable
        # neighborhood signal. Do NOT average across layers — that buries the
        # signal entirely (flat-mean scored ARI ~= 0 on the same data).
        self.layer = layer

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
        """Lazy-load the MERT model."""
        if self.model is None:
            print(f"Loading MERT model on {self.device}...")
            self.processor = Wav2Vec2FeatureExtractor.from_pretrained(self.MODEL_NAME)
            self.model = AutoModel.from_pretrained(self.MODEL_NAME, trust_remote_code=True)
            self.model = self.model.to(self.device)
            self.model.eval()
            print("Model loaded.")

    def _cache_key(self, audio_path: Path) -> str:
        """Cache key from file identity + embedding scheme.

        Includes model, sample rate, chunk duration and pooling version so that
        changing how embeddings are produced invalidates the cache. Layer is
        deliberately excluded: we cache all 25 layer vectors, so switching
        self.layer reuses the same cached forward pass.
        """
        stat = audio_path.stat()
        key_str = (
            f"{audio_path.resolve()}:{stat.st_mtime}:{stat.st_size}"
            f":{self.MODEL_NAME}:{self.SAMPLE_RATE}:{self.CHUNK_DURATION}"
            f":{self.POOLING_VERSION}"
        )
        return hashlib.md5(key_str.encode()).hexdigest()

    def _load_cached(self, cache_key: str) -> np.ndarray | None:
        """Load embedding from cache if exists."""
        cache_path = self.cache_dir / f"{cache_key}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        return None

    def _save_cached(self, cache_key: str, embedding: np.ndarray):
        """Save embedding to cache."""
        cache_path = self.cache_dir / f"{cache_key}.pkl"
        with open(cache_path, "wb") as f:
            pickle.dump(embedding, f)

    def load_audio(self, audio_path: Path) -> np.ndarray:
        """Load audio file and convert to 24kHz mono."""
        audio, sr = librosa.load(audio_path, sr=self.SAMPLE_RATE, mono=True)
        return audio

    def chunk_audio(self, audio: np.ndarray) -> list[np.ndarray]:
        """Split audio into 5-second chunks (no overlap)."""
        chunk_samples = int(self.CHUNK_DURATION * self.SAMPLE_RATE)
        chunks = []
        for start in range(0, len(audio), chunk_samples):
            chunk = audio[start : start + chunk_samples]
            # Only include chunks that are at least 1 second
            if len(chunk) >= self.SAMPLE_RATE:
                # Pad short final chunk if needed
                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
                chunks.append(chunk)
        return chunks

    def _embed_chunk_all_layers(self, chunk: np.ndarray) -> np.ndarray:
        """Embed a chunk, keeping every hidden layer: (25, 1024).

        Time is mean-pooled within the ~5s chunk (fine: over 5s timbre/energy
        are roughly stationary, and 5s is MERT's training context). Layers are
        NOT averaged — the caller selects one via _select_layer.
        """
        self._load_model()

        # Process with feature extractor
        inputs = self.processor(
            chunk,
            sampling_rate=self.SAMPLE_RATE,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get all hidden states
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        # Stack all 25 hidden states: (25, batch, time, 1024)
        hidden_states = torch.stack(outputs.hidden_states)

        # Mean across time only: (25, batch, 1024) -> (25, 1024)
        time_mean = hidden_states.mean(dim=2)
        return time_mean.squeeze(1).cpu().numpy()

    def _select_layer(self, all_layers: np.ndarray) -> np.ndarray:
        """Pick self.layer from a (25, 1024) matrix and L2-normalize: (1024,).

        L2 normalization is mandatory before any similarity/clustering: without
        it, vector magnitude (which tracks loudness/energy, not musical vibe)
        dominates Euclidean distance. Once normalized, cosine and Euclidean
        rank neighbors identically.
        """
        vec = all_layers[self.layer]
        return vec / (np.linalg.norm(vec) + 1e-8)

    def embed_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Embed a chunk to one L2-normalized vector for self.layer: (1024,)."""
        return self._select_layer(self._embed_chunk_all_layers(chunk))

    def embed_song(self, audio_path: Path, use_cache: bool = True) -> np.ndarray:
        """Embed a whole song to one L2-normalized vector for self.layer: (1024,).

        The cache stores the full (25, 1024) per-layer song matrix, so changing
        self.layer and re-embedding is a cache hit — this is what makes a layer
        sweep cheap.
        """
        return self._select_layer(self._embed_song_all_layers(audio_path, use_cache=use_cache))

    def _embed_song_all_layers(self, audio_path: Path, use_cache: bool = True) -> np.ndarray:
        """Layer-preserving song embedding: (25, 1024), unnormalized."""
        audio_path = Path(audio_path)

        # Check cache
        if use_cache:
            cache_key = self._cache_key(audio_path)
            cached = self._load_cached(cache_key)
            if cached is not None:
                print(f"  [cached] {audio_path.name}")
                return cached

        print(f"  Embedding {audio_path.name}...")

        # Load and chunk audio
        audio = self.load_audio(audio_path)
        chunks = self.chunk_audio(audio)

        if not chunks:
            raise ValueError(f"Audio too short: {audio_path}")

        # (n_chunks, 25, 1024) -> mean-pool over chunks -> (25, 1024)
        chunk_embeddings = [self._embed_chunk_all_layers(chunk) for chunk in chunks]
        song_layers = np.mean(chunk_embeddings, axis=0)

        # Cache the full layer stack (not the selected layer)
        if use_cache:
            self._save_cached(cache_key, song_layers)

        return song_layers

    def embed_songs(self, audio_paths: list[Path], use_cache: bool = True) -> np.ndarray:
        """Embed multiple songs, returning (n_songs, 1024) array."""
        embeddings = []
        for path in audio_paths:
            emb = self.embed_song(path, use_cache=use_cache)
            embeddings.append(emb)
        return np.array(embeddings)


if __name__ == "__main__":
    # Test with a sample audio file if provided
    import sys

    if len(sys.argv) > 1:
        embedder = MERTEmbedder()
        for path in sys.argv[1:]:
            emb = embedder.embed_song(Path(path))
            print(f"{path}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")
