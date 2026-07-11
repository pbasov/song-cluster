# song-cluster

Empirical validation that audio embeddings capture musical "vibe" well enough to
build a personal recommender on. Downloads playlists from a Subsonic/Navidrome
server, embeds every track with **MERT** (acoustic similarity) and **CLAP**
(text-grounded mood), and measures — never assumes — whether the geometry
separates music the way ears do.

## Setup

```bash
uv venv && uv pip install -r requirements.txt
cp .env.example .env   # or create .env with:
# SUBSONIC_URL=https://your.server
# SUBSONIC_USER=you
# SUBSONIC_PASS=secret
```

## Usage

```bash
# List playlists on the server
python main.py --list

# Sweep all 25 MERT layers on two playlists (embeds once; sweep is cache hits)
python main.py --sweep -p1 <id1> -n1 Chill -p2 <id2> -n2 Beat -s 200

# Cluster + t-SNE at a chosen layer (annotated with ARI/accuracy)
python main.py -p1 <id1> -n1 Chill -p2 <id2> -n2 Beat -s 200 --layer 23

# CLAP vs MERT head-to-head + zero-shot text "vibe-check" (no labels)
python vibe_check.py

# The real proof: triplets YOU vouch for
python triplet_eval.py suggest   # drafts candidates from metadata (edit it!)
python triplet_eval.py eval triplets.json

# Chunk-level (within-song) clustering diagnostic
python chunk_analysis.py audio/Chill Chill audio/Beat Beat
```

## Methodology — hard-won rules

1. **Never average MERT's 25 hidden layers.** The flat layer-mean scored
   ARI ≈ 0 on data where single top layers scored ~0.3 — averaging buries the
   signal under the noisy endpoints. Select one layer; sweep to pick it.
2. **Always L2-normalize before comparing.** Vector magnitude tracks
   loudness/energy, not musical similarity. Everything here normalizes before
   K-means / t-SNE / cosine.
3. **Cache the full (25, 1024) per-layer stack per song** (`embeddings_cache/`).
   A 25-layer sweep is then 24 cache hits. Cache keys include the model +
   pooling scheme version, so changing the method invalidates stale vectors;
   MERT and CLAP share the cache directory safely (keys are model-namespaced).
4. **Layer quality is task-dependent — sweep with the metric you'll use.**
   On Chill vs Beat (n=155) all three metrics (K-means ARI, kNN@5 label
   consistency, triplet accuracy) favored layers 19–24, peaking ~22–23. At
   smaller n the metrics *disagreed* (kNN favored mid-stack) — the global
   K-means view and the local neighborhood view are different instruments.
5. **Don't trust the in-sample sweep maximum.** Choosing the layer by max ARI
   on the same data inflates the number. Checks that keep it honest, all run
   from cache: label-shuffle permutation null of the max statistic
   (selection-corrected p), and split-half (choose layer on half A, report on
   held-out half B). On this catalog: in-sample max 0.36, honest split-half
   0.28 ± 0.15, corrected p < 0.0005.
6. **Playlist labels are noisy ground truth.** ~20% of tracks sit acoustically
   with the other playlist (curatorial intent ≠ sound). Playlist separation
   therefore *understates* embedding quality; user-vouched triplets
   (`triplet_eval.py`) are the definitive instrument.
7. **K-means single runs wobble.** Same data + same seed but different row
   order shifts ARI by ~±0.03 (k-means++ init is order-sensitive). Report
   bands, not points.

## Findings so far (Chill vs Beat, n=155)

- **MERT layer 23 is the best single space**: ARI +0.36 in-sample / ~0.28
  honest, 80% accuracy. Misclassified tracks are coherent: loud/driving
  "Chill" picks read as Beat, ambient "Beat" picks read as Chill — the
  boundary is curatorial, not acoustic.
- **CLAP audio space is weaker on the global split** (ARI +0.17) but nearly
  equal on neighborhoods (kNN@5 0.763 vs 0.770); equal-weight MERT+CLAP
  concat doesn't beat MERT alone (kNN 0.777, ARI drops to CLAP's level).
- **Zero-shot text classification is weak uncalibrated**: 61% accuracy with a
  strong beat-bias (Beat 89% / Chill 42%). But its most confident
  disagreements are the same tracks MERT flags (Jon Hopkins – Singularity,
  Agar Agar, Almeeva) — two independent models agreeing those are cross-filed.
- **CLAP's real value is the text interface**: per-track vibe words are
  plausible (Jon Hopkins – Emerald Rush → "dark and brooding" +0.57,
  Khruangbin → "groovy funky") — useful for text-steered filtering, not as
  the base similarity metric.
- **Task-dependence, third demonstration**: on same-artist draft triplets
  CLAP scores 100% and MERT's best layers become mid-stack 8–14 (artist =
  production/timbre fingerprint); on playlist-vibe separation top layers
  19–24 win. There is no universal "best layer" — only best-for-a-metric.

## Files

| file | role |
|---|---|
| `main.py` | pipeline: download → embed → cluster → evaluate → visualize; `--sweep` |
| `embedder.py` | MERT-v1-330M, 5 s chunks @ 24 kHz, all-layer cache |
| `clap_embedder.py` | CLAP (audio+text towers), 10 s chunks @ 48 kHz |
| `classifier.py` | K-means, ARI/accuracy, annotated t-SNE |
| `vibe_check.py` | CLAP vs MERT vs ensemble + zero-shot text vibe-check |
| `triplet_eval.py` | user-vouched triplet eval (the definitive metric) |
| `chunk_analysis.py` | chunk-level clustering diagnostic |
| `subsonic.py` | Subsonic/Navidrome client (salted-token auth) |
