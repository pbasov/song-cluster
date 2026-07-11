"""Vibe-check evaluation: CLAP vs MERT on the same catalog.

Three questions, one run (everything from cache after first pass):
 1. Audio-audio: is CLAP's space better/worse than MERT layer-23 at grouping
    the playlists? (K-means ARI, kNN@5 label consistency, triplet accuracy)
 2. Ensemble: does concatenating the two spaces beat either alone?
 3. Zero-shot vibe-check: score every track against TEXT prompts describing
    each playlist's vibe — no labels, no clustering — and see how well
    text-grounded classification recovers the playlists.

Usage: python vibe_check.py [chill_dir beat_dir]
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from chunk_analysis import find_audio
from clap_embedder import CLAPEmbedder
from classifier import l2_normalize
from embedder import MERTEmbedder

MERT_LAYER = 23  # best by all three metrics on the Chill/Beat sweep (n=155)

# Prompt ensembles per class — averaged, which smooths prompt-wording luck.
CHILL_PROMPTS = [
    "calm relaxing chill-out music",
    "mellow atmospheric downtempo track",
    "peaceful dreamy ambient music",
]
BEAT_PROMPTS = [
    "energetic electronic dance music",
    "driving techno track with a strong beat",
    "upbeat club music with a pounding rhythm",
]

# Small vocabulary for the per-track vibe demo
VIBE_WORDS = [
    "dark and brooding music",
    "euphoric uplifting music",
    "melancholic sad music",
    "aggressive intense music",
    "dreamy ethereal music",
    "groovy funky music",
]


def kmeans_ari(X: np.ndarray, labels: np.ndarray) -> float:
    pred = KMeans(2, random_state=42, n_init=10).fit_predict(X)
    return adjusted_rand_score(labels, pred)


def knn_consistency(X: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    topk = np.argsort(-S, axis=1)[:, :k]
    return float((labels[topk] == labels[:, None]).mean())


def triplet_accuracy(X: np.ndarray, labels: np.ndarray, T: int = 20000, seed: int = 0) -> float:
    rng = np.random.RandomState(seed)
    n = len(labels)
    i0, i1 = np.where(labels == 0)[0], np.where(labels == 1)[0]
    anc = rng.randint(0, n, T)
    pos = np.empty(T, int)
    neg = np.empty(T, int)
    for t in range(T):
        a = anc[t]
        same = i0 if labels[a] == 0 else i1
        other = i1 if labels[a] == 0 else i0
        p = a
        while p == a:
            p = same[rng.randint(len(same))]
        pos[t] = p
        neg[t] = other[rng.randint(len(other))]
    S = X @ X.T
    return float((S[anc, pos] > S[anc, neg]).mean())


def main():
    if len(sys.argv) >= 3:
        chill_dir, beat_dir = Path(sys.argv[1]), Path(sys.argv[2])
    else:
        chill_dir, beat_dir = Path("audio/Chill"), Path("audio/Beat")

    chill, beat = find_audio(chill_dir), find_audio(beat_dir)
    paths = chill + beat
    labels = np.array([0] * len(chill) + [1] * len(beat))
    print(f"n={len(paths)} songs ({len(chill)} Chill, {len(beat)} Beat)")

    # --- Embed in both spaces (cached after first run) ---
    print("\n[1/3] CLAP embeddings...")
    clap = CLAPEmbedder()
    X_clap = l2_normalize(clap.embed_songs(paths))

    print("\n[2/3] MERT embeddings (cache hits)...")
    mert = MERTEmbedder(layer=MERT_LAYER)
    X_mert = l2_normalize(mert.embed_songs(paths))

    # Ensemble: concat the two unit-norm spaces with equal weight
    X_both = l2_normalize(np.hstack([X_mert, X_clap]))

    print("\n[3/3] Evaluating...")
    print(f"\n{'space':<22} | {'ARI':>6} | {'kNN@5':>5} | {'triplet':>7}")
    for name, X in [
        (f"MERT layer {MERT_LAYER}", X_mert),
        ("CLAP", X_clap),
        ("MERT+CLAP concat", X_both),
    ]:
        print(
            f"{name:<22} | {kmeans_ari(X, labels):+.3f} | "
            f"{knn_consistency(X, labels):.3f} | {triplet_accuracy(X, labels):.3f}"
        )

    # --- Zero-shot text vibe-check (no labels used anywhere) ---
    t_chill = clap.embed_text(CHILL_PROMPTS).mean(axis=0)
    t_beat = clap.embed_text(BEAT_PROMPTS).mean(axis=0)
    t_chill /= np.linalg.norm(t_chill) + 1e-8
    t_beat /= np.linalg.norm(t_beat) + 1e-8

    s_chill = X_clap @ t_chill
    s_beat = X_clap @ t_beat
    pred = (s_beat > s_chill).astype(int)  # 1 = beat
    acc = float((pred == labels).mean())
    print(f"\nzero-shot text vibe-check (CLAP, prompt ensembles, no labels):")
    print(f"accuracy vs playlist labels: {acc * 100:.0f}%  "
          f"(Chill: {(pred[labels == 0] == 0).mean() * 100:.0f}%, "
          f"Beat: {(pred[labels == 1] == 1).mean() * 100:.0f}%)")
    print(f"ARI of zero-shot split: {adjusted_rand_score(labels, pred):+.3f}")

    # Most confidently misfiled by text-vibe: top margin disagreements
    margin = s_beat - s_chill  # positive = reads as beat
    print("\nstrongest text-vibe disagreements with playlist labels:")
    wrong = np.where(pred != labels)[0]
    for i in sorted(wrong, key=lambda i: -abs(margin[i]))[:8]:
        direction = "reads as BEAT" if margin[i] > 0 else "reads as CHILL"
        print(f"  {margin[i]:+.3f}  [{'Chill' if labels[i] == 0 else 'Beat':>5}] {paths[i].stem}  ({direction})")

    # --- Per-track vibe demo on a few tracks ---
    t_vibes = clap.embed_text(VIBE_WORDS)
    demo_idx = list(range(0, len(paths), max(1, len(paths) // 6)))[:6]
    print("\nvibe demo (top text match per track):")
    for i in demo_idx:
        sims = t_vibes @ X_clap[i]
        best = int(np.argmax(sims))
        print(f"  {paths[i].stem:<55} -> {VIBE_WORDS[best]} ({sims[best]:+.3f})")


if __name__ == "__main__":
    main()
