"""Triplet eval — the known-answer test for embedding quality.

A triplet is (anchor, positive, negative): "anchor should sound closer to
positive than to negative." Unlike playlist clustering, these are judgments
the USER vouches for, so accuracy here measures the embedding space directly,
with no curatorial label noise.

Two modes:

  python triplet_eval.py suggest [out.json]
      Draft candidate triplets from METADATA ONLY (same-artist heuristics —
      never from the models being tested, to avoid circularity). Edit the
      draft: delete bad ones, fix pairings, add your own. Keep only triplets
      you can vouch for.

  python triplet_eval.py eval [triplets.json]
      Score every MERT layer (0-24, from cache), CLAP, and the MERT+CLAP
      ensemble against the vouched triplets. The best layer BY THIS METRIC
      is the one to trust for recommendations.

Track references are filename stems ("Artist - Title"), matched
case-insensitively against audio/*/; unresolved names are warned and skipped.
"""

import json
import sys
from pathlib import Path

import numpy as np

from chunk_analysis import find_audio
from classifier import l2_normalize
from embedder import MERTEmbedder

AUDIO_DIRS = [Path("audio/Chill"), Path("audio/Beat")]
DEFAULT_TRIPLETS = Path("triplets.json")


def catalog() -> dict[str, Path]:
    """Map lowercase filename stem -> path across all audio dirs."""
    tracks: dict[str, Path] = {}
    for d in AUDIO_DIRS:
        for p in find_audio(d):
            tracks[p.stem.lower()] = p
    return tracks


def artist_of(stem: str) -> str:
    return stem.split(" - ")[0].strip().lower()


def playlist_of(path: Path) -> str:
    return path.parent.name


def suggest(out_path: Path):
    """Draft candidate triplets from metadata only.

    Two difficulty tiers:
      cross-playlist: positive = same artist & playlist, negative = random
        track from the other playlist (tests coarse vibe separation)
      within-playlist: positive = same artist, negative = different artist
        in the SAME playlist (tests fine-grained structure)
    """
    rng = np.random.RandomState(7)
    tracks = catalog()
    stems = sorted(tracks)

    by_artist: dict[str, list[str]] = {}
    for s in stems:
        by_artist.setdefault(artist_of(s), []).append(s)
    multi = {a: ss for a, ss in by_artist.items() if len(ss) >= 2}

    triplets = []
    for artist, ss in sorted(multi.items()):
        anchor, positive = ss[0], ss[1]
        pl = playlist_of(tracks[anchor])
        cross = [s for s in stems if playlist_of(tracks[s]) != pl]
        within = [
            s for s in stems
            if playlist_of(tracks[s]) == pl and artist_of(s) != artist
        ]
        if cross:
            triplets.append({
                "anchor": tracks[anchor].stem,
                "positive": tracks[positive].stem,
                "negative": tracks[cross[rng.randint(len(cross))]].stem,
                "tier": "cross-playlist",
            })
        if within:
            triplets.append({
                "anchor": tracks[anchor].stem,
                "positive": tracks[positive].stem,
                "negative": tracks[within[rng.randint(len(within))]].stem,
                "tier": "within-playlist",
            })

    out_path.write_text(json.dumps(triplets, indent=2, ensure_ascii=False))
    print(f"Drafted {len(triplets)} candidate triplets -> {out_path}")
    print("EDIT THIS FILE: delete any triplet you can't personally vouch for,")
    print("fix pairings, and add your own. Then run: python triplet_eval.py eval")


def load_triplets(path: Path) -> list[dict]:
    triplets = json.loads(path.read_text())
    tracks = catalog()
    resolved = []
    for t in triplets:
        try:
            resolved.append({
                "a": tracks[t["anchor"].lower()],
                "p": tracks[t["positive"].lower()],
                "n": tracks[t["negative"].lower()],
                "tier": t.get("tier", "?"),
            })
        except KeyError as e:
            print(f"  [skip] unresolved track {e} in triplet {t}")
    return resolved


def evaluate(triplets_path: Path):
    triplets = load_triplets(triplets_path)
    if not triplets:
        print("No resolvable triplets."); return
    print(f"{len(triplets)} triplets loaded from {triplets_path}")

    paths = sorted({t[k] for t in triplets for k in ("a", "p", "n")})
    idx = {p: i for i, p in enumerate(paths)}

    def accuracy(X: np.ndarray) -> tuple[float, list[int]]:
        S = X @ X.T
        wrong = [
            j for j, t in enumerate(triplets)
            if S[idx[t["a"]], idx[t["p"]]] <= S[idx[t["a"]], idx[t["n"]]]
        ]
        return 1 - len(wrong) / len(triplets), wrong

    # MERT: load all-layer stacks once, score every layer
    mert = MERTEmbedder()
    stack = np.array([mert._embed_song_all_layers(p) for p in paths])
    print(f"\n{'space':<18} | {'triplet acc':>11}")
    results = {}
    for layer in range(MERTEmbedder.NUM_LAYERS):
        acc, _ = accuracy(l2_normalize(stack[:, layer]))
        results[f"MERT {layer}"] = acc
        print(f"MERT layer {layer:<7} | {acc * 100:10.1f}%")

    # CLAP + ensemble (uses the CLAP cache; embeds on miss)
    try:
        from clap_embedder import CLAPEmbedder
        X_clap = l2_normalize(CLAPEmbedder().embed_songs(paths))
        acc_clap, _ = accuracy(X_clap)
        results["CLAP"] = acc_clap
        print(f"{'CLAP':<18} | {acc_clap * 100:10.1f}%")
        best_layer = max(range(25), key=lambda l: results[f"MERT {l}"])
        X_best = l2_normalize(stack[:, best_layer])
        acc_both, wrong = accuracy(l2_normalize(np.hstack([X_best, X_clap])))
        results["ensemble"] = acc_both
        print(f"{'MERT+CLAP':<18} | {acc_both * 100:10.1f}%  (MERT layer {best_layer})")
    except Exception as e:
        print(f"CLAP unavailable ({e}); MERT-only results shown.")
        best_layer = max(range(25), key=lambda l: results[f"MERT {l}"])
        _, wrong = accuracy(l2_normalize(stack[:, best_layer]))

    print(f"\nbest: {max(results, key=results.get)} ({max(results.values()) * 100:.1f}%)")
    if wrong:
        print("\nfailed triplets (best space):")
        for j in wrong[:10]:
            t = triplets[j]
            print(f"  [{t['tier']}] {t['a'].stem}  ->  {t['p'].stem}  NOT over  {t['n'].stem}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    arg = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TRIPLETS
    if mode == "suggest":
        suggest(arg if arg != DEFAULT_TRIPLETS else Path("triplets_draft.json"))
    elif mode == "eval":
        evaluate(arg)
    else:
        print(__doc__)
