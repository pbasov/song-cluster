#!/usr/bin/env python3
"""Main pipeline for song classification using MERT embeddings."""

import argparse
import sys
from pathlib import Path

import numpy as np

from classifier import evaluate_clustering, print_results, visualize_tsne
from embedder import MERTEmbedder
from subsonic import SubsonicClient


def sanitize_filename(name: str) -> str:
    """Remove or replace characters invalid in filenames."""
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        name = name.replace(char, "_")
    return name


def download_playlist_songs(
    client: SubsonicClient,
    playlist_id: str,
    limit: int,
    output_dir: Path,
) -> list[tuple[Path, dict]]:
    """Download songs from a playlist, return list of (path, song_info) tuples."""
    songs = client.get_playlist_songs(playlist_id, limit=limit)
    print(f"  Found {len(songs)} songs (limited to {limit})")

    downloaded = []
    seen_names: set[str] = set()
    skipped_dupes = 0
    for song in songs:
        song_id = song.get("id")
        title = song.get("title", song_id)
        artist = song.get("artist", "Unknown")

        # Create safe filename
        safe_name = sanitize_filename(f"{artist} - {title}")
        suffix = song.get("suffix", "mp3")

        # Skip duplicate playlist entries (same track listed twice), so a song
        # never contributes two identical vectors to clustering/eval
        if safe_name in seen_names:
            skipped_dupes += 1
            continue
        seen_names.add(safe_name)

        # Check if already downloaded
        existing = list(output_dir.glob(f"{safe_name}.*"))
        if existing:
            print(f"    [exists] {safe_name}")
            downloaded.append((existing[0], song))
            continue

        print(f"    Downloading: {safe_name}")
        path = client.download_song(song_id, output_dir, f"{safe_name}.{suffix}")
        downloaded.append((path, song))

    if skipped_dupes:
        print(f"    [deduped] skipped {skipped_dupes} duplicate playlist entries")

    return downloaded


def interactive_select_playlists(client: SubsonicClient) -> tuple[str, str, str, str]:
    """Interactively select two playlists. Returns (id1, name1, id2, name2)."""
    playlists = client.get_playlists()

    print("\nAvailable playlists:")
    for i, p in enumerate(playlists):
        print(f"  [{i}] {p.get('name')} ({p.get('songCount', 0)} songs) - {p.get('id')}")

    print()
    idx1 = int(input("Select first playlist (number): "))
    idx2 = int(input("Select second playlist (number): "))

    p1, p2 = playlists[idx1], playlists[idx2]
    return p1["id"], p1["name"], p2["id"], p2["name"]


def run_pipeline(
    playlist1_id: str,
    playlist2_id: str,
    playlist1_name: str = "Playlist A",
    playlist2_name: str = "Playlist B",
    songs_per_playlist: int = 10,
    audio_dir: Path = Path("audio"),
    visualize: bool = True,
    layer: int = 23,
):
    """Run the full classification pipeline."""
    client = SubsonicClient()
    embedder = MERTEmbedder(layer=layer)

    audio_dir.mkdir(parents=True, exist_ok=True)

    # Download songs from both playlists
    print(f"\n[1/4] Fetching songs from '{playlist1_name}'...")
    dir1 = audio_dir / sanitize_filename(playlist1_name)
    songs1 = download_playlist_songs(client, playlist1_id, songs_per_playlist, dir1)

    print(f"\n[2/4] Fetching songs from '{playlist2_name}'...")
    dir2 = audio_dir / sanitize_filename(playlist2_name)
    songs2 = download_playlist_songs(client, playlist2_id, songs_per_playlist, dir2)

    # Embed all songs
    print("\n[3/4] Generating MERT embeddings...")
    all_paths = [path for path, _ in songs1] + [path for path, _ in songs2]
    embeddings = embedder.embed_songs(all_paths)

    # Create ground truth labels (0 for playlist1, 1 for playlist2)
    labels = np.array([0] * len(songs1) + [1] * len(songs2))

    # Cluster and evaluate
    print("\n[4/4] Clustering and evaluating...")
    results = evaluate_clustering(
        embeddings,
        labels,
        playlist_names=(playlist1_name, playlist2_name),
    )
    print_results(results)

    # Optional visualization
    if visualize:
        safe_name1 = sanitize_filename(playlist1_name)
        safe_name2 = sanitize_filename(playlist2_name)
        output_path = Path("results") / f"tsne_{safe_name1}_vs_{safe_name2}.png"
        visualize_tsne(
            embeddings,
            labels,
            results["predicted"],
            (playlist1_name, playlist2_name),
            output_path=output_path,
            ari=results["ari"],
            accuracy=results["accuracy"],
            subtitle=f"MERT layer {layer} · n={len(labels)}",
        )

    return results


def run_sweep(
    playlist1_id: str,
    playlist2_id: str,
    playlist1_name: str,
    playlist2_name: str,
    songs_per_playlist: int,
    audio_dir: Path,
    layers=None,
):
    """Embed once (caching all layers), then evaluate every layer's ARI.

    This is the payoff of not averaging layers: after the first pass populates
    the cache, each layer is a cache hit, so the whole sweep is nearly free.
    """
    if layers is None:
        layers = range(MERTEmbedder.NUM_LAYERS)

    client = SubsonicClient()
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/3] Fetching '{playlist1_name}'...")
    dir1 = audio_dir / sanitize_filename(playlist1_name)
    songs1 = download_playlist_songs(client, playlist1_id, songs_per_playlist, dir1)

    print(f"\n[2/3] Fetching '{playlist2_name}'...")
    dir2 = audio_dir / sanitize_filename(playlist2_name)
    songs2 = download_playlist_songs(client, playlist2_id, songs_per_playlist, dir2)

    all_paths = [path for path, _ in songs1] + [path for path, _ in songs2]
    all_labels = [0] * len(songs1) + [1] * len(songs2)

    print("\n[3/3] Sweeping layers (first layer embeds, rest are cache hits)...")
    embedder = MERTEmbedder()

    # Pre-embed once with per-song error handling so one corrupt/short file
    # can't abort the whole sweep. Failures are dropped from paths AND labels
    # together to keep them aligned.
    ok_paths: list[Path] = []
    ok_labels: list[int] = []
    for path, label in zip(all_paths, all_labels):
        try:
            embedder._embed_song_all_layers(path)
        except Exception as e:
            print(f"    [skip] {path.name}: {e}")
            continue
        ok_paths.append(path)
        ok_labels.append(label)
    labels = np.array(ok_labels)
    if len(ok_paths) < len(all_paths):
        print(f"  Embedded {len(ok_paths)}/{len(all_paths)} songs ({len(all_paths) - len(ok_paths)} skipped)")

    scored = []
    for layer in layers:
        embedder.layer = layer
        embeddings = embedder.embed_songs(ok_paths)
        res = evaluate_clustering(embeddings, labels, (playlist1_name, playlist2_name))
        scored.append((layer, res["ari"], res["accuracy"]))
        print(f"  layer {layer:2d}: ARI={res['ari']:+.3f}  acc={res['accuracy'] * 100:3.0f}%")

    best = max(scored, key=lambda r: r[1])
    print(f"\nBest layer by ARI: {best[0]} (ARI={best[1]:+.3f}, acc={best[2] * 100:.0f}%)")
    print("Re-run without --sweep and with --layer <n> to visualize the winner.")
    return scored


def main():
    parser = argparse.ArgumentParser(
        description="Classify songs from two playlists using MERT embeddings"
    )
    parser.add_argument("--playlist1", "-p1", help="First playlist ID")
    parser.add_argument("--playlist2", "-p2", help="Second playlist ID")
    parser.add_argument("--name1", "-n1", default="Playlist A", help="Name for first playlist")
    parser.add_argument("--name2", "-n2", default="Playlist B", help="Name for second playlist")
    parser.add_argument(
        "--songs", "-s", type=int, default=10, help="Number of songs per playlist (default: 10)"
    )
    parser.add_argument(
        "--audio-dir", "-a", type=Path, default=Path("audio"), help="Directory for audio files"
    )
    parser.add_argument(
        "--no-viz", action="store_true", help="Skip t-SNE visualization"
    )
    parser.add_argument(
        "--layer", type=int, default=23,
        help="MERT hidden layer to use, 0-24 (default: 23, best on Chill/Beat sweep; use --sweep to pick for your data)",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Embed once and report ARI for every layer (cheap; picks best layer)",
    )
    parser.add_argument(
        "--list", "-l", action="store_true", help="List available playlists and exit"
    )

    args = parser.parse_args()

    # List playlists mode
    if args.list:
        from subsonic import list_playlists
        list_playlists()
        return

    # Get playlist IDs
    if args.playlist1 and args.playlist2:
        playlist1_id, playlist1_name = args.playlist1, args.name1
        playlist2_id, playlist2_name = args.playlist2, args.name2
    else:
        # Interactive mode
        client = SubsonicClient()
        playlist1_id, playlist1_name, playlist2_id, playlist2_name = interactive_select_playlists(
            client
        )

    # Layer sweep mode: embed once, score every layer, pick the best
    if args.sweep:
        run_sweep(
            playlist1_id=playlist1_id,
            playlist2_id=playlist2_id,
            playlist1_name=playlist1_name,
            playlist2_name=playlist2_name,
            songs_per_playlist=args.songs,
            audio_dir=args.audio_dir,
        )
        return

    # Run pipeline
    run_pipeline(
        playlist1_id=playlist1_id,
        playlist2_id=playlist2_id,
        playlist1_name=playlist1_name,
        playlist2_name=playlist2_name,
        songs_per_playlist=args.songs,
        audio_dir=args.audio_dir,
        visualize=not args.no_viz,
        layer=args.layer,
    )


if __name__ == "__main__":
    main()
