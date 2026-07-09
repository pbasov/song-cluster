"""Chunk-level analysis - keep all chunks, don't pool to song level."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

from embedder import MERTEmbedder


def embed_songs_keep_chunks(embedder: MERTEmbedder, audio_paths: list[Path]) -> list[tuple[Path, list[np.ndarray]]]:
    """Embed songs but return all chunks, not pooled."""
    results = []
    for path in audio_paths:
        print(f"  Processing {path.name}...")
        audio = embedder.load_audio(path)
        chunks = embedder.chunk_audio(audio)

        chunk_embeddings = []
        for chunk in chunks:
            emb = embedder.embed_chunk(chunk)
            chunk_embeddings.append(emb)

        results.append((path, chunk_embeddings))
    return results


def run_chunk_analysis(
    playlist1_dir: Path,
    playlist2_dir: Path,
    playlist1_name: str = "Playlist A",
    playlist2_name: str = "Playlist B",
):
    """Run clustering on all chunks from two playlists."""
    embedder = MERTEmbedder()

    songs1 = sorted(playlist1_dir.glob("*.ogg"))
    songs2 = sorted(playlist2_dir.glob("*.ogg"))

    print(f"\nProcessing {playlist1_name} ({len(songs1)} songs)...")
    results1 = embed_songs_keep_chunks(embedder, songs1)

    print(f"\nProcessing {playlist2_name} ({len(songs2)} songs)...")
    results2 = embed_songs_keep_chunks(embedder, songs2)

    # Flatten all chunks with metadata
    all_chunks = []
    chunk_labels = []  # 0 = playlist1, 1 = playlist2
    chunk_songs = []   # which song each chunk came from

    for path, chunks in results1:
        for chunk_emb in chunks:
            all_chunks.append(chunk_emb)
            chunk_labels.append(0)
            chunk_songs.append(path.stem)

    for path, chunks in results2:
        for chunk_emb in chunks:
            all_chunks.append(chunk_emb)
            chunk_labels.append(1)
            chunk_songs.append(path.stem)

    all_chunks = np.array(all_chunks)
    chunk_labels = np.array(chunk_labels)

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"  From {playlist1_name}: {np.sum(chunk_labels == 0)}")
    print(f"  From {playlist2_name}: {np.sum(chunk_labels == 1)}")

    # Cluster all chunks
    print("\nClustering...")
    predicted = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(all_chunks)

    # Metrics
    ari = adjusted_rand_score(chunk_labels, predicted)
    direct = np.sum(predicted == chunk_labels)
    flipped = np.sum((1 - predicted) == chunk_labels)
    correct = max(direct, flipped)

    print(f"\n=== Chunk-Level Clustering Results ===")
    print(f"Adjusted Rand Index (ARI): {ari:.2f}")
    print(f"Accuracy: {correct}/{len(chunk_labels)} ({100*correct/len(chunk_labels):.0f}%)")

    # Cluster composition
    if flipped > direct:
        predicted = 1 - predicted

    for cluster_id in [0, 1]:
        mask = predicted == cluster_id
        from_1 = np.sum((chunk_labels == 0) & mask)
        from_2 = np.sum((chunk_labels == 1) & mask)
        print(f"\nCluster {cluster_id}: {from_1} chunks from {playlist1_name}, {from_2} from {playlist2_name}")

    # t-SNE visualization
    print("\nRunning t-SNE (this may take a moment with many chunks)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    coords = tsne.fit_transform(all_chunks)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Ground truth
    colors_gt = ["#2ecc71" if l == 0 else "#e74c3c" for l in chunk_labels]
    ax1.scatter(coords[:, 0], coords[:, 1], c=colors_gt, s=15, alpha=0.5)
    ax1.set_title(f"Ground Truth (Playlist Labels) - {len(all_chunks)} chunks")
    ax1.set_xlabel("t-SNE 1")
    ax1.set_ylabel("t-SNE 2")
    ax1.legend(handles=[
        Patch(facecolor="#2ecc71", label=playlist1_name),
        Patch(facecolor="#e74c3c", label=playlist2_name),
    ])

    # Predicted
    colors_pred = ["#3498db" if p == 0 else "#9b59b6" for p in predicted]
    ax2.scatter(coords[:, 0], coords[:, 1], c=colors_pred, s=15, alpha=0.5)
    ax2.set_title("Predicted Clusters (K-means)")
    ax2.set_xlabel("t-SNE 1")
    ax2.set_ylabel("t-SNE 2")
    ax2.legend(handles=[
        Patch(facecolor="#3498db", label="Cluster 0"),
        Patch(facecolor="#9b59b6", label="Cluster 1"),
    ])

    plt.tight_layout()

    safe1 = playlist1_name.replace(" ", "_")
    safe2 = playlist2_name.replace(" ", "_")
    output_path = Path("results") / f"tsne_chunks_{safe1}_vs_{safe2}.png"
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nVisualization saved to: {output_path}")

    return all_chunks, chunk_labels, predicted, chunk_songs


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 5:
        dir1, name1, dir2, name2 = sys.argv[1:5]
        run_chunk_analysis(Path(dir1), Path(dir2), name1, name2)
    else:
        # Default: SOAD vs Blues
        run_chunk_analysis(
            Path("audio/SOAD"), Path("audio/Blues"),
            "SOAD", "Blues"
        )
