"""Clustering and evaluation for song embeddings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization. Idempotent on already-unit vectors.

    Ensures clustering/geometry depends on direction (musical similarity), not
    magnitude (loudness/energy). See Principle 1 in the design notes.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-8)


def cluster_embeddings(embeddings: np.ndarray, k: int = 2) -> np.ndarray:
    """Run K-means clustering on embeddings (L2-normalized first)."""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    return kmeans.fit_predict(l2_normalize(embeddings))


def optimal_accuracy(predicted: np.ndarray, ground_truth: np.ndarray) -> tuple[int, int]:
    """
    Calculate accuracy with optimal cluster-to-label alignment.
    Returns (correct_count, total_count).
    """
    # For k=2, just check both possible alignments
    direct_match = np.sum(predicted == ground_truth)
    flipped_match = np.sum((1 - predicted) == ground_truth)
    correct = max(direct_match, flipped_match)
    return correct, len(ground_truth)


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: np.ndarray,
    playlist_names: tuple[str, str] = ("Playlist A", "Playlist B"),
) -> dict:
    """
    Cluster embeddings and evaluate against ground truth labels.

    Args:
        embeddings: (n_songs, 1024) array of song embeddings
        labels: (n_songs,) array of ground truth labels (0 or 1)
        playlist_names: Names of the two playlists for display

    Returns:
        Dictionary with metrics and cluster assignments
    """
    # Run clustering
    predicted = cluster_embeddings(embeddings, k=2)

    # Calculate metrics
    ari = adjusted_rand_score(labels, predicted)
    correct, total = optimal_accuracy(predicted, labels)
    accuracy = correct / total

    # Count cluster composition
    cluster_composition = {}
    for cluster_id in [0, 1]:
        cluster_mask = predicted == cluster_id
        from_playlist_0 = np.sum((labels == 0) & cluster_mask)
        from_playlist_1 = np.sum((labels == 1) & cluster_mask)
        cluster_composition[cluster_id] = (from_playlist_0, from_playlist_1)

    return {
        "ari": ari,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "predicted": predicted,
        "cluster_composition": cluster_composition,
        "playlist_names": playlist_names,
    }


def print_results(results: dict):
    """Print clustering results in formatted output."""
    print("\n=== Clustering Results ===")
    print(f"Adjusted Rand Index (ARI): {results['ari']:.2f}    # -1 to 1, higher = better match")
    print(
        f"Accuracy: {results['correct']}/{results['total']} "
        f"({results['accuracy']*100:.0f}%)              # after optimal cluster-label alignment"
    )
    print()

    name_a, name_b = results["playlist_names"]
    for cluster_id, (from_a, from_b) in results["cluster_composition"].items():
        print(f"Cluster {cluster_id}: {from_a} from {name_a}, {from_b} from {name_b}")


def visualize_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    predicted: np.ndarray,
    playlist_names: tuple[str, str],
    output_path: Path | str = "results/tsne.png",
    ari: float | None = None,
    accuracy: float | None = None,
    subtitle: str | None = None,
):
    """Create t-SNE visualization and save to file.

    If ari/accuracy are given they are rendered in the figure title so the plot
    is self-contained. subtitle carries extra context (e.g. layer, n).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reduce to 2D (normalize first, same as clustering)
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(embeddings) - 1))
    coords = tsne.fit_transform(l2_normalize(embeddings))

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot ground truth
    colors_gt = ["#2ecc71" if l == 0 else "#e74c3c" for l in labels]
    ax1.scatter(coords[:, 0], coords[:, 1], c=colors_gt, s=100, alpha=0.7, edgecolors="black")
    ax1.set_title("Ground Truth (Playlist Labels)")
    ax1.set_xlabel("t-SNE 1")
    ax1.set_ylabel("t-SNE 2")

    # Add legend for ground truth
    from matplotlib.patches import Patch

    legend_gt = [
        Patch(facecolor="#2ecc71", label=playlist_names[0]),
        Patch(facecolor="#e74c3c", label=playlist_names[1]),
    ]
    ax1.legend(handles=legend_gt, loc="best")

    # Plot predicted clusters
    colors_pred = ["#3498db" if p == 0 else "#9b59b6" for p in predicted]
    ax2.scatter(coords[:, 0], coords[:, 1], c=colors_pred, s=100, alpha=0.7, edgecolors="black")
    ax2.set_title("Predicted Clusters (K-means)")
    ax2.set_xlabel("t-SNE 1")
    ax2.set_ylabel("t-SNE 2")

    # Add legend for predicted
    legend_pred = [
        Patch(facecolor="#3498db", label="Cluster 0"),
        Patch(facecolor="#9b59b6", label="Cluster 1"),
    ]
    ax2.legend(handles=legend_pred, loc="best")

    # Self-contained title: playlists + optional layer/n context + metrics
    title_bits = [f"{playlist_names[0]} vs {playlist_names[1]}"]
    if subtitle:
        title_bits.append(subtitle)
    metric_bits = []
    if ari is not None:
        metric_bits.append(f"ARI = {ari:+.2f}")
    if accuracy is not None:
        metric_bits.append(f"accuracy = {accuracy * 100:.0f}%")
    if metric_bits:
        title_bits.append("   ".join(metric_bits))
    fig.suptitle("      —      ".join(title_bits), fontsize=13, y=0.99)

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nt-SNE visualization saved to: {output_path}")


if __name__ == "__main__":
    # Demo with random data
    np.random.seed(42)

    # Simulate two clusters
    cluster_0 = np.random.randn(10, 1024) + np.array([1] * 1024)
    cluster_1 = np.random.randn(10, 1024) + np.array([-1] * 1024)
    embeddings = np.vstack([cluster_0, cluster_1])
    labels = np.array([0] * 10 + [1] * 10)

    results = evaluate_clustering(embeddings, labels, ("Cluster A", "Cluster B"))
    print_results(results)
