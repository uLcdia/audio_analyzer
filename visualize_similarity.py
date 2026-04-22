import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Set font to support CJK characters
mpl.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK JP"]
mpl.rcParams["axes.unicode_minus"] = False


def load_similarity_data(directory):
    """Load all similarity JSON files from the directory."""
    similarity_files = glob.glob(os.path.join(directory, "*.json"))

    all_data = {}
    for file_path in similarity_files:
        with open(file_path, "r", encoding="utf-8") as f:
            # filename = Path(file_path).stem.replace("_similarity", "")
            filename = Path(file_path).stem
            all_data[filename] = json.load(f)

    return all_data


def extract_metrics_and_tracks(similarity_data):
    """Extract available metrics and track names from the data."""
    tracks = set(similarity_data.keys())

    # Get metrics from the first comparison in the first track
    first_track = next(iter(similarity_data.values()))
    first_comparison = next(iter(first_track.values()))
    metrics = list(first_comparison.keys())

    # Add all compared tracks
    for track_data in similarity_data.values():
        for compared_track in track_data.keys():
            tracks.add(compared_track.replace(".json", ""))

    # Clean track names
    tracks = sorted([t.replace(".json", "") for t in tracks])

    return metrics, tracks


def create_similarity_matrix(similarity_data, tracks, metric):
    """Create a similarity matrix for a specific metric."""
    n = len(tracks)
    matrix = np.zeros((n, n))

    # Fill diagonal with 1.0 (self-similarity)
    np.fill_diagonal(matrix, 1.0)

    # Fill the matrix
    for i, track1 in enumerate(tracks):
        if track1 in similarity_data:
            for j, track2 in enumerate(tracks):
                if i != j:
                    # Try both with and without .json extension
                    track2_key = f"{track2}.json"
                    if track2_key in similarity_data[track1]:
                        matrix[i][j] = similarity_data[track1][track2_key][metric]

    return matrix


def create_custom_colormap():
    """Create a custom colormap from the specified gradient."""
    colors = ["#FBC02D", "#FFF176", "#C5E1A5", "#4DD0E1", "#0097A7"]
    positions = [0, 0.3, 0.5, 0.7, 1.00]

    # Create colormap
    cmap = LinearSegmentedColormap.from_list(
        "custom_similarity", list(zip(positions, colors))
    )
    return cmap


def plot_heatmap(matrix, tracks, metric, ax, no_ticks=False):
    """Plot a heatmap for a similarity matrix."""
    cmap = create_custom_colormap()
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Set ticks and labels unless excluded
    if not no_ticks:
        # Only show ticks if tracks are reasonable number, otherwise it crowds axes
        if len(tracks) < 100:
            ax.set_xticks(np.arange(len(tracks)))
            ax.set_yticks(np.arange(len(tracks)))
            ax.set_xticklabels(tracks, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(tracks, fontsize=8)
        else:
            # For huge datasets, just hide ticks or show indices to avoid overlap
            ax.set_xticks([])
            ax.set_yticks([])

    # Only add text annotations if the matrix is small enough to be readable
    if len(tracks) <= 30:
        for i in range(len(tracks)):
            for j in range(len(tracks)):
                # Use white text for darker backgrounds, black for lighter
                text_color = "white" if matrix[i, j] < 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.2f}",  # Reduced precision to 2 for space
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

    ax.set_title(f"{metric.capitalize()} Similarity", fontsize=12, fontweight="bold")

    return im


def plot_bar_comparison(similarity_data, tracks, metrics, ax, no_ticks=False):
    """Plot grouped bar chart or histogram comparing all metrics."""
    # Prepare data for all pairwise comparisons
    comparisons = []
    comparison_labels = []

    for i, track1 in enumerate(tracks):
        if track1 in similarity_data:
            for track2 in tracks:
                if track1 != track2:
                    track2_key = f"{track2}.json"
                    if track2_key in similarity_data[track1]:
                        comparisons.append(
                            [similarity_data[track1][track2_key][m] for m in metrics]
                        )
                        comparison_labels.append(f"{track1}\nvs\n{track2}")

    if not comparisons:
        return

    comparisons = np.array(comparisons)
    colors = ["#ff7f0e", "#2ca02c", "#1f77b4"]

    # Switch to Histogram if data is enormous
    if len(comparisons) > 50:
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax.hist(
                comparisons[:, i],
                bins=50,
                alpha=0.6,
                label=metric.capitalize(),
                color=color,
                density=True,
            )

        ax.set_xlabel("Similarity Score", fontweight="bold")
        ax.set_ylabel("Density (Frequency)", fontweight="bold")
        ax.set_title(
            "Distribution of Similarity Scores", fontsize=12, fontweight="bold"
        )
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(0, 1.0)

    else:
        # Original Bar Chart Logic for small datasets
        x = np.arange(len(comparison_labels))
        width = 0.25

        for i, (metric, color) in enumerate(zip(metrics, colors)):
            offset = width * (i - len(metrics) / 2 + 0.5)
            ax.bar(
                x + offset,
                comparisons[:, i],
                width,
                label=metric.capitalize(),
                color=color,
                alpha=0.8,
            )

        ax.set_xlabel("Track Comparisons", fontweight="bold")
        ax.set_ylabel("Similarity Score", fontweight="bold")
        ax.set_title(
            "Metric Comparison Across Track Pairs", fontsize=12, fontweight="bold"
        )
        # if not no_ticks:
        if False:
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_labels, rotation=0, ha="center", fontsize=8)
        ax.legend()
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)


def visualize_similarity(input_dir, output_path, no_ticks=False):
    """Main function to create similarity visualizations."""
    # Load data
    similarity_data = load_similarity_data(input_dir)

    if not similarity_data:
        print(f"No similarity files found in {input_dir}")
        return

    # Extract metrics and tracks
    metrics, tracks = extract_metrics_and_tracks(similarity_data)

    print(f"Found {len(tracks)} tracks: {', '.join(tracks)}")
    print(f"Found {len(metrics)} metrics: {', '.join(metrics)}")

    # Create figure with subplots
    n_metrics = len(metrics)
    fig = plt.figure(figsize=(16, 5 * ((n_metrics + 1) // 2)))

    # Create heatmaps for each metric (2 columns)
    for idx, metric in enumerate(metrics):
        ax = plt.subplot(2, 2, idx + 1)
        matrix = create_similarity_matrix(similarity_data, tracks, metric)
        im = plot_heatmap(matrix, tracks, metric, ax, no_ticks=no_ticks)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Similarity Score", rotation=270, labelpad=20)

    # Add comparison bar chart in the last position
    ax = plt.subplot(2, 2, 4)
    plot_bar_comparison(similarity_data, tracks, metrics, ax, no_ticks=no_ticks)

    plt.tight_layout()

    # Save figure
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    print(f"\nVisualization saved to: {output_path}")

    # Don't display in non-interactive mode
    # plt.show()


def main():
    """Command-line interface for visualizing music similarity data."""
    parser = argparse.ArgumentParser(
        description="Visualize music similarity data from JSON files using matplotlib",
        usage="%(prog)s input_dir output_file",
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Path to the directory containing similarity JSON files",
    )
    parser.add_argument(
        "output_file",
        type=str,
        help="Path to save the visualization (e.g., output.png)",
    )
    parser.add_argument(
        "--no-ticks",
        action="store_true",
        help="Exclude x and y ticks from heatmaps for large datasets",
    )

    args = parser.parse_args()

    # Validate input directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        return 1

    if not os.path.isdir(args.input_dir):
        print(f"Error: Input path is not a directory: {args.input_dir}")
        return 1

    # Create output directory if needed
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Run visualization
    visualize_similarity(args.input_dir, args.output_file, no_ticks=args.no_ticks)
    return 0


if __name__ == "__main__":
    exit(main())
