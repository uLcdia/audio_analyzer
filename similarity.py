import argparse
import glob
import json
import os
from itertools import combinations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

"""
Selected features and weights for music similarity:
- essential_mfcc_segment_mean (vector): 0.25
- chroma_strength (vector): 0.20
- key_signature (scalar): 0.15
- tempo_bpm (scalar): 0.15
- energy_mean (scalar): 0.10
- spectral_centroid_mean (scalar): 0.075
- spectral_bandwidth_mean (scalar): 0.075
Vectors use cosine similarity; scalars use normalized difference.
"""

FEATURES = {
    "essential_mfcc_segment_mean": {"type": "vector", "weight": 0.25},
    "chroma_strength": {"type": "vector", "weight": 0.20},
    "key_signature": {"type": "scalar", "weight": 0.15},
    "tempo_bpm": {"type": "scalar", "weight": 0.15},
    "energy_mean": {"type": "scalar", "weight": 0.10},
    "spectral_centroid_mean": {"type": "scalar", "weight": 0.075},
    "spectral_bandwidth_mean": {"type": "scalar", "weight": 0.075},
}


def cosine_sim(vec1, vec2):
    vec1 = np.array(vec1).reshape(1, -1)
    vec2 = np.array(vec2).reshape(1, -1)
    return float(cosine_similarity(vec1, vec2)[0, 0])


def pearson_corr(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    # Check for empty vectors
    if vec1.size == 0 or vec2.size == 0:
        return 0.0  # Return 0 similarity for empty vectors

    # Check for insufficient data points
    if vec1.size < 2 or vec2.size < 2:
        return 0.0  # Pearson correlation is undefined for <2 data points

    # Check for zero variance
    if np.std(vec1) == 0 or np.std(vec2) == 0:
        return 0.0  # Return 0 similarity for constant vectors

    return float(np.corrcoef(vec1, vec2)[0, 1])


def euclidean_dist(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return float(np.linalg.norm(vec1 - vec2))


def normalized_diff(val1, val2, max_range=1.0):
    if isinstance(val1, (list, np.ndarray)):
        val1 = float(np.mean(val1))
    else:
        val1 = float(val1)
    if isinstance(val2, (list, np.ndarray)):
        val2 = float(np.mean(val2))
    else:
        val2 = float(val2)
    denom = max(abs(val1), abs(val2), max_range)
    if denom == 0:
        return 1.0 if val1 == val2 else 0.0
    return 1.0 - (abs(val1 - val2) / denom)


def calculate_similarity(features1, features2, metrics=["cosine"]):
    """Calculate similarity using specified metrics.

    Args:
        features1: First feature set
        features2: Second feature set
        metrics: List of metrics to calculate ('cosine', 'pearson', 'euclidean', or 'all')

    Returns:
        Dict mapping metric names to similarity scores
    """
    # Handle 'all' case
    if metrics == "all" or (isinstance(metrics, list) and "all" in metrics):
        metrics = ["cosine", "pearson", "euclidean"]

    # Initialize accumulators
    metric_sims = {m: 0.0 for m in metrics}
    metric_weights = {m: 0.0 for m in metrics}

    for feat, meta in FEATURES.items():
        if feat not in features1 or feat not in features2:
            continue

        weight = meta["weight"]
        value1 = features1[feat]
        value2 = features2[feat]

        # Handle scalar features (same for all metrics)
        if meta["type"] != "vector":
            sim = normalized_diff(value1, value2)
            for metric in metrics:
                metric_sims[metric] += sim * weight
                metric_weights[metric] += weight
            continue

        # Handle vector features (different for each metric)
        vec1 = np.array(value1)
        vec2 = np.array(value2)

        for metric in metrics:
            if metric == "cosine":
                sim = cosine_sim(vec1, vec2)
            elif metric == "pearson":
                sim = pearson_corr(vec1, vec2)
            elif metric == "euclidean":
                dist = euclidean_dist(vec1, vec2)
                # Convert distance to similarity score (0-1)
                sim = 1 / (1 + dist) if dist != 0 else 1.0
            else:
                continue

            metric_sims[metric] += sim * weight
            metric_weights[metric] += weight

    # Calculate final scores
    results = {}
    for metric in metrics:
        total_weight = metric_weights[metric]
        if total_weight > 0:
            results[metric] = metric_sims[metric] / total_weight
        else:
            results[metric] = 0.0

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Calculate pairwise similarity for all JSON files in a directory.",
        usage="%(prog)s input_dir output_dir [--metrics METRICS [METRICS ...]]",
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Path to the input directory containing feature JSON files.",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="Path to the output directory to save the similarity matrix.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["cosine"],
        help="Similarity metrics to calculate (cosine, pearson, euclidean, or all). Use 'all' to calculate all metrics.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    json_files = glob.glob(os.path.join(args.input_dir, "*.json"))

    file_features = {}
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            file_features[os.path.basename(file_path)] = data["features"]

    # Initialize similarity data for each file
    similarity_data = {file: {} for file in file_features.keys()}

    # Calculate pairwise similarities
    for file1, file2 in combinations(file_features.keys(), 2):
        scores = calculate_similarity(
            file_features[file1], file_features[file2], metrics=args.metrics
        )

        # Store scores in both directions
        similarity_data[file1][file2] = scores
        similarity_data[file2][file1] = scores

    # Save one JSON file per input feature file
    saved_files = []
    for filename, similarities in similarity_data.items():
        # Create output filename based on input filename
        base_name = os.path.splitext(filename)[0]
        output_filename = f"{base_name}.json"
        output_path = os.path.join(args.output_dir, output_filename)

        # Write similarity data for this file
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(similarities, f, indent=4)

        saved_files.append(output_filename)

    print(f"Saved {len(saved_files)} similarity files to {args.output_dir}")
    for filename in sorted(saved_files):
        print(f"  - {filename}")


if __name__ == "__main__":
    main()
