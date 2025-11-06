import argparse
import json
import os
import glob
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

def calculate_similarity(features1, features2):
    weighted_sim = 0.0
    total_weight = 0.0
    for feat, meta in FEATURES.items():
        if feat not in features1 or feat not in features2:
            continue
        weight = meta["weight"]
        total_weight += weight
        if meta["type"] == "vector":
            sim = cosine_sim(features1[feat], features2[feat])
        else:
            sim = normalized_diff(features1[feat], features2[feat])
        weighted_sim += sim * weight

    if total_weight > 0:
        return weighted_sim / total_weight
    return 0.0

def main():
    parser = argparse.ArgumentParser(description="Calculate pairwise similarity for all JSON files in a directory.")
    parser.add_argument("input_dir", type=str, help="Path to the input directory containing feature JSON files.")
    parser.add_argument("output_dir", type=str, help="Path to the output directory to save the similarity matrix.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    json_files = glob.glob(os.path.join(args.input_dir, '*.json'))

    file_features = {}
    for file_path in json_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            file_features[os.path.basename(file_path)] = data["features"]

    similarity_matrix = {}
    for file1, file2 in combinations(file_features.keys(), 2):
        score = calculate_similarity(file_features[file1], file_features[file2])
        if file1 not in similarity_matrix:
            similarity_matrix[file1] = {}
        if file2 not in similarity_matrix:
            similarity_matrix[file2] = {}
        similarity_matrix[file1][file2] = score
        similarity_matrix[file2][file1] = score

    output_path = os.path.join(args.output_dir, 'similarity_matrix.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(similarity_matrix, f, indent=4)

    print(f"Similarity matrix saved to {output_path}")

if __name__ == "__main__":
    main()