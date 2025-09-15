import argparse
import json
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
    # Handle lists/arrays by reducing to mean value
    if isinstance(val1, (list, np.ndarray)):
        val1 = float(np.mean(val1))
    else:
        val1 = float(val1)
    if isinstance(val2, (list, np.ndarray)):
        val2 = float(np.mean(val2))
    else:
        val2 = float(val2)
    denom = max(abs(val1), abs(val2), max_range)
    return 1.0 - (abs(val1 - val2) / denom)

def main():
    parser = argparse.ArgumentParser(description="Calculate weighted music similarity between two compressed audio feature JSON files.")
    parser.add_argument("file1", type=str, help="Path to first compressed feature JSON file")
    parser.add_argument("file2", type=str, help="Path to second compressed feature JSON file")
    args = parser.parse_args()

    with open(args.file1, "r") as f1:
        data1 = json.load(f1)
    with open(args.file2, "r") as f2:
        data2 = json.load(f2)

    features1 = data1["features"]
    features2 = data2["features"]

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
        final_score = weighted_sim / total_weight
    else:
        final_score = 0.0

    print(f"Weighted similarity score: {final_score:.4f}")

if __name__ == "__main__":
    main()