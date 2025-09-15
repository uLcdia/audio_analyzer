"""
Practical Examples for Compressed Audio Features

This script demonstrates various use cases for the compressed audio features module,
showing how to use the features for different applications like classification,
similarity analysis, and general audio analysis.
"""

import numpy as np
import os
import logging
from typing import List, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from .comprehensive_extractor import ComprehensiveCompressedExtractor

logger = logging.getLogger(__name__)


def demo_essential_features(audio_path: str) -> None:
    """
    Demonstrate extraction of essential compressed features.

    Args:
        audio_path (str): Path to audio file
    """
    print("\n=== Essential Features Demo ===")

    extractor = ComprehensiveCompressedExtractor()

    try:
        # Extract essential features with different compression levels
        from typing import cast, Literal

        for level in ['light', 'medium', 'heavy']:
            features = extractor.extract_essential_features(
                audio_path=audio_path,
                compression_level=cast(Literal['light', 'medium', 'heavy'], level)
            )

            vector = extractor.get_feature_vector(features)

            print(f"\n{level.upper()} Compression:")
            print(f"  Features: {len(features)} items")
            print(f"  Vector size: {len(vector)} dimensions")
            print(f"  Key features:")
            print(f"    Tempo: {features.get('tempo_bpm', 'N/A'):.1f} BPM")
            print(f"    Category: {features.get('tempo_category', 'N/A')}")
            print(f"    Key: {features.get('key_signature', 'N/A')}")
            print(f"    Energy: {features.get('energy_mean', 'N/A'):.3f}")

    except Exception as e:
        print(f"Error in essential features demo: {e}")


def demo_classification_pipeline(audio_paths: List[str], labels: List[str]) -> None:
    """
    Demonstrate using compressed features for classification.

    Args:
        audio_paths (List[str]): List of audio file paths
        labels (List[str]): Corresponding labels for each audio file
    """
    print("\n=== Classification Pipeline Demo ===")

    if len(audio_paths) != len(labels):
        print("Error: Number of audio paths must match number of labels")
        return

    extractor = ComprehensiveCompressedExtractor()

    try:
        # Extract features for all files
        feature_vectors = []
        valid_labels = []

        for i, (audio_path, label) in enumerate(zip(audio_paths, labels)):
            try:
                print(f"Processing {i+1}/{len(audio_paths)}: {os.path.basename(audio_path)}")

                features = extractor.extract_classification_features(
                    audio_path=audio_path,
                    compression_level='medium'
                )

                vector = extractor.get_feature_vector(features)
                if len(vector) > 0:
                    feature_vectors.append(vector)
                    valid_labels.append(label)

            except Exception as e:
                print(f"  Error processing {audio_path}: {e}")
                continue

        if len(feature_vectors) < 2:
            print("Need at least 2 valid audio files for classification demo")
            return

        # Convert to numpy array
        X = np.array(feature_vectors)
        print(f"\nFeature matrix shape: {X.shape}")

        # Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        print(f"Features normalized (mean=0, std=1)")

        # Apply PCA for dimensionality reduction
        pca = PCA(n_components=min(10, X.shape[1], X.shape[0]-1))
        X_pca = pca.fit_transform(X_scaled)
        print(f"PCA applied: {X.shape[1]} → {X_pca.shape[1]} dimensions")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_[:3]}")

        # Show feature importance (correlation with first PC)
        feature_importance = np.abs(pca.components_[0])
        top_features = np.argsort(feature_importance)[-5:]
        print(f"Most important features (PC1): {top_features}")

        # Classification would go here with actual labels
        print(f"Ready for classification with {len(valid_labels)} samples")
        print(f"Labels: {set(valid_labels)}")

    except Exception as e:
        print(f"Error in classification demo: {e}")


def demo_similarity_analysis(audio_paths: List[str]) -> None:
    """
    Demonstrate audio similarity analysis using compressed features.

    Args:
        audio_paths (List[str]): List of audio file paths
    """
    print("\n=== Similarity Analysis Demo ===")

    if len(audio_paths) < 2:
        print("Need at least 2 audio files for similarity analysis")
        return

    extractor = ComprehensiveCompressedExtractor()

    try:
        # Extract similarity features for all files
        features_list = []
        file_names = []

        for audio_path in audio_paths:
            try:
                print(f"Processing: {os.path.basename(audio_path)}")

                features = extractor.extract_similarity_features(
                    audio_path=audio_path,
                    compression_level='heavy'  # Most compressed for similarity
                )

                vector = extractor.get_feature_vector(features)
                if len(vector) > 0:
                    features_list.append(vector)
                    file_names.append(os.path.basename(audio_path))

            except Exception as e:
                print(f"  Error: {e}")
                continue

        if len(features_list) < 2:
            print("Need at least 2 valid feature vectors for similarity analysis")
            return

        # Convert to numpy array and normalize
        X = np.array(features_list)
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X)

        # Compute similarity matrix
        similarity_matrix = cosine_similarity(X_normalized)

        print(f"\nSimilarity Matrix ({len(file_names)}x{len(file_names)}):")
        print("Files:", file_names)

        # Print similarity matrix with file names
        for i, name_i in enumerate(file_names):
            print(f"\n{name_i}:")
            for j, name_j in enumerate(file_names):
                if i != j:  # Skip self-similarity
                    sim = similarity_matrix[i, j]
                    print(f"  vs {name_j}: {sim:.3f}")

        # Find most similar pair
        max_sim = -1
        best_pair = None
        for i in range(len(file_names)):
            for j in range(i+1, len(file_names)):
                sim = similarity_matrix[i, j]
                if sim > max_sim:
                    max_sim = sim
                    best_pair = (file_names[i], file_names[j])

        if best_pair:
            print(f"\nMost similar pair: {best_pair[0]} ↔ {best_pair[1]} (similarity: {max_sim:.3f})")

    except Exception as e:
        print(f"Error in similarity analysis demo: {e}")


def demo_feature_comparison(audio_path: str) -> None:
    """
    Compare different types of compressed features on the same audio file.

    Args:
        audio_path (str): Path to audio file
    """
    print("\n=== Feature Type Comparison Demo ===")

    extractor = ComprehensiveCompressedExtractor()

    try:
        print(f"Analyzing: {os.path.basename(audio_path)}")

        # Extract different types of features
        feature_types = {
            'Essential': extractor.extract_essential_features,
            'Classification': extractor.extract_classification_features,
            'Similarity': extractor.extract_similarity_features,
        }

        results = {}

        for name, extract_func in feature_types.items():
            try:
                features = extract_func(audio_path=audio_path, compression_level='medium')
                vector = extractor.get_feature_vector(features)

                results[name] = {
                    'features': features,
                    'vector': vector,
                    'size': len(vector)
                }

                print(f"\n{name} Features:")
                print(f"  Dictionary items: {len(features)}")
                print(f"  Vector size: {len(vector)}")
                print(f"  Vector range: [{vector.min():.3f}, {vector.max():.3f}]")

                # Show sample features
                sample_keys = list(features.keys())[:5]
                for key in sample_keys:
                    value = features[key]
                    if isinstance(value, (int, float)):
                        print(f"    {key}: {value:.3f}")
                    elif isinstance(value, str):
                        print(f"    {key}: {value}")
                    else:
                        print(f"    {key}: {type(value).__name__}")

            except Exception as e:
                print(f"  Error extracting {name} features: {e}")
                continue

        # Compare vector sizes
        if len(results) > 1:
            print(f"\nVector Size Comparison:")
            for name, data in results.items():
                print(f"  {name}: {data['size']} dimensions")

    except Exception as e:
        print(f"Error in feature comparison demo: {e}")


def demo_temporal_resolution_effects(audio_path: str) -> None:
    """
    Demonstrate the effect of different temporal resolutions on compressed features.

    Args:
        audio_path (str): Path to audio file
    """
    print("\n=== Temporal Resolution Effects Demo ===")

    extractor = ComprehensiveCompressedExtractor()

    try:
        print(f"Analyzing: {os.path.basename(audio_path)}")

        # Test different temporal resolutions
        resolutions = [0.5, 1.0, 2.0, 4.0]  # seconds

        for resolution in resolutions:
            try:
                features = extractor.extract_all_compressed_features(
                    audio_path=audio_path,
                    compression_level='light',
                    temporal_resolution=resolution
                )

                vector = extractor.get_feature_vector(features)

                # Count temporal features (arrays vs scalars)
                temporal_features = 0
                scalar_features = 0

                for key, value in features.items():
                    if isinstance(value, np.ndarray) and value.size > 1:
                        temporal_features += 1
                    elif isinstance(value, (int, float, np.integer, np.floating)):
                        scalar_features += 1

                print(f"\nTemporal resolution: {resolution}s")
                print(f"  Total features: {len(features)}")
                print(f"  Temporal features: {temporal_features}")
                print(f"  Scalar features: {scalar_features}")
                print(f"  Vector size: {len(vector)}")

            except Exception as e:
                print(f"  Error at resolution {resolution}s: {e}")
                continue

    except Exception as e:
        print(f"Error in temporal resolution demo: {e}")


def run_comprehensive_demo(demo_audio_dir: str = "./extra/music/") -> None:
    """
    Run all demonstration functions with sample audio files.

    Args:
        demo_audio_dir (str): Directory containing demo audio files
    """
    print("=== Compressed Audio Features - Comprehensive Demo ===")

    # Look for demo audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
    audio_files = []

    if os.path.exists(demo_audio_dir):
        for file in os.listdir(demo_audio_dir):
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(os.path.join(demo_audio_dir, file))

    if not audio_files:
        print(f"No audio files found in {demo_audio_dir}")
        print("Please provide audio files to run the demo")
        return

    print(f"Found {len(audio_files)} audio files")
    for i, path in enumerate(audio_files[:5]):  # Show first 5
        print(f"  {i+1}. {os.path.basename(path)}")

    # Run demos with available files
    if len(audio_files) >= 1:
        demo_essential_features(audio_files[0])
        demo_feature_comparison(audio_files[0])
        demo_temporal_resolution_effects(audio_files[0])

    if len(audio_files) >= 2:
        demo_similarity_analysis(audio_files[:min(4, len(audio_files))])

        # Create dummy labels for classification demo
        labels = [f"genre_{i % 3}" for i in range(len(audio_files))]
        demo_classification_pipeline(audio_files[:min(6, len(audio_files))], labels[:min(6, len(audio_files))])


if __name__ == "__main__":
    import sys

    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # Run demo
    if len(sys.argv) > 1:
        demo_dir = sys.argv[1]
    else:
        demo_dir = "./extra/music/"

    try:
        run_comprehensive_demo(demo_dir)
    except Exception as e:
        print(f"Demo failed: {e}")
        sys.exit(1)