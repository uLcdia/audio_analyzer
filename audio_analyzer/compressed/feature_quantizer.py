"""
Feature Quantization Utilities

This module provides various quantization and compression techniques
for reducing the precision and dimensionality of audio features.
"""

import logging
from typing import Any, Dict, Literal, Optional, Union

import numpy as np
from scipy import stats as scipy_stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class FeatureQuantizer:
    """
    A class for quantizing and compressing audio features using various techniques.

    Provides methods for:
    - Uniform quantization (binning)
    - K-means based vector quantization
    - Statistical summarization
    - Perceptual quantization
    """

    def __init__(self):
        """Initialize the FeatureQuantizer."""
        self._scaler = None
        self._kmeans_models = {}

    def uniform_quantize(
        self,
        features: np.ndarray,
        n_levels: int = 16,
        method: Literal["uniform", "quantile"] = "uniform",
    ) -> np.ndarray:
        """
        Apply uniform quantization to features.

        Args:
            features (np.ndarray): Input features to quantize.
            n_levels (int): Number of quantization levels. Defaults to 16.
            method (str): Quantization method ('uniform' or 'quantile'). Defaults to 'uniform'.

        Returns:
            np.ndarray: Quantized features with values in range [0, n_levels-1].
        """
        try:
            if method == "uniform":
                # Uniform binning based on min-max range
                min_val, max_val = features.min(), features.max()
                if max_val == min_val:
                    return np.zeros_like(features, dtype=np.int32)

                # Create uniform bins
                bins = np.linspace(min_val, max_val, n_levels + 1)
                quantized = np.digitize(features, bins) - 1
                quantized = np.clip(quantized, 0, n_levels - 1)

            else:  # quantile
                # Quantile-based binning
                quantiles = np.linspace(0, 1, n_levels + 1)
                bins = np.quantile(features, quantiles)
                quantized = np.digitize(features, bins) - 1
                quantized = np.clip(quantized, 0, n_levels - 1)

            logger.info(
                f"Uniform quantization applied: {features.shape} -> {n_levels} levels"
            )
            return quantized.astype(np.int32)

        except Exception as e:
            logger.error(f"Error in uniform quantization: {e}")
            raise

    def vector_quantize(
        self, features: np.ndarray, n_clusters: int = 64, feature_name: str = "default"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply vector quantization using K-means clustering.

        Args:
            features (np.ndarray): Input features with shape (n_samples, n_features).
            n_clusters (int): Number of clusters for quantization. Defaults to 64.
            feature_name (str): Name for storing the model. Defaults to "default".

        Returns:
            tuple[np.ndarray, np.ndarray]: Quantized cluster indices and cluster centers.
        """
        try:
            original_shape = features.shape
            if features.ndim == 1:
                features = features.reshape(-1, 1)
            elif features.ndim > 2:
                # Flatten all but last dimension
                features = features.reshape(-1, features.shape[-1])
            # else: keep original_shape as is

            # Standardize features
            if self._scaler is None:
                self._scaler = StandardScaler()
                features_scaled = self._scaler.fit_transform(features)
            else:
                features_scaled = self._scaler.transform(features)

            # Apply K-means
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_indices = kmeans.fit_predict(features_scaled)

            # Store model for future use
            self._kmeans_models[feature_name] = kmeans

            # Reshape back to original shape (except last dimension)
            if len(original_shape) > 2:
                cluster_indices = cluster_indices.reshape(original_shape[:-1])

            logger.info(
                f"Vector quantization applied: {original_shape} -> {n_clusters} clusters"
            )
            return cluster_indices, kmeans.cluster_centers_

        except Exception as e:
            logger.error(f"Error in vector quantization: {e}")
            raise

    def statistical_summarize(
        self,
        features: np.ndarray,
        axis: int = -1,
        stats_list: Optional[list[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Summarize features using statistical measures.

        Args:
            features (np.ndarray): Input features.
            axis (int): Axis along which to compute statistics. Defaults to -1.
            stats_list (Optional[list[str]]): List of statistics to compute.
                Available: 'mean', 'std', 'min', 'max', 'median', 'q25', 'q75', 'skew', 'kurtosis'.

        Returns:
            Dict[str, np.ndarray]: Dictionary of statistical summaries.
        """
        if stats_list is None:
            stats_list = ["mean", "std", "min", "max", "median"]

        try:
            summary = {}

            if "mean" in stats_list:
                summary["mean"] = np.mean(features, axis=axis)
            if "std" in stats_list:
                summary["std"] = np.std(features, axis=axis)
            if "min" in stats_list:
                summary["min"] = np.min(features, axis=axis)
            if "max" in stats_list:
                summary["max"] = np.max(features, axis=axis)
            if "median" in stats_list:
                summary["median"] = np.median(features, axis=axis)
            if "q25" in stats_list:
                summary["q25"] = np.percentile(features, 25, axis=axis)
            if "q75" in stats_list:
                summary["q75"] = np.percentile(features, 75, axis=axis)
            if "skew" in stats_list:
                summary["skew"] = scipy_stats.skew(features, axis=axis)
            if "kurtosis" in stats_list:
                summary["kurtosis"] = scipy_stats.kurtosis(features, axis=axis)

            logger.info(f"Statistical summary computed with {len(summary)} statistics")
            return summary

        except Exception as e:
            logger.error(f"Error in statistical summarization: {e}")
            raise

    def perceptual_quantize_chroma(
        self, chroma: np.ndarray, n_levels: int = 8
    ) -> np.ndarray:
        """
        Apply perceptually-motivated quantization to chroma features.

        Args:
            chroma (np.ndarray): Chroma features with shape (12, n_frames).
            n_levels (int): Number of quantization levels. Defaults to 8.

        Returns:
            np.ndarray: Perceptually quantized chroma features.
        """
        try:
            # Normalize each chroma vector to sum to 1
            chroma_norm = chroma / (np.sum(chroma, axis=0, keepdims=True) + 1e-8)

            # Apply logarithmic compression (perceptual)
            chroma_log = np.log1p(chroma_norm * 100)  # log1p for stability

            # Quantize using uniform method
            quantized = self.uniform_quantize(chroma_log, n_levels, method="uniform")

            logger.info(f"Perceptual chroma quantization applied: {n_levels} levels")
            return quantized

        except Exception as e:
            logger.error(f"Error in perceptual chroma quantization: {e}")
            raise

    def perceptual_quantize_mfcc(
        self, mfcc: np.ndarray, n_levels: int = 16, focus_low_coeffs: bool = True
    ) -> np.ndarray:
        """
        Apply perceptually-motivated quantization to MFCC features.

        Args:
            mfcc (np.ndarray): MFCC features with shape (n_mfcc, n_frames).
            n_levels (int): Number of quantization levels. Defaults to 16.
            focus_low_coeffs (bool): Give higher precision to lower coefficients. Defaults to True.

        Returns:
            np.ndarray: Perceptually quantized MFCC features.
        """
        try:
            quantized = np.zeros_like(mfcc, dtype=np.int32)

            if focus_low_coeffs:
                # Higher precision for lower MFCC coefficients
                n_low = min(4, mfcc.shape[0])  # First 4 coefficients
                n_high = max(1, n_levels // 4)  # Fewer levels for higher coefficients

                # Quantize low coefficients with more levels
                quantized[:n_low] = self.uniform_quantize(
                    mfcc[:n_low], n_levels, method="quantile"
                )

                # Quantize high coefficients with fewer levels
                if mfcc.shape[0] > n_low:
                    quantized[n_low:] = self.uniform_quantize(
                        mfcc[n_low:], n_high, method="quantile"
                    )
            else:
                # Uniform quantization across all coefficients
                quantized = self.uniform_quantize(mfcc, n_levels, method="quantile")

            logger.info(f"Perceptual MFCC quantization applied: {n_levels} levels")
            return quantized

        except Exception as e:
            logger.error(f"Error in perceptual MFCC quantization: {e}")
            raise

    def compress_spectral_features(
        self,
        features: Dict[str, np.ndarray],
        compression_level: Literal["light", "medium", "heavy"] = "medium",
    ) -> Dict[str, np.ndarray]:
        """
        Compress multiple spectral features with different strategies.

        Args:
            features (Dict[str, np.ndarray]): Dictionary of spectral features.
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, np.ndarray]: Compressed features.
        """
        try:
            compressed = {}

            # Define compression parameters based on level
            if compression_level == "light":
                quantization_levels = {"chroma": 16, "mfcc": 32, "spectral": 16}
                stats_list = ["mean", "std", "min", "max", "median"]
            elif compression_level == "medium":
                quantization_levels = {"chroma": 8, "mfcc": 16, "spectral": 8}
                stats_list = ["mean", "std", "median"]
            else:  # heavy
                quantization_levels = {"chroma": 4, "mfcc": 8, "spectral": 4}
                stats_list = ["mean", "std"]

            for feature_name, feature_data in features.items():
                if "chroma" in feature_name.lower():
                    # Perceptual quantization for chroma
                    compressed[f"{feature_name}_quantized"] = (
                        self.perceptual_quantize_chroma(
                            feature_data, quantization_levels["chroma"]
                        )
                    )
                elif "mfcc" in feature_name.lower():
                    # Perceptual quantization for MFCC
                    compressed[f"{feature_name}_quantized"] = (
                        self.perceptual_quantize_mfcc(
                            feature_data, quantization_levels["mfcc"]
                        )
                    )
                else:
                    # Statistical summarization for other features
                    stats = self.statistical_summarize(
                        feature_data, axis=-1, stats_list=stats_list
                    )
                    for stat_name, stat_data in stats.items():
                        compressed[f"{feature_name}_{stat_name}"] = stat_data

            logger.info(
                f"Spectral features compressed: {len(features)} -> {len(compressed)}"
            )
            return compressed

        except Exception as e:
            logger.error(f"Error in spectral feature compression: {e}")
            raise

    def quantize_temporal_features(
        self,
        features: np.ndarray,
        window_size: int = 43,  # ~1 second at sr=22050, hop=512
        overlap: float = 0.5,
        aggregation: Literal["mean", "median", "max"] = "mean",
    ) -> np.ndarray:
        """
        Quantize features temporally by aggregating over windows.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            window_size (int): Size of temporal windows in frames. Defaults to 43.
            overlap (float): Overlap between windows (0-1). Defaults to 0.5.
            aggregation (str): Aggregation method. Defaults to 'mean'.

        Returns:
            np.ndarray: Temporally quantized features.
        """
        try:
            if features.ndim == 1:
                features = features.reshape(1, -1)

            n_frames = features.shape[-1]
            step_size = max(1, int(window_size * (1 - overlap)))
            n_windows = max(1, (n_frames - window_size) // step_size + 1)

            # Create output array
            output_shape = features.shape[:-1] + (n_windows,)
            quantized = np.zeros(output_shape)

            for i in range(n_windows):
                start_idx = i * step_size
                end_idx = min(start_idx + window_size, n_frames)

                window_data = features[..., start_idx:end_idx]

                if aggregation == "mean":
                    quantized[..., i] = np.mean(window_data, axis=-1)
                elif aggregation == "median":
                    quantized[..., i] = np.median(window_data, axis=-1)
                elif aggregation == "max":
                    quantized[..., i] = np.max(window_data, axis=-1)

            logger.info(
                f"Temporal quantization: {n_frames} frames -> {n_windows} windows"
            )
            return quantized

        except Exception as e:
            logger.error(f"Error in temporal quantization: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    print("\n=== Feature Quantizer Demo ===")

    quantizer = FeatureQuantizer()

    # Test uniform quantization
    print("\n1. Uniform Quantization:")
    test_features = np.random.randn(100)
    quantized = quantizer.uniform_quantize(test_features, n_levels=8)
    print(f"   Original range: [{test_features.min():.3f}, {test_features.max():.3f}]")
    print(f"   Quantized range: [{quantized.min()}, {quantized.max()}]")

    # Test vector quantization
    print("\n2. Vector Quantization:")
    test_vectors = np.random.randn(1000, 12)  # Like chroma features
    indices, centers = quantizer.vector_quantize(test_vectors, n_clusters=16)
    print(f"   Input shape: {test_vectors.shape}")
    print(f"   Cluster indices range: [{indices.min()}, {indices.max()}]")
    print(f"   Centers shape: {centers.shape}")

    # Test statistical summarization
    print("\n3. Statistical Summary:")
    test_time_series = np.random.randn(12, 100)  # Like chroma over time
    stats = quantizer.statistical_summarize(test_time_series, axis=1)
    print(f"   Input shape: {test_time_series.shape}")
    print(f"   Summary statistics: {list(stats.keys())}")
    print(f"   Summary shapes: {[v.shape for v in stats.values()]}")

    # Test temporal quantization
    print("\n4. Temporal Quantization:")
    temporal_data = np.random.randn(5, 200)  # 5 features over 200 frames
    temporal_quant = quantizer.quantize_temporal_features(temporal_data, window_size=20)
    print(f"   Input shape: {temporal_data.shape}")
    print(f"   Temporally quantized shape: {temporal_quant.shape}")
