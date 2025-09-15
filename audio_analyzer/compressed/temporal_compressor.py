"""
Temporal Compression Utilities

This module provides methods for compressing audio features along the time dimension,
reducing temporal resolution while preserving important characteristics.
"""

import numpy as np
import logging
from typing import Optional, Union, Dict, Any, Literal, Callable
from scipy import signal, ndimage

logger = logging.getLogger(__name__)


class TemporalCompressor:
    """
    A class for compressing audio features along the time dimension.

    Provides methods for:
    - Temporal downsampling with anti-aliasing
    - Multi-resolution analysis
    - Segment-based summarization
    - Event-based compression
    """

    def __init__(self):
        """Initialize the TemporalCompressor."""
        pass

    def downsample_features(
        self,
        features: np.ndarray,
        factor: int = 4,
        method: Literal['decimate', 'mean', 'median', 'max'] = 'decimate',
        apply_filter: bool = True
    ) -> np.ndarray:
        """
        Downsample features along the time dimension.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            factor (int): Downsampling factor. Defaults to 4.
            method (str): Downsampling method. Defaults to 'decimate'.
            apply_filter (bool): Apply anti-aliasing filter for 'decimate'. Defaults to True.

        Returns:
            np.ndarray: Downsampled features.
        """
        try:
            if features.ndim == 1:
                features = features.reshape(1, -1)

            if method == 'decimate':
                # Use scipy's decimate with anti-aliasing filter
                expected_length = features.shape[1] // factor
                downsampled = np.zeros((features.shape[0], expected_length))
                for i in range(features.shape[0]):
                    if apply_filter and features.shape[1] >= 30:  # Ensure minimum length for filter
                        decimated = signal.decimate(features[i], factor, zero_phase=True)
                        # Handle potential length mismatch
                        min_len = min(expected_length, len(decimated))
                        downsampled[i, :min_len] = decimated[:min_len]
                    else:
                        # Fallback to simple indexing for short sequences
                        simple_downsample = features[i, ::factor]
                        min_len = min(expected_length, len(simple_downsample))
                        downsampled[i, :min_len] = simple_downsample[:min_len]
            else:
                # Block-based downsampling
                n_frames = features.shape[-1]
                n_blocks = n_frames // factor
                truncated = features[..., :n_blocks * factor]
                reshaped = truncated.reshape(features.shape[:-1] + (n_blocks, factor))

                if method == 'mean':
                    downsampled = np.mean(reshaped, axis=-1)
                elif method == 'median':
                    downsampled = np.median(reshaped, axis=-1)
                elif method == 'max':
                    downsampled = np.max(reshaped, axis=-1)
                else:
                    raise ValueError(f"Unknown method: {method}")

            logger.info(f"Temporal downsampling: {features.shape} -> {downsampled.shape} (factor={factor})")
            return downsampled

        except Exception as e:
            logger.error(f"Error in temporal downsampling: {e}")
            raise

    def multi_resolution_compress(
        self,
        features: np.ndarray,
        scales: list[int] = [1, 2, 4, 8]
    ) -> Dict[str, np.ndarray]:
        """
        Create multi-resolution representation of features.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            scales (list[int]): List of downsampling scales. Defaults to [1, 2, 4, 8].

        Returns:
            Dict[str, np.ndarray]: Dictionary of features at different temporal resolutions.
        """
        try:
            multi_res = {}

            for scale in scales:
                if scale == 1:
                    multi_res[f'scale_{scale}'] = features.copy()
                else:
                    compressed = self.downsample_features(
                        features, factor=scale, method='decimate'
                    )
                    multi_res[f'scale_{scale}'] = compressed

            logger.info(f"Multi-resolution compression created: {len(scales)} scales")
            return multi_res

        except Exception as e:
            logger.error(f"Error in multi-resolution compression: {e}")
            raise

    def segment_based_compress(
        self,
        features: np.ndarray,
        segment_length: float = 1.0,  # seconds
        hop_length: int = 512,
        sr: int = 22050,
        aggregation_funcs: Optional[list[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Compress features by aggregating over fixed-length segments.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            segment_length (float): Length of each segment in seconds. Defaults to 1.0.
            hop_length (int): Hop length used in feature extraction. Defaults to 512.
            sr (int): Sampling rate. Defaults to 22050.
            aggregation_funcs (Optional[list[str]]): List of aggregation functions.

        Returns:
            Dict[str, np.ndarray]: Dictionary of aggregated features per segment.
        """
        if aggregation_funcs is None:
            aggregation_funcs = ['mean', 'std', 'max']

        try:
            # Convert segment length to frames
            frames_per_segment = int(segment_length * sr / hop_length)
            if frames_per_segment <= 0:
                frames_per_segment = 1
            n_frames = features.shape[-1]
            n_segments = max(1, n_frames // frames_per_segment)

            # Truncate to fit exact number of segments
            truncated_frames = n_segments * frames_per_segment
            if truncated_frames > n_frames:
                truncated_frames = n_frames
                n_segments = n_frames // frames_per_segment

            truncated = features[..., :truncated_frames]

            # Reshape for segment-wise processing
            if features.ndim == 1:
                reshaped = truncated.reshape(n_segments, frames_per_segment)
            else:
                reshaped = truncated.reshape(features.shape[:-1] + (n_segments, frames_per_segment))

            compressed = {}
            for func_name in aggregation_funcs:
                if func_name == 'mean':
                    compressed[f'segment_{func_name}'] = np.mean(reshaped, axis=-1)
                elif func_name == 'std':
                    compressed[f'segment_{func_name}'] = np.std(reshaped, axis=-1)
                elif func_name == 'max':
                    compressed[f'segment_{func_name}'] = np.max(reshaped, axis=-1)
                elif func_name == 'min':
                    compressed[f'segment_{func_name}'] = np.min(reshaped, axis=-1)
                elif func_name == 'median':
                    compressed[f'segment_{func_name}'] = np.median(reshaped, axis=-1)
                elif func_name == 'range':
                    compressed[f'segment_{func_name}'] = np.max(reshaped, axis=-1) - np.min(reshaped, axis=-1)

            logger.info(f"Segment-based compression: {n_frames} frames -> {n_segments} segments")
            return compressed

        except Exception as e:
            logger.error(f"Error in segment-based compression: {e}")
            raise

    def adaptive_compress(
        self,
        features: np.ndarray,
        variance_threshold: float = 0.1,
        min_segment_length: int = 5,
        max_segment_length: int = 50
    ) -> Dict[str, np.ndarray]:
        """
        Compress features adaptively based on local variance.

        High-variance regions get finer temporal resolution, low-variance regions get coarser resolution.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            variance_threshold (float): Threshold for determining high/low variance. Defaults to 0.1.
            min_segment_length (int): Minimum segment length in frames. Defaults to 5.
            max_segment_length (int): Maximum segment length in frames. Defaults to 50.

        Returns:
            Dict[str, np.ndarray]: Dictionary containing compressed features and segment info.
        """
        try:
            if features.ndim == 1:
                features = features.reshape(1, -1)

            n_frames = features.shape[-1]

            # Compute local variance using sliding window
            window_size = min_segment_length
            local_variance = np.zeros(n_frames)

            for i in range(n_frames):
                start_idx = max(0, i - window_size // 2)
                end_idx = min(n_frames, i + window_size // 2 + 1)
                window_data = features[:, start_idx:end_idx]
                local_variance[i] = np.var(window_data)

            # Create adaptive segments
            segments = []
            i = 0
            while i < n_frames:
                # Determine segment length based on local variance
                current_var = local_variance[i]
                if current_var > variance_threshold:
                    segment_length = min_segment_length
                else:
                    segment_length = max_segment_length

                end_idx = min(i + segment_length, n_frames)
                segments.append((i, end_idx))
                i = end_idx

            # Aggregate features for each segment
            n_segments = len(segments)
            compressed_mean = np.zeros((features.shape[0], n_segments))
            compressed_std = np.zeros((features.shape[0], n_segments))
            segment_lengths = np.zeros(n_segments)

            for seg_idx, (start, end) in enumerate(segments):
                segment_data = features[:, start:end]
                compressed_mean[:, seg_idx] = np.mean(segment_data, axis=1)
                compressed_std[:, seg_idx] = np.std(segment_data, axis=1)
                segment_lengths[seg_idx] = end - start

            result = {
                'adaptive_mean': compressed_mean,
                'adaptive_std': compressed_std,
                'segment_lengths': segment_lengths,
                'local_variance': local_variance
            }

            logger.info(f"Adaptive compression: {n_frames} frames -> {n_segments} segments")
            return result

        except Exception as e:
            logger.error(f"Error in adaptive compression: {e}")
            raise

    def onset_based_compress(
        self,
        features: np.ndarray,
        onset_frames: np.ndarray,
        context_length: int = 10
    ) -> Dict[str, np.ndarray]:
        """
        Compress features around onset events.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            onset_frames (np.ndarray): Array of onset frame indices.
            context_length (int): Number of frames before/after onset to include. Defaults to 10.

        Returns:
            Dict[str, np.ndarray]: Dictionary of onset-based features.
        """
        try:
            if features.ndim == 1:
                features = features.reshape(1, -1)

            n_frames = features.shape[-1]
            n_onsets = len(onset_frames)
            context_size = 2 * context_length + 1

            # Extract context around each onset
            onset_contexts = np.zeros((features.shape[0], n_onsets, context_size))
            valid_onsets = []

            for i, onset_frame in enumerate(onset_frames):
                start_idx = max(0, int(onset_frame) - context_length)
                end_idx = min(n_frames, int(onset_frame) + context_length + 1)

                if end_idx - start_idx >= context_length:  # Ensure minimum context
                    context_data = features[:, start_idx:end_idx]

                    # Pad if necessary
                    if context_data.shape[1] < context_size:
                        padding = context_size - context_data.shape[1]
                        context_data = np.pad(context_data, ((0, 0), (0, padding)), mode='edge')

                    onset_contexts[:, len(valid_onsets), :context_data.shape[1]] = context_data
                    valid_onsets.append(onset_frame)

            # Trim to valid onsets
            onset_contexts = onset_contexts[:, :len(valid_onsets), :]

            # Compute statistics across onsets
            result = {
                'onset_contexts': onset_contexts,
                'onset_mean': np.mean(onset_contexts, axis=1),
                'onset_std': np.std(onset_contexts, axis=1),
                'n_onsets': len(valid_onsets),
                'valid_onset_frames': np.array(valid_onsets)
            }

            logger.info(f"Onset-based compression: {n_onsets} onsets -> {len(valid_onsets)} valid contexts")
            return result

        except Exception as e:
            logger.error(f"Error in onset-based compression: {e}")
            raise

    def hierarchical_compress(
        self,
        features: np.ndarray,
        levels: int = 3,
        base_factor: int = 2
    ) -> Dict[str, np.ndarray]:
        """
        Create hierarchical temporal compression at multiple levels.

        Args:
            features (np.ndarray): Input features with time as last dimension.
            levels (int): Number of compression levels. Defaults to 3.
            base_factor (int): Base downsampling factor. Defaults to 2.

        Returns:
            Dict[str, np.ndarray]: Dictionary of features at different compression levels.
        """
        try:
            compressed = {'level_0': features.copy()}

            current_features = features
            for level in range(1, levels + 1):
                factor = base_factor ** level
                compressed_features = self.downsample_features(
                    current_features, factor=base_factor, method='mean'
                )
                compressed[f'level_{level}'] = compressed_features
                current_features = compressed_features

            logger.info(f"Hierarchical compression created: {levels + 1} levels")
            return compressed

        except Exception as e:
            logger.error(f"Error in hierarchical compression: {e}")
            raise

    def compress_with_statistics(
        self,
        features: np.ndarray,
        compression_method: str = 'segment',
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Comprehensive temporal compression with multiple statistical summaries.

        Args:
            features (np.ndarray): Input features.
            compression_method (str): Method to use ('segment', 'downsample', 'adaptive').
                Defaults to 'segment'.
            **kwargs: Additional arguments for the compression method.

        Returns:
            Dict[str, np.ndarray]: Dictionary of compressed features with statistics.
        """
        try:
            if compression_method == 'segment':
                result = self.segment_based_compress(features, **kwargs)
            elif compression_method == 'downsample':
                downsampled = self.downsample_features(features, **kwargs)
                result = {'downsampled': downsampled}
            elif compression_method == 'adaptive':
                result = self.adaptive_compress(features, **kwargs)
            else:
                raise ValueError(f"Unknown compression method: {compression_method}")

            # Add global statistics
            result['global_mean'] = np.mean(features, axis=-1)
            result['global_std'] = np.std(features, axis=-1)
            result['global_max'] = np.max(features, axis=-1)
            result['global_min'] = np.min(features, axis=-1)
            result['global_range'] = result['global_max'] - result['global_min']

            logger.info(f"Comprehensive temporal compression completed with {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in comprehensive temporal compression: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    print("\n=== Temporal Compressor Demo ===")

    compressor = TemporalCompressor()

    # Create test features (e.g., 12 chroma features over 200 time frames)
    test_features = np.random.randn(12, 200) + np.sin(np.linspace(0, 4*np.pi, 200))
    print(f"Test features shape: {test_features.shape}")

    # Test downsampling
    print("\n1. Temporal Downsampling:")
    downsampled = compressor.downsample_features(test_features, factor=4, method='mean')
    print(f"   Downsampled shape: {downsampled.shape}")

    # Test segment-based compression
    print("\n2. Segment-based Compression:")
    segments = compressor.segment_based_compress(test_features, segment_length=1.0)
    print(f"   Segment features:")
    for name, data in segments.items():
        print(f"     {name}: {data.shape}")

    # Test multi-resolution
    print("\n3. Multi-resolution:")
    multi_res = compressor.multi_resolution_compress(test_features)
    print(f"   Multi-resolution scales:")
    for name, data in multi_res.items():
        print(f"     {name}: {data.shape}")

    # Test adaptive compression
    print("\n4. Adaptive Compression:")
    adaptive = compressor.adaptive_compress(test_features)
    print(f"   Adaptive features:")
    for name, data in adaptive.items():
        if isinstance(data, np.ndarray):
            print(f"     {name}: {data.shape}")
        else:
            print(f"     {name}: {data}")

    # Test hierarchical compression
    print("\n5. Hierarchical Compression:")
    hierarchical = compressor.hierarchical_compress(test_features, levels=3)
    print(f"   Hierarchical levels:")
    for name, data in hierarchical.items():
        print(f"     {name}: {data.shape}")