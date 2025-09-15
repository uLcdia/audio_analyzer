"""
Zero Crossing Rate Feature Extraction Module

This module provides zero crossing rate feature extraction capabilities using librosa.
Computes the zero-crossing rate of an audio time series.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Dict, Any, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class ZeroCrossingRateExtractor:
    """
    A class to extract zero crossing rate features.

    Computes the zero-crossing rate of an audio time series, which is a simple
    measure of the frequency content and can be useful for speech/music
    discrimination and other audio analysis tasks.
    """

    def __init__(self):
        """Initialize the ZeroCrossingRateExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for zero crossing rate analysis.

        Args:
            audio_path (str): Path to the audio file.
            mono (bool): Whether to convert to mono. Defaults to True.

        Returns:
            tuple[np.ndarray, int]: Audio time series and sampling rate.
        """
        return self._audio_loader.load_audio(audio_path, mono)

    def _get_audio_data(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> tuple[np.ndarray, int]:
        """
        Get audio data from arguments or pre-loaded data.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.

        Returns:
            tuple[np.ndarray, int]: Audio data and sampling rate.
        """
        return self._audio_loader.get_audio_data(y, sr)

    def extract_zero_crossing_rate(
        self,
        y: np.ndarray,
        frame_length: int = 2048,
        hop_length: int = 512,
        center: bool = True,
        **kwargs
    ) -> np.ndarray:
        """
        Compute the zero-crossing rate of an audio time series.

        Args:
            y (np.ndarray): Audio time series. Multi-channel is supported.
            frame_length (int): Length of the frame over which to compute zero
                crossing rates. Defaults to 2048.
            hop_length (int): Number of samples to advance for each frame.
                Defaults to 512.
            center (bool): If True, frames are centered by padding the edges of y.
                This is similar to the padding in librosa.stft, but uses edge-value
                copies instead of zero-padding. Defaults to True.
            **kwargs: Additional keyword arguments to pass to librosa.zero_crossings:
                - threshold (float): If specified, values where -threshold <= y <= threshold
                  are clipped to 0.
                - ref_magnitude (float or callable): If numeric, the threshold is scaled
                  relative to ref_magnitude. If callable, the threshold is scaled relative
                  to ref_magnitude(np.abs(y)).
                - zero_pos (bool): If True then the value 0 is interpreted as having
                  positive sign. If False, then 0, -1, and +1 all have distinct signs.
                - axis (int): Axis along which to compute zero-crossings.

        Returns:
            np.ndarray: Zero crossing rate for each frame.
                Shape: (..., 1, t) where t is the number of frames.
                zcr[..., 0, i] is the fraction of zero crossings in frame i.

        Raises:
            Exception: For errors during zero crossing rate computation.

        Examples:
            >>> extractor = ZeroCrossingRateExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> zcr = extractor.extract_zero_crossing_rate(y)

            With custom parameters:
            >>> zcr = extractor.extract_zero_crossing_rate(y, frame_length=1024,
            ...                                           hop_length=256)
        """
        try:
            zcr = librosa.feature.zero_crossing_rate(
                y,
                frame_length=frame_length,
                hop_length=hop_length,
                center=center,
                **kwargs
            )

            logger.info(f"Zero crossing rate computed: shape {zcr.shape}")
            return zcr

        except Exception as e:
            logger.error(f"Error computing zero crossing rate: {e}")
            raise

    def extract_zcr_statistics(
        self,
        zcr: np.ndarray,
        axis: int = -1
    ) -> Dict[str, float]:
        """
        Extract statistical features from zero crossing rate values.

        Args:
            zcr (np.ndarray): Zero crossing rate values with shape (..., 1, t).
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to -1.

        Returns:
            Dict[str, float]: Dictionary containing statistical features:
                - 'mean': Mean ZCR
                - 'std': Standard deviation of ZCR
                - 'min': Minimum ZCR
                - 'max': Maximum ZCR
                - 'median': Median ZCR
                - 'range': Range (max - min) of ZCR
                - 'q25': 25th percentile of ZCR
                - 'q75': 75th percentile of ZCR

        Examples:
            >>> extractor = ZeroCrossingRateExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> zcr = extractor.extract_zero_crossing_rate(y)
            >>> stats = extractor.extract_zcr_statistics(zcr)
        """
        try:
            # Flatten to 1D for statistics
            zcr_flat = zcr.flatten() if zcr.ndim > 1 else zcr

            stats = {
                'mean': float(np.mean(zcr_flat)),
                'std': float(np.std(zcr_flat)),
                'min': float(np.min(zcr_flat)),
                'max': float(np.max(zcr_flat)),
                'median': float(np.median(zcr_flat)),
                'range': float(np.max(zcr_flat) - np.min(zcr_flat)),
                'q25': float(np.percentile(zcr_flat, 25)),
                'q75': float(np.percentile(zcr_flat, 75))
            }

            logger.info(f"ZCR statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing ZCR statistics: {e}")
            raise

    def extract_zcr_with_threshold(
        self,
        y: np.ndarray,
        threshold: float = 0.01,
        ref_magnitude: Optional[float] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Extract zero crossing rate with specified threshold for noise suppression.

        Args:
            y (np.ndarray): Audio time series.
            threshold (float): Threshold for clipping small values to zero.
                Defaults to 0.01.
            ref_magnitude (Optional[float]): Reference magnitude for scaling threshold.
                If None, uses the maximum absolute value of the signal.
            **kwargs: Additional arguments passed to extract_zero_crossing_rate.

        Returns:
            np.ndarray: Zero crossing rate with threshold applied.

        Examples:
            >>> extractor = ZeroCrossingRateExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> zcr_thresh = extractor.extract_zcr_with_threshold(y, threshold=0.05)
        """
        try:
            if ref_magnitude is None:
                ref_magnitude = np.max(np.abs(y))

            zcr = self.extract_zero_crossing_rate(
                y,
                threshold=threshold,
                ref_magnitude=ref_magnitude,
                **kwargs
            )

            logger.info(f"ZCR with threshold computed: threshold={threshold}, ref_mag={ref_magnitude}")
            return zcr

        except Exception as e:
            logger.error(f"Error computing ZCR with threshold: {e}")
            raise

    def detect_voiced_unvoiced(
        self,
        y: np.ndarray,
        zcr_threshold: float = 0.1,
        energy_threshold: Optional[float] = None,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> Dict[str, np.ndarray]:
        """
        Simple voiced/unvoiced detection based on zero crossing rate and energy.

        This provides a basic classification of audio frames into voiced (low ZCR,
        typically speech vowels) and unvoiced (high ZCR, typically consonants or noise).

        Args:
            y (np.ndarray): Audio time series.
            zcr_threshold (float): ZCR threshold for voiced/unvoiced classification.
                Defaults to 0.1.
            energy_threshold (Optional[float]): Energy threshold. If None, uses
                mean energy. Defaults to None.
            frame_length (int): Frame length for analysis. Defaults to 2048.
            hop_length (int): Hop length for analysis. Defaults to 512.

        Returns:
            Dict[str, np.ndarray]: Dictionary containing:
                - 'zcr': Zero crossing rate values
                - 'energy': Frame energy values (RMS)
                - 'voiced_frames': Boolean array indicating voiced frames
                - 'unvoiced_frames': Boolean array indicating unvoiced frames

        Examples:
            >>> extractor = ZeroCrossingRateExtractor()
            >>> y, sr = extractor.load_audio("speech.wav")
            >>> classification = extractor.detect_voiced_unvoiced(y)
            >>> voiced_ratio = np.mean(classification['voiced_frames'])
        """
        try:
            # Compute ZCR
            zcr = self.extract_zero_crossing_rate(
                y, frame_length=frame_length, hop_length=hop_length
            )

            # Compute energy (RMS)
            energy = librosa.feature.rms(
                y=y, frame_length=frame_length, hop_length=hop_length
            )

            # Flatten for easier processing
            zcr_flat = zcr.flatten()
            energy_flat = energy.flatten()

            # Set energy threshold if not provided
            if energy_threshold is None:
                energy_threshold = float(np.mean(energy_flat))

            # Simple voiced/unvoiced classification
            # Voiced: low ZCR and sufficient energy
            # Unvoiced: high ZCR or low energy
            voiced_frames = (zcr_flat < zcr_threshold) & (energy_flat > energy_threshold)
            unvoiced_frames = ~voiced_frames

            result = {
                'zcr': zcr,
                'energy': energy,
                'voiced_frames': voiced_frames,
                'unvoiced_frames': unvoiced_frames
            }

            logger.info(f"Voiced/unvoiced detection completed: "
                       f"{np.sum(voiced_frames)}/{len(voiced_frames)} voiced frames")
            return result

        except Exception as e:
            logger.error(f"Error in voiced/unvoiced detection: {e}")
            raise

    def extract_comprehensive_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_statistics: bool = True,
        include_threshold_variants: bool = True,
        include_voiced_unvoiced: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Extract comprehensive zero crossing rate features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate (not directly used but kept for consistency).
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_statistics (bool): Whether to include statistical features.
                Defaults to True.
            include_threshold_variants (bool): Whether to include threshold variants.
                Defaults to True.
            include_voiced_unvoiced (bool): Whether to include voiced/unvoiced detection.
                Defaults to True.
            **kwargs: Additional arguments passed to ZCR extraction methods.

        Returns:
            Dict[str, Any]: Dictionary containing comprehensive ZCR features.
        """
        if audio_path:
            y_data, _ = self._audio_loader.load_audio(audio_path)
        else:
            y_data, _ = self._get_audio_data(y, sr)

        features = {}

        # Extract basic ZCR
        try:
            zcr = self.extract_zero_crossing_rate(y_data, **kwargs)
            features['zcr'] = zcr

            # Include statistics if requested
            if include_statistics:
                zcr_stats = self.extract_zcr_statistics(zcr)
                features['zcr_statistics'] = zcr_stats

        except Exception as e:
            logger.warning(f"Failed to compute basic ZCR: {e}")
            features['zcr'] = None
            if include_statistics:
                features['zcr_statistics'] = None

        # Include threshold variants if requested
        if include_threshold_variants:
            thresholds = [0.01, 0.05, 0.1]
            for threshold in thresholds:
                try:
                    zcr_thresh = self.extract_zcr_with_threshold(
                        y_data, threshold=threshold, **kwargs
                    )
                    features[f'zcr_threshold_{threshold}'] = zcr_thresh

                    if include_statistics:
                        thresh_stats = self.extract_zcr_statistics(zcr_thresh)
                        features[f'zcr_threshold_{threshold}_statistics'] = thresh_stats

                except Exception as e:
                    logger.warning(f"Failed to compute ZCR with threshold {threshold}: {e}")
                    features[f'zcr_threshold_{threshold}'] = None
                    if include_statistics:
                        features[f'zcr_threshold_{threshold}_statistics'] = None

        # Include voiced/unvoiced detection if requested
        if include_voiced_unvoiced:
            try:
                voiced_unvoiced = self.detect_voiced_unvoiced(y_data, **kwargs)
                features['voiced_unvoiced'] = voiced_unvoiced
            except Exception as e:
                logger.warning(f"Failed to compute voiced/unvoiced detection: {e}")
                features['voiced_unvoiced'] = None

        logger.info(f"Comprehensive ZCR feature extraction completed")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = ZeroCrossingRateExtractor()

        try:
            print("\n=== Zero Crossing Rate Features Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic ZCR
            print("\n1. Basic Zero Crossing Rate:")
            zcr = extractor.extract_zero_crossing_rate(y)
            print(f"   Shape: {zcr.shape}")
            print(f"   Range: [{zcr.min():.6f}, {zcr.max():.6f}]")

            # Test with custom parameters
            print("\n2. ZCR with custom frame parameters:")
            zcr_custom = extractor.extract_zero_crossing_rate(y, frame_length=1024, hop_length=256)
            print(f"   Shape: {zcr_custom.shape}")

            # Test with threshold
            print("\n3. ZCR with threshold:")
            zcr_thresh = extractor.extract_zcr_with_threshold(y, threshold=0.05)
            print(f"   Shape: {zcr_thresh.shape}")

            # Test statistics
            print("\n4. ZCR Statistics:")
            stats = extractor.extract_zcr_statistics(zcr)
            for stat_name, value in stats.items():
                print(f"   {stat_name}: {value:.6f}")

            # Test voiced/unvoiced detection
            print("\n5. Voiced/Unvoiced Detection:")
            voiced_unvoiced = extractor.detect_voiced_unvoiced(y)
            voiced_ratio = np.mean(voiced_unvoiced['voiced_frames'])
            print(f"   Voiced frames ratio: {voiced_ratio:.3f}")
            print(f"   ZCR shape: {voiced_unvoiced['zcr'].shape}")
            print(f"   Energy shape: {voiced_unvoiced['energy'].shape}")

            # Test comprehensive features
            print("\n6. Comprehensive ZCR Features:")
            comp_features = extractor.extract_comprehensive_features(y=y, sr=sr)
            for feature_name, features in comp_features.items():
                if isinstance(features, dict):
                    print(f"   {feature_name}: {len(features)} items/statistics")
                elif features is not None and hasattr(features, 'shape'):
                    print(f"   {feature_name}: {features.shape}")
                elif features is not None:
                    print(f"   {feature_name}: computed")
                else:
                    print(f"   {feature_name}: Failed")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")