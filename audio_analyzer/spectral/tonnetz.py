"""
Tonnetz Feature Extraction Module

This module provides tonnetz (tonal centroid) feature extraction capabilities using librosa.
Computes a 6-dimensional representation of harmonic content based on chroma features.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Dict, Any
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class TonnetzExtractor:
    """
    A class to extract tonnetz (tonal centroid) features.

    Computes the tonal centroid features using the method of Harte, Sandler, & Gasser (2006)
    to project chroma features onto a 6-dimensional basis representing the perfect fifth,
    minor third, and major third each as two-dimensional coordinates.
    """

    def __init__(self):
        """Initialize the TonnetzExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for tonnetz analysis.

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

    def extract_tonnetz(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        chroma: Optional[np.ndarray] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute the tonal centroid features (tonnetz).

        This representation uses the method of Harte, Sandler, & Gasser (2006) to project
        chroma features onto a 6-dimensional basis representing the perfect fifth, minor
        third, and major third each as two-dimensional coordinates.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            chroma (Optional[np.ndarray]): Normalized energy for each chroma bin at each frame.
                If None, a CQT chromagram is performed.
            **kwargs: Additional keyword arguments to chroma_cqt if chroma is not pre-computed.
                Available options include:
                - C (np.ndarray): Pre-computed constant-Q spectrogram
                - hop_length (int): Number of samples between successive chroma frames
                - fmin (float): Minimum frequency to analyze in the CQT
                - norm (int): Column-wise normalization of the chromagram
                - threshold (float): Pre-normalization energy threshold
                - tuning (float): Deviation from A440 tuning
                - n_chroma (int): Number of chroma bins to produce
                - n_octaves (int): Number of octaves to analyze above fmin
                - window (np.ndarray): Optional window parameter
                - bins_per_octave (int): Number of bins per octave in the CQT
                - cqt_mode (str): Constant-Q transform mode

        Returns:
            np.ndarray: Tonal centroid features for each frame.
                Shape: (..., 6, t)
                Tonnetz dimensions:
                - 0: Fifth x-axis
                - 1: Fifth y-axis
                - 2: Minor x-axis
                - 3: Minor y-axis
                - 4: Major x-axis
                - 5: Major y-axis

        Raises:
            Exception: For errors during tonnetz computation.

        Examples:
            >>> extractor = TonnetzExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tonnetz = extractor.extract_tonnetz(y=y, sr=sr)

            Or with pre-computed chroma:
            >>> chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            >>> tonnetz = extractor.extract_tonnetz(chroma=chroma)

        References:
            Harte, C., Sandler, M., & Gasser, M. (2006). "Detecting Harmonic Change in
            Musical Audio." In Proceedings of the 1st ACM Workshop on Audio and Music
            Computing Multimedia (pp. 21-26). Santa Barbara, CA, USA: ACM Press.
            doi:10.1145/1178723.1178727.
        """
        try:
            if chroma is None:
                y_data, sr_data = self._get_audio_data(y, sr)
                tonnetz = librosa.feature.tonnetz(
                    y=y_data,
                    sr=sr_data,
                    chroma=chroma,
                    **kwargs
                )
            else:
                # If chroma is provided, y and sr are not needed
                tonnetz = librosa.feature.tonnetz(
                    y=y,
                    sr=sr or 22050,  # Provide default sr if None
                    chroma=chroma,
                    **kwargs
                )

            logger.info(f"Tonnetz features computed: shape {tonnetz.shape}")
            return tonnetz

        except Exception as e:
            logger.error(f"Error computing tonnetz features: {e}")
            raise

    def extract_tonnetz_statistics(
        self,
        tonnetz: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract statistical features from tonnetz coefficients.

        Args:
            tonnetz (np.ndarray): Tonnetz features with shape (..., 6, t).
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to -1.

        Returns:
            Dict[str, np.ndarray]: Dictionary containing statistical features:
                - 'mean': Mean tonnetz values over time
                - 'std': Standard deviation of tonnetz values
                - 'min': Minimum tonnetz values
                - 'max': Maximum tonnetz values
                - 'median': Median tonnetz values
                - 'range': Range (max - min) of tonnetz values

        Examples:
            >>> extractor = TonnetzExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tonnetz = extractor.extract_tonnetz(y=y, sr=sr)
            >>> stats = extractor.extract_tonnetz_statistics(tonnetz)
        """
        try:
            stats = {
                'mean': np.mean(tonnetz, axis=axis),
                'std': np.std(tonnetz, axis=axis),
                'min': np.min(tonnetz, axis=axis),
                'max': np.max(tonnetz, axis=axis),
                'median': np.median(tonnetz, axis=axis),
                'range': np.max(tonnetz, axis=axis) - np.min(tonnetz, axis=axis)
            }

            logger.info(f"Tonnetz statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing tonnetz statistics: {e}")
            raise

    def extract_harmonic_tonnetz(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        apply_harmonic_filter: bool = True,
        **kwargs
    ) -> np.ndarray:
        """
        Extract tonnetz features from the harmonic component of audio.

        This method applies harmonic filtering to the audio before computing tonnetz
        features, which can provide cleaner tonal centroid representations.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            apply_harmonic_filter (bool): Whether to apply harmonic filtering.
                Defaults to True.
            **kwargs: Additional arguments passed to extract_tonnetz.

        Returns:
            np.ndarray: Tonnetz features computed from harmonic audio.

        Examples:
            >>> extractor = TonnetzExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> harmonic_tonnetz = extractor.extract_harmonic_tonnetz(y=y, sr=sr)
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            if apply_harmonic_filter:
                # Apply harmonic filter to isolate harmonic content
                y_harmonic = librosa.effects.harmonic(y_data)
                logger.info("Applied harmonic filter to audio")
            else:
                y_harmonic = y_data

            tonnetz = self.extract_tonnetz(y=y_harmonic, sr=sr_data, **kwargs)

            logger.info(f"Harmonic tonnetz features computed: shape {tonnetz.shape}")
            return tonnetz

        except Exception as e:
            logger.error(f"Error computing harmonic tonnetz features: {e}")
            raise

    def extract_comprehensive_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_statistics: bool = True,
        include_harmonic: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Extract comprehensive tonnetz features including statistics and harmonic variants.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_statistics (bool): Whether to include statistical features.
                Defaults to True.
            include_harmonic (bool): Whether to include harmonic-filtered tonnetz.
                Defaults to True.
            **kwargs: Additional arguments passed to tonnetz extraction.

        Returns:
            Dict[str, Any]: Dictionary containing tonnetz features and optionally
                statistics and harmonic variants.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Extract standard tonnetz
        try:
            tonnetz = self.extract_tonnetz(y=y_data, sr=sr_data, **kwargs)
            features['tonnetz'] = tonnetz

            # Include statistics if requested
            if include_statistics:
                tonnetz_stats = self.extract_tonnetz_statistics(tonnetz)
                features['tonnetz_statistics'] = tonnetz_stats

        except Exception as e:
            logger.warning(f"Failed to compute standard tonnetz: {e}")
            features['tonnetz'] = None
            if include_statistics:
                features['tonnetz_statistics'] = None

        # Extract harmonic tonnetz if requested
        if include_harmonic:
            try:
                harmonic_tonnetz = self.extract_harmonic_tonnetz(
                    y=y_data, sr=sr_data, **kwargs
                )
                features['harmonic_tonnetz'] = harmonic_tonnetz

                # Include statistics for harmonic tonnetz
                if include_statistics:
                    harmonic_stats = self.extract_tonnetz_statistics(harmonic_tonnetz)
                    features['harmonic_tonnetz_statistics'] = harmonic_stats

            except Exception as e:
                logger.warning(f"Failed to compute harmonic tonnetz: {e}")
                features['harmonic_tonnetz'] = None
                if include_statistics:
                    features['harmonic_tonnetz_statistics'] = None

        logger.info(f"Comprehensive tonnetz feature extraction completed")
        return features

    def tonnetz_to_chroma_comparison(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Compare tonnetz features with the underlying chroma features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            **kwargs: Additional arguments for chroma computation.

        Returns:
            Dict[str, np.ndarray]: Dictionary containing both tonnetz and chroma features:
                - 'tonnetz': Tonnetz features (6, t)
                - 'chroma': Chroma features used for tonnetz computation
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Compute chroma features first
            chroma = librosa.feature.chroma_cqt(y=y_data, sr=sr_data, **kwargs)

            # Compute tonnetz from the chroma
            tonnetz = self.extract_tonnetz(chroma=chroma)

            features = {
                'tonnetz': tonnetz,
                'chroma': chroma
            }

            logger.info(f"Tonnetz-chroma comparison completed")
            return features

        except Exception as e:
            logger.error(f"Error in tonnetz-chroma comparison: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = TonnetzExtractor()

        try:
            print("\n=== Tonnetz Features Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic tonnetz
            print("\n1. Basic Tonnetz Features:")
            tonnetz = extractor.extract_tonnetz(y=y, sr=sr)
            print(f"   Shape: {tonnetz.shape}")
            print(f"   Range: [{tonnetz.min():.6f}, {tonnetz.max():.6f}]")

            # Test harmonic tonnetz
            print("\n2. Harmonic Tonnetz Features:")
            harmonic_tonnetz = extractor.extract_harmonic_tonnetz(y=y, sr=sr)
            print(f"   Shape: {harmonic_tonnetz.shape}")

            # Test statistics
            print("\n3. Tonnetz Statistics:")
            stats = extractor.extract_tonnetz_statistics(tonnetz)
            for stat_name, values in stats.items():
                print(f"   {stat_name} shape: {values.shape}")

            # Test comprehensive features
            print("\n4. Comprehensive Tonnetz Features:")
            comp_features = extractor.extract_comprehensive_features(y=y, sr=sr)
            for feature_name, features in comp_features.items():
                if isinstance(features, dict):
                    print(f"   {feature_name}: {len(features)} statistics")
                elif features is not None:
                    print(f"   {feature_name}: {features.shape}")
                else:
                    print(f"   {feature_name}: Failed")

            # Test tonnetz-chroma comparison
            print("\n5. Tonnetz-Chroma Comparison:")
            comparison = extractor.tonnetz_to_chroma_comparison(y=y, sr=sr)
            for feature_name, features in comparison.items():
                print(f"   {feature_name}: {features.shape}")

            # Display tonnetz dimension meanings
            print("\n6. Tonnetz Dimension Meanings:")
            print("   Dimension 0: Fifth x-axis")
            print("   Dimension 1: Fifth y-axis")
            print("   Dimension 2: Minor x-axis")
            print("   Dimension 3: Minor y-axis")
            print("   Dimension 4: Major x-axis")
            print("   Dimension 5: Major y-axis")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")