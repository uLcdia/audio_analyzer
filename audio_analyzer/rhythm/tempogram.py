"""
Tempogram Feature Extraction Module

This module provides tempogram computation capabilities using librosa's tempogram function.
The tempogram represents local autocorrelation of the onset strength envelope.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class TempogramExtractor:
    """
    A class to extract tempogram features from audio signals.

    Provides tempogram computation using local autocorrelation of onset strength envelope.
    The tempogram is a time-frequency representation showing tempo patterns over time.
    """

    def __init__(self):
        """Initialize the TempogramExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for tempogram analysis.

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
            tuple[np.ndarray, int]: Audio time series and sampling rate.
        """
        return self._audio_loader.get_audio_data(y, sr)

    def tempogram(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        win_length: int = 384,
        center: bool = True,
        window: str = 'hann',
        norm: Optional[float] = np.inf
    ) -> np.ndarray:
        """
        Compute the tempogram: local autocorrelation of the onset strength envelope.

        The tempogram is computed by applying local autocorrelation to the onset strength
        envelope using a sliding window approach.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope
                as provided by librosa.onset.onset_strength. If multi-dimensional,
                tempograms are computed independently for each band (first dimension).
            hop_length (int): Number of audio samples between successive onset measurements.
                Defaults to 512.
            win_length (int): Length of the onset autocorrelation window (in frames/onset
                measurements). The default settings (384) corresponds to
                384 * hop_length / sr ~= 8.9s. Defaults to 384.
            center (bool): If True, onset autocorrelation windows are centered.
                If False, windows are left-aligned. Defaults to True.
            window (str): A window specification as in stft. Defaults to 'hann'.
            norm (Optional[float]): Normalization mode. Set to None to disable normalization.
                Defaults to np.inf.

        Returns:
            np.ndarray: Localized autocorrelation of the onset strength envelope with
                shape (win_length, n_frames). If given multi-band input
                (onset_envelope.shape==(m,n)) then tempogram[i] is the tempogram
                of onset_envelope[i].

        Raises:
            Exception: For errors during tempogram computation.

        Examples:
            >>> extractor = TempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tempogram = extractor.tempogram(y=y, sr=sr)
            >>> print(f"Tempogram shape: {tempogram.shape}")

            Using pre-computed onset envelope:
            >>> onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            >>> tempogram = extractor.tempogram(onset_envelope=onset_env, sr=sr)
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            tempogram = librosa.feature.tempogram(
                y=y_data,
                sr=sr_data if sr_data is not None else 22050,
                onset_envelope=onset_envelope,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                window=window,
                norm=norm
            )

            logger.info(f"Tempogram features computed: shape {tempogram.shape}")
            return tempogram

        except Exception as e:
            logger.error(f"Error computing tempogram features: {e}")
            raise

    def tempogram_from_onset(
        self,
        onset_envelope: np.ndarray,
        sr: int,
        hop_length: int = 512,
        win_length: int = 384,
        center: bool = True,
        window: str = 'hann',
        norm: Optional[float] = np.inf
    ) -> np.ndarray:
        """
        Compute tempogram directly from onset strength envelope.

        This is a convenience method for when you already have a computed onset envelope.

        Args:
            onset_envelope (np.ndarray): Pre-computed onset strength envelope.
            sr (int): Sampling rate.
            hop_length (int): Hop length used for onset computation. Defaults to 512.
            win_length (int): Autocorrelation window length. Defaults to 384.
            center (bool): Whether to center windows. Defaults to True.
            window (str): Window specification. Defaults to 'hann'.
            norm (Optional[float]): Normalization mode. Defaults to np.inf.

        Returns:
            np.ndarray: Tempogram with shape (win_length, n_frames).

        Examples:
            >>> extractor = TempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
            >>> tempogram = extractor.tempogram_from_onset(onset_env, sr, hop_length=512)
        """
        try:
            tempogram = librosa.feature.tempogram(
                y=None,
                sr=sr,
                onset_envelope=onset_envelope,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                window=window,
                norm=norm
            )

            logger.info(f"Tempogram from onset computed: shape {tempogram.shape}")
            return tempogram

        except Exception as e:
            logger.error(f"Error computing tempogram from onset: {e}")
            raise

    def tempogram_statistics(
        self,
        tempogram: np.ndarray,
        axis: int = 0
    ) -> dict[str, np.ndarray]:
        """
        Extract statistical features from tempogram.

        Args:
            tempogram (np.ndarray): Input tempogram with shape (win_length, n_frames).
            axis (int): Axis along which to compute statistics. Defaults to 0 (lag axis).

        Returns:
            dict[str, np.ndarray]: Dictionary containing statistical features:
                - 'mean': Mean values along the specified axis
                - 'std': Standard deviation values along the specified axis
                - 'max': Maximum values along the specified axis
                - 'argmax': Indices of maximum values along the specified axis

        Examples:
            >>> extractor = TempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tempogram = extractor.tempogram(y=y, sr=sr)
            >>> stats = extractor.tempogram_statistics(tempogram)
            >>> print(f"Mean tempogram energy: {stats['mean'].mean():.3f}")
        """
        try:
            stats = {
                'mean': np.mean(tempogram, axis=axis),
                'std': np.std(tempogram, axis=axis),
                'max': np.max(tempogram, axis=axis),
                'argmax': np.argmax(tempogram, axis=axis)
            }

            logger.info(f"Tempogram statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing tempogram statistics: {e}")
            raise

    def global_tempogram(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        max_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute global autocorrelation tempogram for comparison with local tempogram.

        This computes the global autocorrelation of the entire onset strength envelope,
        which can be used as a reference against the local tempogram analysis.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length for onset computation. Defaults to 512.
            max_size (Optional[int]): Maximum lag for autocorrelation. If None, uses
                the length determined from default tempogram window size.

        Returns:
            np.ndarray: Global autocorrelation with shape (max_size,).

        Examples:
            >>> extractor = TempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> global_ac = extractor.global_tempogram(y=y, sr=sr)
            >>> print(f"Global autocorr shape: {global_ac.shape}")
        """
        try:
            if onset_envelope is None:
                y_data, sr_data = self._get_audio_data(y, sr)
                onset_envelope = librosa.onset.onset_strength(
                    y=y_data, sr=sr_data, hop_length=hop_length
                )

            if max_size is None:
                max_size = 384  # Default tempogram window length

            global_ac = librosa.autocorrelate(onset_envelope, max_size=max_size)
            global_ac = librosa.util.normalize(global_ac)

            logger.info(f"Global tempogram computed: shape {global_ac.shape}")
            return global_ac

        except Exception as e:
            logger.error(f"Error computing global tempogram: {e}")
            raise

    def extract_tempogram_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_statistics: bool = True,
        include_global: bool = True,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract comprehensive tempogram features from audio.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_statistics (bool): Whether to include statistical features.
                Defaults to True.
            include_global (bool): Whether to include global autocorrelation.
                Defaults to True.
            **kwargs: Additional arguments passed to tempogram method.

        Returns:
            dict[str, np.ndarray]: Dictionary containing tempogram features.

        Examples:
            >>> extractor = TempogramExtractor()
            >>> features = extractor.extract_tempogram_features(audio_path="song.wav")
            >>> print(f"Available features: {list(features.keys())}")
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Compute main tempogram
        tempogram = self.tempogram(y_data, sr_data, **kwargs)
        features['tempogram'] = tempogram

        # Compute statistics if requested
        if include_statistics:
            stats = self.tempogram_statistics(tempogram)
            for stat_name, stat_values in stats.items():
                features[f'tempogram_{stat_name}'] = stat_values

        # Compute global autocorrelation if requested
        if include_global:
            hop_length = kwargs.get('hop_length', 512)
            global_ac = self.global_tempogram(
                y_data, sr_data, hop_length=hop_length
            )
            features['global_autocorr'] = global_ac

        logger.info(f"Tempogram feature extraction completed with {len(features)} features")
        return features

    def compare_local_global_tempogram(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        win_length: int = 384,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Compare local tempogram with global autocorrelation.

        This method computes both local and global tempogram representations
        for comparative analysis.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length. Defaults to 512.
            win_length (int): Window length for local analysis. Defaults to 384.
            **kwargs: Additional arguments for tempogram computation.

        Returns:
            dict[str, np.ndarray]: Dictionary containing:
                - 'local_tempogram': Local tempogram analysis
                - 'global_autocorr': Global autocorrelation
                - 'mean_local': Mean of local tempogram over time
                - 'onset_envelope': The onset strength envelope used

        Examples:
            >>> extractor = TempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> comparison = extractor.compare_local_global_tempogram(y=y, sr=sr)
            >>> print(f"Local shape: {comparison['local_tempogram'].shape}")
            >>> print(f"Global shape: {comparison['global_autocorr'].shape}")
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Compute or use provided onset envelope
            if onset_envelope is None:
                onset_envelope = librosa.onset.onset_strength(
                    y=y_data, sr=sr_data, hop_length=hop_length
                )

            # Compute local tempogram
            local_tempogram = self.tempogram(
                y=y_data, sr=sr_data, onset_envelope=onset_envelope,
                hop_length=hop_length, win_length=win_length, **kwargs
            )

            # Compute global autocorrelation
            global_autocorr = self.global_tempogram(
                onset_envelope=onset_envelope, hop_length=hop_length, max_size=win_length
            )

            # Mean local tempogram for comparison
            mean_local = np.mean(local_tempogram, axis=1)

            result = {
                'local_tempogram': local_tempogram,
                'global_autocorr': global_autocorr,
                'mean_local': mean_local,
                'onset_envelope': onset_envelope
            }

            logger.info("Local-global tempogram comparison completed")
            return result

        except Exception as e:
            logger.error(f"Error in local-global tempogram comparison: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = TempogramExtractor()

        try:
            print("\n=== Tempogram Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic tempogram
            print("\n1. Basic Tempogram:")
            tempogram = extractor.tempogram(y, sr)
            print(f"   Shape: {tempogram.shape}")

            # Test with custom parameters
            print("\n2. Custom Parameters Tempogram:")
            tempogram_custom = extractor.tempogram(
                y, sr, hop_length=256, win_length=192, window='hamming'
            )
            print(f"   Shape: {tempogram_custom.shape}")

            # Test tempogram statistics
            print("\n3. Tempogram Statistics:")
            stats = extractor.tempogram_statistics(tempogram)
            for stat_name, values in stats.items():
                if stat_name == 'argmax':
                    print(f"   {stat_name}: shape {values.shape}, "
                          f"mean: {values.mean():.1f}")
                else:
                    print(f"   {stat_name}: shape {values.shape}, "
                          f"mean: {values.mean():.3f}")

            # Test global tempogram
            print("\n4. Global Tempogram:")
            global_ac = extractor.global_tempogram(y, sr)
            print(f"   Shape: {global_ac.shape}")
            print(f"   Peak at lag: {np.argmax(global_ac)}")

            # Test comprehensive features
            print("\n5. All Tempogram Features:")
            all_features = extractor.extract_tempogram_features(y, sr)
            for feature_name, features in all_features.items():
                print(f"   {feature_name}: {features.shape}")

            # Test local-global comparison
            print("\n6. Local-Global Comparison:")
            comparison = extractor.compare_local_global_tempogram(y, sr)
            print(f"   Local tempogram: {comparison['local_tempogram'].shape}")
            print(f"   Global autocorr: {comparison['global_autocorr'].shape}")
            print(f"   Mean local: {comparison['mean_local'].shape}")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")