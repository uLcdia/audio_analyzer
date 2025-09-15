"""
Fourier Tempogram Feature Extraction Module

This module provides Fourier tempogram computation capabilities using librosa's fourier_tempogram function.
The Fourier tempogram computes the short-time Fourier transform of the onset strength envelope.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class FourierTempogramExtractor:
    """
    A class to extract Fourier tempogram features from audio signals.

    Provides Fourier tempogram computation using short-time Fourier transform
    of the onset strength envelope. This represents tempo patterns in the frequency domain.
    """

    def __init__(self):
        """Initialize the FourierTempogramExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for Fourier tempogram analysis.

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

    def fourier_tempogram(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        win_length: int = 384,
        center: bool = True,
        window: str = 'hann'
    ) -> np.ndarray:
        """
        Compute the Fourier tempogram: short-time Fourier transform of onset strength envelope.

        The Fourier tempogram provides a frequency-domain representation of tempo patterns,
        which can be useful for analyzing rhythmic content that varies over time.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope
                as provided by librosa.onset.onset_strength. Multi-channel is supported.
            hop_length (int): Number of audio samples between successive onset measurements.
                Defaults to 512.
            win_length (int): Length of the onset window (in frames/onset measurements).
                The default settings (384) corresponds to 384 * hop_length / sr ~= 8.9s.
                Defaults to 384.
            center (bool): If True, onset windows are centered. If False, windows are
                left-aligned. Defaults to True.
            window (str): A window specification as in stft. Defaults to 'hann'.

        Returns:
            np.ndarray: Complex short-time Fourier transform of the onset envelope with
                shape (win_length // 2 + 1, n_frames).

        Raises:
            Exception: For errors during Fourier tempogram computation.

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> ft = extractor.fourier_tempogram(y=y, sr=sr)
            >>> print(f"Fourier tempogram shape: {ft.shape}")

            Using pre-computed onset envelope:
            >>> onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            >>> ft = extractor.fourier_tempogram(onset_envelope=onset_env, sr=sr)
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            fourier_tg = librosa.feature.fourier_tempogram(
                y=y_data,
                sr=sr_data if sr_data is not None else 22050,
                onset_envelope=onset_envelope,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                window=window
            )

            logger.info(f"Fourier tempogram features computed: shape {fourier_tg.shape}")
            return fourier_tg

        except Exception as e:
            logger.error(f"Error computing Fourier tempogram features: {e}")
            raise

    def fourier_tempogram_from_onset(
        self,
        onset_envelope: np.ndarray,
        sr: int,
        hop_length: int = 512,
        win_length: int = 384,
        center: bool = True,
        window: str = 'hann'
    ) -> np.ndarray:
        """
        Compute Fourier tempogram directly from onset strength envelope.

        This is a convenience method for when you already have a computed onset envelope.

        Args:
            onset_envelope (np.ndarray): Pre-computed onset strength envelope.
            sr (int): Sampling rate.
            hop_length (int): Hop length used for onset computation. Defaults to 512.
            win_length (int): STFT window length. Defaults to 384.
            center (bool): Whether to center windows. Defaults to True.
            window (str): Window specification. Defaults to 'hann'.

        Returns:
            np.ndarray: Complex Fourier tempogram with shape (win_length // 2 + 1, n_frames).

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
            >>> ft = extractor.fourier_tempogram_from_onset(onset_env, sr, hop_length=512)
        """
        try:
            fourier_tg = librosa.feature.fourier_tempogram(
                y=None,
                sr=sr,
                onset_envelope=onset_envelope,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                window=window
            )

            logger.info(f"Fourier tempogram from onset computed: shape {fourier_tg.shape}")
            return fourier_tg

        except Exception as e:
            logger.error(f"Error computing Fourier tempogram from onset: {e}")
            raise

    def fourier_tempogram_magnitude(
        self,
        fourier_tempogram: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute magnitude of Fourier tempogram.

        Args:
            fourier_tempogram (Optional[np.ndarray]): Pre-computed complex Fourier tempogram.
                If None, will compute from audio.
            y (Optional[np.ndarray]): Audio time series (used if fourier_tempogram is None).
            sr (Optional[int]): Sampling rate (used if fourier_tempogram is None).
            **kwargs: Additional arguments for fourier_tempogram computation.

        Returns:
            np.ndarray: Magnitude of Fourier tempogram.

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> magnitude = extractor.fourier_tempogram_magnitude(y=y, sr=sr)
        """
        try:
            if fourier_tempogram is None:
                fourier_tempogram = self.fourier_tempogram(y, sr, **kwargs)

            magnitude = np.abs(fourier_tempogram)

            logger.info(f"Fourier tempogram magnitude computed: shape {magnitude.shape}")
            return magnitude

        except Exception as e:
            logger.error(f"Error computing Fourier tempogram magnitude: {e}")
            raise

    def fourier_tempogram_phase(
        self,
        fourier_tempogram: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute phase of Fourier tempogram.

        Args:
            fourier_tempogram (Optional[np.ndarray]): Pre-computed complex Fourier tempogram.
                If None, will compute from audio.
            y (Optional[np.ndarray]): Audio time series (used if fourier_tempogram is None).
            sr (Optional[int]): Sampling rate (used if fourier_tempogram is None).
            **kwargs: Additional arguments for fourier_tempogram computation.

        Returns:
            np.ndarray: Phase of Fourier tempogram in radians.

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> phase = extractor.fourier_tempogram_phase(y=y, sr=sr)
        """
        try:
            if fourier_tempogram is None:
                fourier_tempogram = self.fourier_tempogram(y, sr, **kwargs)

            phase = np.angle(fourier_tempogram)

            logger.info(f"Fourier tempogram phase computed: shape {phase.shape}")
            return phase

        except Exception as e:
            logger.error(f"Error computing Fourier tempogram phase: {e}")
            raise

    def fourier_tempogram_power(
        self,
        fourier_tempogram: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute power (squared magnitude) of Fourier tempogram.

        Args:
            fourier_tempogram (Optional[np.ndarray]): Pre-computed complex Fourier tempogram.
                If None, will compute from audio.
            y (Optional[np.ndarray]): Audio time series (used if fourier_tempogram is None).
            sr (Optional[int]): Sampling rate (used if fourier_tempogram is None).
            **kwargs: Additional arguments for fourier_tempogram computation.

        Returns:
            np.ndarray: Power of Fourier tempogram.

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> power = extractor.fourier_tempogram_power(y=y, sr=sr)
        """
        try:
            if fourier_tempogram is None:
                fourier_tempogram = self.fourier_tempogram(y, sr, **kwargs)

            power = np.abs(fourier_tempogram) ** 2

            logger.info(f"Fourier tempogram power computed: shape {power.shape}")
            return power

        except Exception as e:
            logger.error(f"Error computing Fourier tempogram power: {e}")
            raise

    def compare_fourier_autocorr_tempograms(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        win_length: int = 384,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Compare Fourier tempogram with autocorrelation tempogram.

        This method computes both Fourier and autocorrelation-based tempograms
        for comparative analysis of rhythmic content representation.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length. Defaults to 512.
            win_length (int): Window length. Defaults to 384.
            **kwargs: Additional arguments for tempogram computation.

        Returns:
            dict[str, np.ndarray]: Dictionary containing:
                - 'fourier_tempogram': Complex Fourier tempogram
                - 'fourier_magnitude': Magnitude of Fourier tempogram
                - 'autocorr_tempogram': Autocorrelation-based tempogram
                - 'onset_envelope': The onset strength envelope used

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> comparison = extractor.compare_fourier_autocorr_tempograms(y=y, sr=sr)
            >>> print(f"Fourier shape: {comparison['fourier_tempogram'].shape}")
            >>> print(f"Autocorr shape: {comparison['autocorr_tempogram'].shape}")
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Compute or use provided onset envelope
            if onset_envelope is None:
                onset_envelope = librosa.onset.onset_strength(
                    y=y_data, sr=sr_data, hop_length=hop_length
                )

            # Compute Fourier tempogram
            fourier_tg = self.fourier_tempogram(
                y=y_data, sr=sr_data, onset_envelope=onset_envelope,
                hop_length=hop_length, win_length=win_length, **kwargs
            )

            # Compute magnitude
            fourier_magnitude = np.abs(fourier_tg)

            # Compute autocorrelation tempogram for comparison
            autocorr_tg = librosa.feature.tempogram(
                y=y_data, sr=sr_data, onset_envelope=onset_envelope,
                hop_length=hop_length, win_length=win_length,
                center=kwargs.get('center', True),
                window=kwargs.get('window', 'hann'),
                norm=np.inf
            )

            result = {
                'fourier_tempogram': fourier_tg,
                'fourier_magnitude': fourier_magnitude,
                'autocorr_tempogram': autocorr_tg,
                'onset_envelope': onset_envelope
            }

            logger.info("Fourier-autocorrelation tempogram comparison completed")
            return result

        except Exception as e:
            logger.error(f"Error in Fourier-autocorrelation tempogram comparison: {e}")
            raise

    def extract_fourier_tempogram_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_magnitude: bool = True,
        include_phase: bool = False,
        include_power: bool = True,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract comprehensive Fourier tempogram features from audio.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_magnitude (bool): Whether to include magnitude. Defaults to True.
            include_phase (bool): Whether to include phase. Defaults to False.
            include_power (bool): Whether to include power. Defaults to True.
            **kwargs: Additional arguments passed to fourier_tempogram method.

        Returns:
            dict[str, np.ndarray]: Dictionary containing Fourier tempogram features.

        Examples:
            >>> extractor = FourierTempogramExtractor()
            >>> features = extractor.extract_fourier_tempogram_features(audio_path="song.wav")
            >>> print(f"Available features: {list(features.keys())}")
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Compute main Fourier tempogram
        fourier_tg = self.fourier_tempogram(y_data, sr_data, **kwargs)
        features['fourier_tempogram'] = fourier_tg

        # Compute magnitude if requested
        if include_magnitude:
            magnitude = np.abs(fourier_tg)
            features['fourier_magnitude'] = magnitude

        # Compute phase if requested
        if include_phase:
            phase = np.angle(fourier_tg)
            features['fourier_phase'] = phase

        # Compute power if requested
        if include_power:
            power = np.abs(fourier_tg) ** 2
            features['fourier_power'] = power

        logger.info(f"Fourier tempogram feature extraction completed with {len(features)} features")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = FourierTempogramExtractor()

        try:
            print("\n=== Fourier Tempogram Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic Fourier tempogram
            print("\n1. Basic Fourier Tempogram:")
            fourier_tg = extractor.fourier_tempogram(y, sr)
            print(f"   Shape: {fourier_tg.shape}")
            print(f"   Complex dtype: {fourier_tg.dtype}")

            # Test magnitude
            print("\n2. Fourier Tempogram Magnitude:")
            magnitude = extractor.fourier_tempogram_magnitude(fourier_tg)
            print(f"   Shape: {magnitude.shape}")
            print(f"   Range: [{magnitude.min():.3f}, {magnitude.max():.3f}]")

            # Test phase
            print("\n3. Fourier Tempogram Phase:")
            phase = extractor.fourier_tempogram_phase(fourier_tg)
            print(f"   Shape: {phase.shape}")
            print(f"   Range: [{phase.min():.3f}, {phase.max():.3f}] radians")

            # Test power
            print("\n4. Fourier Tempogram Power:")
            power = extractor.fourier_tempogram_power(fourier_tg)
            print(f"   Shape: {power.shape}")
            print(f"   Range: [{power.min():.3f}, {power.max():.3f}]")

            # Test with custom parameters
            print("\n5. Custom Parameters:")
            fourier_tg_custom = extractor.fourier_tempogram(
                y, sr, hop_length=256, win_length=192, window='hamming'
            )
            print(f"   Custom shape: {fourier_tg_custom.shape}")

            # Test comprehensive features
            print("\n6. All Fourier Tempogram Features:")
            all_features = extractor.extract_fourier_tempogram_features(
                y, sr, include_phase=True
            )
            for feature_name, features in all_features.items():
                print(f"   {feature_name}: {features.shape}")

            # Test comparison with autocorrelation
            print("\n7. Fourier vs Autocorrelation Comparison:")
            comparison = extractor.compare_fourier_autocorr_tempograms(y, sr)
            print(f"   Fourier tempogram: {comparison['fourier_tempogram'].shape}")
            print(f"   Autocorr tempogram: {comparison['autocorr_tempogram'].shape}")
            print(f"   Fourier magnitude: {comparison['fourier_magnitude'].shape}")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")