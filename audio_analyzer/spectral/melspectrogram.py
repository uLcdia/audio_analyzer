"""
Mel-spectrogram Feature Extraction Module

This module provides comprehensive mel-spectrogram feature extraction capabilities
using librosa's melspectrogram function.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class MelspectrogramExtractor:
    """
    A class to extract mel-scaled spectrogram features.

    Provides mel-spectrogram computation either from audio time series or
    pre-computed power spectrograms using librosa's melspectrogram function.
    """

    def __init__(self):
        """Initialize the MelspectrogramExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for mel-spectrogram analysis.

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

    def melspectrogram(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: str = 'hann',
        center: bool = True,
        pad_mode: Literal['constant', 'edge', 'linear_ramp', 'reflect', 'symmetric', 'empty'] = 'constant',
        power: float = 2.0,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
        htk: bool = False,
        norm: Optional[Union[str, float]] = 'slaney',
        dtype: type = np.float32,
        **kwargs
    ) -> np.ndarray:
        """
        Compute a mel-scaled spectrogram.

        If a spectrogram input S is provided, then it is mapped directly onto the mel basis.
        If a time-series input y, sr is provided, then its magnitude spectrogram S is first
        computed, and then mapped onto the mel scale.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            S (Optional[np.ndarray]): Spectrogram input.
            n_fft (int): Length of the FFT window. Defaults to 2048.
            hop_length (int): Number of samples between successive frames. Defaults to 512.
            win_length (Optional[int]): Each frame of audio is windowed by window().
                The window will be of length win_length and then padded with zeros to match n_fft.
                If unspecified, defaults to win_length = n_fft.
            window (str): Window specification. Defaults to 'hann'.
            center (bool): If True, the signal y is padded so that frame t is centered at y[t * hop_length].
                If False, then frame t begins at y[t * hop_length]. Defaults to True.
            pad_mode (str): Padding mode to use at the edges of the signal if center=True.
                By default, uses zero padding. Defaults to 'constant'.
            power (float): Exponent for the magnitude melspectrogram. e.g., 1 for energy, 2 for power, etc.
                Defaults to 2.0.
            n_mels (int): Number of Mel bands to generate. Defaults to 128.
            fmin (float): Lowest frequency (in Hz). Defaults to 0.0.
            fmax (Optional[float]): Highest frequency (in Hz). If None, use fmax = sr / 2.0.
            htk (bool): Use HTK formula instead of Slaney. Defaults to False.
            norm (Optional[Union[str, float]]): If 'slaney', divide the triangular mel weights by
                the width of the mel band (area normalization). If numeric, use librosa.util.normalize
                to normalize each filter by to unit l_p norm. Otherwise, leave all the triangles
                aiming for a peak value of 1.0. Defaults to 'slaney'.
            dtype (type): The data type of the output basis. Defaults to np.float32.
            **kwargs: Additional keyword arguments for mel filter bank parameters.

        Returns:
            np.ndarray: Mel spectrogram with shape (n_mels, t).

        Raises:
            Exception: For errors during mel-spectrogram computation.

        Examples:
            >>> extractor = MelspectrogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> mel_spec = extractor.melspectrogram(y=y, sr=sr)

            Using a pre-computed power spectrogram:
            >>> D = np.abs(librosa.stft(y))**2
            >>> mel_spec = extractor.melspectrogram(S=D, sr=sr)
        """
        try:
            if S is not None:
                # Use provided spectrogram
                if sr is None:
                    raise ValueError("Sampling rate (sr) must be provided when using spectrogram input (S)")

                mel_spec = librosa.feature.melspectrogram(
                    S=S,
                    sr=sr,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=center,
                    pad_mode=pad_mode,
                    power=power,
                    n_mels=n_mels,
                    fmin=fmin,
                    fmax=fmax,
                    htk=htk,
                    norm=norm,
                    dtype=dtype,
                    **kwargs
                )
            else:
                # Use audio time series
                y_data, sr_data = self._get_audio_data(y, sr)

                mel_spec = librosa.feature.melspectrogram(
                    y=y_data,
                    sr=sr_data,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=center,
                    pad_mode=pad_mode,
                    power=power,
                    n_mels=n_mels,
                    fmin=fmin,
                    fmax=fmax,
                    htk=htk,
                    norm=norm,
                    dtype=dtype,
                    **kwargs
                )

            logger.info(f"Mel-spectrogram computed: shape {mel_spec.shape}")
            return mel_spec

        except Exception as e:
            logger.error(f"Error computing mel-spectrogram: {e}")
            raise

    def melspectrogram_to_db(
        self,
        S: np.ndarray,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: Optional[float] = 80.0
    ) -> np.ndarray:
        """
        Convert a mel-spectrogram to decibel (dB) units.

        Args:
            S (np.ndarray): Input mel-spectrogram.
            ref (float): Reference power. Defaults to 1.0.
            amin (float): Minimum threshold for S (must be positive). Defaults to 1e-10.
            top_db (Optional[float]): Threshold the output at top_db below the peak.
                If None, no thresholding is performed. Defaults to 80.0.

        Returns:
            np.ndarray: S_db ~= 10 * log10(S / ref)

        Examples:
            >>> extractor = MelspectrogramExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> mel_spec = extractor.melspectrogram(y=y, sr=sr)
            >>> mel_db = extractor.melspectrogram_to_db(mel_spec)
        """
        try:
            mel_db = librosa.power_to_db(S, ref=ref, amin=amin, top_db=top_db)
            logger.info(f"Mel-spectrogram converted to dB: shape {mel_db.shape}")
            return mel_db
        except Exception as e:
            logger.error(f"Error converting mel-spectrogram to dB: {e}")
            raise

    def extract_mel_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        return_db: bool = True,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract mel-spectrogram features with optional dB conversion.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            return_db (bool): Whether to also return dB version. Defaults to True.
            **kwargs: Additional arguments passed to melspectrogram method.

        Returns:
            dict[str, np.ndarray]: Dictionary containing mel-spectrogram features.
                Keys include 'melspectrogram' and optionally 'melspectrogram_db'.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Compute mel-spectrogram
        mel_spec = self.melspectrogram(y_data, sr_data, **kwargs)
        features['melspectrogram'] = mel_spec

        # Optionally convert to dB
        if return_db:
            mel_db = self.melspectrogram_to_db(mel_spec)
            features['melspectrogram_db'] = mel_db

        logger.info(f"Mel-spectrogram feature extraction completed")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = MelspectrogramExtractor()

        try:
            print("\n=== Mel-spectrogram Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic mel-spectrogram
            print("\n1. Basic Mel-spectrogram:")
            mel_spec = extractor.melspectrogram(y, sr)
            print(f"   Shape: {mel_spec.shape}")

            # Test with custom parameters
            print("\n2. Mel-spectrogram with custom parameters:")
            mel_spec_custom = extractor.melspectrogram(
                y, sr, n_mels=64, fmax=8000, hop_length=256
            )
            print(f"   Shape: {mel_spec_custom.shape}")

            # Test dB conversion
            print("\n3. Convert to dB:")
            mel_db = extractor.melspectrogram_to_db(mel_spec)
            print(f"   dB range: {mel_db.min():.2f} to {mel_db.max():.2f} dB")

            # Test all features extraction
            print("\n4. All Mel Features:")
            all_features = extractor.extract_mel_features(y, sr)
            for feature_name, features in all_features.items():
                print(f"   {feature_name}: {features.shape}")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")