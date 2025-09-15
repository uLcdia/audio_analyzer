"""
Spectral Feature Extraction Module

This module provides comprehensive spectral feature extraction capabilities
including centroid, bandwidth, contrast, flatness, and rolloff using librosa.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union, Tuple, Any
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class SpectralExtractor:
    """
    A class to extract various spectral features.

    Provides spectral feature extraction methods:
    - Spectral centroid
    - Spectral bandwidth
    - Spectral contrast
    - Spectral flatness
    - Spectral rolloff
    """

    def __init__(self):
        """Initialize the SpectralExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
        """
        Load an audio file for spectral analysis.

        Args:
            audio_path (str): Path to the audio file.
            mono (bool): Whether to convert to mono. Defaults to True.

        Returns:
            Tuple[np.ndarray, int]: Audio time series and sampling rate.
        """
        return self._audio_loader.load_audio(audio_path, mono)

    def _get_audio_data(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Get audio data from arguments or pre-loaded data.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.

        Returns:
            Tuple[np.ndarray, int]: Audio data and sampling rate.
        """
        if y is None or sr is None:
            raise ValueError(
                "Either provide both 'y' and 'sr', or load audio separately"
            )
        return y, sr

    def extract_centroid(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        freq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute the spectral centroid.

        Each frame of a magnitude spectrogram is normalized and treated as a
        distribution over frequency bins, from which the mean (centroid) is extracted per frame.

        Args:
            y: Audio time series.
            sr: Audio sampling rate of y.
            S: (optional) spectrogram magnitude.
            n_fft: FFT window size.
            hop_length: Hop length for STFT.
            win_length: Each frame window length.
            window: Window specification.
            center: If True, pad signal so frame t is centered at y[t * hop_length].
            pad_mode: Padding mode if center=True.
            freq: Center frequencies for spectrogram bins.

        Returns:
            np.ndarray: Centroid frequencies, shape (..., 1, t).
        """
        if S is not None:
            # If spectrogram is provided, use default sr
            sr = sr or 22050
        else:
            y, sr = self._get_audio_data(y, sr)
        return librosa.feature.spectral_centroid(
            y=y,
            sr=sr,
            S=S,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            freq=freq,
        )

    def extract_bandwidth(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        freq: Optional[np.ndarray] = None,
        centroid: Optional[np.ndarray] = None,
        norm: bool = True,
        p: float = 2,
    ) -> np.ndarray:
        """
        Compute p'th-order spectral bandwidth.

        Args:
            y: Audio time series.
            sr: Audio sampling rate of y.
            S: (optional) spectrogram magnitude.
            n_fft: FFT window size.
            hop_length: Hop length for STFT.
            win_length: Each frame window length.
            window: Window specification.
            center: If True, pad signal so frame t is centered at y[t * hop_length].
            pad_mode: Padding mode if center=True.
            freq: Center frequencies for spectrogram bins.
            centroid: Pre-computed centroid frequencies.
            norm: Normalize per-frame spectral energy.
            p: Power to raise deviation from spectral centroid.

        Returns:
            np.ndarray: Frequency bandwidth for each frame, shape (..., 1, t).
        """
        y, sr = self._get_audio_data(y, sr)
        return librosa.feature.spectral_bandwidth(
            y=y,
            sr=sr,
            S=S,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            freq=freq,
            centroid=centroid,
            norm=norm,
            p=p,
        )

    def extract_contrast(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        freq: Optional[np.ndarray] = None,
        fmin: float = 200.0,
        n_bands: int = 6,
        quantile: float = 0.02,
        linear: bool = False,
    ) -> np.ndarray:
        """
        Compute spectral contrast.

        Each frame of a spectrogram S is divided into sub-bands. For each sub-band,
        the energy contrast is estimated by comparing the mean energy in the top
        quantile (peak energy) to that of the bottom quantile (valley energy).

        Args:
            y: Audio time series.
            sr: Audio sampling rate of y.
            S: (optional) spectrogram magnitude.
            n_fft: FFT window size.
            hop_length: Hop length for STFT.
            win_length: Each frame window length.
            window: Window specification.
            center: If True, pad signal so frame t is centered at y[t * hop_length].
            pad_mode: Padding mode if center=True.
            freq: Center frequencies for spectrogram bins.
            fmin: Frequency cutoff for the first bin.
            n_bands: Number of frequency bands.
            quantile: Quantile for determining peaks and valleys.
            linear: If True, return linear difference; else logarithmic.

        Returns:
            np.ndarray: Spectral contrast values, shape (..., n_bands + 1, t).
        """
        y, sr = self._get_audio_data(y, sr)
        return librosa.feature.spectral_contrast(
            y=y,
            sr=sr,
            S=S,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            freq=freq,
            fmin=fmin,
            n_bands=n_bands,
            quantile=quantile,
            linear=linear,
        )

    def extract_flatness(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        amin: float = 1e-10,
        power: float = 2.0,
    ) -> np.ndarray:
        """
        Compute spectral flatness.

        Spectral flatness (or tonality coefficient) is a measure to quantify how much
        noise-like a sound is, as opposed to being tone-like.

        Args:
            y: Audio time series.
            sr: Audio sampling rate of y.
            S: (optional) pre-computed spectrogram magnitude.
            n_fft: FFT window size.
            hop_length: Hop length for STFT.
            win_length: Each frame window length.
            window: Window specification.
            center: If True, pad signal so frame t is centered at y[t * hop_length].
            pad_mode: Padding mode if center=True.
            amin: Minimum threshold for S.
            power: Exponent for the magnitude spectrogram.

        Returns:
            np.ndarray: Spectral flatness for each frame, shape (..., 1, t).
        """
        if S is None:
            y, sr = self._get_audio_data(y, sr)
        return librosa.feature.spectral_flatness(
            y=y,
            S=S,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            amin=amin,
            power=power,
        )

    def extract_rolloff(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        freq: Optional[np.ndarray] = None,
        roll_percent: float = 0.85,
    ) -> np.ndarray:
        """
        Compute roll-off frequency.

        The roll-off frequency is defined for each frame as the center frequency for a
        spectrogram bin such that at least roll_percent of the energy of the spectrum
        in this frame is contained in this bin and the bins below.

        Args:
            y: Audio time series.
            sr: Audio sampling rate of y.
            S: (optional) spectrogram magnitude.
            n_fft: FFT window size.
            hop_length: Hop length for STFT.
            win_length: Each frame window length.
            window: Window specification.
            center: If True, pad signal so frame t is centered at y[t * hop_length].
            pad_mode: Padding mode if center=True.
            freq: Center frequencies for spectrogram bins.
            roll_percent: Roll-off percentage.

        Returns:
            np.ndarray: Roll-off frequency for each frame, shape (..., 1, t).
        """
        y, sr = self._get_audio_data(y, sr)
        return librosa.feature.spectral_rolloff(
            y=y,
            sr=sr,
            S=S,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            freq=freq,
            roll_percent=roll_percent,
        )
