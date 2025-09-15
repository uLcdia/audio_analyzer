"""
Chroma Feature Extraction Module

This module provides comprehensive chroma feature extraction capabilities using different
transform methods (STFT, CQT, CENS, VQT) from librosa.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Dict, Union, Any, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class ChromaExtractor:
    """
    A class to extract various chroma features using different transform methods.

    Provides four different chroma extraction methods:
    - STFT-based chroma (chroma_stft)
    - Constant-Q Transform chroma (chroma_cqt)
    - Chroma Energy Normalized Statistics (chroma_cens)
    - Variable-Q Transform chroma (chroma_vqt)
    """

    def __init__(self):
        """Initialize the ChromaExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for chroma analysis.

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

    def chroma_stft(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        norm: Optional[float] = np.inf,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: str = 'hann',
        center: bool = True,
        pad_mode: Literal['constant', 'edge', 'linear_ramp', 'reflect', 'symmetric', 'empty'] = 'constant',
        tuning: Optional[float] = None,
        n_chroma: int = 12,
        **kwargs
    ) -> np.ndarray:
        """
        Compute a chromagram from a waveform or power spectrogram using STFT.

        This implementation is derived from chromagram_E [1].

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            S (Optional[np.ndarray]): Power spectrogram.
            norm (Optional[float]): Column-wise normalization. If None, no normalization is performed.
            n_fft (int): FFT window size if provided y, sr instead of S. Defaults to 2048.
            hop_length (int): Hop length if provided y, sr instead of S. Defaults to 512.
            win_length (Optional[int]): Each frame of audio is windowed by window().
            window (str): Window specification. Defaults to 'hann'.
            center (bool): If True, the signal y is padded so that frame t is centered at y[t * hop_length].
            pad_mode (str): Padding mode to use at the edges of the signal if center=True.
            tuning (Optional[float]): Deviation from A440 tuning in fractional chroma bins.
            n_chroma (int): Number of chroma bins to produce. Defaults to 12.
            **kwargs: Additional keyword arguments to parameterize chroma filters.

        Returns:
            np.ndarray: Normalized energy for each chroma bin at each frame (shape: n_chroma, t).

        Raises:
            Exception: For errors during chroma computation.

        References:
            [1] Ellis, Daniel P.W. "Chroma feature analysis and synthesis" 2007/04/21
                https://www.ee.columbia.edu/~dpwe/resources/matlab/chroma-ansyn/
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            chroma = librosa.feature.chroma_stft(
                y=y_data,
                sr=sr_data,
                S=S,
                norm=norm,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
                pad_mode=pad_mode,
                tuning=tuning,
                n_chroma=n_chroma,
                **kwargs
            )

            logger.info(f"STFT chroma features computed: shape {chroma.shape}")
            return chroma

        except Exception as e:
            logger.error(f"Error computing STFT chroma features: {e}")
            raise

    def chroma_cqt(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        C: Optional[np.ndarray] = None,
        hop_length: int = 512,
        fmin: Optional[float] = None,
        norm: Optional[float] = np.inf,
        threshold: float = 0.0,
        tuning: Optional[float] = None,
        n_chroma: int = 12,
        n_octaves: int = 7,
        window: Optional[np.ndarray] = None,
        bins_per_octave: int = 36,
        cqt_mode: str = 'full'
    ) -> np.ndarray:
        """
        Compute a constant-Q chromagram.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            C (Optional[np.ndarray]): A pre-computed constant-Q spectrogram.
            hop_length (int): Number of samples between successive chroma frames. Defaults to 512.
            fmin (Optional[float]): Minimum frequency to analyze in the CQT. Default: C1 ~= 32.7 Hz.
            norm (Optional[float]): Column-wise normalization of the chromagram.
            threshold (float): Pre-normalization energy threshold. Values below are discarded.
            tuning (Optional[float]): Deviation (in fractions of a CQT bin) from A440 tuning.
            n_chroma (int): Number of chroma bins to produce. Defaults to 12.
            n_octaves (int): Number of octaves to analyze above fmin. Defaults to 7.
            window (Optional[np.ndarray]): Optional window parameter to filters.cq_to_chroma.
            bins_per_octave (int): Number of bins per octave in the CQT. Defaults to 36.
            cqt_mode (str): Constant-Q transform mode ('full' or 'hybrid'). Defaults to 'full'.

        Returns:
            np.ndarray: The output chromagram (shape: n_chroma, t).

        Raises:
            Exception: For errors during chroma computation.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            chroma = librosa.feature.chroma_cqt(
                y=y_data,
                sr=sr_data,
                C=C,
                hop_length=hop_length,
                fmin=fmin,
                norm=norm,
                threshold=threshold,
                tuning=tuning,
                n_chroma=n_chroma,
                n_octaves=n_octaves,
                window=window,
                bins_per_octave=bins_per_octave,
                cqt_mode=cqt_mode
            )

            logger.info(f"CQT chroma features computed: shape {chroma.shape}")
            return chroma

        except Exception as e:
            logger.error(f"Error computing CQT chroma features: {e}")
            raise

    def chroma_cens(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        C: Optional[np.ndarray] = None,
        hop_length: int = 512,
        fmin: Optional[float] = None,
        tuning: Optional[float] = None,
        n_chroma: int = 12,
        n_octaves: int = 7,
        bins_per_octave: int = 36,
        cqt_mode: str = 'full',
        window: Optional[np.ndarray] = None,
        norm: int = 2,
        win_len_smooth: int = 41,
        smoothing_window: str = 'hann'
    ) -> np.ndarray:
        """
        Compute the chroma variant "Chroma Energy Normalized" (CENS).

        CENS features are robust to dynamics, timbre and articulation, making them
        commonly used in audio matching and retrieval applications.

        The computation follows these steps after obtaining chroma vectors:
        1. L-1 normalization of each chroma vector
        2. Quantization of amplitude based on "log-like" amplitude thresholds
        3. (optional) Smoothing with sliding window
        4. (not implemented) Downsampling

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            C (Optional[np.ndarray]): A pre-computed constant-Q spectrogram.
            hop_length (int): Number of samples between successive chroma frames. Defaults to 512.
            fmin (Optional[float]): Minimum frequency to analyze in the CQT. Default: C1 ~= 32.7 Hz.
            tuning (Optional[float]): Deviation (in fractions of a CQT bin) from A440 tuning.
            n_chroma (int): Number of chroma bins to produce. Defaults to 12.
            n_octaves (int): Number of octaves to analyze above fmin. Defaults to 7.
            bins_per_octave (int): Number of bins per octave in the CQT. Defaults to 36.
            cqt_mode (str): Constant-Q transform mode ('full' or 'hybrid'). Defaults to 'full'.
            window (Optional[np.ndarray]): Optional window parameter to filters.cq_to_chroma.
            norm (int): Column-wise normalization of the chromagram. Defaults to 2.
            win_len_smooth (int): Length of temporal smoothing window. None disables smoothing. Defaults to 41.
            smoothing_window (str): Type of window function for temporal smoothing. Defaults to 'hann'.

        Returns:
            np.ndarray: The output CENS chromagram (shape: n_chroma, t).

        Raises:
            Exception: For errors during chroma computation.

        References:
            Meinard Müller and Sebastian Ewert "Chroma Toolbox: MATLAB implementations
            for extracting variants of chroma-based audio features" In Proceedings of
            the International Conference on Music Information Retrieval (ISMIR), 2011.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            cens = librosa.feature.chroma_cens(
                y=y_data,
                sr=sr_data,
                C=C,
                hop_length=hop_length,
                fmin=fmin,
                tuning=tuning,
                n_chroma=n_chroma,
                n_octaves=n_octaves,
                bins_per_octave=bins_per_octave,
                cqt_mode=cqt_mode,
                window=window,
                norm=norm,
                win_len_smooth=win_len_smooth,
                smoothing_window=smoothing_window
            )

            logger.info(f"CENS chroma features computed: shape {cens.shape}")
            return cens

        except Exception as e:
            logger.error(f"Error computing CENS chroma features: {e}")
            raise

    def chroma_vqt(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        V: Optional[np.ndarray] = None,
        hop_length: int = 512,
        fmin: Optional[float] = None,
        intervals: str = 'equal',
        norm: Optional[float] = np.inf,
        threshold: float = 0.0,
        n_octaves: int = 7,
        bins_per_octave: int = 12,
        gamma: float = 0
    ) -> np.ndarray:
        """
        Compute a variable-Q chromagram.

        This differs from CQT-based chroma by supporting non-equal temperament intervals.
        Unlike CQT- and STFT-based chroma, VQT chroma does not aggregate energy from
        neighboring frequency bands. The number of chroma features produced equals the
        number of intervals used (bins_per_octave).

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            V (Optional[np.ndarray]): A pre-computed variable-Q spectrogram.
            hop_length (int): Number of samples between successive chroma frames. Defaults to 512.
            fmin (Optional[float]): Minimum frequency to analyze in the CQT. Default: C1 ~= 32.7 Hz.
            intervals (str): Interval set specification ('equal', 'pythagorean', 'ji3', etc). Defaults to 'equal'.
            norm (Optional[float]): Column-wise normalization of the chromagram.
            threshold (float): Pre-normalization energy threshold. Values below are discarded.
            n_octaves (int): Number of octaves to analyze above fmin. Defaults to 7.
            bins_per_octave (int): Number of bins per octave in the VQT. Defaults to 12.
            gamma (float): Bandwidth offset for determining filter lengths. Defaults to 0.

        Returns:
            np.ndarray: The output chromagram (shape: bins_per_octave, t).

        Raises:
            Exception: For errors during chroma computation.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            chroma = librosa.feature.chroma_vqt(
                y=y_data,
                sr=sr_data,
                V=V,
                hop_length=hop_length,
                fmin=fmin,
                intervals=intervals,
                norm=norm,
                threshold=threshold,
                n_octaves=n_octaves,
                bins_per_octave=bins_per_octave,
                gamma=gamma
            )

            logger.info(f"VQT chroma features computed: shape {chroma.shape}")
            return chroma

        except Exception as e:
            logger.error(f"Error computing VQT chroma features: {e}")
            raise

    def extract_all_chroma_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        methods: Optional[list[str]] = None,
        **kwargs
    ) -> Dict[str, Union[np.ndarray, None]]:
        """
        Extract all available chroma features or a subset based on specified methods.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            methods (Optional[list[str]]): List of methods to compute.
                                         Options: ['stft', 'cqt', 'cens', 'vqt'].
                                         If None, computes all methods.
            **kwargs: Additional arguments passed to individual chroma methods.

        Returns:
            Dict[str, Union[np.ndarray, None]]: Dictionary containing chroma features for each method.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        if methods is None:
            methods = ['stft', 'cqt', 'cens', 'vqt']

        features = {}

        if 'stft' in methods:
            try:
                features['chroma_stft'] = self.chroma_stft(y_data, sr_data, **kwargs)
            except Exception as e:
                logger.warning(f"STFT chroma could not be computed: {e}")
                features['chroma_stft'] = None

        if 'cqt' in methods:
            try:
                features['chroma_cqt'] = self.chroma_cqt(y_data, sr_data, **kwargs)
            except Exception as e:
                logger.warning(f"CQT chroma could not be computed: {e}")
                features['chroma_cqt'] = None

        if 'cens' in methods:
            try:
                features['chroma_cens'] = self.chroma_cens(y_data, sr_data, **kwargs)
            except Exception as e:
                logger.warning(f"CENS chroma could not be computed: {e}")
                features['chroma_cens'] = None

        if 'vqt' in methods:
            try:
                features['chroma_vqt'] = self.chroma_vqt(y_data, sr_data, **kwargs)
            except Exception as e:
                logger.warning(f"VQT chroma could not be computed: {e}")
                features['chroma_vqt'] = None

        logger.info(f"Chroma feature extraction completed for methods: {methods}")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = ChromaExtractor()

        try:
            print("\n=== Chroma Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test individual methods
            print("\n1. STFT Chroma:")
            chroma_stft = extractor.chroma_stft(y, sr)
            print(f"   Shape: {chroma_stft.shape}")

            print("\n2. CQT Chroma:")
            chroma_cqt = extractor.chroma_cqt(y, sr)
            print(f"   Shape: {chroma_cqt.shape}")

            print("\n3. CENS Chroma:")
            chroma_cens = extractor.chroma_cens(y, sr)
            print(f"   Shape: {chroma_cens.shape}")

            print("\n4. VQT Chroma:")
            chroma_vqt = extractor.chroma_vqt(y, sr)
            print(f"   Shape: {chroma_vqt.shape}")

            # Test all features extraction
            print("\n5. All Chroma Features:")
            all_features = extractor.extract_all_chroma_features(y, sr)
            for method, features in all_features.items():
                if features is not None:
                    print(f"   {method}: {features.shape}")
                else:
                    print(f"   {method}: Failed")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")