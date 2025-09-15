"""
MFCC Feature Extraction Module

This module provides comprehensive MFCC (Mel-frequency Cepstral Coefficients)
feature extraction capabilities using librosa's mfcc function.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class MFCCExtractor:
    """
    A class to extract MFCC (Mel-frequency Cepstral Coefficients) features.

    Provides MFCC computation from audio time series or pre-computed
    log-power Mel spectrograms using librosa's mfcc function.
    """

    def __init__(self):
        """Initialize the MFCCExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for MFCC analysis.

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

    def mfcc(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_mfcc: int = 20,
        dct_type: Literal[1, 2, 3] = 2,
        norm: Optional[Literal['ortho']] = 'ortho',
        lifter: float = 0,
        mel_norm: Optional[Union[Literal['slaney'], float]] = 'slaney',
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
        dtype: type = np.float32,
        **kwargs
    ) -> np.ndarray:
        """
        Compute MFCC (Mel-frequency Cepstral Coefficients).

        If a log-power Mel spectrogram S is provided, then the MFCC is computed directly.
        If a time-series input y, sr is provided, then the MFCC is computed from the
        mel-spectrogram of y.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of y.
            S (Optional[np.ndarray]): Log-power Mel spectrogram.
            n_mfcc (int): Number of MFCCs to return. Defaults to 20.
            dct_type (Literal[1, 2, 3]): Discrete cosine transform (DCT) type.
                By default, DCT type-2 is used. Defaults to 2.
            norm (Optional[Literal['ortho']]): If dct_type is 2 or 3, setting norm='ortho'
                uses an ortho-normal DCT basis. Normalization is not supported for dct_type=1.
                Defaults to 'ortho'.
            lifter (float): If lifter>0, apply liftering (cepstral filtering) to the MFCCs.
                Setting lifter >= 2 * n_mfcc emphasizes the higher-order coefficients.
                As lifter increases, the coefficient weighting becomes approximately linear.
                Defaults to 0.
            mel_norm (Optional[Union[str, float]]): Normalization argument to melspectrogram.
                If 'slaney', divide the triangular mel weights by the width of the mel band.
                Defaults to 'slaney'.
            n_fft (int): Length of the FFT window. Used only if operating on time series input.
                Defaults to 2048.
            hop_length (int): Number of samples between successive frames. Defaults to 512.
            win_length (Optional[int]): Each frame of audio is windowed by window().
                The window will be of length win_length and then padded with zeros to match n_fft.
                If unspecified, defaults to win_length = n_fft.
            window (str): Window specification. Defaults to 'hann'.
            center (bool): If True, the signal y is padded so that frame t is centered at
                y[t * hop_length]. If False, then frame t begins at y[t * hop_length].
                Defaults to True.
            pad_mode (str): Padding mode to use at the edges of the signal if center=True.
                By default, uses zero padding. Defaults to 'constant'.
            power (float): Exponent applied to the spectrum before calculating the melspectrogram
                when the input is a time signal. e.g. 1 for magnitude, 2 for power. Defaults to 2.0.
            n_mels (int): Number of Mel bands to generate. Defaults to 128.
            fmin (float): Lowest frequency (in Hz). Defaults to 0.0.
            fmax (Optional[float]): Highest frequency (in Hz). If None, use fmax = sr / 2.0.
            htk (bool): Use HTK formula instead of Slaney. Defaults to False.
            dtype (type): The data type of the output basis. Defaults to np.float32.
            **kwargs: Additional keyword arguments for mel filter bank parameters.

        Returns:
            np.ndarray: MFCC sequence with shape (n_mfcc, t).

        Raises:
            Exception: For errors during MFCC computation.

        Examples:
            >>> extractor = MFCCExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> mfccs = extractor.mfcc(y=y, sr=sr)

            Using a pre-computed log-power Mel spectrogram:
            >>> S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            >>> mfccs = extractor.mfcc(S=librosa.power_to_db(S))

        Warning:
            If multi-channel audio input y is provided, the MFCC calculation will depend on
            the peak loudness (in decibels) across all channels. The result may differ from
            independent MFCC calculation of each channel.
        """
        try:
            if S is not None:
                # Use provided log-power Mel spectrogram
                mfccs = librosa.feature.mfcc(
                    S=S,
                    n_mfcc=n_mfcc,
                    dct_type=dct_type,
                    norm=norm,
                    lifter=lifter,
                    **kwargs
                )
            else:
                # Use audio time series
                y_data, sr_data = self._get_audio_data(y, sr)

                mfccs = librosa.feature.mfcc(
                    y=y_data,
                    sr=sr_data,
                    n_mfcc=n_mfcc,
                    dct_type=dct_type,
                    norm=norm,
                    lifter=lifter,
                    mel_norm=mel_norm,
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
                    dtype=dtype,
                    **kwargs
                )

            logger.info(f"MFCC features computed: shape {mfccs.shape}")
            return mfccs

        except Exception as e:
            logger.error(f"Error computing MFCC features: {e}")
            raise

    def delta_mfcc(
        self,
        mfccs: np.ndarray,
        width: int = 9,
        order: int = 1,
        axis: int = -1,
        mode: str = 'interp',
        **kwargs
    ) -> np.ndarray:
        """
        Compute delta features: local estimate of the derivative of the input data along
        the selected axis.

        This is commonly used to compute delta and delta-delta (acceleration) features
        from MFCCs.

        Args:
            mfccs (np.ndarray): Input MFCC features.
            width (int): Number of frames over which to compute the delta features.
                Defaults to 9.
            order (int): The order of the difference operator. 1 for first-order derivative
                (delta), 2 for second-order (delta-delta). Defaults to 1.
            axis (int): The axis along which to compute deltas. Defaults to -1 (time axis).
            mode (str): Mode parameter to numpy.pad when handling frame boundaries.
                Defaults to 'interp'.
            **kwargs: Additional arguments to librosa.feature.delta.

        Returns:
            np.ndarray: Delta features with the same shape as input mfccs.

        Examples:
            >>> extractor = MFCCExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> mfccs = extractor.mfcc(y=y, sr=sr)
            >>> delta = extractor.delta_mfcc(mfccs, order=1)  # First derivatives
            >>> delta2 = extractor.delta_mfcc(mfccs, order=2)  # Second derivatives
        """
        try:
            deltas = librosa.feature.delta(
                mfccs,
                width=width,
                order=order,
                axis=axis,
                mode=mode,
                **kwargs
            )
            logger.info(f"Delta MFCC features computed: shape {deltas.shape}, order={order}")
            return deltas
        except Exception as e:
            logger.error(f"Error computing delta MFCC features: {e}")
            raise

    def extract_mfcc_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_deltas: bool = True,
        include_delta_deltas: bool = True,
        delta_width: int = 9,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract comprehensive MFCC features including deltas and delta-deltas.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_deltas (bool): Whether to include first-order delta features.
                Defaults to True.
            include_delta_deltas (bool): Whether to include second-order delta features.
                Defaults to True.
            delta_width (int): Width parameter for delta computation. Defaults to 9.
            **kwargs: Additional arguments passed to mfcc method.

        Returns:
            dict[str, np.ndarray]: Dictionary containing MFCC features.
                Keys include 'mfcc' and optionally 'mfcc_delta', 'mfcc_delta2'.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Compute MFCCs
        mfccs = self.mfcc(y_data, sr_data, **kwargs)
        features['mfcc'] = mfccs

        # Compute delta features
        if include_deltas:
            delta = self.delta_mfcc(mfccs, width=delta_width, order=1)
            features['mfcc_delta'] = delta

        # Compute delta-delta features
        if include_delta_deltas:
            delta2 = self.delta_mfcc(mfccs, width=delta_width, order=2)
            features['mfcc_delta2'] = delta2

        logger.info(f"MFCC feature extraction completed with {len(features)} feature sets")
        return features

    def extract_mfcc_statistics(
        self,
        mfccs: np.ndarray,
        axis: int = 1
    ) -> dict[str, np.ndarray]:
        """
        Extract statistical features from MFCC coefficients.

        Args:
            mfccs (np.ndarray): Input MFCC features with shape (n_mfcc, t).
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to 1.

        Returns:
            dict[str, np.ndarray]: Dictionary containing statistical features:
                - 'mean': Mean values along the specified axis
                - 'std': Standard deviation values along the specified axis
                - 'min': Minimum values along the specified axis
                - 'max': Maximum values along the specified axis

        Examples:
            >>> extractor = MFCCExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> mfccs = extractor.mfcc(y=y, sr=sr)
            >>> stats = extractor.extract_mfcc_statistics(mfccs)
        """
        try:
            stats = {
                'mean': np.mean(mfccs, axis=axis),
                'std': np.std(mfccs, axis=axis),
                'min': np.min(mfccs, axis=axis),
                'max': np.max(mfccs, axis=axis)
            }
            logger.info(f"MFCC statistics computed for {len(stats)} measures")
            return stats
        except Exception as e:
            logger.error(f"Error computing MFCC statistics: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = MFCCExtractor()

        try:
            print("\n=== MFCC Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic MFCCs
            print("\n1. Basic MFCCs:")
            mfccs = extractor.mfcc(y, sr)
            print(f"   Shape: {mfccs.shape}")

            # Test with custom parameters
            print("\n2. MFCCs with custom parameters:")
            mfccs_custom = extractor.mfcc(
                y, sr, n_mfcc=13, hop_length=256, n_mels=64
            )
            print(f"   Shape: {mfccs_custom.shape}")

            # Test delta features
            print("\n3. Delta and Delta-Delta features:")
            delta = extractor.delta_mfcc(mfccs, order=1)
            delta2 = extractor.delta_mfcc(mfccs, order=2)
            print(f"   Delta shape: {delta.shape}")
            print(f"   Delta-Delta shape: {delta2.shape}")

            # Test comprehensive feature extraction
            print("\n4. Comprehensive MFCC features:")
            all_features = extractor.extract_mfcc_features(y, sr)
            for feature_name, features in all_features.items():
                print(f"   {feature_name}: {features.shape}")

            # Test statistics
            print("\n5. MFCC Statistics:")
            stats = extractor.extract_mfcc_statistics(mfccs)
            for stat_name, values in stats.items():
                print(f"   {stat_name}: {values.shape}, range: [{values.min():.3f}, {values.max():.3f}]")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")