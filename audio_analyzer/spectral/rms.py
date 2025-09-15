"""
RMS Feature Extraction Module

This module provides comprehensive RMS (Root-Mean-Square) energy
feature extraction capabilities using librosa's rms function.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Literal
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class RMSExtractor:
    """
    A class to extract RMS (Root-Mean-Square) energy features.

    Provides RMS computation either from audio time series or
    pre-computed spectrograms using librosa's rms function.
    """

    def __init__(self):
        """Initialize the RMSExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for RMS analysis.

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

    def rms(
        self,
        y: Optional[np.ndarray] = None,
        S: Optional[np.ndarray] = None,
        frame_length: int = 2048,
        hop_length: int = 512,
        center: bool = True,
        pad_mode: Literal['constant', 'edge', 'linear_ramp', 'reflect', 'symmetric'] = 'reflect',
        dtype: type = np.float32
    ) -> np.ndarray:
        """
        Compute root-mean-square (RMS) value for each frame, either from the audio
        samples y or from a spectrogram S.

        Computing the RMS value from audio samples is faster as it doesn't require a STFT
        calculation. However, using a spectrogram will give a more accurate representation
        of energy over time because its frames can be windowed, thus prefer using S if
        it's already available.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
                Required if S is not input.
            S (Optional[np.ndarray]): Spectrogram magnitude. Required if y is not input.
            frame_length (int): Length of analysis frame (in samples) for energy calculation.
                Defaults to 2048.
            hop_length (int): Hop length for STFT. Defaults to 512.
            center (bool): If True and operating on time-domain input (y), pad the signal
                by frame_length//2 on either side. If operating on spectrogram input, this
                has no effect. Defaults to True.
            pad_mode (str): Padding mode for centered analysis. Defaults to 'constant'.
            dtype (type): Data type of the output array. Defaults to np.float32.

        Returns:
            np.ndarray: RMS value for each frame with shape (1, t).

        Raises:
            ValueError: If neither y nor S is provided.
            Exception: For errors during RMS computation.

        Examples:
            >>> extractor = RMSExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> rms_energy = extractor.rms(y=y)

            Or from spectrogram input:
            >>> S, phase = librosa.magphase(librosa.stft(y))
            >>> rms_energy = extractor.rms(S=S)
        """
        try:
            if S is not None:
                # Use provided spectrogram
                rms_values = librosa.feature.rms(
                    S=S,
                    frame_length=frame_length,
                    hop_length=hop_length,
                    center=center,
                    pad_mode=pad_mode,
                    dtype=dtype
                )
            elif y is not None:
                # Use audio time series directly
                rms_values = librosa.feature.rms(
                    y=y,
                    frame_length=frame_length,
                    hop_length=hop_length,
                    center=center,
                    pad_mode=pad_mode,
                    dtype=dtype
                )
            else:
                # Try to get audio data from loader
                y_data, _ = self._get_audio_data()
                rms_values = librosa.feature.rms(
                    y=y_data,
                    frame_length=frame_length,
                    hop_length=hop_length,
                    center=center,
                    pad_mode=pad_mode,
                    dtype=dtype
                )

            logger.info(f"RMS energy computed: shape {rms_values.shape}")
            return rms_values

        except Exception as e:
            logger.error(f"Error computing RMS energy: {e}")
            raise

    def rms_statistics(
        self,
        rms_values: np.ndarray,
        axis: int = 1
    ) -> dict[str, float]:
        """
        Extract statistical features from RMS values.

        Args:
            rms_values (np.ndarray): Input RMS values with shape (1, t).
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to 1.

        Returns:
            dict[str, float]: Dictionary containing statistical features:
                - 'mean': Mean RMS energy
                - 'std': Standard deviation of RMS energy
                - 'min': Minimum RMS energy
                - 'max': Maximum RMS energy
                - 'median': Median RMS energy
                - 'range': Range (max - min) of RMS energy

        Examples:
            >>> extractor = RMSExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> rms_values = extractor.rms(y=y)
            >>> stats = extractor.rms_statistics(rms_values)
        """
        try:
            # Flatten to 1D for statistics
            rms_flat = rms_values.flatten() if rms_values.ndim > 1 else rms_values

            stats = {
                'mean': float(np.mean(rms_flat)),
                'std': float(np.std(rms_flat)),
                'min': float(np.min(rms_flat)),
                'max': float(np.max(rms_flat)),
                'median': float(np.median(rms_flat)),
                'range': float(np.max(rms_flat) - np.min(rms_flat))
            }

            logger.info(f"RMS statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing RMS statistics: {e}")
            raise

    def rms_to_db(
        self,
        rms_values: np.ndarray,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: Optional[float] = 80.0
    ) -> np.ndarray:
        """
        Convert RMS values to decibel (dB) units.

        Args:
            rms_values (np.ndarray): Input RMS values.
            ref (float): Reference power. Defaults to 1.0.
            amin (float): Minimum threshold for RMS values (must be positive). Defaults to 1e-10.
            top_db (Optional[float]): Threshold the output at top_db below the peak.
                If None, no thresholding is performed. Defaults to 80.0.

        Returns:
            np.ndarray: RMS values in dB units.

        Examples:
            >>> extractor = RMSExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> rms_values = extractor.rms(y=y)
            >>> rms_db = extractor.rms_to_db(rms_values)
        """
        try:
            rms_db = librosa.amplitude_to_db(rms_values, ref=ref, amin=amin, top_db=top_db)
            logger.info(f"RMS converted to dB: shape {rms_db.shape}")
            return rms_db
        except Exception as e:
            logger.error(f"Error converting RMS to dB: {e}")
            raise

    def extract_rms_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_statistics: bool = True,
        include_db: bool = True,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract comprehensive RMS features including statistics and dB conversion.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate (not used but included for consistency).
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_statistics (bool): Whether to include statistical features.
                Defaults to True.
            include_db (bool): Whether to include dB conversion. Defaults to True.
            **kwargs: Additional arguments passed to rms method.

        Returns:
            dict[str, np.ndarray]: Dictionary containing RMS features.
                Keys may include 'rms', 'rms_db', and 'rms_statistics'.
        """
        if audio_path:
            y_data, _ = self._audio_loader.load_audio(audio_path)
        else:
            y_data = y if y is not None else None

        features = {}

        # Compute RMS values
        rms_values = self.rms(y=y_data, **kwargs)
        features['rms'] = rms_values

        # Include dB conversion
        if include_db:
            rms_db = self.rms_to_db(rms_values)
            features['rms_db'] = rms_db

        # Include statistics
        if include_statistics:
            stats = self.rms_statistics(rms_values)
            features['rms_statistics'] = stats

        logger.info(f"RMS feature extraction completed with {len(features)} feature sets")
        return features

    def rms_onset_detection(
        self,
        rms_values: np.ndarray,
        threshold_factor: float = 1.5,
        min_interval: int = 10
    ) -> np.ndarray:
        """
        Detect onsets based on RMS energy changes.

        This is a simple onset detection method based on sudden increases in RMS energy.

        Args:
            rms_values (np.ndarray): Input RMS values with shape (1, t).
            threshold_factor (float): Factor to multiply the mean RMS to get threshold.
                Defaults to 1.5.
            min_interval (int): Minimum number of frames between detected onsets.
                Defaults to 10.

        Returns:
            np.ndarray: Frame indices where onsets are detected.

        Examples:
            >>> extractor = RMSExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> rms_values = extractor.rms(y=y)
            >>> onsets = extractor.rms_onset_detection(rms_values)
        """
        try:
            # Flatten RMS values
            rms_flat = rms_values.flatten() if rms_values.ndim > 1 else rms_values

            # Calculate threshold based on mean RMS
            threshold = np.mean(rms_flat) * threshold_factor

            # Find frames above threshold
            above_threshold = rms_flat > threshold

            # Find onset points (rising edges)
            onset_candidates = np.where(np.diff(above_threshold.astype(int)) > 0)[0] + 1

            # Filter onsets by minimum interval
            if len(onset_candidates) > 0:
                filtered_onsets = [onset_candidates[0]]
                for onset in onset_candidates[1:]:
                    if onset - filtered_onsets[-1] >= min_interval:
                        filtered_onsets.append(onset)
                onset_frames = np.array(filtered_onsets)
            else:
                onset_frames = np.array([])

            logger.info(f"RMS onset detection found {len(onset_frames)} onsets")
            return onset_frames

        except Exception as e:
            logger.error(f"Error in RMS onset detection: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = RMSExtractor()

        try:
            print("\n=== RMS Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic RMS
            print("\n1. Basic RMS Energy:")
            rms_values = extractor.rms(y=y)
            print(f"   Shape: {rms_values.shape}")
            print(f"   Range: [{rms_values.min():.6f}, {rms_values.max():.6f}]")

            # Test with custom parameters
            print("\n2. RMS with custom frame parameters:")
            rms_custom = extractor.rms(y=y, frame_length=1024, hop_length=256)
            print(f"   Shape: {rms_custom.shape}")

            # Test dB conversion
            print("\n3. Convert to dB:")
            rms_db = extractor.rms_to_db(rms_values)
            print(f"   dB range: [{rms_db.min():.2f}, {rms_db.max():.2f}] dB")

            # Test statistics
            print("\n4. RMS Statistics:")
            stats = extractor.rms_statistics(rms_values)
            for stat_name, value in stats.items():
                print(f"   {stat_name}: {value:.6f}")

            # Test comprehensive feature extraction
            print("\n5. Comprehensive RMS features:")
            all_features = extractor.extract_rms_features(y=y)
            for feature_name, features in all_features.items():
                if isinstance(features, dict):
                    print(f"   {feature_name}: {len(features)} statistics")
                else:
                    print(f"   {feature_name}: {features.shape}")

            # Test onset detection
            print("\n6. RMS-based Onset Detection:")
            onsets = extractor.rms_onset_detection(rms_values)
            print(f"   Detected {len(onsets)} onsets at frames: {onsets[:10]}...")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")