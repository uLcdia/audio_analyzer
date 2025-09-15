"""
Tempogram Ratio Feature Extraction Module

This module provides tempogram ratio computation capabilities using librosa's tempogram_ratio function.
Tempogram ratio features (spectral rhythm patterns) summarize energy at metrically important tempo multiples.
"""

import librosa
import numpy as np
import logging
import scipy.stats
from typing import Optional, Union, Callable
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class TempogramRatioExtractor:
    """
    A class to extract tempogram ratio features from audio signals.

    Provides tempogram ratio computation, also known as spectral rhythm patterns.
    These features summarize energy at metrically important multiples of the tempo,
    capturing rhythmic subdivisions like eighth notes, sixteenth notes, etc.
    """

    # Default metrical subdivision factors as specified in the librosa documentation
    DEFAULT_FACTORS = np.array([
        4.0,        # Sixteenth note
        8.0/3.0,    # Dotted sixteenth
        3.0,        # Eighth triplet
        2.0,        # Eighth note
        4.0/3.0,    # Dotted eighth
        3.0/2.0,    # Quarter triplet
        1.0,        # Quarter note
        2.0/3.0,    # Dotted quarter
        3.0/4.0,    # Half triplet
        1.0/2.0,    # Half note
        1.0/3.0,    # Dotted half note
        3.0/8.0,    # Whole triplet
        1.0/4.0     # Whole note
    ])

    def __init__(self):
        """Initialize the TempogramRatioExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for tempogram ratio analysis.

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

    def tempogram_ratio(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        tg: Optional[np.ndarray] = None,
        bpm: Optional[np.ndarray] = None,
        hop_length: int = 512,
        win_length: int = 384,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        max_tempo: float = 320.0,
        freqs: Optional[np.ndarray] = None,
        factors: Optional[np.ndarray] = None,
        aggregate: Optional[Callable] = None,
        prior: Optional[scipy.stats.rv_continuous] = None,
        center: bool = True,
        window: str = 'hann',
        kind: str = 'linear',
        fill_value: float = 0.0,
        norm: Optional[float] = np.inf
    ) -> np.ndarray:
        """
        Compute tempogram ratio features (spectral rhythm patterns).

        This function summarizes the energy at metrically important multiples of the tempo.
        By default, it measures energy at various metrical subdivisions relative to the
        estimated tempo.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate of the time series.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            tg (Optional[np.ndarray]): Pre-computed tempogram. If provided, then y and
                onset_envelope are ignored, and win_length is inferred from the shape.
            bpm (Optional[np.ndarray]): Pre-computed tempo estimate. This must be a
                per-frame estimate and have dimension compatible with tg.
            hop_length (int): Hop length of the time series. Defaults to 512.
            win_length (int): Window length of the autocorrelation window for tempogram
                calculation. Defaults to 384.
            start_bpm (float): Initial guess of the BPM if bpm is not provided. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            max_tempo (float): If provided, only estimate tempo below this threshold. Defaults to 320.0.
            freqs (Optional[np.ndarray]): Frequencies (in BPM) of the tempogram axis.
            factors (Optional[np.ndarray]): Multiples of the fundamental tempo (bpm) to estimate.
                If not provided, uses default metrical subdivision factors.
            aggregate (Optional[Callable]): Aggregation function for estimating global tempogram ratio.
                If None, then ratios are estimated independently for each frame.
            prior (Optional[scipy.stats.rv_continuous]): A prior distribution over tempo (in BPM).
                If given, start_bpm and std_bpm will be ignored.
            center (bool): If True, onset windows are centered. If False, windows are left-aligned.
                Defaults to True.
            window (str): A window specification as in stft. Defaults to 'hann'.
            kind (str): Interpolation mode for measuring tempogram ratios. Defaults to 'linear'.
            fill_value (float): Value to fill when extrapolating beyond observed frequency range.
                Defaults to 0.0.
            norm (Optional[float]): Normalization mode. Set to None to disable normalization.
                Defaults to np.inf.

        Returns:
            np.ndarray: The tempogram ratio for the specified factors. If aggregate is provided,
                the trailing time axis will be removed. If aggregate is not provided (default),
                ratios will be estimated for each frame.

        Raises:
            Exception: For errors during tempogram ratio computation.

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tgr = extractor.tempogram_ratio(y=y, sr=sr)
            >>> print(f"Tempogram ratio shape: {tgr.shape}")

            Using custom factors:
            >>> custom_factors = np.array([2.0, 1.0, 0.5])  # eighth, quarter, half notes
            >>> tgr = extractor.tempogram_ratio(y=y, sr=sr, factors=custom_factors)
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Use default factors if none provided
            if factors is None:
                factors = self.DEFAULT_FACTORS

            tgr = librosa.feature.tempogram_ratio(
                y=y_data,
                sr=sr_data if sr_data is not None else 22050,
                onset_envelope=onset_envelope,
                tg=tg,
                bpm=bpm,
                hop_length=hop_length,
                win_length=win_length,
                start_bpm=start_bpm,
                std_bpm=std_bpm,
                max_tempo=max_tempo,
                freqs=freqs,
                factors=factors,
                aggregate=aggregate,
                prior=prior,
                center=center,
                window=window,
                kind=kind,
                fill_value=fill_value,
                norm=norm
            )

            logger.info(f"Tempogram ratio features computed: shape {tgr.shape}")
            return tgr

        except Exception as e:
            logger.error(f"Error computing tempogram ratio features: {e}")
            raise

    def tempogram_ratio_from_tempogram(
        self,
        tg: np.ndarray,
        sr: int,
        bpm: Optional[np.ndarray] = None,
        hop_length: int = 512,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        max_tempo: float = 320.0,
        factors: Optional[np.ndarray] = None,
        aggregate: Optional[Callable] = None,
        prior: Optional[scipy.stats.rv_continuous] = None,
        kind: str = 'linear',
        fill_value: float = 0.0
    ) -> np.ndarray:
        """
        Compute tempogram ratio directly from a pre-computed tempogram.

        Args:
            tg (np.ndarray): Pre-computed tempogram.
            sr (int): Sampling rate.
            bpm (Optional[np.ndarray]): Pre-computed tempo estimate.
            hop_length (int): Hop length used for tempogram computation. Defaults to 512.
            start_bpm (float): Initial BPM guess if bpm not provided. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            max_tempo (float): Maximum tempo threshold. Defaults to 320.0.
            factors (Optional[np.ndarray]): Tempo multiples to estimate.
            aggregate (Optional[Callable]): Aggregation function.
            prior (Optional[scipy.stats.rv_continuous]): Prior distribution over tempo.
            kind (str): Interpolation mode. Defaults to 'linear'.
            fill_value (float): Fill value for extrapolation. Defaults to 0.0.

        Returns:
            np.ndarray: Tempogram ratio features.

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tg = librosa.feature.tempogram(y=y, sr=sr)
            >>> tgr = extractor.tempogram_ratio_from_tempogram(tg, sr)
        """
        try:
            if factors is None:
                factors = self.DEFAULT_FACTORS

            tgr = librosa.feature.tempogram_ratio(
                y=None,
                sr=sr,
                tg=tg,
                bpm=bpm,
                hop_length=hop_length,
                start_bpm=start_bpm,
                std_bpm=std_bpm,
                max_tempo=max_tempo,
                factors=factors,
                aggregate=aggregate,
                prior=prior,
                kind=kind,
                fill_value=fill_value
            )

            logger.info(f"Tempogram ratio from tempogram computed: shape {tgr.shape}")
            return tgr

        except Exception as e:
            logger.error(f"Error computing tempogram ratio from tempogram: {e}")
            raise

    def global_tempogram_ratio(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        factors: Optional[np.ndarray] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute global (aggregated) tempogram ratio features.

        This is a convenience method that computes tempogram ratios with aggregation
        enabled to produce a single summary vector.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            factors (Optional[np.ndarray]): Tempo multiples to estimate.
            **kwargs: Additional arguments passed to tempogram_ratio.

        Returns:
            np.ndarray: Global tempogram ratio with shape (n_factors,).

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> global_tgr = extractor.global_tempogram_ratio(y=y, sr=sr)
            >>> print(f"Global tempogram ratio shape: {global_tgr.shape}")
        """
        # Force aggregation
        kwargs['aggregate'] = np.mean
        return self.tempogram_ratio(y=y, sr=sr, factors=factors, **kwargs)

    def dynamic_tempogram_ratio(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        factors: Optional[np.ndarray] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Compute dynamic (frame-wise) tempogram ratio features.

        This is a convenience method that computes tempogram ratios without aggregation
        to produce time-varying features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            factors (Optional[np.ndarray]): Tempo multiples to estimate.
            **kwargs: Additional arguments passed to tempogram_ratio.

        Returns:
            np.ndarray: Dynamic tempogram ratio with shape (n_factors, n_frames).

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> dynamic_tgr = extractor.dynamic_tempogram_ratio(y=y, sr=sr)
            >>> print(f"Dynamic tempogram ratio shape: {dynamic_tgr.shape}")
        """
        # Force no aggregation
        kwargs['aggregate'] = None
        return self.tempogram_ratio(y=y, sr=sr, factors=factors, **kwargs)

    def get_factor_descriptions(self, factors: Optional[np.ndarray] = None) -> list[str]:
        """
        Get human-readable descriptions for tempogram ratio factors.

        Args:
            factors (Optional[np.ndarray]): Factor array. If None, uses default factors.

        Returns:
            list[str]: List of descriptions for each factor.

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> descriptions = extractor.get_factor_descriptions()
            >>> for i, desc in enumerate(descriptions):
            ...     print(f"Factor {i}: {desc}")
        """
        if factors is None:
            factors = self.DEFAULT_FACTORS

        descriptions = []
        default_descriptions = [
            "Sixteenth note", "Dotted sixteenth", "Eighth triplet", "Eighth note",
            "Dotted eighth", "Quarter triplet", "Quarter note", "Dotted quarter",
            "Half triplet", "Half note", "Dotted half note", "Whole triplet", "Whole note"
        ]

        for factor in factors:
            # Find matching factor in DEFAULT_FACTORS
            match_found = False
            for j, default_factor in enumerate(self.DEFAULT_FACTORS):
                if np.allclose(factor, default_factor):
                    descriptions.append(default_descriptions[j])
                    match_found = True
                    break

            if not match_found:
                descriptions.append(f"Factor {factor:.3f}")

        return descriptions

    def tempogram_ratio_statistics(
        self,
        tgr: np.ndarray,
        axis: int = 1
    ) -> dict[str, np.ndarray]:
        """
        Extract statistical features from tempogram ratio.

        Args:
            tgr (np.ndarray): Input tempogram ratio features.
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to 1.

        Returns:
            dict[str, np.ndarray]: Dictionary containing statistical features.

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tgr = extractor.dynamic_tempogram_ratio(y=y, sr=sr)
            >>> stats = extractor.tempogram_ratio_statistics(tgr)
        """
        try:
            stats = {
                'mean': np.mean(tgr, axis=axis),
                'std': np.std(tgr, axis=axis),
                'max': np.max(tgr, axis=axis),
                'min': np.min(tgr, axis=axis),
                'argmax': np.argmax(tgr, axis=axis)
            }

            logger.info(f"Tempogram ratio statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing tempogram ratio statistics: {e}")
            raise

    def extract_tempogram_ratio_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        include_global: bool = True,
        include_dynamic: bool = True,
        include_statistics: bool = True,
        factors: Optional[np.ndarray] = None,
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract comprehensive tempogram ratio features from audio.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            include_global (bool): Whether to include global features. Defaults to True.
            include_dynamic (bool): Whether to include dynamic features. Defaults to True.
            include_statistics (bool): Whether to include statistical features. Defaults to True.
            factors (Optional[np.ndarray]): Tempo multiples to estimate.
            **kwargs: Additional arguments passed to tempogram_ratio methods.

        Returns:
            dict[str, np.ndarray]: Dictionary containing tempogram ratio features.

        Examples:
            >>> extractor = TempogramRatioExtractor()
            >>> features = extractor.extract_tempogram_ratio_features(audio_path="song.wav")
            >>> print(f"Available features: {list(features.keys())}")
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        if factors is None:
            factors = self.DEFAULT_FACTORS

        # Global tempogram ratio
        if include_global:
            global_tgr = self.global_tempogram_ratio(
                y_data, sr_data, factors=factors, **kwargs
            )
            features['global_tempogram_ratio'] = global_tgr

        # Dynamic tempogram ratio
        if include_dynamic:
            dynamic_tgr = self.dynamic_tempogram_ratio(
                y_data, sr_data, factors=factors, **kwargs
            )
            features['dynamic_tempogram_ratio'] = dynamic_tgr

            # Statistics from dynamic features
            if include_statistics:
                stats = self.tempogram_ratio_statistics(dynamic_tgr)
                for stat_name, stat_values in stats.items():
                    features[f'tgr_{stat_name}'] = stat_values

        logger.info(f"Tempogram ratio feature extraction completed with {len(features)} features")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = TempogramRatioExtractor()

        try:
            print("\n=== Tempogram Ratio Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test basic tempogram ratio
            print("\n1. Basic Tempogram Ratio:")
            tgr = extractor.dynamic_tempogram_ratio(y, sr)
            print(f"   Shape: {tgr.shape}")
            print(f"   Factors used: {len(extractor.DEFAULT_FACTORS)}")

            # Show factor descriptions
            print("\n2. Factor Descriptions:")
            descriptions = extractor.get_factor_descriptions()
            for i, desc in enumerate(descriptions[:5]):  # Show first 5
                print(f"   Factor {i} ({extractor.DEFAULT_FACTORS[i]:.3f}): {desc}")
            print(f"   ... and {len(descriptions)-5} more")

            # Test global tempogram ratio
            print("\n3. Global Tempogram Ratio:")
            global_tgr = extractor.global_tempogram_ratio(y, sr)
            print(f"   Shape: {global_tgr.shape}")
            print(f"   Max energy at factor: {np.argmax(global_tgr)} "
                  f"({descriptions[np.argmax(global_tgr)]})")

            # Test custom factors
            print("\n4. Custom Factors (simple subdivisions):")
            custom_factors = np.array([2.0, 1.0, 0.5, 0.25])  # 8th, quarter, half, whole
            custom_descriptions = ["Eighth", "Quarter", "Half", "Whole"]
            custom_tgr = extractor.dynamic_tempogram_ratio(y, sr, factors=custom_factors)
            print(f"   Shape: {custom_tgr.shape}")

            # Test statistics
            print("\n5. Tempogram Ratio Statistics:")
            stats = extractor.tempogram_ratio_statistics(tgr)
            for stat_name, values in stats.items():
                if stat_name == 'argmax':
                    print(f"   {stat_name}: shape {values.shape}, most frequent: "
                          f"{np.bincount(values).argmax()}")
                else:
                    print(f"   {stat_name}: shape {values.shape}, "
                          f"range [{values.min():.3f}, {values.max():.3f}]")

            # Test comprehensive features
            print("\n6. All Tempogram Ratio Features:")
            all_features = extractor.extract_tempogram_ratio_features(y, sr)
            for feature_name, features in all_features.items():
                print(f"   {feature_name}: {features.shape}")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")