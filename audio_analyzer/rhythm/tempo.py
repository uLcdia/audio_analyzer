"""
Tempo Feature Extraction Module

This module provides tempo estimation capabilities using librosa's tempo function.
The tempo extractor can estimate both static and dynamic tempo from audio signals.
"""

import librosa
import numpy as np
import logging
import scipy.stats
from typing import Optional, Union, Callable, Any
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class TempoExtractor:
    """
    A class to extract tempo features from audio signals.

    Provides tempo estimation using onset strength envelope analysis
    with support for both static and dynamic tempo estimation.
    """

    def __init__(self):
        """Initialize the TempoExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for tempo analysis.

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

    def tempo(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        tg: Optional[np.ndarray] = None,
        hop_length: int = 512,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        ac_size: float = 8.0,
        max_tempo: float = 320.0,
        aggregate: Optional[Callable] = np.mean,
        prior: Optional[scipy.stats.rv_continuous] = None
    ) -> np.ndarray:
        """
        Estimate the tempo (beats per minute) from an audio signal.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Sampling rate of the time series.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            tg (Optional[np.ndarray]): Pre-computed tempogram. If provided, then y and
                onset_envelope are ignored, and win_length is inferred from the shape.
            hop_length (int): Hop length of the time series. Defaults to 512.
            start_bpm (float): Initial guess of the BPM. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            ac_size (float): Length (in seconds) of the auto-correlation window. Defaults to 8.0.
            max_tempo (float): If provided, only estimate tempo below this threshold. Defaults to 320.0.
            aggregate (Optional[Callable]): Aggregation function for estimating global tempo.
                If None, then tempo is estimated independently for each frame. Defaults to np.mean.
            prior (Optional[scipy.stats.rv_continuous]): A prior distribution over tempo
                (in beats per minute). By default, a pseudo-log-normal prior is used.
                If given, start_bpm and std_bpm will be ignored.

        Returns:
            np.ndarray: Estimated tempo (beats per minute). If input is multi-channel,
                one tempo estimate per channel is provided.

        Raises:
            Exception: For errors during tempo computation.

        Examples:
            >>> extractor = TempoExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tempo = extractor.tempo(y=y, sr=sr)
            >>> print(f"Estimated tempo: {tempo[0]:.2f} BPM")

            Dynamic tempo estimation:
            >>> dynamic_tempo = extractor.tempo(y=y, sr=sr, aggregate=None)
            >>> print(f"Dynamic tempo shape: {dynamic_tempo.shape}")

            Using a custom prior:
            >>> prior = scipy.stats.uniform(30, 300)  # uniform over 30-300 BPM
            >>> tempo_uniform = extractor.tempo(y=y, sr=sr, prior=prior)
        """
        try:
            if tg is None and onset_envelope is None:
                y_data, sr_data = self._get_audio_data(y, sr)
            else:
                y_data, sr_data = y, sr

            tempo = librosa.feature.tempo(
                y=y_data,
                sr=sr_data if sr_data is not None else 22050,
                onset_envelope=onset_envelope,
                tg=tg,
                hop_length=hop_length,
                start_bpm=start_bpm,
                std_bpm=std_bpm,
                ac_size=ac_size,
                max_tempo=max_tempo,
                aggregate=aggregate,
                prior=prior
            )

            logger.info(f"Tempo features computed: shape {tempo.shape}")
            return tempo

        except Exception as e:
            logger.error(f"Error computing tempo features: {e}")
            raise

    def dynamic_tempo(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        ac_size: float = 8.0,
        max_tempo: float = 320.0,
        prior: Optional[scipy.stats.rv_continuous] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Estimate dynamic tempo (tempo over time) from an audio signal.

        This is a convenience method that calls tempo() with aggregate=None.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate of the time series.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length of the time series. Defaults to 512.
            start_bpm (float): Initial guess of the BPM. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            ac_size (float): Length (in seconds) of the auto-correlation window. Defaults to 8.0.
            max_tempo (float): Maximum tempo to estimate. Defaults to 320.0.
            prior (Optional[scipy.stats.rv_continuous]): A prior distribution over tempo.
            **kwargs: Additional arguments passed to tempo().

        Returns:
            np.ndarray: Dynamic tempo estimates with shape (n_frames,).

        Examples:
            >>> extractor = TempoExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> dynamic_tempo = extractor.dynamic_tempo(y=y, sr=sr)
            >>> print(f"Tempo variation: {dynamic_tempo.min():.1f} - {dynamic_tempo.max():.1f} BPM")
        """
        return self.tempo(
            y=y,
            sr=sr,
            onset_envelope=onset_envelope,
            hop_length=hop_length,
            start_bpm=start_bpm,
            std_bpm=std_bpm,
            ac_size=ac_size,
            max_tempo=max_tempo,
            aggregate=None,
            prior=prior,
            **kwargs
        )

    def static_tempo(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        ac_size: float = 8.0,
        max_tempo: float = 320.0,
        prior: Optional[scipy.stats.rv_continuous] = None,
        **kwargs
    ) -> float:
        """
        Estimate static (global) tempo from an audio signal.

        This is a convenience method that returns a single tempo value.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate of the time series.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length of the time series. Defaults to 512.
            start_bpm (float): Initial guess of the BPM. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            ac_size (float): Length (in seconds) of the auto-correlation window. Defaults to 8.0.
            max_tempo (float): Maximum tempo to estimate. Defaults to 320.0.
            prior (Optional[scipy.stats.rv_continuous]): A prior distribution over tempo.
            **kwargs: Additional arguments passed to tempo().

        Returns:
            float: Static tempo estimate in BPM.

        Examples:
            >>> extractor = TempoExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> bpm = extractor.static_tempo(y=y, sr=sr)
            >>> print(f"Song tempo: {bpm:.1f} BPM")
        """
        tempo_array = self.tempo(
            y=y,
            sr=sr,
            onset_envelope=onset_envelope,
            hop_length=hop_length,
            start_bpm=start_bpm,
            std_bpm=std_bpm,
            ac_size=ac_size,
            max_tempo=max_tempo,
            aggregate=np.mean,
            prior=prior,
            **kwargs
        )
        return float(tempo_array.item())

    def tempo_with_confidence(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        onset_envelope: Optional[np.ndarray] = None,
        hop_length: int = 512,
        start_bpm: float = 120.0,
        std_bpm: float = 1.0,
        ac_size: float = 8.0,
        max_tempo: float = 320.0,
        prior: Optional[scipy.stats.rv_continuous] = None,
        **kwargs
    ) -> dict[str, Union[float, np.ndarray]]:
        """
        Estimate tempo with confidence metrics.

        This method computes both static and dynamic tempo estimates and provides
        statistical measures that can indicate confidence in the estimate.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate of the time series.
            onset_envelope (Optional[np.ndarray]): Pre-computed onset strength envelope.
            hop_length (int): Hop length of the time series. Defaults to 512.
            start_bpm (float): Initial guess of the BPM. Defaults to 120.0.
            std_bpm (float): Standard deviation of tempo distribution. Defaults to 1.0.
            ac_size (float): Length (in seconds) of the auto-correlation window. Defaults to 8.0.
            max_tempo (float): Maximum tempo to estimate. Defaults to 320.0.
            prior (Optional[scipy.stats.rv_continuous]): A prior distribution over tempo.
            **kwargs: Additional arguments passed to tempo().

        Returns:
            dict[str, Union[float, np.ndarray]]: Dictionary containing:
                - 'static_tempo': Global tempo estimate
                - 'dynamic_tempo': Frame-wise tempo estimates
                - 'tempo_std': Standard deviation of dynamic tempo
                - 'tempo_stability': Measure of tempo stability (1/coefficient_of_variation)

        Examples:
            >>> extractor = TempoExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> tempo_info = extractor.tempo_with_confidence(y=y, sr=sr)
            >>> print(f"Tempo: {tempo_info['static_tempo']:.1f} BPM")
            >>> print(f"Stability: {tempo_info['tempo_stability']:.2f}")
        """
        try:
            # Get both static and dynamic tempo
            static_tempo = self.static_tempo(
                y=y, sr=sr, onset_envelope=onset_envelope, hop_length=hop_length,
                start_bpm=start_bpm, std_bpm=std_bpm, ac_size=ac_size,
                max_tempo=max_tempo, prior=prior, **kwargs
            )

            dynamic_tempo = self.dynamic_tempo(
                y=y, sr=sr, onset_envelope=onset_envelope, hop_length=hop_length,
                start_bpm=start_bpm, std_bpm=std_bpm, ac_size=ac_size,
                max_tempo=max_tempo, prior=prior, **kwargs
            )

            # Calculate confidence metrics
            tempo_std = float(np.std(dynamic_tempo))
            tempo_mean = float(np.mean(dynamic_tempo))

            # Stability measure: higher values indicate more stable tempo
            if tempo_mean > 0:
                tempo_stability = tempo_mean / max(tempo_std, 1e-8)  # Avoid division by zero
            else:
                tempo_stability = 0.0

            result = {
                'static_tempo': static_tempo,
                'dynamic_tempo': dynamic_tempo,
                'tempo_std': tempo_std,
                'tempo_stability': tempo_stability
            }

            logger.info(f"Tempo with confidence computed: static={static_tempo:.1f} BPM, "
                       f"stability={tempo_stability:.2f}")

            return result

        except Exception as e:
            logger.error(f"Error computing tempo with confidence: {e}")
            raise

    def extract_tempo_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        **kwargs
    ) -> dict[str, Union[float, np.ndarray]]:
        """
        Extract comprehensive tempo features from audio.

        This is a convenience method that computes all available tempo features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            **kwargs: Additional arguments passed to tempo methods.

        Returns:
            dict[str, Union[float, np.ndarray]]: Dictionary containing all tempo features.

        Examples:
            >>> extractor = TempoExtractor()
            >>> features = extractor.extract_tempo_features(audio_path="song.wav")
            >>> print(f"Features: {list(features.keys())}")
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        return self.tempo_with_confidence(y_data, sr_data, **kwargs)


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = TempoExtractor()

        try:
            print("\n=== Tempo Feature Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test static tempo
            print("\n1. Static Tempo:")
            static_tempo = extractor.static_tempo(y, sr)
            print(f"   Tempo: {static_tempo:.2f} BPM")

            # Test dynamic tempo
            print("\n2. Dynamic Tempo:")
            dynamic_tempo = extractor.dynamic_tempo(y, sr)
            print(f"   Shape: {dynamic_tempo.shape}")
            print(f"   Range: {dynamic_tempo.min():.1f} - {dynamic_tempo.max():.1f} BPM")

            # Test tempo with confidence
            print("\n3. Tempo with Confidence:")
            tempo_info = extractor.tempo_with_confidence(y, sr)
            print(f"   Static Tempo: {tempo_info['static_tempo']:.2f} BPM")
            print(f"   Tempo Std: {tempo_info['tempo_std']:.2f}")
            print(f"   Tempo Stability: {tempo_info['tempo_stability']:.2f}")

            # Test with custom prior
            print("\n4. Tempo with Uniform Prior:")
            import scipy.stats
            prior = scipy.stats.uniform(60, 180)  # uniform over 60-240 BPM
            tempo_uniform = extractor.static_tempo(y, sr, prior=prior)  # type: ignore
            print(f"   Uniform Prior Tempo: {tempo_uniform:.2f} BPM")

            # Test comprehensive features
            print("\n5. All Tempo Features:")
            all_features = extractor.extract_tempo_features(y, sr)
            for feature_name, values in all_features.items():
                if isinstance(values, np.ndarray):
                    print(f"   {feature_name}: {values.shape}")
                else:
                    print(f"   {feature_name}: {values:.2f}")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")