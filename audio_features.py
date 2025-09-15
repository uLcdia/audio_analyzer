import librosa
import numpy as np
import os
import logging
from typing import Optional, Dict, Union, Tuple, Any

from audio_analyzer.tools.load import AudioLoader

# Spectral feature extractors
from audio_analyzer.spectral.chroma import ChromaExtractor
from audio_analyzer.spectral.melspectrogram import MelspectrogramExtractor
from audio_analyzer.spectral.mfcc import MFCCExtractor
from audio_analyzer.spectral.poly_features import PolyFeaturesExtractor
from audio_analyzer.spectral.rms import RMSExtractor
from audio_analyzer.spectral.spectral import SpectralExtractor
from audio_analyzer.spectral.tonnetz import TonnetzExtractor
from audio_analyzer.spectral.zero_crossing_rate import ZeroCrossingRateExtractor

# Rhythm feature extractors
from audio_analyzer.rhythm.fourier_tempogram import FourierTempogramExtractor
from audio_analyzer.rhythm.tempo import TempoExtractor
from audio_analyzer.rhythm.tempogram import TempogramExtractor
from audio_analyzer.rhythm.tempogram_ratio import TempogramRatioExtractor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """
    A class to extract various audio features using librosa.
    """

    def __init__(self):
        """
        Initializes the AudioFeatureExtractor with all spectral and rhythm extractors.
        """
        self._audio_loader = AudioLoader()

        # Initialize spectral extractors
        self._chroma_extractor = ChromaExtractor()
        self._melspectrogram_extractor = MelspectrogramExtractor()
        self._mfcc_extractor = MFCCExtractor()
        self._poly_features_extractor = PolyFeaturesExtractor()
        self._rms_extractor = RMSExtractor()
        self._spectral_extractor = SpectralExtractor()
        self._tonnetz_extractor = TonnetzExtractor()
        self._zcr_extractor = ZeroCrossingRateExtractor()

        # Initialize rhythm extractors
        self._fourier_tempogram_extractor = FourierTempogramExtractor()
        self._tempo_extractor = TempoExtractor()
        self._tempogram_extractor = TempogramExtractor()
        self._tempogram_ratio_extractor = TempogramRatioExtractor()

    def load_audio(self, audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
        """
        Loads an audio file and resamples it to the extractor's target sampling rate.

        Args:
            audio_path (str): The path to the audio file.
            mono (bool): Whether to convert the audio to mono. Defaults to True.

        Returns:
            Tuple[np.ndarray, int]: A tuple containing the audio time series (y) and
                                    the sampling rate (sr) after loading/resampling.

        Raises:
            FileNotFoundError: If the specified audio file does not exist.
            Exception: For other errors during audio loading.
        """
        return self._audio_loader.load_audio(audio_path, mono)

    def _get_audio_data(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Internal helper to get audio data (y, sr) either from arguments or from
        the instance's pre-loaded data. Prioritizes arguments.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.

        Returns:
            Tuple[np.ndarray, int]: The audio time series (y) and sampling rate (sr).

        Raises:
            ValueError: If no audio data is provided and none is pre-loaded.
        """
        return self._audio_loader.get_audio_data(y, sr)

    def get_tempo(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> float:
        """
        Estimates the tempo (beats per minute) of the audio.

        Args:
            y (Optional[np.ndarray]): Audio time series. If None, uses pre-loaded audio.
            sr (Optional[int]): Sampling rate. If None, uses pre-loaded sampling rate.

        Returns:
            float: Estimated tempo in BPM.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)
            tempo = (librosa.feature.tempo(y=y_data, sr=sr_data)).item()
            logger.info(f"Tempo estimated: {tempo:.2f} BPM")
            return float(tempo)
        except Exception as e:
            logger.error(f"Error estimating tempo: {e}")
            raise

    def get_mfcc(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, n_mfcc: int = 20
    ) -> np.ndarray:
        """
        Computes Mel-frequency cepstral coefficients (MFCCs).

        Args:
            y (Optional[np.ndarray]): Audio time series. If None, uses pre-loaded audio.
            sr (Optional[int]): Sampling rate. If None, uses pre-loaded sampling rate.
            n_mfcc (int): Number of MFCCs to return. Defaults to 20.

        Returns:
            np.ndarray: MFCC features (shape: n_mfcc, number_of_frames).
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)
            mfccs = librosa.feature.mfcc(
                y=y_data,
                sr=sr_data,
                n_mfcc=n_mfcc,
            )
            logger.info(f"MFCCs computed: shape {mfccs.shape}")
            return mfccs
        except Exception as e:
            logger.error(f"Error computing MFCCs: {e}")
            raise

    def get_chroma(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        n_chroma: int = 12,
    ) -> np.ndarray:
        """
        Computes Chroma feature from the audio.

        Args:
            y (Optional[np.ndarray]): Audio time series. If None, uses pre-loaded audio.
            sr (Optional[int]): Sampling rate. If None, uses pre-loaded sampling rate.
            n_chroma (int): Number of chroma bins (typically 12 for Western music). Defaults to 12.

        Returns:
            np.ndarray: Chroma features (shape: n_chroma, number_of_frames).
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)
            chroma = librosa.feature.chroma_cqt(
                y=y_data,
                sr=sr_data,
                n_chroma=n_chroma,
            )
            logger.info(f"Chroma features computed: shape {chroma.shape}")
            return chroma
        except Exception as e:
            logger.error(f"Error computing Chroma features: {e}")
            raise

    # Spectral feature methods
    def extract_all_chroma_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, Union[np.ndarray, None]]:
        """Extract all chroma features using the ChromaExtractor."""
        return self._chroma_extractor.extract_all_chroma_features(y, sr, **kwargs)

    def extract_melspectrogram_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract mel-spectrogram features using the MelspectrogramExtractor."""
        return self._melspectrogram_extractor.extract_mel_features(y, sr, **kwargs)

    def extract_mfcc_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract comprehensive MFCC features using the MFCCExtractor."""
        return self._mfcc_extractor.extract_mfcc_features(y, sr, **kwargs)

    def extract_poly_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, Union[np.ndarray, Dict]]:
        """Extract polynomial features using the PolyFeaturesExtractor."""
        return self._poly_features_extractor.extract_comprehensive_features(y, sr, **kwargs)

    def extract_rms_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract RMS features using the RMSExtractor."""
        return self._rms_extractor.extract_rms_features(y, sr, **kwargs)

    def extract_spectral_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract spectral features (centroid, bandwidth, contrast, flatness, rolloff)."""
        y_data, sr_data = self._get_audio_data(y, sr)
        features = {}

        try:
            features['spectral_centroid'] = self._spectral_extractor.extract_centroid(y_data, sr_data, **kwargs)
        except Exception as e:
            logger.warning(f"Spectral centroid could not be computed: {e}")
            features['spectral_centroid'] = None

        try:
            features['spectral_bandwidth'] = self._spectral_extractor.extract_bandwidth(y_data, sr_data, **kwargs)
        except Exception as e:
            logger.warning(f"Spectral bandwidth could not be computed: {e}")
            features['spectral_bandwidth'] = None

        try:
            features['spectral_contrast'] = self._spectral_extractor.extract_contrast(y_data, sr_data, **kwargs)
        except Exception as e:
            logger.warning(f"Spectral contrast could not be computed: {e}")
            features['spectral_contrast'] = None

        try:
            features['spectral_flatness'] = self._spectral_extractor.extract_flatness(y_data, sr_data, **kwargs)
        except Exception as e:
            logger.warning(f"Spectral flatness could not be computed: {e}")
            features['spectral_flatness'] = None

        try:
            features['spectral_rolloff'] = self._spectral_extractor.extract_rolloff(y_data, sr_data, **kwargs)
        except Exception as e:
            logger.warning(f"Spectral rolloff could not be computed: {e}")
            features['spectral_rolloff'] = None

        return features

    def extract_tonnetz_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, Any]:
        """Extract tonnetz features using the TonnetzExtractor."""
        return self._tonnetz_extractor.extract_comprehensive_features(y, sr, **kwargs)

    def extract_zcr_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, Any]:
        """Extract zero crossing rate features using the ZeroCrossingRateExtractor."""
        return self._zcr_extractor.extract_comprehensive_features(y, sr, **kwargs)

    # Rhythm feature methods
    def extract_fourier_tempogram_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract Fourier tempogram features using the FourierTempogramExtractor."""
        return self._fourier_tempogram_extractor.extract_fourier_tempogram_features(y, sr, **kwargs)

    def extract_tempo_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, Union[float, np.ndarray]]:
        """Extract tempo features using the TempoExtractor."""
        return self._tempo_extractor.extract_tempo_features(y, sr, **kwargs)

    def extract_tempogram_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract tempogram features using the TempogramExtractor."""
        return self._tempogram_extractor.extract_tempogram_features(y, sr, **kwargs)

    def extract_tempogram_ratio_features(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None, **kwargs
    ) -> Dict[str, np.ndarray]:
        """Extract tempogram ratio features using the TempogramRatioExtractor."""
        return self._tempogram_ratio_extractor.extract_tempogram_ratio_features(y, sr, **kwargs)

    def get_all_features(
        self,
        audio_path: Optional[str] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        n_mfcc: int = 20,
        n_chroma: int = 12,
        include_all_spectral: bool = True,
        include_all_rhythm: bool = True,
    ) -> Dict[str, Any]:
        """
        Computes a comprehensive dictionary of all supported features for an audio segment.

        Args:
            audio_path (Optional[str]): Path to the audio file.
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            n_mfcc (int): Number of MFCCs to compute.
            n_chroma (int): Number of chroma bins.
            include_all_spectral (bool): Whether to include all spectral features.
            include_all_rhythm (bool): Whether to include all rhythm features.

        Returns:
            Dict[str, Any]: A comprehensive dictionary containing various features.
        """
        if audio_path:
            y_proc, sr_proc = self._audio_loader.load_audio(audio_path)
        else:
            y_proc, sr_proc = self._audio_loader.get_audio_data(y, sr)

        features = {}

        # Basic features (backward compatibility)
        try:
            features["tempo"] = self.get_tempo(y_proc, sr_proc)
        except Exception:
            features["tempo"] = None
            logger.warning("Tempo could not be computed.")

        try:
            features["mfcc"] = self.get_mfcc(y_proc, sr_proc, n_mfcc)
        except Exception:
            features["mfcc"] = None
            logger.warning("MFCC could not be computed.")

        try:
            features["chroma"] = self.get_chroma(y_proc, sr_proc, n_chroma)
        except Exception:
            features["chroma"] = None
            logger.warning("Chroma could not be computed.")

        # All spectral features
        if include_all_spectral:
            try:
                features.update(self.extract_all_chroma_features(y_proc, sr_proc))
            except Exception:
                logger.warning("All chroma features could not be computed.")

            try:
                features.update(self.extract_melspectrogram_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Mel-spectrogram features could not be computed.")

            try:
                features.update(self.extract_mfcc_features(y_proc, sr_proc))
            except Exception:
                logger.warning("MFCC features could not be computed.")

            try:
                features.update(self.extract_poly_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Polynomial features could not be computed.")

            try:
                features.update(self.extract_rms_features(y_proc, sr_proc))
            except Exception:
                logger.warning("RMS features could not be computed.")

            try:
                features.update(self.extract_spectral_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Spectral features could not be computed.")

            try:
                features.update(self.extract_tonnetz_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Tonnetz features could not be computed.")

            try:
                features.update(self.extract_zcr_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Zero crossing rate features could not be computed.")

        # All rhythm features
        if include_all_rhythm:
            try:
                features.update(self.extract_fourier_tempogram_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Fourier tempogram features could not be computed.")

            try:
                features.update(self.extract_tempo_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Tempo features could not be computed.")

            try:
                features.update(self.extract_tempogram_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Tempogram features could not be computed.")

            try:
                features.update(self.extract_tempogram_ratio_features(y_proc, sr_proc))
            except Exception:
                logger.warning("Tempogram ratio features could not be computed.")

        logger.info(f"All requested features computed. Total features: {len(features)}")
        return features


if __name__ == "__main__":
    audio_path = "./extra/music/paranoid_android.flac"
    if audio_path and os.path.exists(audio_path):
        extractor = AudioFeatureExtractor()
        try:
            print("\n=== Audio Feature Extractor Demo ===")
            y_loaded, sr_loaded = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y_loaded.shape}, SR: {sr_loaded}")

            print("\n1. Basic Features (Backward Compatibility)")
            tempo_val = extractor.get_tempo(y=y_loaded, sr=sr_loaded)
            mfcc_data = extractor.get_mfcc(y=y_loaded, sr=sr_loaded)
            chroma_data = extractor.get_chroma(y=y_loaded, sr=sr_loaded)
            print(f"   Tempo: {tempo_val:.2f} BPM")
            print(f"   MFCC shape: {mfcc_data.shape}")
            print(f"   Chroma shape: {chroma_data.shape}")

            print("\n2. Spectral Features Demo")
            print("   2.1. All Chroma Features:")
            chroma_features = extractor.extract_all_chroma_features(y_loaded, sr_loaded)
            for name, features in chroma_features.items():
                if features is not None:
                    print(f"        {name}: {features.shape}")
                else:
                    print(f"        {name}: Failed")

            print("   2.2. Mel-Spectrogram Features:")
            mel_features = extractor.extract_melspectrogram_features(y_loaded, sr_loaded)
            for name, features in mel_features.items():
                print(f"        {name}: {features.shape}")

            print("   2.3. RMS Features:")
            rms_features = extractor.extract_rms_features(y_loaded, sr_loaded)
            for name, features in rms_features.items():
                if hasattr(features, 'shape'):
                    print(f"        {name}: {features.shape}")
                elif isinstance(features, dict):
                    print(f"        {name}: {len(features)} statistics")
                else:
                    print(f"        {name}: scalar value")

            print("   2.4. Spectral Features (centroid, bandwidth, etc.):")
            spectral_features = extractor.extract_spectral_features(y_loaded, sr_loaded)
            for name, features in spectral_features.items():
                if features is not None:
                    print(f"        {name}: {features.shape}")
                else:
                    print(f"        {name}: Failed")

            print("\n3. Rhythm Features Demo")
            print("   3.1. Tempo Features:")
            tempo_features = extractor.extract_tempo_features(y_loaded, sr_loaded)
            for name, features in tempo_features.items():
                if isinstance(features, (int, float)):
                    print(f"        {name}: {features:.2f}")
                elif hasattr(features, 'shape'):
                    print(f"        {name}: {features.shape}")
                else:
                    print(f"        {name}: {type(features).__name__}")

            print("   3.2. Tempogram Features:")
            tempogram_features = extractor.extract_tempogram_features(y_loaded, sr_loaded)
            for name, features in tempogram_features.items():
                print(f"        {name}: {features.shape}")

            print("   3.3. Fourier Tempogram Features:")
            ft_features = extractor.extract_fourier_tempogram_features(y_loaded, sr_loaded)
            for name, features in ft_features.items():
                print(f"        {name}: {features.shape}")

            print("\n4. Comprehensive Feature Extraction")
            # Test basic features only
            print("   4.1. Basic features only:")
            basic_features = extractor.get_all_features(
                y=y_loaded, sr=sr_loaded,
                include_all_spectral=False,
                include_all_rhythm=False
            )
            print(f"        Total basic features: {len(basic_features)}")
            for name in ["tempo", "mfcc", "chroma"]:
                if name in basic_features and basic_features[name] is not None:
                    if isinstance(basic_features[name], (int, float)):
                        print(f"        {name}: {basic_features[name]:.2f}")
                    elif hasattr(basic_features[name], 'shape'):
                        print(f"        {name}: {basic_features[name].shape}")
                    else:
                        print(f"        {name}: {type(basic_features[name]).__name__}")

            # Test with limited features to avoid overwhelming output
            print("   4.2. All features (this may take a moment):")
            all_features = extractor.get_all_features(y=y_loaded, sr=sr_loaded)
            print(f"        Total comprehensive features: {len(all_features)}")

            # Show a sample of feature types
            feature_types = {}
            for name, features in all_features.items():
                if isinstance(features, (int, float)):
                    feature_type = type(features).__name__
                elif isinstance(features, dict):
                    feature_type = f"dict({len(features)} items)"
                elif features is None:
                    feature_type = "None"
                elif hasattr(features, 'shape'):
                    feature_type = f"array{features.shape}"
                else:
                    feature_type = type(features).__name__

                if feature_type not in feature_types:
                    feature_types[feature_type] = []
                feature_types[feature_type].append(name)

            for feature_type, names in feature_types.items():
                print(f"        {feature_type}: {len(names)} features")
                if len(names) <= 3:
                    print(f"          Examples: {', '.join(names)}")
                else:
                    print(f"          Examples: {', '.join(names[:3])}, ...")

        except Exception as e:
            logger.error(f"Demonstration failed: {e}")
            import traceback
            traceback.print_exc()

    else:
        logger.warning("Skipping demonstration due to missing dummy audio file.")
