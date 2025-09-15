"""
Compressed Spectral Features Extractor

This module provides compressed versions of spectral features with reduced precision
and dimensionality, making them suitable for general-purpose audio analysis.
"""

import numpy as np
import logging
from typing import Optional, Dict, Any, Literal
from audio_analyzer.tools.load import AudioLoader
from audio_analyzer.spectral.chroma import ChromaExtractor
from audio_analyzer.spectral.mfcc import MFCCExtractor
from audio_analyzer.spectral.melspectrogram import MelspectrogramExtractor
from audio_analyzer.spectral.spectral import SpectralExtractor
from audio_analyzer.spectral.tonnetz import TonnetzExtractor
from audio_analyzer.spectral.rms import RMSExtractor
from audio_analyzer.spectral.zero_crossing_rate import ZeroCrossingRateExtractor
from .feature_quantizer import FeatureQuantizer
from .temporal_compressor import TemporalCompressor

logger = logging.getLogger(__name__)


class CompressedSpectralExtractor:
    """
    A class to extract compressed spectral features suitable for general use.

    Provides compressed versions of:
    - Chroma features
    - MFCC features
    - Spectral shape features
    - Tonal features
    - Energy features
    """

    def __init__(self):
        """Initialize the CompressedSpectralExtractor."""
        self._audio_loader = AudioLoader()
        self._chroma_extractor = ChromaExtractor()
        self._mfcc_extractor = MFCCExtractor()
        self._mel_extractor = MelspectrogramExtractor()
        self._spectral_extractor = SpectralExtractor()
        self._tonnetz_extractor = TonnetzExtractor()
        self._rms_extractor = RMSExtractor()
        self._zcr_extractor = ZeroCrossingRateExtractor()
        self._quantizer = FeatureQuantizer()
        self._temporal_compressor = TemporalCompressor()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for compressed spectral analysis.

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

    def extract_compressed_chroma(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0  # seconds
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed chroma features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, np.ndarray]: Compressed chroma features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract basic chroma features
            chroma = self._chroma_extractor.chroma_cqt(y_data, sr_data)

            # Apply perceptual quantization
            if compression_level == 'light':
                n_levels = 16
            elif compression_level == 'medium':
                n_levels = 8
            else:  # heavy
                n_levels = 4

            quantized_chroma = self._quantizer.perceptual_quantize_chroma(chroma, n_levels)

            # Apply temporal compression
            temporal_features = self._temporal_compressor.segment_based_compress(
                quantized_chroma.astype(np.float32),
                segment_length=temporal_resolution,
                sr=sr_data,
                aggregation_funcs=['mean', 'std', 'max']
            )

            # Add key signature estimation (dominant chroma)
            chroma_mean = np.mean(chroma, axis=1)
            key_signature = np.argmax(chroma_mean)

            result = {
                'compressed_chroma': quantized_chroma,
                'key_signature': key_signature,
                'chroma_strength': np.max(chroma_mean) / (np.mean(chroma_mean) + 1e-8)
            }
            result.update(temporal_features)

            logger.info(f"Compressed chroma extracted: {compression_level} level, {temporal_resolution}s resolution")
            return result

        except Exception as e:
            logger.error(f"Error in compressed chroma extraction: {e}")
            raise

    def extract_compressed_mfcc(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        n_mfcc: int = 13,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        include_deltas: bool = True,
        temporal_resolution: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed MFCC features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            n_mfcc (int): Number of MFCC coefficients. Defaults to 13.
            compression_level (str): Level of compression. Defaults to 'medium'.
            include_deltas (bool): Include delta features. Defaults to True.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, np.ndarray]: Compressed MFCC features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract MFCC features
            mfcc_features = self._mfcc_extractor.extract_mfcc_features(
                y_data, sr_data, n_mfcc=n_mfcc,
                include_deltas=include_deltas, include_delta_deltas=include_deltas
            )

            result = {}

            # Compress each MFCC feature type
            for feature_name, feature_data in mfcc_features.items():
                if compression_level == 'light':
                    n_levels = 32
                elif compression_level == 'medium':
                    n_levels = 16
                else:  # heavy
                    n_levels = 8

                # Apply perceptual quantization
                quantized = self._quantizer.perceptual_quantize_mfcc(
                    feature_data, n_levels, focus_low_coeffs=True
                )
                result[f'{feature_name}_quantized'] = quantized

                # Apply temporal compression
                temporal_features = self._temporal_compressor.segment_based_compress(
                    feature_data,
                    segment_length=temporal_resolution,
                    sr=sr_data,
                    aggregation_funcs=['mean', 'std']
                )

                for temp_name, temp_data in temporal_features.items():
                    result[f'{feature_name}_{temp_name}'] = temp_data

            # Add spectral centroid as complementary feature
            centroid = self._spectral_extractor.extract_centroid(y_data, sr_data)
            centroid_stats = self._quantizer.statistical_summarize(centroid, axis=1, stats_list=['mean', 'std'])
            result.update({f'spectral_centroid_{k}': v for k, v in centroid_stats.items()})

            logger.info(f"Compressed MFCC extracted: {n_mfcc} coefficients, {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed MFCC extraction: {e}")
            raise

    def extract_compressed_spectral_shape(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed spectral shape features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, np.ndarray]: Compressed spectral shape features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract spectral features
            centroid = self._spectral_extractor.extract_centroid(y_data, sr_data)
            bandwidth = self._spectral_extractor.extract_bandwidth(y_data, sr_data)
            rolloff = self._spectral_extractor.extract_rolloff(y_data, sr_data)
            flatness = self._spectral_extractor.extract_flatness(y_data, sr_data)

            spectral_features = {
                'spectral_centroid': centroid,
                'spectral_bandwidth': bandwidth,
                'spectral_rolloff': rolloff,
                'spectral_flatness': flatness
            }

            # Determine stats list based on compression level
            if compression_level == 'light':
                stats_list = ['mean', 'std', 'min', 'max', 'median']
            elif compression_level == 'medium':
                stats_list = ['mean', 'std', 'median']
            else:  # heavy
                stats_list = ['mean', 'std']

            result = {}
            for feature_name, feature_data in spectral_features.items():
                # Statistical summarization
                stats = self._quantizer.statistical_summarize(
                    feature_data, axis=1, stats_list=stats_list
                )
                for stat_name, stat_data in stats.items():
                    result[f'{feature_name}_{stat_name}'] = stat_data

                # Temporal compression
                temporal_features = self._temporal_compressor.segment_based_compress(
                    feature_data,
                    segment_length=temporal_resolution,
                    sr=sr_data,
                    aggregation_funcs=['mean', 'std']
                )
                for temp_name, temp_data in temporal_features.items():
                    result[f'{feature_name}_{temp_name}'] = temp_data

            logger.info(f"Compressed spectral shape extracted: {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed spectral shape extraction: {e}")
            raise

    def extract_compressed_energy_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed energy-related features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, np.ndarray]: Compressed energy features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract energy features
            rms_features = self._rms_extractor.extract_rms_features(
                y_data, include_statistics=True, include_db=True
            )
            zcr_features = self._zcr_extractor.extract_comprehensive_features(
                y_data, sr_data, include_statistics=True,
                include_threshold_variants=False, include_voiced_unvoiced=True
            )

            result = {}

            # Process RMS features
            if 'rms' in rms_features:
                rms = rms_features['rms']

                # Quantize RMS values
                if compression_level == 'light':
                    n_levels = 16
                elif compression_level == 'medium':
                    n_levels = 8
                else:  # heavy
                    n_levels = 4

                quantized_rms = self._quantizer.uniform_quantize(rms, n_levels)
                result['rms_quantized'] = quantized_rms

                # Temporal compression
                temporal_rms = self._temporal_compressor.segment_based_compress(
                    rms, segment_length=temporal_resolution, sr=sr_data,
                    aggregation_funcs=['mean', 'std', 'max']
                )
                for name, data in temporal_rms.items():
                    result[f'rms_{name}'] = data

            # Process ZCR features
            if 'zcr' in zcr_features:
                zcr = zcr_features['zcr']

                # Statistical summary
                zcr_stats = self._quantizer.statistical_summarize(
                    zcr, axis=1, stats_list=['mean', 'std', 'median']
                )
                for name, data in zcr_stats.items():
                    result[f'zcr_{name}'] = data

            # Add voice activity detection results if available
            if 'voiced_unvoiced' in zcr_features:
                vu_data = zcr_features['voiced_unvoiced']
                if 'voiced_frames' in vu_data:
                    voiced_ratio = np.mean(vu_data['voiced_frames'])
                    result['voiced_ratio'] = voiced_ratio

            # Add energy statistics from RMS
            if 'rms_statistics' in rms_features:
                if isinstance(rms_features['rms_statistics'], dict):
                    for name, value in rms_features['rms_statistics'].items():
                        result[f'energy_{name}'] = value
                elif isinstance(rms_features['rms_statistics'], np.ndarray):
                    # Handle case where rms_statistics is an array
                    result['energy_mean'] = np.mean(rms_features['rms_statistics'])
                    result['energy_std'] = np.std(rms_features['rms_statistics'])
                else:
                    # Fallback for other types
                    result['energy_mean'] = float(rms_features['rms_statistics']) if rms_features['rms_statistics'] is not None else 0.0

            logger.info(f"Compressed energy features extracted: {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed energy features extraction: {e}")
            raise

    def extract_compressed_tonal_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed tonal features using Tonnetz.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, np.ndarray]: Compressed tonal features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract tonnetz features
            tonnetz = self._tonnetz_extractor.extract_tonnetz(y_data, sr_data)

            # Determine stats based on compression level
            if compression_level == 'light':
                stats_list = ['mean', 'std', 'min', 'max', 'median']
            elif compression_level == 'medium':
                stats_list = ['mean', 'std', 'median']
            else:  # heavy
                stats_list = ['mean', 'std']

            # Statistical summarization
            result = {}
            tonnetz_stats = self._quantizer.statistical_summarize(
                tonnetz, axis=1, stats_list=stats_list
            )
            for name, data in tonnetz_stats.items():
                result[f'tonnetz_{name}'] = data

            # Temporal compression
            temporal_tonnetz = self._temporal_compressor.segment_based_compress(
                tonnetz, segment_length=temporal_resolution, sr=sr_data,
                aggregation_funcs=['mean', 'std']
            )
            for name, data in temporal_tonnetz.items():
                result[f'tonnetz_{name}'] = data

            # Add harmonic strength measure
            harmonic_strength = np.mean(np.abs(tonnetz), axis=1)
            result['harmonic_strength'] = harmonic_strength

            logger.info(f"Compressed tonal features extracted: {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed tonal features extraction: {e}")
            raise

    def extract_comprehensive_compressed_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0,
        include_chroma: bool = True,
        include_mfcc: bool = True,
        include_spectral_shape: bool = True,
        include_energy: bool = True,
        include_tonal: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive compressed spectral features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.
            include_chroma (bool): Include chroma features. Defaults to True.
            include_mfcc (bool): Include MFCC features. Defaults to True.
            include_spectral_shape (bool): Include spectral shape features. Defaults to True.
            include_energy (bool): Include energy features. Defaults to True.
            include_tonal (bool): Include tonal features. Defaults to True.

        Returns:
            Dict[str, np.ndarray]: Comprehensive compressed spectral features.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        result = {}

        try:
            if include_chroma:
                chroma_features = self.extract_compressed_chroma(
                    y_data, sr_data, compression_level, temporal_resolution
                )
                result.update(chroma_features)

            if include_mfcc:
                mfcc_features = self.extract_compressed_mfcc(
                    y_data, sr_data, compression_level=compression_level,
                    temporal_resolution=temporal_resolution
                )
                result.update(mfcc_features)

            if include_spectral_shape:
                shape_features = self.extract_compressed_spectral_shape(
                    y_data, sr_data, compression_level, temporal_resolution
                )
                result.update(shape_features)

            if include_energy:
                energy_features = self.extract_compressed_energy_features(
                    y_data, sr_data, compression_level, temporal_resolution
                )
                result.update(energy_features)

            if include_tonal:
                tonal_features = self.extract_compressed_tonal_features(
                    y_data, sr_data, compression_level, temporal_resolution
                )
                result.update(tonal_features)

            logger.info(f"Comprehensive compressed spectral features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in comprehensive compressed spectral feature extraction: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = CompressedSpectralExtractor()

        try:
            print("\n=== Compressed Spectral Features Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test compressed chroma
            print("\n1. Compressed Chroma Features:")
            chroma_features = extractor.extract_compressed_chroma(
                y, sr, compression_level='medium', temporal_resolution=2.0
            )
            for name, data in chroma_features.items():
                if isinstance(data, np.ndarray):
                    print(f"   {name}: {data.shape}")
                else:
                    print(f"   {name}: {data}")

            # Test compressed MFCC
            print("\n2. Compressed MFCC Features:")
            mfcc_features = extractor.extract_compressed_mfcc(
                y, sr, n_mfcc=13, compression_level='medium'
            )
            print(f"   Total MFCC features: {len(mfcc_features)}")
            for i, (name, data) in enumerate(list(mfcc_features.items())[:5]):
                print(f"   {name}: {data.shape}")
            if len(mfcc_features) > 5:
                print(f"   ... and {len(mfcc_features) - 5} more")

            # Test comprehensive features
            print("\n3. Comprehensive Features (light compression):")
            all_features = extractor.extract_comprehensive_compressed_features(
                y, sr, compression_level='light', temporal_resolution=1.0
            )
            print(f"   Total features extracted: {len(all_features)}")

            # Group features by type
            feature_types = {}
            for name in all_features.keys():
                feature_type = name.split('_')[0]
                if feature_type not in feature_types:
                    feature_types[feature_type] = 0
                feature_types[feature_type] += 1

            print("   Features by type:")
            for ftype, count in feature_types.items():
                print(f"     {ftype}: {count} features")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")