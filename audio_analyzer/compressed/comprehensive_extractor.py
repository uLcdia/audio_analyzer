"""
Comprehensive Compressed Feature Extractor

This module provides a unified interface for extracting all compressed audio features
from both spectral and rhythm analysis modules.
"""

import numpy as np
import logging
from typing import Optional, Dict, Any, Literal, Union
from .compressed_spectral import CompressedSpectralExtractor
from .compressed_rhythm import CompressedRhythmExtractor
from .feature_quantizer import FeatureQuantizer
from .temporal_compressor import TemporalCompressor

logger = logging.getLogger(__name__)


class ComprehensiveCompressedExtractor:
    """
    A unified class to extract all compressed audio features.

    Provides a single interface for extracting compressed versions of:
    - Spectral features (chroma, MFCC, spectral shape, energy, tonal)
    - Rhythm features (tempo, beat strength, rhythmic patterns, meter, onset density)

    Features are compressed using:
    - Perceptual quantization
    - Statistical summarization
    - Temporal compression
    - Adaptive compression
    """

    def __init__(self):
        """Initialize the ComprehensiveCompressedExtractor."""
        self._spectral_extractor = CompressedSpectralExtractor()
        self._rhythm_extractor = CompressedRhythmExtractor()
        self._quantizer = FeatureQuantizer()
        self._temporal_compressor = TemporalCompressor()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for comprehensive compressed analysis.

        Args:
            audio_path (str): Path to the audio file.
            mono (bool): Whether to convert to mono. Defaults to True.

        Returns:
            tuple[np.ndarray, int]: Audio time series and sampling rate.
        """
        return self._spectral_extractor.load_audio(audio_path, mono)

    def extract_essential_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, Any]:
        """
        Extract essential compressed features suitable for most applications.

        This includes the most commonly used and informative features:
        - Basic tempo information
        - Key chroma features
        - Core MFCC features
        - Energy characteristics
        - Basic spectral shape

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, Any]: Essential compressed features.
        """
        if audio_path:
            y_data, sr_data = self.load_audio(audio_path)
        else:
            y_data, sr_data = self._spectral_extractor._get_audio_data(y, sr)

        try:
            result = {}

            # Essential tempo features
            tempo_features = self._rhythm_extractor.extract_compressed_tempo(
                y_data, sr_data, compression_level
            )
            result.update({
                'tempo_bpm': tempo_features['tempo_bpm'],
                'tempo_category': tempo_features['tempo_category'],
                'tempo_confidence': tempo_features['tempo_confidence']
            })

            # Essential chroma features
            chroma_features = self._spectral_extractor.extract_compressed_chroma(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            result.update({
                'key_signature': chroma_features.get('key_signature', 'C'),
                'chroma_strength': chroma_features.get('chroma_strength', 0.5)
            })

            # Essential MFCC features (first 4 coefficients only)
            mfcc_features = self._spectral_extractor.extract_compressed_mfcc(
                y_data, sr_data, n_mfcc=4, compression_level=compression_level,
                include_deltas=False, temporal_resolution=2.0
            )
            # Keep only basic MFCC stats
            for key in list(mfcc_features.keys()):
                if 'mfcc_segment_mean' in key:
                    result[key.replace('mfcc_', 'essential_mfcc_')] = mfcc_features[key]

            # Essential energy features
            energy_features = self._spectral_extractor.extract_compressed_energy_features(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            result.update({
                'energy_mean': energy_features.get('energy_mean', 0),
                'energy_std': energy_features.get('energy_std', 0),
                'voiced_ratio': energy_features.get('voiced_ratio', 0.5)
            })

            # Essential spectral shape
            shape_features = self._spectral_extractor.extract_compressed_spectral_shape(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            result.update({
                'spectral_centroid_mean': shape_features.get('spectral_centroid_mean'),
                'spectral_bandwidth_mean': shape_features.get('spectral_bandwidth_mean')
            })

            logger.info(f"Essential features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in essential feature extraction: {e}")
            raise

    def extract_classification_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, Any]:
        """
        Extract features optimized for audio classification tasks.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, Any]: Classification-optimized features.
        """
        if audio_path:
            y_data, sr_data = self.load_audio(audio_path)
        else:
            y_data, sr_data = self._spectral_extractor._get_audio_data(y, sr)

        try:
            result = {}

            # Comprehensive MFCC (good for classification)
            mfcc_features = self._spectral_extractor.extract_compressed_mfcc(
                y_data, sr_data, n_mfcc=13, compression_level=compression_level,
                include_deltas=True, temporal_resolution=1.0
            )

            # Keep statistical summaries for classification
            for key, value in mfcc_features.items():
                if any(stat in key for stat in ['mean', 'std', 'segment_mean', 'segment_std']):
                    result[key] = value

            # Spectral features for timbre classification
            spectral_features = self._spectral_extractor.extract_compressed_spectral_shape(
                y_data, sr_data, compression_level, temporal_resolution=1.0
            )
            result.update(spectral_features)

            # Energy features for dynamics
            energy_features = self._spectral_extractor.extract_compressed_energy_features(
                y_data, sr_data, compression_level, temporal_resolution=1.0
            )
            result.update(energy_features)

            # Rhythm features for genre/style classification
            rhythm_features = self._rhythm_extractor.extract_comprehensive_compressed_rhythm_features(
                y_data, sr_data, compression_level=compression_level,
                temporal_resolution=1.0, include_rhythmic_patterns=True,
                include_meter=True, include_onset_density=True
            )

            # Select key rhythm features
            rhythm_keys = ['tempo_bpm', 'tempo_category', 'rhythm_complexity',
                          'onset_density', 'dominant_subdivision', 'meter_strength']
            for key in rhythm_keys:
                if key in rhythm_features:
                    result[key] = rhythm_features[key]

            logger.info(f"Classification features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in classification feature extraction: {e}")
            raise

    def extract_similarity_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, Any]:
        """
        Extract features optimized for audio similarity and retrieval tasks.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, Any]: Similarity-optimized features.
        """
        if audio_path:
            y_data, sr_data = self.load_audio(audio_path)
        else:
            y_data, sr_data = self._spectral_extractor._get_audio_data(y, sr)

        try:
            result = {}

            # Chroma features for harmonic similarity
            chroma_features = self._spectral_extractor.extract_compressed_chroma(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            result.update(chroma_features)

            # Tonal features for harmonic content
            tonal_features = self._spectral_extractor.extract_compressed_tonal_features(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            result.update(tonal_features)

            # Rhythmic patterns for rhythm similarity
            pattern_features = self._rhythm_extractor.extract_compressed_rhythmic_patterns(
                y_data, sr_data, compression_level
            )
            result.update(pattern_features)

            # Tempo for rhythm similarity
            tempo_features = self._rhythm_extractor.extract_compressed_tempo(
                y_data, sr_data, compression_level
            )
            result.update(tempo_features)

            # Basic spectral shape for timbre similarity
            spectral_features = self._spectral_extractor.extract_compressed_spectral_shape(
                y_data, sr_data, compression_level, temporal_resolution=2.0
            )
            # Keep only mean values for similarity
            for key, value in spectral_features.items():
                if 'mean' in key:
                    result[key] = value

            logger.info(f"Similarity features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in similarity feature extraction: {e}")
            raise

    def extract_all_compressed_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0
    ) -> Dict[str, Any]:
        """
        Extract all available compressed features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, Any]: All compressed features.
        """
        if audio_path:
            y_data, sr_data = self.load_audio(audio_path)
        else:
            y_data, sr_data = self._spectral_extractor._get_audio_data(y, sr)

        try:
            result = {}

            # Extract all spectral features
            spectral_features = self._spectral_extractor.extract_comprehensive_compressed_features(
                y_data, sr_data, compression_level=compression_level,
                temporal_resolution=temporal_resolution
            )
            result.update(spectral_features)

            # Extract all rhythm features
            rhythm_features = self._rhythm_extractor.extract_comprehensive_compressed_rhythm_features(
                y_data, sr_data, compression_level=compression_level,
                temporal_resolution=temporal_resolution
            )
            result.update(rhythm_features)

            logger.info(f"All compressed features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in comprehensive feature extraction: {e}")
            raise

    def get_feature_vector(
        self,
        features: Dict[str, Any],
        feature_type: Literal['essential', 'classification', 'similarity'] = 'essential'
    ) -> np.ndarray:
        """
        Convert feature dictionary to a flat feature vector for ML applications.

        Args:
            features (Dict[str, Any]): Feature dictionary.
            feature_type (str): Type of features to vectorize. Defaults to 'essential'.

        Returns:
            np.ndarray: Flat feature vector.
        """
        try:
            vector_parts = []

            for key, value in features.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    vector_parts.append([float(value)])
                elif isinstance(value, np.ndarray):
                    if value.size == 1:
                        vector_parts.append([float(value.item())])
                    elif value.ndim == 1 and value.size <= 20:  # Limit vector size
                        vector_parts.append(value.flatten().astype(float))
                    else:
                        # Use statistics for large arrays
                        stats = [float(np.mean(value)), float(np.std(value))]
                        vector_parts.append(stats)

            if vector_parts:
                feature_vector = np.concatenate(vector_parts)
                logger.info(f"Feature vector created: {len(feature_vector)} dimensions")
                return feature_vector
            else:
                return np.array([])

        except Exception as e:
            logger.error(f"Error creating feature vector: {e}")
            return np.array([])


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = ComprehensiveCompressedExtractor()

        try:
            print("\n=== Comprehensive Compressed Features Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test essential features (most compact)
            print("\n1. Essential Features:")
            essential_features = extractor.extract_essential_features(
                y, sr, compression_level='medium'
            )
            print(f"   Total essential features: {len(essential_features)}")
            for name, value in essential_features.items():
                print(f"   {name}: {value}")

            # Test classification features
            print("\n2. Classification Features:")
            classification_features = extractor.extract_classification_features(
                y, sr, compression_level='medium'
            )
            print(f"   Total classification features: {len(classification_features)}")

            # Group by feature type
            feature_types = {}
            for name in classification_features.keys():
                feature_type = name.split('_')[0]
                feature_types[feature_type] = feature_types.get(feature_type, 0) + 1
            print(f"   Feature types: {feature_types}")

            # Test feature vector creation
            print("\n3. Feature Vector:")
            feature_vector = extractor.get_feature_vector(essential_features)
            print(f"   Essential feature vector size: {len(feature_vector)}")
            print(f"   Vector range: [{feature_vector.min():.3f}, {feature_vector.max():.3f}]")

            # Test similarity features
            print("\n4. Similarity Features:")
            similarity_features = extractor.extract_similarity_features(
                y, sr, compression_level='heavy'  # Most compressed for similarity
            )
            print(f"   Total similarity features: {len(similarity_features)}")

            # Compare compression levels
            print("\n5. Compression Level Comparison:")
            from typing import cast, Literal
            for level in ['light', 'medium', 'heavy']:
                features = extractor.extract_essential_features(
                    y, sr, compression_level=cast(Literal['light', 'medium', 'heavy'], level)
                )
                vector = extractor.get_feature_vector(features)
                print(f"   {level}: {len(vector)} dimensions")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")