"""
Compressed Rhythm Features Extractor

This module provides compressed versions of rhythm features with reduced precision
and dimensionality, making them suitable for general-purpose audio analysis.
"""

import numpy as np
import logging
from typing import Optional, Dict, Any, Literal
from audio_analyzer.tools.load import AudioLoader
from audio_analyzer.rhythm.tempo import TempoExtractor
from audio_analyzer.rhythm.tempogram import TempogramExtractor
from audio_analyzer.rhythm.fourier_tempogram import FourierTempogramExtractor
from audio_analyzer.rhythm.tempogram_ratio import TempogramRatioExtractor
from .feature_quantizer import FeatureQuantizer
from .temporal_compressor import TemporalCompressor

logger = logging.getLogger(__name__)


class CompressedRhythmExtractor:
    """
    A class to extract compressed rhythm features suitable for general use.

    Provides compressed versions of:
    - Tempo features
    - Rhythmic patterns
    - Beat strength features
    - Meter features
    """

    def __init__(self):
        """Initialize the CompressedRhythmExtractor."""
        self._audio_loader = AudioLoader()
        self._tempo_extractor = TempoExtractor()
        self._tempogram_extractor = TempogramExtractor()
        self._fourier_tempogram_extractor = FourierTempogramExtractor()
        self._tempogram_ratio_extractor = TempogramRatioExtractor()
        self._quantizer = FeatureQuantizer()
        self._temporal_compressor = TemporalCompressor()

    def load_audio(self, audio_path: str, mono: bool = True) -> tuple[np.ndarray, int]:
        """
        Load an audio file for compressed rhythm analysis.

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

    def extract_compressed_tempo(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, Any]:
        """
        Extract compressed tempo features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, Any]: Compressed tempo features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract tempo with confidence
            tempo_info = self._tempo_extractor.tempo_with_confidence(y_data, sr_data)

            result = {
                'tempo_bpm': tempo_info['static_tempo'],
                'tempo_stability': tempo_info['tempo_stability'],
                'tempo_confidence': min(float(tempo_info['tempo_stability']) / 50.0, 1.0),  # Normalize
            }

            # Add tempo category
            bpm = tempo_info['static_tempo']
            if bpm < 60:
                tempo_category = 0  # Very slow
            elif bpm < 90:
                tempo_category = 1  # Slow
            elif bpm < 120:
                tempo_category = 2  # Moderate
            elif bpm < 160:
                tempo_category = 3  # Fast
            else:
                tempo_category = 4  # Very fast

            result['tempo_category'] = tempo_category

            # Compress dynamic tempo based on level
            if compression_level in ['light', 'medium']:
                dynamic_tempo = tempo_info['dynamic_tempo']

                if isinstance(dynamic_tempo, np.ndarray):
                    if compression_level == 'light':
                        # Downsample by factor of 2
                        compressed_dynamic = self._temporal_compressor.downsample_features(
                            dynamic_tempo.reshape(1, -1), factor=2, method='mean'
                        ).flatten()
                    else:  # medium
                        # Downsample by factor of 4
                        compressed_dynamic = self._temporal_compressor.downsample_features(
                            dynamic_tempo.reshape(1, -1), factor=4, method='mean'
                        ).flatten()

                    result['dynamic_tempo_compressed'] = compressed_dynamic
                    result['tempo_variance'] = tempo_info['tempo_std']

            logger.info(f"Compressed tempo extracted: {bpm:.1f} BPM, category {tempo_category}")
            return result

        except Exception as e:
            logger.error(f"Error in compressed tempo extraction: {e}")
            raise

    def extract_compressed_beat_strength(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed beat strength features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, np.ndarray]: Compressed beat strength features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract tempogram features
            tempogram_features = self._tempogram_extractor.extract_tempogram_features(
                y_data, sr_data, include_statistics=True, include_global=True
            )

            result = {}

            # Process tempogram
            if 'tempogram' in tempogram_features:
                tempogram = tempogram_features['tempogram']

                # Compress based on level
                if compression_level == 'heavy':
                    # Only keep global statistics
                    beat_strength_mean = np.mean(tempogram)
                    beat_strength_std = np.std(tempogram)
                    result['beat_strength_mean'] = beat_strength_mean
                    result['beat_strength_std'] = beat_strength_std

                else:
                    # Keep per-lag statistics
                    if compression_level == 'light':
                        stats_list = ['mean', 'std', 'max', 'argmax']
                    else:  # medium
                        stats_list = ['mean', 'std', 'max']

                    lag_stats = self._quantizer.statistical_summarize(
                        tempogram, axis=1, stats_list=stats_list
                    )
                    for name, data in lag_stats.items():
                        result[f'beat_strength_{name}'] = data

            # Add global autocorrelation peak
            if 'global_autocorr' in tempogram_features:
                global_ac = tempogram_features['global_autocorr']
                peak_lag = np.argmax(global_ac)
                peak_strength = np.max(global_ac)
                result['global_beat_peak_lag'] = peak_lag
                result['global_beat_strength'] = peak_strength

            logger.info(f"Compressed beat strength extracted: {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed beat strength extraction: {e}")
            raise

    def extract_compressed_rhythmic_patterns(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, np.ndarray]:
        """
        Extract compressed rhythmic pattern features using tempogram ratios.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, np.ndarray]: Compressed rhythmic pattern features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Define factor subsets based on compression level
            all_factors = self._tempogram_ratio_extractor.DEFAULT_FACTORS

            if compression_level == 'heavy':
                # Only basic subdivisions
                selected_factors = np.array([2.0, 1.0, 0.5, 0.25])  # 8th, quarter, half, whole
                factor_names = ['eighth_note', 'quarter_note', 'half_note', 'whole_note']
            elif compression_level == 'medium':
                # Common subdivisions
                selected_factors = all_factors[:8]  # First 8 factors
                factor_names = [
                    'sixteenth', 'dotted_sixteenth', 'eighth_triplet', 'eighth',
                    'dotted_eighth', 'quarter_triplet', 'quarter', 'dotted_quarter'
                ]
            else:  # light
                # All factors
                selected_factors = all_factors
                factor_names = self._tempogram_ratio_extractor.get_factor_descriptions(selected_factors)

            # Extract tempogram ratios
            tgr_features = self._tempogram_ratio_extractor.extract_tempogram_ratio_features(
                y_data, sr_data, factors=selected_factors,
                include_global=True, include_dynamic=(compression_level != 'heavy'),
                include_statistics=True
            )

            result = {}

            # Process global tempogram ratios
            if 'global_tempogram_ratio' in tgr_features:
                global_tgr = tgr_features['global_tempogram_ratio']

                # Store with meaningful names
                for i, (factor, name) in enumerate(zip(selected_factors, factor_names)):
                    if i < len(global_tgr):
                        result[f'rhythm_strength_{name}'] = global_tgr[i]

                # Find dominant rhythmic subdivision
                dominant_idx = np.argmax(global_tgr)
                result['dominant_subdivision'] = dominant_idx
                result['dominant_subdivision_strength'] = global_tgr[dominant_idx]

            # Add rhythm complexity measure
            if 'dynamic_tempogram_ratio' in tgr_features:
                dynamic_tgr = tgr_features['dynamic_tempogram_ratio']
                # Measure of rhythmic complexity (variance across subdivisions)
                rhythm_complexity = np.mean(np.std(dynamic_tgr, axis=0))
                result['rhythm_complexity'] = rhythm_complexity

            logger.info(f"Compressed rhythmic patterns extracted: {len(selected_factors)} subdivisions")
            return result

        except Exception as e:
            logger.error(f"Error in compressed rhythmic patterns extraction: {e}")
            raise

    def extract_compressed_meter_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium'
    ) -> Dict[str, Any]:
        """
        Extract compressed meter and timing features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.

        Returns:
            Dict[str, Any]: Compressed meter features.
        """
        try:
            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract Fourier tempogram for frequency domain analysis
            fourier_features = self._fourier_tempogram_extractor.extract_fourier_tempogram_features(
                y_data, sr_data, include_magnitude=True, include_power=True, include_phase=False
            )

            result = {}

            if 'fourier_magnitude' in fourier_features:
                fourier_mag = fourier_features['fourier_magnitude']

                # Find peaks in Fourier tempogram (meter-related periodicities)
                if compression_level == 'heavy':
                    # Only overall meter strength
                    meter_strength = np.mean(fourier_mag)
                    result['meter_strength'] = meter_strength

                else:
                    # Analyze frequency bins for different meters
                    n_bins = fourier_mag.shape[0]

                    # Define meter-related frequency ranges (very rough approximation)
                    # Lower frequencies -> longer periods -> slower meters
                    if compression_level == 'light':
                        meter_ranges = [
                            (0, n_bins // 8),      # Very slow patterns
                            (n_bins // 8, n_bins // 4),   # Slow patterns
                            (n_bins // 4, n_bins // 2),   # Medium patterns
                            (n_bins // 2, 3 * n_bins // 4),   # Fast patterns
                            (3 * n_bins // 4, n_bins)     # Very fast patterns
                        ]
                        meter_names = ['very_slow', 'slow', 'medium', 'fast', 'very_fast']
                    else:  # medium
                        meter_ranges = [
                            (0, n_bins // 4),      # Slow patterns
                            (n_bins // 4, 3 * n_bins // 4),   # Medium patterns
                            (3 * n_bins // 4, n_bins)     # Fast patterns
                        ]
                        meter_names = ['slow', 'medium', 'fast']

                    for (start, end), name in zip(meter_ranges, meter_names):
                        range_energy = np.mean(fourier_mag[start:end])
                        result[f'meter_energy_{name}'] = range_energy

            # Add regularity measure
            if 'fourier_power' in fourier_features:
                fourier_power = fourier_features['fourier_power']
                # Measure of rhythmic regularity (concentration of power)
                power_concentration = np.max(fourier_power) / (np.mean(fourier_power) + 1e-8)
                result['rhythm_regularity'] = min(power_concentration / 10.0, 1.0)  # Normalize

            logger.info(f"Compressed meter features extracted: {compression_level} level")
            return result

        except Exception as e:
            logger.error(f"Error in compressed meter features extraction: {e}")
            raise

    def extract_compressed_onset_density(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0
    ) -> Dict[str, Any]:
        """
        Extract compressed onset density features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.

        Returns:
            Dict[str, Any]: Compressed onset density features.
        """
        try:
            import librosa

            y_data, sr_data = self._get_audio_data(y, sr)

            # Extract onset strength and onsets
            onset_env = librosa.onset.onset_strength(y=y_data, sr=sr_data, hop_length=512)
            onset_frames = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=sr_data, hop_length=512, units='frames'
            )

            result = {}

            # Basic onset statistics
            total_duration = len(y_data) / sr_data
            onset_density = len(onset_frames) / total_duration
            result['onset_density'] = onset_density  # Onsets per second

            if compression_level in ['light', 'medium']:
                # Temporal onset density variation
                frames_per_segment = int(temporal_resolution * sr_data / 512)
                n_segments = len(onset_env) // frames_per_segment

                if n_segments > 0:
                    onset_density_segments = []
                    for i in range(n_segments):
                        start_frame = i * frames_per_segment
                        end_frame = (i + 1) * frames_per_segment

                        # Count onsets in this segment
                        segment_onsets = np.sum(
                            (onset_frames >= start_frame) & (onset_frames < end_frame)
                        )
                        segment_density = segment_onsets / temporal_resolution
                        onset_density_segments.append(segment_density)

                    onset_density_segments = np.array(onset_density_segments)
                    result['onset_density_mean'] = np.mean(onset_density_segments)
                    result['onset_density_std'] = np.std(onset_density_segments)

                    if compression_level == 'light':
                        result['onset_density_segments'] = onset_density_segments

            # Onset strength statistics
            onset_strength_stats = self._quantizer.statistical_summarize(
                onset_env.reshape(1, -1), axis=1,
                stats_list=['mean', 'std'] if compression_level == 'heavy' else ['mean', 'std', 'max']
            )
            for name, data in onset_strength_stats.items():
                result[f'onset_strength_{name}'] = data.item() if data.size == 1 else data

            logger.info(f"Compressed onset density extracted: {onset_density:.2f} onsets/sec")
            return result

        except Exception as e:
            logger.error(f"Error in compressed onset density extraction: {e}")
            raise

    def extract_comprehensive_compressed_rhythm_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        compression_level: Literal['light', 'medium', 'heavy'] = 'medium',
        temporal_resolution: float = 1.0,
        include_tempo: bool = True,
        include_beat_strength: bool = True,
        include_rhythmic_patterns: bool = True,
        include_meter: bool = True,
        include_onset_density: bool = True
    ) -> Dict[str, Any]:
        """
        Extract comprehensive compressed rhythm features.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            compression_level (str): Level of compression. Defaults to 'medium'.
            temporal_resolution (float): Temporal resolution in seconds. Defaults to 1.0.
            include_tempo (bool): Include tempo features. Defaults to True.
            include_beat_strength (bool): Include beat strength features. Defaults to True.
            include_rhythmic_patterns (bool): Include rhythmic pattern features. Defaults to True.
            include_meter (bool): Include meter features. Defaults to True.
            include_onset_density (bool): Include onset density features. Defaults to True.

        Returns:
            Dict[str, Any]: Comprehensive compressed rhythm features.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        result = {}

        try:
            if include_tempo:
                tempo_features = self.extract_compressed_tempo(
                    y_data, sr_data, compression_level
                )
                result.update(tempo_features)

            if include_beat_strength:
                beat_features = self.extract_compressed_beat_strength(
                    y_data, sr_data, compression_level
                )
                result.update(beat_features)

            if include_rhythmic_patterns:
                pattern_features = self.extract_compressed_rhythmic_patterns(
                    y_data, sr_data, compression_level
                )
                result.update(pattern_features)

            if include_meter:
                meter_features = self.extract_compressed_meter_features(
                    y_data, sr_data, compression_level
                )
                result.update(meter_features)

            if include_onset_density:
                onset_features = self.extract_compressed_onset_density(
                    y_data, sr_data, compression_level, temporal_resolution
                )
                result.update(onset_features)

            logger.info(f"Comprehensive compressed rhythm features extracted: {len(result)} features")
            return result

        except Exception as e:
            logger.error(f"Error in comprehensive compressed rhythm feature extraction: {e}")
            raise


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = CompressedRhythmExtractor()

        try:
            print("\n=== Compressed Rhythm Features Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test compressed tempo
            print("\n1. Compressed Tempo Features:")
            tempo_features = extractor.extract_compressed_tempo(
                y, sr, compression_level='medium'
            )
            for name, data in tempo_features.items():
                if isinstance(data, np.ndarray) and data.size > 5:
                    print(f"   {name}: array shape {data.shape}")
                else:
                    print(f"   {name}: {data}")

            # Test beat strength
            print("\n2. Compressed Beat Strength:")
            beat_features = extractor.extract_compressed_beat_strength(
                y, sr, compression_level='medium'
            )
            for name, data in beat_features.items():
                if isinstance(data, np.ndarray):
                    print(f"   {name}: {data.shape}")
                else:
                    print(f"   {name}: {data}")

            # Test rhythmic patterns
            print("\n3. Compressed Rhythmic Patterns:")
            pattern_features = extractor.extract_compressed_rhythmic_patterns(
                y, sr, compression_level='medium'
            )
            print(f"   Total pattern features: {len(pattern_features)}")
            for i, (name, data) in enumerate(list(pattern_features.items())[:5]):
                print(f"   {name}: {data}")
            if len(pattern_features) > 5:
                print(f"   ... and {len(pattern_features) - 5} more")

            # Test comprehensive features
            print("\n4. Comprehensive Features (light compression):")
            all_features = extractor.extract_comprehensive_compressed_rhythm_features(
                y, sr, compression_level='light'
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