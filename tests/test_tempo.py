"""
Unit tests for audio_analyzer/rhythm/tempo.py

This module contains comprehensive tests for the TempoExtractor class,
including all tempo estimation methods and error handling.
"""

import os
import pytest
import numpy as np
import scipy.stats
import logging
from unittest.mock import patch, MagicMock

# Import the module to test
from audio_analyzer.rhythm.tempo import TempoExtractor


class TestTempoExtractorInitialization:
    """Test cases for TempoExtractor initialization."""

    def test_tempo_extractor_initialization(self):
        """Test TempoExtractor initialization."""
        extractor = TempoExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestTempoExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.rhythm.tempo.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempoExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.rhythm.tempo.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempoExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestTempoExtraction:
    """Test cases for tempo method."""

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_default_parameters(self, mock_tempo):
        """Test tempo with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_sr = 22050
        mock_tempo_result = np.array([120.0])
        mock_tempo.return_value = mock_tempo_result

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.tempo(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_tempo.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                tg=None,
                hop_length=512,
                start_bpm=120.0,
                std_bpm=1.0,
                ac_size=8.0,
                max_tempo=320.0,
                aggregate=np.mean,
                prior=None
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_tempo_result)

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_custom_parameters(self, mock_tempo):
        """Test tempo with custom parameters."""
        mock_y = np.random.rand(44100)
        mock_sr = 44100
        mock_tempo_result = np.array([140.0])
        mock_tempo.return_value = mock_tempo_result

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.tempo(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                start_bpm=140.0,
                std_bpm=2.0,
                ac_size=4.0,
                max_tempo=200.0,
                aggregate=np.median
            )

            # Check that librosa was called with custom parameters
            mock_tempo.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                tg=None,
                hop_length=256,
                start_bpm=140.0,
                std_bpm=2.0,
                ac_size=4.0,
                max_tempo=200.0,
                aggregate=np.median,
                prior=None
            )

            np.testing.assert_array_equal(result, mock_tempo_result)

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_with_onset_envelope(self, mock_tempo):
        """Test tempo with pre-computed onset envelope."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset = np.random.rand(100)
        mock_tempo_result = np.array([130.0])
        mock_tempo.return_value = mock_tempo_result

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.tempo(
                y=mock_y, sr=mock_sr, onset_envelope=mock_onset
            )

            mock_tempo.assert_called_once()
            call_args = mock_tempo.call_args[1]
            assert 'onset_envelope' in call_args
            np.testing.assert_array_equal(call_args['onset_envelope'], mock_onset)

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_with_tempogram(self, mock_tempo):
        """Test tempo with pre-computed tempogram."""
        mock_tg = np.random.rand(384, 100)
        mock_tempo_result = np.array([125.0])
        mock_tempo.return_value = mock_tempo_result

        extractor = TempoExtractor()
        result = extractor.tempo(tg=mock_tg, sr=22050)

        mock_tempo.assert_called_once()
        call_args = mock_tempo.call_args[1]
        assert 'tg' in call_args
        np.testing.assert_array_equal(call_args['tg'], mock_tg)

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    @patch('audio_analyzer.rhythm.tempo.logger')
    def test_tempo_exception_handling(self, mock_logger, mock_tempo):
        """Test tempo exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tempo.side_effect = Exception("Tempo computation failed")

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.tempo(mock_y, mock_sr)

            assert "Tempo computation failed" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing tempo features" in mock_logger.error.call_args[0][0]


class TestDynamicTempo:
    """Test cases for dynamic_tempo method."""

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.tempo')
    def test_dynamic_tempo(self, mock_tempo):
        """Test dynamic_tempo method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_dynamic_result = np.random.rand(100) * 50 + 100  # Tempo between 100-150
        mock_tempo.return_value = mock_dynamic_result

        extractor = TempoExtractor()
        result = extractor.dynamic_tempo(mock_y, mock_sr, hop_length=256)

        # Check that tempo was called with aggregate=None
        mock_tempo.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            onset_envelope=None,
            hop_length=256,
            start_bpm=120.0,
            std_bpm=1.0,
            ac_size=8.0,
            max_tempo=320.0,
            aggregate=None,
            prior=None
        )

        np.testing.assert_array_equal(result, mock_dynamic_result)


class TestStaticTempo:
    """Test cases for static_tempo method."""

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.tempo')
    def test_static_tempo(self, mock_tempo):
        """Test static_tempo method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_static_result = np.array([135.5])
        mock_tempo.return_value = mock_static_result

        extractor = TempoExtractor()
        result = extractor.static_tempo(mock_y, mock_sr, start_bpm=130.0)

        # Check that tempo was called with aggregate=np.mean
        mock_tempo.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            onset_envelope=None,
            hop_length=512,
            start_bpm=130.0,
            std_bpm=1.0,
            ac_size=8.0,
            max_tempo=320.0,
            aggregate=np.mean,
            prior=None
        )

        # Check that result is converted to float
        assert isinstance(result, float)
        assert result == 135.5


class TestTempoWithConfidence:
    """Test cases for tempo_with_confidence method."""

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.dynamic_tempo')
    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.static_tempo')
    def test_tempo_with_confidence(self, mock_static, mock_dynamic):
        """Test tempo_with_confidence method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_static_result = 120.0
        mock_dynamic_result = np.array([118.0, 120.0, 122.0, 119.0, 121.0])

        mock_static.return_value = mock_static_result
        mock_dynamic.return_value = mock_dynamic_result

        extractor = TempoExtractor()
        result = extractor.tempo_with_confidence(mock_y, mock_sr)

        # Check that both methods were called
        mock_static.assert_called_once()
        mock_dynamic.assert_called_once()

        # Check result structure
        assert isinstance(result, dict)
        assert 'static_tempo' in result
        assert 'dynamic_tempo' in result
        assert 'tempo_std' in result
        assert 'tempo_stability' in result

        # Check values
        assert result['static_tempo'] == mock_static_result
        np.testing.assert_array_equal(result['dynamic_tempo'], mock_dynamic_result)
        assert isinstance(result['tempo_std'], float)
        assert isinstance(result['tempo_stability'], float)

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.dynamic_tempo')
    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.static_tempo')
    def test_tempo_with_confidence_stable_tempo(self, mock_static, mock_dynamic):
        """Test tempo_with_confidence with stable tempo."""
        mock_static_result = 120.0
        mock_dynamic_result = np.array([120.0, 120.0, 120.0])  # Very stable

        mock_static.return_value = mock_static_result
        mock_dynamic.return_value = mock_dynamic_result

        extractor = TempoExtractor()
        result = extractor.tempo_with_confidence(None, None)

        # Should have high stability (low std dev)
        assert result['tempo_std'] == 0.0
        assert result['tempo_stability'] > 1000  # Very high stability

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.dynamic_tempo')
    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.static_tempo')
    def test_tempo_with_confidence_variable_tempo(self, mock_static, mock_dynamic):
        """Test tempo_with_confidence with variable tempo."""
        mock_static_result = 120.0
        mock_dynamic_result = np.array([100.0, 140.0, 110.0, 130.0])  # Variable

        mock_static.return_value = mock_static_result
        mock_dynamic.return_value = mock_dynamic_result

        extractor = TempoExtractor()
        result = extractor.tempo_with_confidence(None, None)

        # Should have lower stability (higher std dev)
        assert result['tempo_std'] > 0.0
        assert result['tempo_stability'] < result['tempo_std'] * 10


class TestExtractTempoFeatures:
    """Test cases for extract_tempo_features method."""

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.tempo_with_confidence')
    def test_extract_tempo_features_with_audio_data(self, mock_confidence):
        """Test extract_tempo_features with audio data."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_features = {
            'static_tempo': 125.0,
            'dynamic_tempo': np.random.rand(100) * 20 + 115,
            'tempo_std': 3.2,
            'tempo_stability': 39.1
        }
        mock_confidence.return_value = mock_features

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.extract_tempo_features(mock_y, mock_sr, hop_length=256)

            mock_confidence.assert_called_once_with(mock_y, mock_sr, hop_length=256)
            assert result == mock_features

    @patch('audio_analyzer.rhythm.tempo.TempoExtractor.tempo_with_confidence')
    def test_extract_tempo_features_with_audio_path(self, mock_confidence):
        """Test extract_tempo_features with audio path."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_features = {
            'static_tempo': 130.0,
            'dynamic_tempo': np.random.rand(50) * 10 + 125,
            'tempo_std': 2.1,
            'tempo_stability': 61.9
        }
        mock_confidence.return_value = mock_features

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.extract_tempo_features(audio_path="test.wav", start_bpm=130.0)

            mock_loader.load_audio.assert_called_once_with("test.wav")
            mock_confidence.assert_called_once_with(mock_y, mock_sr, start_bpm=130.0)
            assert result == mock_features


class TestTempoWithPrior:
    """Test cases for tempo with custom prior distributions."""

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_with_uniform_prior(self, mock_tempo):
        """Test tempo with uniform prior distribution."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_tempo_result = np.array([150.0])
        mock_tempo.return_value = mock_tempo_result

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            prior = scipy.stats.uniform(60, 180)  # uniform over 60-240 BPM
            extractor = TempoExtractor()
            result = extractor.tempo(mock_y, mock_sr, prior=prior)  # type: ignore

            # Check that prior was passed
            mock_tempo.assert_called_once()
            call_args = mock_tempo.call_args[1]
            assert 'prior' in call_args
            assert call_args['prior'] is prior


class TestIntegration:
    """Integration tests with real audio files."""

    def test_tempo_extraction_with_real_audio_file(self, sample_audio_files):
        """Test tempo extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = TempoExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test static tempo
        static_tempo = extractor.static_tempo(y, sr)
        assert isinstance(static_tempo, float)
        assert 30.0 <= static_tempo <= 300.0  # Reasonable tempo range

        # Test dynamic tempo
        dynamic_tempo = extractor.dynamic_tempo(y, sr)
        assert isinstance(dynamic_tempo, np.ndarray)
        assert dynamic_tempo.ndim == 1
        assert len(dynamic_tempo) > 0
        assert np.all(dynamic_tempo >= 30.0)
        assert np.all(dynamic_tempo <= 300.0)

    def test_tempo_extraction_different_parameters(self, sample_audio_files):
        """Test tempo extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempoExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different hop lengths
        tempo_256 = extractor.dynamic_tempo(y, sr, hop_length=256)
        tempo_1024 = extractor.dynamic_tempo(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert len(tempo_256) > len(tempo_1024)

        # Test with different tempo ranges
        tempo_narrow = extractor.static_tempo(y, sr, max_tempo=150.0)
        tempo_wide = extractor.static_tempo(y, sr, max_tempo=300.0)

        assert isinstance(tempo_narrow, float)
        assert isinstance(tempo_wide, float)

    def test_comprehensive_tempo_features(self, sample_audio_files):
        """Test comprehensive tempo feature extraction."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempoExtractor()

        # Test comprehensive feature extraction
        features = extractor.extract_tempo_features(audio_path=audio_path)

        assert isinstance(features, dict)
        assert 'static_tempo' in features
        assert 'dynamic_tempo' in features
        assert 'tempo_std' in features
        assert 'tempo_stability' in features

        # Check data types and ranges
        assert isinstance(features['static_tempo'], float)
        assert isinstance(features['dynamic_tempo'], np.ndarray)
        assert isinstance(features['tempo_std'], float)
        assert isinstance(features['tempo_stability'], float)

        assert 30.0 <= features['static_tempo'] <= 300.0
        assert features['tempo_std'] >= 0.0
        assert features['tempo_stability'] >= 0.0


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.rhythm.tempo.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tempo_result = np.array([120.0])

        with patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo') as mock_tempo:
            mock_tempo.return_value = mock_tempo_result

            with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = TempoExtractor()
                extractor.tempo(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "Tempo features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_tempo_result.shape}" in mock_logger.info.call_args[0][0]

    @patch('audio_analyzer.rhythm.tempo.logger')
    def test_confidence_logging(self, mock_logger):
        """Test logging in tempo_with_confidence."""
        with patch('audio_analyzer.rhythm.tempo.TempoExtractor.static_tempo') as mock_static:
            with patch('audio_analyzer.rhythm.tempo.TempoExtractor.dynamic_tempo') as mock_dynamic:
                mock_static.return_value = 120.0
                mock_dynamic.return_value = np.array([120.0, 120.0])

                extractor = TempoExtractor()
                extractor.tempo_with_confidence(None, None)

                # Check that confidence logging occurred
                info_calls = mock_logger.info.call_args_list
                assert len(info_calls) >= 1
                assert any("Tempo with confidence computed" in str(call) for call in info_calls)


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    def test_tempo_with_zero_mean_dynamic(self):
        """Test tempo_with_confidence with zero mean dynamic tempo."""
        with patch('audio_analyzer.rhythm.tempo.TempoExtractor.static_tempo') as mock_static:
            with patch('audio_analyzer.rhythm.tempo.TempoExtractor.dynamic_tempo') as mock_dynamic:
                mock_static.return_value = 0.0
                mock_dynamic.return_value = np.array([0.0, 0.0, 0.0])

                extractor = TempoExtractor()
                result = extractor.tempo_with_confidence(None, None)

                # Should handle zero mean gracefully
                assert result['tempo_stability'] == 0.0

    @patch('audio_analyzer.rhythm.tempo.librosa.feature.tempo')
    def test_tempo_with_none_sr(self, mock_tempo):
        """Test tempo with None sampling rate (should use default)."""
        mock_tempo.return_value = np.array([120.0])

        with patch('audio_analyzer.rhythm.tempo.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (np.random.rand(1000), None)
            mock_loader_class.return_value = mock_loader

            extractor = TempoExtractor()
            result = extractor.tempo()

            # Should use default sampling rate
            mock_tempo.assert_called_once()
            call_args = mock_tempo.call_args[1]
            assert call_args['sr'] == 22050  # Default fallback


if __name__ == "__main__":
    pytest.main([__file__])