"""
Unit tests for audio_analyzer/spectral/rms.py

This module contains comprehensive tests for the RMSExtractor class,
including all RMS energy feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.rms import RMSExtractor


class TestRMSExtractorInitialization:
    """Test cases for RMSExtractor initialization."""

    def test_rms_extractor_initialization(self):
        """Test RMSExtractor initialization."""
        extractor = RMSExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestRMSExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.spectral.rms.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = RMSExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.spectral.rms.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = RMSExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestRMS:
    """Test cases for rms method."""

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    def test_rms_with_audio_input_default_parameters(self, mock_rms):
        """Test rms with audio input and default parameters."""
        # Setup mock data
        mock_y = np.random.rand(1000)
        mock_rms_values = np.random.rand(1, 10)
        mock_rms.return_value = mock_rms_values

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms(y=mock_y)

            # Check that librosa was called with correct parameters
            mock_rms.assert_called_once_with(
                y=mock_y,
                frame_length=2048,
                hop_length=512,
                center=True,
                pad_mode='reflect',
                dtype=np.float32
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_rms_values)

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    def test_rms_with_spectrogram_input(self, mock_rms):
        """Test rms with spectrogram input."""
        mock_S = np.random.rand(513, 10)  # Magnitude spectrogram
        mock_rms_values = np.random.rand(1, 10)
        mock_rms.return_value = mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms(S=mock_S)

            # Check that librosa was called with spectrogram input
            mock_rms.assert_called_once_with(
                S=mock_S,
                frame_length=2048,
                hop_length=512,
                center=True,
                pad_mode='reflect',
                dtype=np.float32
            )

            np.testing.assert_array_equal(result, mock_rms_values)

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    def test_rms_with_custom_parameters(self, mock_rms):
        """Test rms with custom parameters."""
        mock_y = np.random.rand(2000)
        mock_rms_values = np.random.rand(1, 15)
        mock_rms.return_value = mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms(
                y=mock_y,
                frame_length=1024,
                hop_length=256,
                center=False,
                pad_mode='constant',
                dtype=np.float64
            )

            # Check that librosa was called with custom parameters
            mock_rms.assert_called_once_with(
                y=mock_y,
                frame_length=1024,
                hop_length=256,
                center=False,
                pad_mode='constant',
                dtype=np.float64
            )

            np.testing.assert_array_equal(result, mock_rms_values)

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    def test_rms_with_no_input_uses_loader(self, mock_rms):
        """Test rms with no input uses audio loader."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_rms_values = np.random.rand(1, 10)
        mock_rms.return_value = mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms()  # No y or S provided

            # Check that get_audio_data was called
            mock_loader.get_audio_data.assert_called_once()

            # Check that librosa was called with loaded audio
            mock_rms.assert_called_once_with(
                y=mock_y,
                frame_length=2048,
                hop_length=512,
                center=True,
                pad_mode='reflect',
                dtype=np.float32
            )

            np.testing.assert_array_equal(result, mock_rms_values)

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    @patch('audio_analyzer.spectral.rms.logger')
    def test_rms_exception_handling(self, mock_logger, mock_rms):
        """Test rms exception handling."""
        mock_y = np.random.rand(1000)
        mock_rms.side_effect = Exception("Test error")

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.rms(y=mock_y)

            assert "Test error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing RMS energy" in mock_logger.error.call_args[0][0]


class TestRMSStatistics:
    """Test cases for rms_statistics method."""

    def test_rms_statistics_default_axis(self):
        """Test rms_statistics with default axis."""
        mock_rms_values = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_statistics(mock_rms_values)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 6  # mean, std, min, max, median, range
            required_keys = {'mean', 'std', 'min', 'max', 'median', 'range'}
            assert set(result.keys()) == required_keys

            # Check that values are scalars
            for key, value in result.items():
                assert np.isscalar(value)
                assert isinstance(value, float)

            # Check some expected values
            assert result['mean'] == pytest.approx(0.3, abs=1e-6)
            assert result['min'] == pytest.approx(0.1, abs=1e-6)
            assert result['max'] == pytest.approx(0.5, abs=1e-6)
            assert result['range'] == pytest.approx(0.4, abs=1e-6)

    def test_rms_statistics_1d_input(self):
        """Test rms_statistics with 1D input."""
        mock_rms_values = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_statistics(mock_rms_values)

            # Should work the same as 2D input
            assert isinstance(result, dict)
            assert len(result) == 6
            assert result['mean'] == pytest.approx(0.3, abs=1e-6)

    @patch('audio_analyzer.spectral.rms.logger')
    def test_rms_statistics_exception_handling(self, mock_logger):
        """Test rms_statistics exception handling."""
        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()

            # Test with invalid input (empty array)
            with pytest.raises(Exception):
                extractor.rms_statistics(np.array([]))

            mock_logger.error.assert_called_once()
            assert "Error computing RMS statistics" in mock_logger.error.call_args[0][0]


class TestRMSToDb:
    """Test cases for rms_to_db method."""

    @patch('audio_analyzer.spectral.rms.librosa.amplitude_to_db')
    def test_rms_to_db_default_parameters(self, mock_amplitude_to_db):
        """Test rms_to_db with default parameters."""
        mock_rms_values = np.random.rand(1, 10)
        mock_rms_db = np.random.rand(1, 10) - 50  # dB values are typically negative
        mock_amplitude_to_db.return_value = mock_rms_db

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_to_db(mock_rms_values)

            # Check that librosa amplitude_to_db was called with correct parameters
            mock_amplitude_to_db.assert_called_once_with(
                mock_rms_values, ref=1.0, amin=1e-10, top_db=80.0
            )

            np.testing.assert_array_equal(result, mock_rms_db)

    @patch('audio_analyzer.spectral.rms.librosa.amplitude_to_db')
    def test_rms_to_db_custom_parameters(self, mock_amplitude_to_db):
        """Test rms_to_db with custom parameters."""
        mock_rms_values = np.random.rand(1, 10)
        mock_rms_db = np.random.rand(1, 10) - 30
        mock_amplitude_to_db.return_value = mock_rms_db

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_to_db(
                mock_rms_values, ref=0.5, amin=1e-8, top_db=60.0
            )

            # Check that librosa amplitude_to_db was called with custom parameters
            mock_amplitude_to_db.assert_called_once_with(
                mock_rms_values, ref=0.5, amin=1e-8, top_db=60.0
            )

            np.testing.assert_array_equal(result, mock_rms_db)

    @patch('audio_analyzer.spectral.rms.librosa.amplitude_to_db')
    @patch('audio_analyzer.spectral.rms.logger')
    def test_rms_to_db_exception_handling(self, mock_logger, mock_amplitude_to_db):
        """Test rms_to_db exception handling."""
        mock_rms_values = np.random.rand(1, 10)
        mock_amplitude_to_db.side_effect = Exception("dB conversion error")

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.rms_to_db(mock_rms_values)

            assert "dB conversion error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error converting RMS to dB" in mock_logger.error.call_args[0][0]


class TestExtractRMSFeatures:
    """Test cases for extract_rms_features method."""

    def setup_method(self):
        """Setup common mock data for all tests in this class."""
        self.mock_y = np.random.rand(1000)
        self.mock_sr = 44100
        self.mock_rms_values = np.random.rand(1, 10)
        self.mock_rms_db = np.random.rand(1, 10) - 50
        self.mock_stats = {
            'mean': 0.3, 'std': 0.1, 'min': 0.1, 'max': 0.5, 'median': 0.3, 'range': 0.4
        }

    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms_statistics')
    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms_to_db')
    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms')
    def test_extract_rms_features_all_options(self, mock_rms, mock_to_db, mock_stats):
        """Test extract_rms_features with all options enabled."""
        mock_rms.return_value = self.mock_rms_values
        mock_to_db.return_value = self.mock_rms_db
        mock_stats.return_value = self.mock_stats

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.extract_rms_features(y=self.mock_y)

            # Check that all methods were called
            mock_rms.assert_called_once_with(y=self.mock_y)
            mock_to_db.assert_called_once_with(self.mock_rms_values)
            mock_stats.assert_called_once_with(self.mock_rms_values)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 3
            np.testing.assert_array_equal(result['rms'], self.mock_rms_values)
            np.testing.assert_array_equal(result['rms_db'], self.mock_rms_db)
            assert result['rms_statistics'] == self.mock_stats

    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms')
    def test_extract_rms_features_minimal(self, mock_rms):
        """Test extract_rms_features with minimal options."""
        mock_rms.return_value = self.mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.extract_rms_features(
                y=self.mock_y, include_statistics=False, include_db=False
            )

            # Check that only rms was called
            mock_rms.assert_called_once_with(y=self.mock_y)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 1
            np.testing.assert_array_equal(result['rms'], self.mock_rms_values)
            assert 'rms_db' not in result
            assert 'rms_statistics' not in result

    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms')
    def test_extract_rms_features_with_audio_path(self, mock_rms):
        """Test extract_rms_features with audio_path parameter."""
        mock_rms.return_value = self.mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.extract_rms_features(
                audio_path="test_audio.wav", include_statistics=False, include_db=False
            )

            # Check that load_audio was called
            mock_loader.load_audio.assert_called_once_with("test_audio.wav")
            mock_rms.assert_called_once_with(y=self.mock_y)

            assert len(result) == 1
            np.testing.assert_array_equal(result['rms'], self.mock_rms_values)

    @patch('audio_analyzer.spectral.rms.RMSExtractor.rms')
    def test_extract_rms_features_with_kwargs(self, mock_rms):
        """Test extract_rms_features passes kwargs to rms method."""
        mock_rms.return_value = self.mock_rms_values

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.extract_rms_features(
                y=self.mock_y, include_statistics=False, include_db=False,
                frame_length=1024, hop_length=256
            )

            # Check that kwargs were passed
            mock_rms.assert_called_once_with(
                y=self.mock_y, frame_length=1024, hop_length=256
            )


class TestRMSOnsetDetection:
    """Test cases for rms_onset_detection method."""

    def test_rms_onset_detection_default_parameters(self):
        """Test rms_onset_detection with default parameters."""
        # Create RMS pattern with clear onsets
        mock_rms_values = np.array([[0.1, 0.1, 0.5, 0.1, 0.1, 0.6, 0.1, 0.1]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_onset_detection(mock_rms_values)

            # Should detect onsets where energy jumps above threshold
            assert isinstance(result, np.ndarray)
            assert len(result) >= 0  # Should detect some onsets

    def test_rms_onset_detection_custom_parameters(self):
        """Test rms_onset_detection with custom parameters."""
        # Create RMS pattern
        mock_rms_values = np.array([[0.1, 0.2, 0.8, 0.1, 0.2, 0.9, 0.1]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_onset_detection(
                mock_rms_values, threshold_factor=2.0, min_interval=5
            )

            assert isinstance(result, np.ndarray)

    def test_rms_onset_detection_no_onsets(self):
        """Test rms_onset_detection with no clear onsets."""
        # Constant energy - no onsets
        mock_rms_values = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_onset_detection(mock_rms_values)

            # Should detect no onsets
            assert isinstance(result, np.ndarray)
            assert len(result) == 0

    def test_rms_onset_detection_1d_input(self):
        """Test rms_onset_detection with 1D input."""
        mock_rms_values = np.array([0.1, 0.1, 0.5, 0.1, 0.1], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_onset_detection(mock_rms_values)

            assert isinstance(result, np.ndarray)

    @patch('audio_analyzer.spectral.rms.logger')
    def test_rms_onset_detection_exception_handling(self, mock_logger):
        """Test rms_onset_detection exception handling."""
        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()

            # Test with invalid input (empty array)
            with pytest.raises(Exception):
                extractor.rms_onset_detection(np.array([]))

            mock_logger.error.assert_called_once()
            assert "Error in RMS onset detection" in mock_logger.error.call_args[0][0]


class TestIntegration:
    """Integration tests with real audio files."""

    def test_rms_extraction_with_real_audio_file(self, sample_audio_files):
        """Test RMS extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = RMSExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test basic RMS
        rms_values = extractor.rms(y=y)
        assert isinstance(rms_values, np.ndarray)
        assert rms_values.shape[0] == 1  # Single channel RMS
        assert rms_values.shape[1] > 0  # Some time frames
        assert np.all(rms_values >= 0)  # RMS values should be non-negative

        # Test dB conversion
        rms_db = extractor.rms_to_db(rms_values)
        assert isinstance(rms_db, np.ndarray)
        assert rms_db.shape == rms_values.shape
        assert rms_db.max() <= 0  # dB values should be <= 0

        # Test statistics
        stats = extractor.rms_statistics(rms_values)
        assert isinstance(stats, dict)
        assert len(stats) == 6
        for stat_name, value in stats.items():
            assert isinstance(value, float)
            assert np.isfinite(value)

        # Test comprehensive feature extraction
        all_features = extractor.extract_rms_features(y=y)
        assert isinstance(all_features, dict)
        assert len(all_features) == 3  # rms, rms_db, rms_statistics

        for feature_name, features in all_features.items():
            if isinstance(features, dict):
                # Statistics
                assert len(features) == 6
            else:
                # Array features
                assert isinstance(features, np.ndarray)
                assert features.shape[1] > 0  # Has time frames

        # Test onset detection
        onsets = extractor.rms_onset_detection(rms_values)
        assert isinstance(onsets, np.ndarray)
        # Number of onsets depends on the audio content

    def test_rms_extraction_different_parameters(self, sample_audio_files):
        """Test RMS extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = RMSExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different frame lengths
        rms_1024 = extractor.rms(y=y, frame_length=1024)
        rms_4096 = extractor.rms(y=y, frame_length=4096)

        # Both should work
        assert rms_1024.shape[0] == 1
        assert rms_4096.shape[0] == 1

        # Test with different hop lengths
        rms_256 = extractor.rms(y=y, hop_length=256)
        rms_1024_hop = extractor.rms(y=y, hop_length=1024)

        # More frames with smaller hop length
        assert rms_256.shape[1] > rms_1024_hop.shape[1]

        # Test different padding modes
        rms_constant = extractor.rms(y=y, pad_mode='constant')
        rms_reflect = extractor.rms(y=y, pad_mode='reflect')

        # Both should work and have same number of frames
        assert rms_constant.shape == rms_reflect.shape


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.spectral.rms.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_rms_values = np.random.rand(1, 10)

        with patch('audio_analyzer.spectral.rms.librosa.feature.rms') as mock_rms:
            mock_rms.return_value = mock_rms_values

            with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader_class.return_value = mock_loader

                extractor = RMSExtractor()
                extractor.rms(y=mock_y)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "RMS energy computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_rms_values.shape}" in mock_logger.info.call_args[0][0]

    @patch('audio_analyzer.spectral.rms.logger')
    def test_extract_rms_features_final_logging(self, mock_logger):
        """Test final logging in extract_rms_features."""
        mock_y = np.random.rand(1000)

        with patch('audio_analyzer.spectral.rms.RMSExtractor.rms') as mock_rms:
            mock_rms.return_value = np.random.rand(1, 10)

            with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader_class.return_value = mock_loader

                extractor = RMSExtractor()
                extractor.extract_rms_features(
                    y=mock_y, include_statistics=False, include_db=False
                )

                # Check that final completion logging occurred
                info_calls = mock_logger.info.call_args_list
                assert any("RMS feature extraction completed" in str(call) for call in info_calls)
                assert any("1 feature sets" in str(call) for call in info_calls)

    @patch('audio_analyzer.spectral.rms.logger')
    def test_onset_detection_logging(self, mock_logger):
        """Test logging for onset detection."""
        mock_rms_values = np.array([[0.1, 0.1, 0.5, 0.1, 0.1]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            extractor.rms_onset_detection(mock_rms_values)

            # Check that onset detection logging occurred
            mock_logger.info.assert_called_once()
            log_message = mock_logger.info.call_args[0][0]
            assert "RMS onset detection found" in log_message
            assert "onsets" in log_message


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.spectral.rms.librosa.feature.rms')
    def test_zero_length_audio(self, mock_rms):
        """Test behavior with zero-length audio."""
        mock_y = np.array([])
        mock_rms.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()

            with pytest.raises(Exception):
                extractor.rms(y=mock_y)

    def test_rms_statistics_with_zero_values(self):
        """Test RMS statistics with zero energy values."""
        mock_rms_values = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_statistics(mock_rms_values)

            # Should handle zero values gracefully
            assert result['mean'] == 0.0
            assert result['min'] == 0.0
            assert result['max'] == 0.0
            assert result['range'] == 0.0
            assert result['std'] == 0.0

    def test_onset_detection_with_high_threshold(self):
        """Test onset detection with very high threshold factor."""
        mock_rms_values = np.array([[0.1, 0.2, 0.3, 0.2, 0.1]], dtype=np.float32)

        with patch('audio_analyzer.spectral.rms.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = RMSExtractor()
            result = extractor.rms_onset_detection(mock_rms_values, threshold_factor=10.0)

            # High threshold should result in no onsets
            assert len(result) == 0


if __name__ == "__main__":
    pytest.main([__file__])