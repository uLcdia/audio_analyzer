"""
Unit tests for audio_analyzer/spectral/melspectrogram.py

This module contains comprehensive tests for the MelspectrogramExtractor class,
including all mel-spectrogram feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.melspectrogram import MelspectrogramExtractor


class TestMelspectrogramExtractorInitialization:
    """Test cases for MelspectrogramExtractor initialization."""

    def test_melspectrogram_extractor_initialization(self):
        """Test MelspectrogramExtractor initialization."""
        extractor = MelspectrogramExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestMelspectrogramExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.spectral.melspectrogram.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = MelspectrogramExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.spectral.melspectrogram.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = MelspectrogramExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestMelspectrogram:
    """Test cases for melspectrogram method."""

    @patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram')
    def test_melspectrogram_default_parameters(self, mock_melspectrogram):
        """Test melspectrogram with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_mel_spec = np.random.rand(128, 10)
        mock_melspectrogram.return_value = mock_mel_spec

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.melspectrogram(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_melspectrogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                n_fft=2048,
                hop_length=512,
                win_length=None,
                window='hann',
                center=True,
                pad_mode='constant',
                power=2.0,
                n_mels=128,
                fmin=0.0,
                fmax=None,
                htk=False,
                norm='slaney',
                dtype=np.float32
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_mel_spec)

    @patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram')
    def test_melspectrogram_custom_parameters(self, mock_melspectrogram):
        """Test melspectrogram with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_mel_spec = np.random.rand(64, 15)
        mock_melspectrogram.return_value = mock_mel_spec

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.melspectrogram(
                y=mock_y,
                sr=mock_sr,
                n_fft=4096,
                hop_length=1024,
                window='hamming',
                center=False,
                power=1.0,
                n_mels=64,
                fmax=8000,
                htk=True,
                norm=2.0
            )

            # Check that librosa was called with custom parameters
            mock_melspectrogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                n_fft=4096,
                hop_length=1024,
                win_length=None,
                window='hamming',
                center=False,
                pad_mode='constant',
                power=1.0,
                n_mels=64,
                fmin=0.0,
                fmax=8000,
                htk=True,
                norm=2.0,
                dtype=np.float32
            )

            np.testing.assert_array_equal(result, mock_mel_spec)

    @patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram')
    def test_melspectrogram_with_spectrogram_input(self, mock_melspectrogram):
        """Test melspectrogram with spectrogram input."""
        mock_S = np.random.rand(513, 10)
        mock_sr = 44100
        mock_mel_spec = np.random.rand(128, 10)
        mock_melspectrogram.return_value = mock_mel_spec

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.melspectrogram(S=mock_S, sr=mock_sr)

            # Check that librosa was called with spectrogram input
            mock_melspectrogram.assert_called_once_with(
                S=mock_S,
                sr=mock_sr,
                n_fft=2048,
                hop_length=512,
                win_length=None,
                window='hann',
                center=True,
                pad_mode='constant',
                power=2.0,
                n_mels=128,
                fmin=0.0,
                fmax=None,
                htk=False,
                norm='slaney',
                dtype=np.float32
            )

            np.testing.assert_array_equal(result, mock_mel_spec)

    def test_melspectrogram_with_spectrogram_but_no_sr(self):
        """Test melspectrogram raises error when S is provided but sr is None."""
        mock_S = np.random.rand(513, 10)

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()

            with pytest.raises(ValueError) as excinfo:
                extractor.melspectrogram(S=mock_S, sr=None)

            assert "Sampling rate (sr) must be provided" in str(excinfo.value)

    @patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram')
    @patch('audio_analyzer.spectral.melspectrogram.logger')
    def test_melspectrogram_exception_handling(self, mock_logger, mock_melspectrogram):
        """Test melspectrogram exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_melspectrogram.side_effect = Exception("Test error")

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.melspectrogram(mock_y, mock_sr)

            assert "Test error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing mel-spectrogram" in mock_logger.error.call_args[0][0]


class TestMelspectrogramToDb:
    """Test cases for melspectrogram_to_db method."""

    @patch('audio_analyzer.spectral.melspectrogram.librosa.power_to_db')
    def test_melspectrogram_to_db_default_parameters(self, mock_power_to_db):
        """Test melspectrogram_to_db with default parameters."""
        mock_mel_spec = np.random.rand(128, 10)
        mock_mel_db = np.random.rand(128, 10) - 50  # dB values are typically negative
        mock_power_to_db.return_value = mock_mel_db

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.melspectrogram_to_db(mock_mel_spec)

            # Check that librosa power_to_db was called with correct parameters
            mock_power_to_db.assert_called_once_with(
                mock_mel_spec, ref=1.0, amin=1e-10, top_db=80.0
            )

            np.testing.assert_array_equal(result, mock_mel_db)

    @patch('audio_analyzer.spectral.melspectrogram.librosa.power_to_db')
    def test_melspectrogram_to_db_custom_parameters(self, mock_power_to_db):
        """Test melspectrogram_to_db with custom parameters."""
        mock_mel_spec = np.random.rand(128, 10)
        mock_mel_db = np.random.rand(128, 10) - 30
        mock_power_to_db.return_value = mock_mel_db

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.melspectrogram_to_db(
                mock_mel_spec, ref=0.5, amin=1e-8, top_db=60.0
            )

            # Check that librosa power_to_db was called with custom parameters
            mock_power_to_db.assert_called_once_with(
                mock_mel_spec, ref=0.5, amin=1e-8, top_db=60.0
            )

            np.testing.assert_array_equal(result, mock_mel_db)

    @patch('audio_analyzer.spectral.melspectrogram.librosa.power_to_db')
    @patch('audio_analyzer.spectral.melspectrogram.logger')
    def test_melspectrogram_to_db_exception_handling(self, mock_logger, mock_power_to_db):
        """Test melspectrogram_to_db exception handling."""
        mock_mel_spec = np.random.rand(128, 10)
        mock_power_to_db.side_effect = Exception("dB conversion error")

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.melspectrogram_to_db(mock_mel_spec)

            assert "dB conversion error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error converting mel-spectrogram to dB" in mock_logger.error.call_args[0][0]


class TestExtractMelFeatures:
    """Test cases for extract_mel_features method."""

    def setup_method(self):
        """Setup common mock data for all tests in this class."""
        self.mock_y = np.random.rand(1000)
        self.mock_sr = 44100
        self.mock_mel_spec = np.random.rand(128, 10)
        self.mock_mel_db = np.random.rand(128, 10) - 50

    @patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram_to_db')
    @patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram')
    def test_extract_mel_features_with_db(self, mock_melspectrogram, mock_to_db):
        """Test extract_mel_features with dB conversion."""
        mock_melspectrogram.return_value = self.mock_mel_spec
        mock_to_db.return_value = self.mock_mel_db

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.extract_mel_features(self.mock_y, self.mock_sr)

            # Check that both methods were called
            mock_melspectrogram.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_to_db.assert_called_once_with(self.mock_mel_spec)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 2
            np.testing.assert_array_equal(result['melspectrogram'], self.mock_mel_spec)
            np.testing.assert_array_equal(result['melspectrogram_db'], self.mock_mel_db)

    @patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram')
    def test_extract_mel_features_without_db(self, mock_melspectrogram):
        """Test extract_mel_features without dB conversion."""
        mock_melspectrogram.return_value = self.mock_mel_spec

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.extract_mel_features(
                self.mock_y, self.mock_sr, return_db=False
            )

            # Check that only melspectrogram was called
            mock_melspectrogram.assert_called_once_with(self.mock_y, self.mock_sr)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 1
            np.testing.assert_array_equal(result['melspectrogram'], self.mock_mel_spec)
            assert 'melspectrogram_db' not in result

    @patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram')
    def test_extract_mel_features_with_audio_path(self, mock_melspectrogram):
        """Test extract_mel_features with audio_path parameter."""
        mock_melspectrogram.return_value = self.mock_mel_spec

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.extract_mel_features(
                audio_path="test_audio.wav", return_db=False
            )

            # Check that load_audio was called instead of get_audio_data
            mock_loader.load_audio.assert_called_once_with("test_audio.wav")
            mock_melspectrogram.assert_called_once_with(self.mock_y, self.mock_sr)

            assert len(result) == 1
            np.testing.assert_array_equal(result['melspectrogram'], self.mock_mel_spec)

    @patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram')
    def test_extract_mel_features_with_kwargs(self, mock_melspectrogram):
        """Test extract_mel_features passes kwargs to melspectrogram method."""
        mock_melspectrogram.return_value = self.mock_mel_spec

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()
            result = extractor.extract_mel_features(
                self.mock_y, self.mock_sr, return_db=False,
                n_mels=64, fmax=8000, hop_length=256
            )

            # Check that kwargs were passed
            mock_melspectrogram.assert_called_once_with(
                self.mock_y, self.mock_sr, n_mels=64, fmax=8000, hop_length=256
            )


class TestIntegration:
    """Integration tests with real audio files."""

    def test_melspectrogram_extraction_with_real_audio_file(self, sample_audio_files):
        """Test mel-spectrogram extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = MelspectrogramExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test basic mel-spectrogram
        mel_spec = extractor.melspectrogram(y, sr)
        assert isinstance(mel_spec, np.ndarray)
        assert mel_spec.shape[0] == 128  # Default n_mels
        assert mel_spec.shape[1] > 0  # Some time frames

        # Test dB conversion
        mel_db = extractor.melspectrogram_to_db(mel_spec)
        assert isinstance(mel_db, np.ndarray)
        assert mel_db.shape == mel_spec.shape
        assert mel_db.max() <= 0  # dB values should be <= 0

        # Test extract_mel_features
        all_features = extractor.extract_mel_features(y, sr)
        assert isinstance(all_features, dict)
        assert len(all_features) == 2  # melspectrogram and melspectrogram_db

        for feature_name, features in all_features.items():
            assert isinstance(features, np.ndarray)
            assert features.shape[1] > 0  # Has time frames

    def test_melspectrogram_extraction_different_parameters(self, sample_audio_files):
        """Test mel-spectrogram extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = MelspectrogramExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different n_mels values
        mel_spec_64 = extractor.melspectrogram(y, sr, n_mels=64)
        assert mel_spec_64.shape[0] == 64

        mel_spec_256 = extractor.melspectrogram(y, sr, n_mels=256)
        assert mel_spec_256.shape[0] == 256

        # Test with different hop lengths
        mel_spec_256_hop = extractor.melspectrogram(y, sr, hop_length=256)
        mel_spec_1024_hop = extractor.melspectrogram(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert mel_spec_256_hop.shape[1] > mel_spec_1024_hop.shape[1]


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.spectral.melspectrogram.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_mel_spec = np.random.rand(128, 10)

        with patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram') as mock_melspectrogram:
            mock_melspectrogram.return_value = mock_mel_spec

            with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = MelspectrogramExtractor()
                extractor.melspectrogram(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "Mel-spectrogram computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_mel_spec.shape}" in mock_logger.info.call_args[0][0]

    @patch('audio_analyzer.spectral.melspectrogram.logger')
    def test_extract_mel_features_final_logging(self, mock_logger):
        """Test final logging in extract_mel_features."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100

        with patch('audio_analyzer.spectral.melspectrogram.MelspectrogramExtractor.melspectrogram') as mock_melspectrogram:
            mock_melspectrogram.return_value = np.random.rand(128, 10)

            with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = MelspectrogramExtractor()
                extractor.extract_mel_features(mock_y, mock_sr, return_db=False)

                # Check that final completion logging occurred
                info_calls = mock_logger.info.call_args_list
                assert any("Mel-spectrogram feature extraction completed" in str(call) for call in info_calls)


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.spectral.melspectrogram.librosa.feature.melspectrogram')
    def test_zero_length_audio(self, mock_melspectrogram):
        """Test behavior with zero-length audio."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_melspectrogram.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()

            with pytest.raises(Exception):
                extractor.melspectrogram(mock_y, mock_sr)

    def test_invalid_mel_spec_for_db_conversion(self):
        """Test melspectrogram_to_db with invalid input."""
        with patch('audio_analyzer.spectral.melspectrogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MelspectrogramExtractor()

            # Test with negative values (should still work but may produce warnings)
            mock_mel_spec = np.random.rand(128, 10) - 0.5  # Some negative values

            with patch('audio_analyzer.spectral.melspectrogram.librosa.power_to_db') as mock_power_to_db:
                mock_power_to_db.return_value = np.random.rand(128, 10) - 50
                result = extractor.melspectrogram_to_db(mock_mel_spec)
                assert result is not None


if __name__ == "__main__":
    pytest.main([__file__])