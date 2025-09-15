"""
Unit tests for audio_analyzer/spectral/chroma.py

This module contains comprehensive tests for the ChromaExtractor class,
including all chroma feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.chroma import ChromaExtractor


class TestChromaExtractorInitialization:
    """Test cases for ChromaExtractor initialization."""

    def test_chroma_extractor_initialization(self):
        """Test ChromaExtractor initialization."""
        extractor = ChromaExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestChromaExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.spectral.chroma.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ChromaExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.spectral.chroma.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ChromaExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestChromaSTFT:
    """Test cases for chroma_stft method."""

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_stft')
    def test_chroma_stft_default_parameters(self, mock_chroma_stft):
        """Test chroma_stft with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma = np.random.rand(12, 10)
        mock_chroma_stft.return_value = mock_chroma

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_stft(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_chroma_stft.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                S=None,
                norm=np.inf,
                n_fft=2048,
                hop_length=512,
                win_length=None,
                window='hann',
                center=True,
                pad_mode='constant',
                tuning=None,
                n_chroma=12
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_stft')
    def test_chroma_stft_custom_parameters(self, mock_chroma_stft):
        """Test chroma_stft with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_chroma = np.random.rand(24, 15)
        mock_chroma_stft.return_value = mock_chroma

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_stft(
                y=mock_y,
                sr=mock_sr,
                norm=2.0,
                n_fft=4096,
                hop_length=1024,
                window='hamming',
                center=False,
                n_chroma=24
            )

            # Check that librosa was called with custom parameters
            mock_chroma_stft.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                S=None,
                norm=2.0,
                n_fft=4096,
                hop_length=1024,
                win_length=None,
                window='hamming',
                center=False,
                pad_mode='constant',
                tuning=None,
                n_chroma=24
            )

            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_stft')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_chroma_stft_exception_handling(self, mock_logger, mock_chroma_stft):
        """Test chroma_stft exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma_stft.side_effect = Exception("Test error")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.chroma_stft(mock_y, mock_sr)

            assert "Test error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing STFT chroma features" in mock_logger.error.call_args[0][0]


class TestChromaCQT:
    """Test cases for chroma_cqt method."""

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cqt')
    def test_chroma_cqt_default_parameters(self, mock_chroma_cqt):
        """Test chroma_cqt with default parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma = np.random.rand(12, 10)
        mock_chroma_cqt.return_value = mock_chroma

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_cqt(mock_y, mock_sr)

            mock_chroma_cqt.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                C=None,
                hop_length=512,
                fmin=None,
                norm=np.inf,
                threshold=0.0,
                tuning=None,
                n_chroma=12,
                n_octaves=7,
                window=None,
                bins_per_octave=36,
                cqt_mode='full'
            )

            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cqt')
    def test_chroma_cqt_custom_parameters(self, mock_chroma_cqt):
        """Test chroma_cqt with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_chroma = np.random.rand(24, 15)
        mock_chroma_cqt.return_value = mock_chroma

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_cqt(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                fmin=65.4,
                norm=2.0,
                threshold=0.01,
                n_chroma=24,
                n_octaves=5,
                bins_per_octave=48,
                cqt_mode='hybrid'
            )

            mock_chroma_cqt.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                C=None,
                hop_length=256,
                fmin=65.4,
                norm=2.0,
                threshold=0.01,
                tuning=None,
                n_chroma=24,
                n_octaves=5,
                window=None,
                bins_per_octave=48,
                cqt_mode='hybrid'
            )

            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cqt')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_chroma_cqt_exception_handling(self, mock_logger, mock_chroma_cqt):
        """Test chroma_cqt exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma_cqt.side_effect = Exception("CQT error")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.chroma_cqt(mock_y, mock_sr)

            assert "CQT error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing CQT chroma features" in mock_logger.error.call_args[0][0]


class TestChromaCENS:
    """Test cases for chroma_cens method."""

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cens')
    def test_chroma_cens_default_parameters(self, mock_chroma_cens):
        """Test chroma_cens with default parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_cens = np.random.rand(12, 10)
        mock_chroma_cens.return_value = mock_cens

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_cens(mock_y, mock_sr)

            mock_chroma_cens.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                C=None,
                hop_length=512,
                fmin=None,
                tuning=None,
                n_chroma=12,
                n_octaves=7,
                bins_per_octave=36,
                cqt_mode='full',
                window=None,
                norm=2,
                win_len_smooth=41,
                smoothing_window='hann'
            )

            np.testing.assert_array_equal(result, mock_cens)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cens')
    def test_chroma_cens_custom_parameters(self, mock_chroma_cens):
        """Test chroma_cens with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_cens = np.random.rand(24, 15)
        mock_chroma_cens.return_value = mock_cens

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_cens(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                fmin=32.7,
                n_chroma=24,
                n_octaves=5,
                bins_per_octave=48,
                cqt_mode='hybrid',
                norm=1,
                win_len_smooth=21,
                smoothing_window='hamming'
            )

            mock_chroma_cens.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                C=None,
                hop_length=256,
                fmin=32.7,
                tuning=None,
                n_chroma=24,
                n_octaves=5,
                bins_per_octave=48,
                cqt_mode='hybrid',
                window=None,
                norm=1,
                win_len_smooth=21,
                smoothing_window='hamming'
            )

            np.testing.assert_array_equal(result, mock_cens)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_cens')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_chroma_cens_exception_handling(self, mock_logger, mock_chroma_cens):
        """Test chroma_cens exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma_cens.side_effect = Exception("CENS error")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.chroma_cens(mock_y, mock_sr)

            assert "CENS error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing CENS chroma features" in mock_logger.error.call_args[0][0]


class TestChromaVQT:
    """Test cases for chroma_vqt method."""

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_vqt')
    def test_chroma_vqt_default_parameters(self, mock_chroma_vqt):
        """Test chroma_vqt with default parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma = np.random.rand(12, 10)
        mock_chroma_vqt.return_value = mock_chroma

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_vqt(mock_y, mock_sr)

            mock_chroma_vqt.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                V=None,
                hop_length=512,
                fmin=None,
                intervals='equal',
                norm=np.inf,
                threshold=0.0,
                n_octaves=7,
                bins_per_octave=12,
                gamma=0
            )

            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_vqt')
    def test_chroma_vqt_custom_parameters(self, mock_chroma_vqt):
        """Test chroma_vqt with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_chroma = np.random.rand(24, 15)
        mock_chroma_vqt.return_value = mock_chroma

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.chroma_vqt(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                fmin=65.4,
                intervals='pythagorean',
                norm=2.0,
                threshold=0.01,
                n_octaves=5,
                bins_per_octave=24,
                gamma=0.1
            )

            mock_chroma_vqt.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                V=None,
                hop_length=256,
                fmin=65.4,
                intervals='pythagorean',
                norm=2.0,
                threshold=0.01,
                n_octaves=5,
                bins_per_octave=24,
                gamma=0.1
            )

            np.testing.assert_array_equal(result, mock_chroma)

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_vqt')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_chroma_vqt_exception_handling(self, mock_logger, mock_chroma_vqt):
        """Test chroma_vqt exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma_vqt.side_effect = Exception("VQT error")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.chroma_vqt(mock_y, mock_sr)

            assert "VQT error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing VQT chroma features" in mock_logger.error.call_args[0][0]


class TestExtractAllChromaFeatures:
    """Test cases for extract_all_chroma_features method."""

    def setup_method(self):
        """Setup common mock data for all tests in this class."""
        self.mock_y = np.random.rand(1000)
        self.mock_sr = 44100
        self.mock_chroma_stft = np.random.rand(12, 10)
        self.mock_chroma_cqt = np.random.rand(12, 10)
        self.mock_chroma_cens = np.random.rand(12, 10)
        self.mock_chroma_vqt = np.random.rand(12, 10)

    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_vqt')
    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_cens')
    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_cqt')
    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft')
    def test_extract_all_chroma_features_default_methods(self, mock_stft, mock_cqt, mock_cens, mock_vqt):
        """Test extract_all_chroma_features with default methods (all)."""
        # Setup mocks
        mock_stft.return_value = self.mock_chroma_stft
        mock_cqt.return_value = self.mock_chroma_cqt
        mock_cens.return_value = self.mock_chroma_cens
        mock_vqt.return_value = self.mock_chroma_vqt

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(self.mock_y, self.mock_sr)

            # Check that all methods were called
            mock_stft.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_cqt.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_cens.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_vqt.assert_called_once_with(self.mock_y, self.mock_sr)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 4
            np.testing.assert_array_equal(result['chroma_stft'], self.mock_chroma_stft)
            np.testing.assert_array_equal(result['chroma_cqt'], self.mock_chroma_cqt)
            np.testing.assert_array_equal(result['chroma_cens'], self.mock_chroma_cens)
            np.testing.assert_array_equal(result['chroma_vqt'], self.mock_chroma_vqt)

    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_cqt')
    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft')
    def test_extract_all_chroma_features_specific_methods(self, mock_stft, mock_cqt):
        """Test extract_all_chroma_features with specific methods."""
        mock_stft.return_value = self.mock_chroma_stft
        mock_cqt.return_value = self.mock_chroma_cqt

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(
                self.mock_y, self.mock_sr, methods=['stft', 'cqt']
            )

            # Check that only specified methods were called
            mock_stft.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_cqt.assert_called_once_with(self.mock_y, self.mock_sr)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 2
            np.testing.assert_array_equal(result['chroma_stft'], self.mock_chroma_stft)
            np.testing.assert_array_equal(result['chroma_cqt'], self.mock_chroma_cqt)

    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_extract_all_chroma_features_with_audio_path(self, mock_logger, mock_stft):
        """Test extract_all_chroma_features with audio_path parameter."""
        mock_stft.return_value = self.mock_chroma_stft

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(
                audio_path="test_audio.wav", methods=['stft']
            )

            # Check that load_audio was called instead of get_audio_data
            mock_loader.load_audio.assert_called_once_with("test_audio.wav")
            mock_stft.assert_called_once_with(self.mock_y, self.mock_sr)

            assert len(result) == 1
            np.testing.assert_array_equal(result['chroma_stft'], self.mock_chroma_stft)

    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft')
    @patch('audio_analyzer.spectral.chroma.logger')
    def test_extract_all_chroma_features_with_exception(self, mock_logger, mock_stft):
        """Test extract_all_chroma_features handles exceptions gracefully."""
        mock_stft.side_effect = Exception("STFT failed")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(
                self.mock_y, self.mock_sr, methods=['stft']
            )

            # Check that exception was logged and None was returned
            mock_logger.warning.assert_called_once()
            assert "STFT chroma could not be computed" in mock_logger.warning.call_args[0][0]

            assert result['chroma_stft'] is None

    @patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft')
    def test_extract_all_chroma_features_with_kwargs(self, mock_stft):
        """Test extract_all_chroma_features passes kwargs to individual methods."""
        mock_stft.return_value = self.mock_chroma_stft

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(
                self.mock_y, self.mock_sr, methods=['stft'],
                n_fft=4096, hop_length=1024
            )

            # Check that kwargs were passed
            mock_stft.assert_called_once_with(
                self.mock_y, self.mock_sr, n_fft=4096, hop_length=1024
            )


class TestIntegration:
    """Integration tests with real audio files."""

    def test_chroma_extraction_with_real_audio_file(self, sample_audio_files):
        """Test chroma extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = ChromaExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test individual methods
        chroma_stft = extractor.chroma_stft(y, sr)
        assert isinstance(chroma_stft, np.ndarray)
        assert chroma_stft.shape[0] == 12  # 12 chroma bins
        assert chroma_stft.shape[1] > 0  # Some time frames

        chroma_cqt = extractor.chroma_cqt(y, sr)
        assert isinstance(chroma_cqt, np.ndarray)
        assert chroma_cqt.shape[0] == 12
        assert chroma_cqt.shape[1] > 0

        # Test extract_all_chroma_features
        all_features = extractor.extract_all_chroma_features(y, sr)
        assert isinstance(all_features, dict)
        assert len(all_features) == 4

        for method_name, features in all_features.items():
            assert features is not None
            assert isinstance(features, np.ndarray)
            assert features.shape[1] > 0  # Has time frames

    def test_chroma_extraction_different_parameters(self, sample_audio_files):
        """Test chroma extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = ChromaExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different n_chroma values
        chroma_24 = extractor.chroma_stft(y, sr, n_chroma=24)
        assert chroma_24.shape[0] == 24

        # Test with different hop lengths
        chroma_256 = extractor.chroma_stft(y, sr, hop_length=256)
        chroma_1024 = extractor.chroma_stft(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert chroma_256.shape[1] > chroma_1024.shape[1]


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.spectral.chroma.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_chroma = np.random.rand(12, 10)

        with patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_stft') as mock_chroma_stft:
            mock_chroma_stft.return_value = mock_chroma

            with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = ChromaExtractor()
                extractor.chroma_stft(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "STFT chroma features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_chroma.shape}" in mock_logger.info.call_args[0][0]

    @patch('audio_analyzer.spectral.chroma.logger')
    def test_extract_all_features_final_logging(self, mock_logger):
        """Test final logging in extract_all_chroma_features."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100

        with patch('audio_analyzer.spectral.chroma.ChromaExtractor.chroma_stft') as mock_stft:
            mock_stft.return_value = np.random.rand(12, 10)

            with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = ChromaExtractor()
                extractor.extract_all_chroma_features(mock_y, mock_sr, methods=['stft'])

                # Check that final completion logging occurred
                info_calls = mock_logger.info.call_args_list
                assert any("Chroma feature extraction completed" in str(call) for call in info_calls)
                assert any("['stft']" in str(call) for call in info_calls)


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    def test_empty_methods_list(self):
        """Test extract_all_chroma_features with empty methods list."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(mock_y, mock_sr, methods=[])

            assert isinstance(result, dict)
            assert len(result) == 0

    def test_invalid_method_names(self):
        """Test extract_all_chroma_features with invalid method names."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()
            result = extractor.extract_all_chroma_features(
                mock_y, mock_sr, methods=['invalid_method', 'stft']
            )

            # Only valid methods should be in result
            assert 'chroma_stft' in result
            assert 'invalid_method' not in result

    @patch('audio_analyzer.spectral.chroma.librosa.feature.chroma_stft')
    def test_zero_length_audio(self, mock_chroma_stft):
        """Test behavior with zero-length audio."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_chroma_stft.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.spectral.chroma.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = ChromaExtractor()

            with pytest.raises(Exception):
                extractor.chroma_stft(mock_y, mock_sr)


if __name__ == "__main__":
    pytest.main([__file__])