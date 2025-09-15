"""
Unit tests for audio_analyzer/spectral/spectral.py

This module contains comprehensive tests for the SpectralExtractor class,
including all spectral feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.spectral import SpectralExtractor


class TestSpectralExtractorInitialization:
    """Test cases for SpectralExtractor initialization."""

    def test_spectral_extractor_initialization(self):
        """Test SpectralExtractor initialization."""
        extractor = SpectralExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, "load_audio")
        assert hasattr(extractor._audio_loader, "get_audio_data")


class TestSpectralExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch("audio_analyzer.spectral.spectral.AudioLoader")
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = SpectralExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr

    def test_get_audio_data_with_valid_data(self):
        """Test _get_audio_data with valid y and sr."""
        extractor = SpectralExtractor()
        y = np.random.rand(1000)
        sr = 44100

        result_y, result_sr = extractor._get_audio_data(y, sr)
        assert np.array_equal(result_y, y)
        assert result_sr == sr

    def test_get_audio_data_with_none_values(self):
        """Test _get_audio_data with None values raises ValueError."""
        extractor = SpectralExtractor()

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(None, None)

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(np.random.rand(1000), None)

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(None, 44100)


class TestSpectralExtractorCentroid:
    """Test cases for spectral centroid extraction."""

    @patch("librosa.feature.spectral_centroid")
    def test_extract_centroid_with_audio(self, mock_librosa_centroid):
        """Test extract_centroid with audio time series."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)  # 1 second at 22050 Hz
        sr = 22050
        mock_centroid = np.random.rand(1, 43)  # Typical shape for 1s audio
        mock_librosa_centroid.return_value = mock_centroid

        # Test
        result = extractor.extract_centroid(y=y, sr=sr)

        # Verify
        mock_librosa_centroid.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
        )
        assert np.array_equal(result, mock_centroid)

    @patch("librosa.feature.spectral_centroid")
    def test_extract_centroid_with_spectrogram(self, mock_librosa_centroid):
        """Test extract_centroid with pre-computed spectrogram."""
        # Setup
        extractor = SpectralExtractor()
        S = np.random.rand(1025, 43)
        mock_centroid = np.random.rand(1, 43)
        mock_librosa_centroid.return_value = mock_centroid

        # Test
        result = extractor.extract_centroid(S=S)

        # Verify
        mock_librosa_centroid.assert_called_once_with(
            y=None,
            sr=22050,
            S=S,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
        )
        assert np.array_equal(result, mock_centroid)

    @patch("librosa.feature.spectral_centroid")
    def test_extract_centroid_custom_parameters(self, mock_librosa_centroid):
        """Test extract_centroid with custom parameters."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_centroid = np.random.rand(1, 43)
        mock_librosa_centroid.return_value = mock_centroid

        # Test
        result = extractor.extract_centroid(
            y=y, sr=sr, n_fft=1024, hop_length=256, window="hamming"
        )

        # Verify
        mock_librosa_centroid.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=1024,
            hop_length=256,
            win_length=None,
            window="hamming",
            center=True,
            pad_mode="constant",
            freq=None,
        )
        assert np.array_equal(result, mock_centroid)


class TestSpectralExtractorBandwidth:
    """Test cases for spectral bandwidth extraction."""

    @patch("librosa.feature.spectral_bandwidth")
    def test_extract_bandwidth_with_audio(self, mock_librosa_bandwidth):
        """Test extract_bandwidth with audio time series."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_bandwidth = np.random.rand(1, 43)
        mock_librosa_bandwidth.return_value = mock_bandwidth

        # Test
        result = extractor.extract_bandwidth(y=y, sr=sr)

        # Verify
        mock_librosa_bandwidth.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            centroid=None,
            norm=True,
            p=2,
        )
        assert np.array_equal(result, mock_bandwidth)

    @patch("librosa.feature.spectral_bandwidth")
    def test_extract_bandwidth_custom_parameters(self, mock_librosa_bandwidth):
        """Test extract_bandwidth with custom parameters."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_bandwidth = np.random.rand(1, 43)
        mock_librosa_bandwidth.return_value = mock_bandwidth

        # Test
        result = extractor.extract_bandwidth(y=y, sr=sr, p=3, norm=False)

        # Verify
        mock_librosa_bandwidth.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            centroid=None,
            norm=False,
            p=3,
        )
        assert np.array_equal(result, mock_bandwidth)


class TestSpectralExtractorContrast:
    """Test cases for spectral contrast extraction."""

    @patch("librosa.feature.spectral_contrast")
    def test_extract_contrast_with_audio(self, mock_librosa_contrast):
        """Test extract_contrast with audio time series."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_contrast = np.random.rand(7, 43)  # 6 bands + 1
        mock_librosa_contrast.return_value = mock_contrast

        # Test
        result = extractor.extract_contrast(y=y, sr=sr)

        # Verify
        mock_librosa_contrast.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            fmin=200.0,
            n_bands=6,
            quantile=0.02,
            linear=False,
        )
        assert np.array_equal(result, mock_contrast)

    @patch("librosa.feature.spectral_contrast")
    def test_extract_contrast_custom_parameters(self, mock_librosa_contrast):
        """Test extract_contrast with custom parameters."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_contrast = np.random.rand(5, 43)  # 4 bands + 1
        mock_librosa_contrast.return_value = mock_contrast

        # Test
        result = extractor.extract_contrast(y=y, sr=sr, n_bands=4, linear=True)

        # Verify
        mock_librosa_contrast.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            fmin=200.0,
            n_bands=4,
            quantile=0.02,
            linear=True,
        )
        assert np.array_equal(result, mock_contrast)


class TestSpectralExtractorFlatness:
    """Test cases for spectral flatness extraction."""

    @patch("librosa.feature.spectral_flatness")
    def test_extract_flatness_with_audio(self, mock_librosa_flatness):
        """Test extract_flatness with audio time series."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_flatness = np.random.rand(1, 43)
        mock_librosa_flatness.return_value = mock_flatness

        # Test
        result = extractor.extract_flatness(y=y, sr=sr)

        # Verify
        mock_librosa_flatness.assert_called_once_with(
            y=y,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            amin=1e-10,
            power=2.0,
        )
        assert np.array_equal(result, mock_flatness)

    @patch("librosa.feature.spectral_flatness")
    def test_extract_flatness_with_spectrogram(self, mock_librosa_flatness):
        """Test extract_flatness with pre-computed spectrogram."""
        # Setup
        extractor = SpectralExtractor()
        S = np.random.rand(1025, 43)
        mock_flatness = np.random.rand(1, 43)
        mock_librosa_flatness.return_value = mock_flatness

        # Test
        result = extractor.extract_flatness(S=S)

        # Verify
        mock_librosa_flatness.assert_called_once_with(
            y=None,
            S=S,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            amin=1e-10,
            power=2.0,
        )
        assert np.array_equal(result, mock_flatness)

    @patch("librosa.feature.spectral_flatness")
    def test_extract_flatness_custom_parameters(self, mock_librosa_flatness):
        """Test extract_flatness with custom parameters."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_flatness = np.random.rand(1, 43)
        mock_librosa_flatness.return_value = mock_flatness

        # Test
        result = extractor.extract_flatness(y=y, sr=sr, power=1.0, amin=1e-5)

        # Verify
        mock_librosa_flatness.assert_called_once_with(
            y=y,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            amin=1e-5,
            power=1.0,
        )
        assert np.array_equal(result, mock_flatness)


class TestSpectralExtractorRolloff:
    """Test cases for spectral rolloff extraction."""

    @patch("librosa.feature.spectral_rolloff")
    def test_extract_rolloff_with_audio(self, mock_librosa_rolloff):
        """Test extract_rolloff with audio time series."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_rolloff = np.random.rand(1, 43)
        mock_librosa_rolloff.return_value = mock_rolloff

        # Test
        result = extractor.extract_rolloff(y=y, sr=sr)

        # Verify
        mock_librosa_rolloff.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            roll_percent=0.85,
        )
        assert np.array_equal(result, mock_rolloff)

    @patch("librosa.feature.spectral_rolloff")
    def test_extract_rolloff_custom_parameters(self, mock_librosa_rolloff):
        """Test extract_rolloff with custom parameters."""
        # Setup
        extractor = SpectralExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_rolloff = np.random.rand(1, 43)
        mock_librosa_rolloff.return_value = mock_rolloff

        # Test
        result = extractor.extract_rolloff(y=y, sr=sr, roll_percent=0.95)

        # Verify
        mock_librosa_rolloff.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            freq=None,
            roll_percent=0.95,
        )
        assert np.array_equal(result, mock_rolloff)


class TestSpectralExtractorIntegration:
    """Integration tests for SpectralExtractor."""

    @patch("audio_analyzer.spectral.spectral.AudioLoader")
    @patch("librosa.feature.spectral_centroid")
    def test_full_workflow_centroid(
        self, mock_librosa_centroid, mock_audio_loader_class
    ):
        """Test full workflow for centroid extraction."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_centroid = np.random.rand(1, 43)
        mock_librosa_centroid.return_value = mock_centroid

        # Test
        extractor = SpectralExtractor()
        y, sr = extractor.load_audio("test.wav")
        result = extractor.extract_centroid(y=y, sr=sr)

        # Verify
        assert np.array_equal(result, mock_centroid)
        mock_loader.load_audio.assert_called_once_with("test.wav", True)
        mock_librosa_centroid.assert_called_once()

    def test_error_handling_missing_audio_data(self):
        """Test error handling when audio data is missing."""
        extractor = SpectralExtractor()

        with pytest.raises(ValueError):
            extractor.extract_centroid()

        with pytest.raises(ValueError):
            extractor.extract_bandwidth()

        with pytest.raises(ValueError):
            extractor.extract_contrast()

        with pytest.raises(ValueError):
            extractor.extract_flatness()

        with pytest.raises(ValueError):
            extractor.extract_rolloff()
