"""
Unit tests for audio_analyzer/spectral/tonnetz.py

This module contains comprehensive tests for the TonnetzExtractor class,
including all tonnetz feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Any

# Import the module to test
from audio_analyzer.spectral.tonnetz import TonnetzExtractor


class TestTonnetzExtractorInitialization:
    """Test cases for TonnetzExtractor initialization."""

    def test_tonnetz_extractor_initialization(self):
        """Test TonnetzExtractor initialization."""
        extractor = TonnetzExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, "load_audio")
        assert hasattr(extractor._audio_loader, "get_audio_data")


class TestTonnetzExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr


class TestTonnetzExtraction:
    """Test cases for tonnetz features extraction."""

    @patch("librosa.feature.tonnetz")
    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_tonnetz_with_audio(self, mock_audio_loader_class, mock_librosa_tonnetz):
        """Test extract_tonnetz with audio time series."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_tonnetz = np.random.rand(6, 43)  # 6 tonnetz dimensions, 43 time frames
        mock_librosa_tonnetz.return_value = mock_tonnetz

        # Test
        extractor = TonnetzExtractor()
        result = extractor.extract_tonnetz(y=mock_y, sr=mock_sr)

        # Verify
        mock_librosa_tonnetz.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            chroma=None
        )
        assert np.array_equal(result, mock_tonnetz)

    @patch("librosa.feature.tonnetz")
    def test_extract_tonnetz_with_chroma(self, mock_librosa_tonnetz):
        """Test extract_tonnetz with pre-computed chroma."""
        # Setup
        extractor = TonnetzExtractor()
        chroma = np.random.rand(12, 43)  # 12 chroma bins, 43 time frames
        mock_tonnetz = np.random.rand(6, 43)
        mock_librosa_tonnetz.return_value = mock_tonnetz

        # Test
        result = extractor.extract_tonnetz(chroma=chroma)

        # Verify
        mock_librosa_tonnetz.assert_called_once_with(
            y=None,
            sr=22050,
            chroma=chroma
        )
        assert np.array_equal(result, mock_tonnetz)

    @patch("librosa.feature.tonnetz")
    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_tonnetz_with_kwargs(self, mock_audio_loader_class, mock_librosa_tonnetz):
        """Test extract_tonnetz with additional keyword arguments."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_tonnetz = np.random.rand(6, 43)
        mock_librosa_tonnetz.return_value = mock_tonnetz

        # Test with custom parameters
        extractor = TonnetzExtractor()
        result = extractor.extract_tonnetz(
            y=mock_y, sr=mock_sr,
            hop_length=256, n_chroma=24
        )

        # Verify
        mock_librosa_tonnetz.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            chroma=None,
            hop_length=256,
            n_chroma=24
        )
        assert np.array_equal(result, mock_tonnetz)


class TestTonnetzStatistics:
    """Test cases for tonnetz statistics."""

    def test_extract_tonnetz_statistics(self):
        """Test extract_tonnetz_statistics with valid tonnetz data."""
        extractor = TonnetzExtractor()

        # Create mock tonnetz data (6 dimensions, time frames)
        tonnetz = np.array([
            [0.1, 0.2, 0.3, 0.2, 0.1],  # Fifth x-axis
            [0.05, 0.1, 0.15, 0.1, 0.05],  # Fifth y-axis
            [-0.1, -0.2, -0.1, 0.0, 0.1],  # Minor x-axis
            [-0.05, -0.1, -0.05, 0.0, 0.05],  # Minor y-axis
            [0.2, 0.4, 0.6, 0.4, 0.2],  # Major x-axis
            [0.1, 0.2, 0.3, 0.2, 0.1],  # Major y-axis
        ])

        # Test
        stats = extractor.extract_tonnetz_statistics(tonnetz)

        # Verify
        assert isinstance(stats, dict)
        assert 'mean' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert 'median' in stats
        assert 'range' in stats

        # Check shapes - should be (6,) for 6 tonnetz dimensions
        expected_shape = (6,)
        assert stats['mean'].shape == expected_shape
        assert stats['std'].shape == expected_shape
        assert stats['min'].shape == expected_shape
        assert stats['max'].shape == expected_shape
        assert stats['median'].shape == expected_shape
        assert stats['range'].shape == expected_shape

    def test_extract_tonnetz_statistics_different_axis(self):
        """Test extract_tonnetz_statistics with different axis parameter."""
        extractor = TonnetzExtractor()

        # Create mock tonnetz data
        tonnetz = np.random.rand(6, 100)  # 6 dimensions, 100 time frames

        # Test with different axis
        stats = extractor.extract_tonnetz_statistics(tonnetz, axis=0)

        # Verify shape changes with axis - now aggregating across dimensions
        expected_shape = (100,)
        assert stats['mean'].shape == expected_shape


class TestHarmonicTonnetz:
    """Test cases for harmonic tonnetz extraction."""

    @patch("librosa.effects.harmonic")
    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_harmonic_tonnetz_with_filter(self, mock_audio_loader_class, mock_harmonic):
        """Test extract_harmonic_tonnetz with harmonic filtering."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_y_harmonic = np.random.rand(22050)
        mock_harmonic.return_value = mock_y_harmonic

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract_tonnetz:
            mock_tonnetz = np.random.rand(6, 43)
            mock_extract_tonnetz.return_value = mock_tonnetz

            # Test
            result = extractor.extract_harmonic_tonnetz(y=mock_y, sr=mock_sr)

            # Verify
            mock_harmonic.assert_called_once_with(mock_y)
            mock_extract_tonnetz.assert_called_once_with(y=mock_y_harmonic, sr=mock_sr)
            assert np.array_equal(result, mock_tonnetz)

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_harmonic_tonnetz_without_filter(self, mock_audio_loader_class):
        """Test extract_harmonic_tonnetz without harmonic filtering."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract_tonnetz, \
             patch("librosa.effects.harmonic") as mock_harmonic:
            mock_tonnetz = np.random.rand(6, 43)
            mock_extract_tonnetz.return_value = mock_tonnetz

            # Test without harmonic filter
            result = extractor.extract_harmonic_tonnetz(
                y=mock_y, sr=mock_sr, apply_harmonic_filter=False
            )

            # Verify harmonic filter was not called
            mock_harmonic.assert_not_called()
            mock_extract_tonnetz.assert_called_once_with(y=mock_y, sr=mock_sr)
            assert np.array_equal(result, mock_tonnetz)


class TestTonnetzChromaComparison:
    """Test cases for tonnetz-chroma comparison."""

    @patch("librosa.feature.chroma_cqt")
    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_tonnetz_to_chroma_comparison(self, mock_audio_loader_class, mock_chroma_cqt):
        """Test tonnetz_to_chroma_comparison method."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_chroma = np.random.rand(12, 43)
        mock_chroma_cqt.return_value = mock_chroma

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract_tonnetz:
            mock_tonnetz = np.random.rand(6, 43)
            mock_extract_tonnetz.return_value = mock_tonnetz

            # Test
            result = extractor.tonnetz_to_chroma_comparison(y=mock_y, sr=mock_sr)

            # Verify
            mock_chroma_cqt.assert_called_once_with(y=mock_y, sr=mock_sr)
            mock_extract_tonnetz.assert_called_once_with(chroma=mock_chroma)

            assert 'tonnetz' in result
            assert 'chroma' in result
            assert np.array_equal(result['tonnetz'], mock_tonnetz)
            assert np.array_equal(result['chroma'], mock_chroma)


class TestTonnetzComprehensive:
    """Test cases for comprehensive tonnetz feature extraction."""

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_comprehensive_features_with_audio_path(self, mock_audio_loader_class):
        """Test comprehensive features extraction with audio file path."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract, \
             patch.object(extractor, 'extract_harmonic_tonnetz') as mock_harmonic, \
             patch.object(extractor, 'extract_tonnetz_statistics') as mock_stats:

            # Setup mock returns
            mock_tonnetz = np.random.rand(6, 43)
            mock_harmonic_tonnetz = np.random.rand(6, 43)
            mock_statistics = {'mean': np.array([1.0]), 'std': np.array([0.5])}

            mock_extract.return_value = mock_tonnetz
            mock_harmonic.return_value = mock_harmonic_tonnetz
            mock_stats.return_value = mock_statistics

            # Test
            result = extractor.extract_comprehensive_features(
                audio_path="test.wav",
                include_statistics=True,
                include_harmonic=True
            )

            # Verify
            assert 'tonnetz' in result
            assert 'tonnetz_statistics' in result
            assert 'harmonic_tonnetz' in result
            assert 'harmonic_tonnetz_statistics' in result

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_comprehensive_features_with_audio_data(self, mock_audio_loader_class):
        """Test comprehensive features extraction with audio data."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract, \
             patch.object(extractor, 'extract_harmonic_tonnetz') as mock_harmonic:

            # Setup mock returns
            mock_tonnetz = np.random.rand(6, 43)
            mock_harmonic_tonnetz = np.random.rand(6, 43)

            mock_extract.return_value = mock_tonnetz
            mock_harmonic.return_value = mock_harmonic_tonnetz

            # Test
            result = extractor.extract_comprehensive_features(
                y=mock_y, sr=mock_sr,
                include_statistics=False,
                include_harmonic=True
            )

            # Verify calls
            mock_extract.assert_called_once_with(y=mock_y, sr=mock_sr)
            mock_harmonic.assert_called_once_with(y=mock_y, sr=mock_sr)

            # Verify no statistics keys
            stat_keys = [key for key in result.keys() if 'statistics' in key]
            assert len(stat_keys) == 0

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_comprehensive_features_without_harmonic(self, mock_audio_loader_class):
        """Test comprehensive features extraction without harmonic variants."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract, \
             patch.object(extractor, 'extract_harmonic_tonnetz') as mock_harmonic:

            mock_tonnetz = np.random.rand(6, 43)
            mock_extract.return_value = mock_tonnetz

            # Test
            result = extractor.extract_comprehensive_features(
                y=mock_y, sr=mock_sr,
                include_harmonic=False
            )

            # Verify harmonic method was not called
            mock_harmonic.assert_not_called()

            # Verify no harmonic keys
            harmonic_keys = [key for key in result.keys() if 'harmonic' in key]
            assert len(harmonic_keys) == 0

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_comprehensive_features_with_failures(self, mock_audio_loader_class):
        """Test comprehensive features extraction with some methods failing."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TonnetzExtractor()

        with patch.object(extractor, 'extract_tonnetz') as mock_extract, \
             patch.object(extractor, 'extract_harmonic_tonnetz') as mock_harmonic:

            # Setup mock to fail for standard tonnetz but succeed for harmonic
            mock_extract.side_effect = Exception("Standard tonnetz failed")
            mock_harmonic.return_value = np.random.rand(6, 43)

            # Test
            result = extractor.extract_comprehensive_features(
                y=mock_y, sr=mock_sr,
                include_statistics=True,
                include_harmonic=True
            )

            # Verify failed methods return None
            assert result['tonnetz'] is None
            assert result['tonnetz_statistics'] is None
            # But harmonic should succeed
            assert result['harmonic_tonnetz'] is not None


class TestTonnetzErrorHandling:
    """Test cases for error handling."""

    @patch("librosa.feature.tonnetz")
    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    def test_extract_tonnetz_librosa_error(self, mock_audio_loader_class, mock_librosa_tonnetz):
        """Test error handling when librosa function fails."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        # Setup mock to raise exception
        mock_librosa_tonnetz.side_effect = Exception("Librosa error")

        # Test
        extractor = TonnetzExtractor()
        with pytest.raises(Exception, match="Librosa error"):
            extractor.extract_tonnetz(y=mock_y, sr=mock_sr)

    def test_extract_tonnetz_statistics_invalid_input(self):
        """Test error handling for invalid statistics input."""
        extractor = TonnetzExtractor()

        # Test with invalid input (empty array)
        with pytest.raises(Exception):
            extractor.extract_tonnetz_statistics(np.array([]))


class TestTonnetzIntegration:
    """Integration tests for TonnetzExtractor."""

    @patch("audio_analyzer.spectral.tonnetz.AudioLoader")
    @patch("librosa.feature.tonnetz")
    def test_full_workflow_tonnetz(
        self, mock_librosa_tonnetz, mock_audio_loader_class
    ):
        """Test full workflow for tonnetz extraction."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_tonnetz = np.random.rand(6, 43)
        mock_librosa_tonnetz.return_value = mock_tonnetz

        # Test
        extractor = TonnetzExtractor()
        y, sr = extractor.load_audio("test.wav")
        result = extractor.extract_tonnetz(y=y, sr=sr)

        # Verify
        assert np.array_equal(result, mock_tonnetz)
        mock_loader.load_audio.assert_called_once_with("test.wav", True)
        mock_librosa_tonnetz.assert_called_once()

    def test_tonnetz_dimensions_shape(self):
        """Test that tonnetz features have correct 6-dimensional shape."""
        extractor = TonnetzExtractor()

        with patch("librosa.feature.tonnetz") as mock_librosa_tonnetz, \
             patch("audio_analyzer.spectral.tonnetz.AudioLoader") as mock_audio_loader_class:

            # Setup mocks
            mock_loader = MagicMock()
            mock_y = np.random.rand(22050)
            mock_sr = 22050
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_audio_loader_class.return_value = mock_loader

            # Mock tonnetz with correct 6 dimensions
            mock_tonnetz = np.random.rand(6, 100)  # 6 tonnetz dimensions, 100 time frames
            mock_librosa_tonnetz.return_value = mock_tonnetz

            result = extractor.extract_tonnetz(y=mock_y, sr=mock_sr)

            # Verify shape
            assert result.shape[0] == 6  # Should have 6 tonnetz dimensions
            assert result.shape == (6, 100)