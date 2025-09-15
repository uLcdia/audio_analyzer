"""
Unit tests for audio_analyzer/spectral/poly_features.py

This module contains comprehensive tests for the PolyFeaturesExtractor class,
including all polynomial feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.poly_features import PolyFeaturesExtractor


class TestPolyFeaturesExtractorInitialization:
    """Test cases for PolyFeaturesExtractor initialization."""

    def test_poly_features_extractor_initialization(self):
        """Test PolyFeaturesExtractor initialization."""
        extractor = PolyFeaturesExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, "load_audio")
        assert hasattr(extractor._audio_loader, "get_audio_data")


class TestPolyFeaturesExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch("audio_analyzer.spectral.poly_features.AudioLoader")
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = PolyFeaturesExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr

    def test_get_audio_data_with_valid_data(self):
        """Test _get_audio_data with valid y and sr."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(1000)
        sr = 44100

        result_y, result_sr = extractor._get_audio_data(y, sr)
        assert np.array_equal(result_y, y)
        assert result_sr == sr

    def test_get_audio_data_with_none_values(self):
        """Test _get_audio_data with None values raises ValueError."""
        extractor = PolyFeaturesExtractor()

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(None, None)

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(np.random.rand(1000), None)

        with pytest.raises(ValueError, match="Either provide both 'y' and 'sr'"):
            extractor._get_audio_data(None, 44100)


class TestPolyFeaturesExtraction:
    """Test cases for polynomial features extraction."""

    @patch("librosa.feature.poly_features")
    def test_extract_poly_features_with_audio(self, mock_librosa_poly):
        """Test extract_poly_features with audio time series."""
        # Setup
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)  # 1 second at 22050 Hz
        sr = 22050
        mock_coeffs = np.random.rand(2, 43)  # order=1 -> 2 coefficients
        mock_librosa_poly.return_value = mock_coeffs

        # Test
        result = extractor.extract_poly_features(y=y, sr=sr, order=1)

        # Verify
        mock_librosa_poly.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            order=1,
            freq=None,
        )
        assert np.array_equal(result, mock_coeffs)

    @patch("librosa.feature.poly_features")
    def test_extract_poly_features_with_spectrogram(self, mock_librosa_poly):
        """Test extract_poly_features with pre-computed spectrogram."""
        # Setup
        extractor = PolyFeaturesExtractor()
        S = np.random.rand(1025, 43)
        mock_coeffs = np.random.rand(3, 43)  # order=2 -> 3 coefficients
        mock_librosa_poly.return_value = mock_coeffs

        # Test
        result = extractor.extract_poly_features(S=S, order=2)

        # Verify
        mock_librosa_poly.assert_called_once_with(
            y=None,
            sr=22050,  # default sr when S is provided
            S=S,
            n_fft=2048,
            hop_length=512,
            win_length=None,
            window="hann",
            center=True,
            pad_mode="constant",
            order=2,
            freq=None,
        )
        assert np.array_equal(result, mock_coeffs)

    @patch("librosa.feature.poly_features")
    def test_extract_poly_features_custom_parameters(self, mock_librosa_poly):
        """Test extract_poly_features with custom parameters."""
        # Setup
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050
        mock_coeffs = np.random.rand(4, 43)  # order=3 -> 4 coefficients
        mock_librosa_poly.return_value = mock_coeffs

        # Test
        result = extractor.extract_poly_features(
            y=y, sr=sr, order=3, n_fft=1024, hop_length=256, window="hamming"
        )

        # Verify
        mock_librosa_poly.assert_called_once_with(
            y=y,
            sr=sr,
            S=None,
            n_fft=1024,
            hop_length=256,
            win_length=None,
            window="hamming",
            center=True,
            pad_mode="constant",
            order=3,
            freq=None,
        )
        assert np.array_equal(result, mock_coeffs)

    def test_extract_poly_features_missing_data_raises_error(self):
        """Test that missing audio data raises ValueError."""
        extractor = PolyFeaturesExtractor()

        with pytest.raises(ValueError):
            extractor.extract_poly_features()


class TestPolyFeaturesMultipleOrders:
    """Test cases for multiple order polynomial features extraction."""

    def test_extract_multiple_orders(self):
        """Test extract_multiple_orders with multiple polynomial orders."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050

        with patch.object(extractor, 'extract_poly_features') as mock_extract:
            # Setup mock return values for different orders
            mock_extract.side_effect = [
                np.random.rand(1, 43),  # order 0
                np.random.rand(2, 43),  # order 1
                np.random.rand(3, 43),  # order 2
            ]

            # Test
            result = extractor.extract_multiple_orders(y=y, sr=sr, orders=[0, 1, 2])

            # Verify
            assert len(result) == 3
            assert 'poly_order_0' in result
            assert 'poly_order_1' in result
            assert 'poly_order_2' in result
            assert mock_extract.call_count == 3

    def test_extract_multiple_orders_with_failure(self):
        """Test extract_multiple_orders when one order fails."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050

        with patch.object(extractor, 'extract_poly_features') as mock_extract:
            # Setup mock to fail for order 1
            mock_extract.side_effect = [
                np.random.rand(1, 43),  # order 0 - success
                Exception("Order 1 failed"),  # order 1 - failure
                np.random.rand(3, 43),  # order 2 - success
            ]

            # Test
            result = extractor.extract_multiple_orders(y=y, sr=sr, orders=[0, 1, 2])

            # Verify
            assert len(result) == 3
            assert result['poly_order_0'] is not None
            assert result['poly_order_1'] is None  # Failed
            assert result['poly_order_2'] is not None


class TestPolyFeaturesStatistics:
    """Test cases for polynomial features statistics."""

    def test_extract_poly_statistics(self):
        """Test extract_poly_statistics with valid coefficients."""
        extractor = PolyFeaturesExtractor()

        # Create mock coefficient data (order+1, time_frames)
        coefficients = np.array([
            [1.0, 2.0, 3.0, 2.0, 1.0],  # highest order coefficient
            [0.5, 1.0, 1.5, 1.0, 0.5],  # next coefficient
            [0.1, 0.2, 0.3, 0.2, 0.1],  # constant term
        ])

        # Test
        stats = extractor.extract_poly_statistics(coefficients)

        # Verify
        assert isinstance(stats, dict)
        assert 'mean' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert 'median' in stats
        assert 'range' in stats

        # Check shapes
        expected_shape = (3,)  # 3 coefficient orders
        assert stats['mean'].shape == expected_shape
        assert stats['std'].shape == expected_shape
        assert stats['min'].shape == expected_shape
        assert stats['max'].shape == expected_shape
        assert stats['median'].shape == expected_shape
        assert stats['range'].shape == expected_shape

    def test_extract_poly_statistics_different_axis(self):
        """Test extract_poly_statistics with different axis parameter."""
        extractor = PolyFeaturesExtractor()

        # Create mock coefficient data
        coefficients = np.random.rand(3, 100)  # 3 orders, 100 time frames

        # Test with different axis
        stats = extractor.extract_poly_statistics(coefficients, axis=0)

        # Verify shape changes with axis
        expected_shape = (100,)  # Now aggregating across coefficient orders
        assert stats['mean'].shape == expected_shape


class TestPolyFeaturesComprehensive:
    """Test cases for comprehensive feature extraction."""

    @patch("audio_analyzer.spectral.poly_features.AudioLoader")
    def test_extract_comprehensive_features_with_audio_path(self, mock_audio_loader_class):
        """Test comprehensive features extraction with audio file path."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = PolyFeaturesExtractor()

        with patch.object(extractor, 'extract_multiple_orders') as mock_multiple, \
             patch.object(extractor, 'extract_poly_statistics') as mock_stats:

            # Setup mock returns
            mock_multiple.return_value = {
                'poly_order_0': np.random.rand(1, 43),
                'poly_order_1': np.random.rand(2, 43),
            }
            mock_stats.return_value = {'mean': np.array([1.0]), 'std': np.array([0.5])}

            # Test
            result = extractor.extract_comprehensive_features(
                audio_path="test.wav",
                orders=[0, 1],
                include_statistics=True
            )

            # Verify
            assert 'poly_order_0' in result
            assert 'poly_order_1' in result
            assert 'poly_order_0_statistics' in result
            assert 'poly_order_1_statistics' in result

    def test_extract_comprehensive_features_with_audio_data(self):
        """Test comprehensive features extraction with audio data."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050

        with patch.object(extractor, 'extract_multiple_orders') as mock_multiple, \
             patch.object(extractor, 'extract_poly_statistics') as mock_stats:

            # Setup mock returns
            mock_multiple.return_value = {
                'poly_order_0': np.random.rand(1, 43),
                'poly_order_1': np.random.rand(2, 43),
            }
            mock_stats.return_value = {'mean': np.array([1.0]), 'std': np.array([0.5])}

            # Test
            result = extractor.extract_comprehensive_features(
                y=y, sr=sr,
                orders=[0, 1, 2],
                include_statistics=True
            )

            # Verify calls
            mock_multiple.assert_called_once_with(y=y, sr=sr, orders=[0, 1, 2])
            assert mock_stats.call_count >= 2  # Called for each successful order

    def test_extract_comprehensive_features_without_statistics(self):
        """Test comprehensive features extraction without statistics."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050

        with patch.object(extractor, 'extract_multiple_orders') as mock_multiple:
            mock_multiple.return_value = {
                'poly_order_0': np.random.rand(1, 43),
                'poly_order_1': np.random.rand(2, 43),
            }

            # Test
            result = extractor.extract_comprehensive_features(
                y=y, sr=sr,
                orders=[0, 1],
                include_statistics=False
            )

            # Verify no statistics keys
            stat_keys = [key for key in result.keys() if 'statistics' in key]
            assert len(stat_keys) == 0


class TestPolyFeaturesErrorHandling:
    """Test cases for error handling."""

    @patch("librosa.feature.poly_features")
    def test_extract_poly_features_librosa_error(self, mock_librosa_poly):
        """Test error handling when librosa function fails."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(22050)
        sr = 22050

        # Setup mock to raise exception
        mock_librosa_poly.side_effect = Exception("Librosa error")

        # Test
        with pytest.raises(Exception, match="Librosa error"):
            extractor.extract_poly_features(y=y, sr=sr)

    def test_extract_poly_statistics_invalid_input(self):
        """Test error handling for invalid statistics input."""
        extractor = PolyFeaturesExtractor()

        # Test with invalid input (empty array)
        with pytest.raises(Exception):
            extractor.extract_poly_statistics(np.array([]))


class TestPolyFeaturesIntegration:
    """Integration tests for PolyFeaturesExtractor."""

    @patch("audio_analyzer.spectral.poly_features.AudioLoader")
    @patch("librosa.feature.poly_features")
    def test_full_workflow_poly_features(
        self, mock_librosa_poly, mock_audio_loader_class
    ):
        """Test full workflow for polynomial features extraction."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_coeffs = np.random.rand(2, 43)
        mock_librosa_poly.return_value = mock_coeffs

        # Test
        extractor = PolyFeaturesExtractor()
        y, sr = extractor.load_audio("test.wav")
        result = extractor.extract_poly_features(y=y, sr=sr, order=1)

        # Verify
        assert np.array_equal(result, mock_coeffs)
        mock_loader.load_audio.assert_called_once_with("test.wav", True)
        mock_librosa_poly.assert_called_once()

    def test_different_polynomial_orders(self):
        """Test different polynomial orders produce correct coefficient shapes."""
        extractor = PolyFeaturesExtractor()
        y = np.random.rand(1000)
        sr = 22050

        with patch("librosa.feature.poly_features") as mock_librosa_poly:
            # Test different orders
            orders_and_expected_shapes = [
                (0, (1, 5)),  # constant: 1 coefficient
                (1, (2, 5)),  # linear: 2 coefficients
                (2, (3, 5)),  # quadratic: 3 coefficients
                (3, (4, 5)),  # cubic: 4 coefficients
            ]

            for order, expected_shape in orders_and_expected_shapes:
                mock_coeffs = np.random.rand(*expected_shape)
                mock_librosa_poly.return_value = mock_coeffs

                result = extractor.extract_poly_features(y=y, sr=sr, order=order)

                # Verify shape matches expected (order+1) coefficients
                assert result.shape == expected_shape
                assert result.shape[0] == order + 1