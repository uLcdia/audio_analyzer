"""
Unit tests for audio_analyzer/spectral/zero_crossing_rate.py

This module contains comprehensive tests for the ZeroCrossingRateExtractor class,
including all zero crossing rate feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Any

# Import the module to test
from audio_analyzer.spectral.zero_crossing_rate import ZeroCrossingRateExtractor


class TestZeroCrossingRateExtractorInitialization:
    """Test cases for ZeroCrossingRateExtractor initialization."""

    def test_zcr_extractor_initialization(self):
        """Test ZeroCrossingRateExtractor initialization."""
        extractor = ZeroCrossingRateExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, "load_audio")
        assert hasattr(extractor._audio_loader, "get_audio_data")


class TestZeroCrossingRateExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ZeroCrossingRateExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ZeroCrossingRateExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)
        assert np.array_equal(y, mock_y)
        assert sr == mock_sr


class TestZeroCrossingRateExtraction:
    """Test cases for zero crossing rate extraction."""

    @patch("librosa.feature.zero_crossing_rate")
    def test_extract_zero_crossing_rate_basic(self, mock_librosa_zcr):
        """Test extract_zero_crossing_rate with basic parameters."""
        # Setup
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_zcr = np.random.rand(1, 43)  # Shape (1, time_frames)
        mock_librosa_zcr.return_value = mock_zcr

        # Test
        result = extractor.extract_zero_crossing_rate(y)

        # Verify
        mock_librosa_zcr.assert_called_once_with(
            y,
            frame_length=2048,
            hop_length=512,
            center=True
        )
        assert np.array_equal(result, mock_zcr)

    @patch("librosa.feature.zero_crossing_rate")
    def test_extract_zero_crossing_rate_custom_parameters(self, mock_librosa_zcr):
        """Test extract_zero_crossing_rate with custom parameters."""
        # Setup
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)
        mock_zcr = np.random.rand(1, 87)  # Different shape due to hop_length=256
        mock_librosa_zcr.return_value = mock_zcr

        # Test
        result = extractor.extract_zero_crossing_rate(
            y, frame_length=1024, hop_length=256, center=False
        )

        # Verify
        mock_librosa_zcr.assert_called_once_with(
            y,
            frame_length=1024,
            hop_length=256,
            center=False
        )
        assert np.array_equal(result, mock_zcr)

    @patch("librosa.feature.zero_crossing_rate")
    def test_extract_zero_crossing_rate_with_kwargs(self, mock_librosa_zcr):
        """Test extract_zero_crossing_rate with additional keyword arguments."""
        # Setup
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)
        mock_zcr = np.random.rand(1, 43)
        mock_librosa_zcr.return_value = mock_zcr

        # Test with additional kwargs
        result = extractor.extract_zero_crossing_rate(
            y, threshold=0.01, zero_pos=True
        )

        # Verify
        mock_librosa_zcr.assert_called_once_with(
            y,
            frame_length=2048,
            hop_length=512,
            center=True,
            threshold=0.01,
            zero_pos=True
        )
        assert np.array_equal(result, mock_zcr)


class TestZeroCrossingRateStatistics:
    """Test cases for zero crossing rate statistics."""

    def test_extract_zcr_statistics(self):
        """Test extract_zcr_statistics with valid ZCR data."""
        extractor = ZeroCrossingRateExtractor()

        # Create mock ZCR data (1, time_frames)
        zcr = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])

        # Test
        stats = extractor.extract_zcr_statistics(zcr)

        # Verify
        assert isinstance(stats, dict)
        assert 'mean' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert 'median' in stats
        assert 'range' in stats
        assert 'q25' in stats
        assert 'q75' in stats

        # Check values are floats
        for key, value in stats.items():
            assert isinstance(value, float)

        # Check some expected values
        assert stats['min'] == 0.1
        assert stats['max'] == 1.0
        assert stats['range'] == 0.9
        assert stats['mean'] == 0.55  # Mean of 0.1 to 1.0
        assert stats['median'] == 0.55  # Median of 0.1 to 1.0

    def test_extract_zcr_statistics_1d_input(self):
        """Test extract_zcr_statistics with 1D input."""
        extractor = ZeroCrossingRateExtractor()

        # Create 1D ZCR data
        zcr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        # Test
        stats = extractor.extract_zcr_statistics(zcr)

        # Verify
        assert isinstance(stats, dict)
        assert len(stats) == 8  # All statistics computed


class TestZeroCrossingRateWithThreshold:
    """Test cases for ZCR with threshold."""

    def test_extract_zcr_with_threshold_default_ref(self):
        """Test extract_zcr_with_threshold with default reference magnitude."""
        extractor = ZeroCrossingRateExtractor()
        y = np.array([0.1, -0.2, 0.3, -0.4, 0.5])

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_extract:
            mock_zcr = np.random.rand(1, 5)
            mock_extract.return_value = mock_zcr

            # Test
            result = extractor.extract_zcr_with_threshold(y, threshold=0.05)

            # Verify
            expected_ref_mag = np.max(np.abs(y))  # Should be 0.5
            mock_extract.assert_called_once_with(
                y,
                threshold=0.05,
                ref_magnitude=expected_ref_mag
            )
            assert np.array_equal(result, mock_zcr)

    def test_extract_zcr_with_threshold_custom_ref(self):
        """Test extract_zcr_with_threshold with custom reference magnitude."""
        extractor = ZeroCrossingRateExtractor()
        y = np.array([0.1, -0.2, 0.3, -0.4, 0.5])

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_extract:
            mock_zcr = np.random.rand(1, 5)
            mock_extract.return_value = mock_zcr

            # Test
            result = extractor.extract_zcr_with_threshold(
                y, threshold=0.1, ref_magnitude=1.0
            )

            # Verify
            mock_extract.assert_called_once_with(
                y,
                threshold=0.1,
                ref_magnitude=1.0
            )
            assert np.array_equal(result, mock_zcr)


class TestVoicedUnvoicedDetection:
    """Test cases for voiced/unvoiced detection."""

    @patch("librosa.feature.rms")
    def test_detect_voiced_unvoiced_basic(self, mock_rms):
        """Test detect_voiced_unvoiced with basic parameters."""
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)

        # Setup mocks
        mock_zcr = np.array([[0.05, 0.15, 0.08, 0.2, 0.06]])  # Mix of low/high ZCR
        mock_energy = np.array([[0.1, 0.05, 0.15, 0.08, 0.12]])  # Mix of energies
        mock_rms.return_value = mock_energy

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_zcr_extract:
            mock_zcr_extract.return_value = mock_zcr

            # Test
            result = extractor.detect_voiced_unvoiced(y, zcr_threshold=0.1)

            # Verify
            assert 'zcr' in result
            assert 'energy' in result
            assert 'voiced_frames' in result
            assert 'unvoiced_frames' in result

            # Check shapes
            assert result['zcr'].shape == mock_zcr.shape
            assert result['energy'].shape == mock_energy.shape
            assert len(result['voiced_frames']) == 5  # Number of frames
            assert len(result['unvoiced_frames']) == 5

            # Check that voiced and unvoiced are complementary
            assert np.array_equal(
                result['voiced_frames'],
                ~result['unvoiced_frames']
            )

    @patch("librosa.feature.rms")
    def test_detect_voiced_unvoiced_custom_thresholds(self, mock_rms):
        """Test detect_voiced_unvoiced with custom thresholds."""
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)

        # Setup mocks
        mock_zcr = np.array([[0.05, 0.15, 0.08]])
        mock_energy = np.array([[0.1, 0.05, 0.15]])
        mock_rms.return_value = mock_energy

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_zcr_extract:
            mock_zcr_extract.return_value = mock_zcr

            # Test with custom thresholds
            result = extractor.detect_voiced_unvoiced(
                y, zcr_threshold=0.12, energy_threshold=0.08
            )

            # Verify
            zcr_flat = mock_zcr.flatten()
            energy_flat = mock_energy.flatten()
            expected_voiced = (zcr_flat < 0.12) & (energy_flat > 0.08)

            assert np.array_equal(result['voiced_frames'], expected_voiced)

    @patch("librosa.feature.rms")
    def test_detect_voiced_unvoiced_default_energy_threshold(self, mock_rms):
        """Test detect_voiced_unvoiced with default energy threshold."""
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)

        # Setup mocks
        mock_zcr = np.array([[0.05, 0.15, 0.08]])
        mock_energy = np.array([[0.1, 0.05, 0.15]])
        mock_rms.return_value = mock_energy

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_zcr_extract:
            mock_zcr_extract.return_value = mock_zcr

            # Test with no energy threshold specified
            result = extractor.detect_voiced_unvoiced(y, zcr_threshold=0.1)

            # Verify energy threshold was computed as mean
            expected_energy_threshold = np.mean(mock_energy.flatten())
            zcr_flat = mock_zcr.flatten()
            energy_flat = mock_energy.flatten()
            expected_voiced = (zcr_flat < 0.1) & (energy_flat > expected_energy_threshold)

            assert np.array_equal(result['voiced_frames'], expected_voiced)


class TestZeroCrossingRateComprehensive:
    """Test cases for comprehensive ZCR feature extraction."""

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    def test_extract_comprehensive_features_with_audio_path(self, mock_audio_loader_class):
        """Test comprehensive features extraction with audio file path."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ZeroCrossingRateExtractor()

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_extract, \
             patch.object(extractor, 'extract_zcr_with_threshold') as mock_threshold, \
             patch.object(extractor, 'detect_voiced_unvoiced') as mock_voiced, \
             patch.object(extractor, 'extract_zcr_statistics') as mock_stats:

            # Setup mock returns
            mock_zcr = np.random.rand(1, 43)
            mock_zcr_thresh = np.random.rand(1, 43)
            mock_voiced_result = {
                'zcr': mock_zcr,
                'energy': np.random.rand(1, 43),
                'voiced_frames': np.array([True, False, True]),
                'unvoiced_frames': np.array([False, True, False])
            }
            mock_statistics = {'mean': 0.5, 'std': 0.2}

            mock_extract.return_value = mock_zcr
            mock_threshold.return_value = mock_zcr_thresh
            mock_voiced.return_value = mock_voiced_result
            mock_stats.return_value = mock_statistics

            # Test
            result = extractor.extract_comprehensive_features(
                audio_path="test.wav",
                include_statistics=True,
                include_threshold_variants=True,
                include_voiced_unvoiced=True
            )

            # Verify
            assert 'zcr' in result
            assert 'zcr_statistics' in result
            assert 'voiced_unvoiced' in result
            # Check threshold variants
            threshold_keys = [key for key in result.keys() if 'threshold' in key]
            assert len(threshold_keys) > 0

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    def test_extract_comprehensive_features_with_audio_data(self, mock_audio_loader_class):
        """Test comprehensive features extraction with audio data."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ZeroCrossingRateExtractor()

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_extract:
            mock_zcr = np.random.rand(1, 43)
            mock_extract.return_value = mock_zcr

            # Test
            result = extractor.extract_comprehensive_features(
                y=mock_y, sr=mock_sr,
                include_statistics=False,
                include_threshold_variants=False,
                include_voiced_unvoiced=False
            )

            # Verify only basic ZCR is computed
            assert 'zcr' in result
            assert 'zcr_statistics' not in result
            assert 'voiced_unvoiced' not in result
            threshold_keys = [key for key in result.keys() if 'threshold' in key]
            assert len(threshold_keys) == 0

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    def test_extract_comprehensive_features_with_failures(self, mock_audio_loader_class):
        """Test comprehensive features extraction with some methods failing."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = ZeroCrossingRateExtractor()

        with patch.object(extractor, 'extract_zero_crossing_rate') as mock_extract, \
             patch.object(extractor, 'detect_voiced_unvoiced') as mock_voiced:

            # Setup mock to fail for basic ZCR but succeed for voiced/unvoiced
            mock_extract.side_effect = Exception("ZCR extraction failed")
            mock_voiced.return_value = {
                'zcr': np.random.rand(1, 43),
                'energy': np.random.rand(1, 43),
                'voiced_frames': np.array([True, False]),
                'unvoiced_frames': np.array([False, True])
            }

            # Test
            result = extractor.extract_comprehensive_features(
                y=mock_y, sr=mock_sr,
                include_statistics=True,
                include_voiced_unvoiced=True
            )

            # Verify failed methods return None
            assert result['zcr'] is None
            assert result['zcr_statistics'] is None
            # But voiced/unvoiced should succeed
            assert result['voiced_unvoiced'] is not None


class TestZeroCrossingRateErrorHandling:
    """Test cases for error handling."""

    @patch("librosa.feature.zero_crossing_rate")
    def test_extract_zero_crossing_rate_librosa_error(self, mock_librosa_zcr):
        """Test error handling when librosa function fails."""
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)

        # Setup mock to raise exception
        mock_librosa_zcr.side_effect = Exception("Librosa error")

        # Test
        with pytest.raises(Exception, match="Librosa error"):
            extractor.extract_zero_crossing_rate(y)

    def test_extract_zcr_statistics_invalid_input(self):
        """Test error handling for invalid statistics input."""
        extractor = ZeroCrossingRateExtractor()

        # Test with empty array
        with pytest.raises(Exception):
            extractor.extract_zcr_statistics(np.array([]))


class TestZeroCrossingRateIntegration:
    """Integration tests for ZeroCrossingRateExtractor."""

    @patch("audio_analyzer.spectral.zero_crossing_rate.AudioLoader")
    @patch("librosa.feature.zero_crossing_rate")
    def test_full_workflow_zcr(
        self, mock_librosa_zcr, mock_audio_loader_class
    ):
        """Test full workflow for ZCR extraction."""
        # Setup mocks
        mock_loader = MagicMock()
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        mock_zcr = np.random.rand(1, 43)
        mock_librosa_zcr.return_value = mock_zcr

        # Test
        extractor = ZeroCrossingRateExtractor()
        y, sr = extractor.load_audio("test.wav")
        result = extractor.extract_zero_crossing_rate(y)

        # Verify
        assert np.array_equal(result, mock_zcr)
        mock_loader.load_audio.assert_called_once_with("test.wav", True)
        mock_librosa_zcr.assert_called_once()

    def test_zcr_shape_consistency(self):
        """Test that ZCR features have consistent shape (1, time_frames)."""
        extractor = ZeroCrossingRateExtractor()

        with patch("librosa.feature.zero_crossing_rate") as mock_librosa_zcr:
            # Mock ZCR with correct shape
            mock_zcr = np.random.rand(1, 100)  # (1, time_frames)
            mock_librosa_zcr.return_value = mock_zcr

            y = np.random.rand(22050)
            result = extractor.extract_zero_crossing_rate(y)

            # Verify shape
            assert result.shape[0] == 1  # Should have 1 feature dimension
            assert result.shape == (1, 100)

    def test_different_frame_parameters_affect_output_shape(self):
        """Test that different frame parameters affect output time dimension."""
        extractor = ZeroCrossingRateExtractor()
        y = np.random.rand(22050)  # 1 second at 22050 Hz

        with patch("librosa.feature.zero_crossing_rate") as mock_librosa_zcr:
            # Test with different hop lengths
            hop_lengths_and_expected_frames = [
                (512, 43),   # Default: ~43 frames
                (256, 86),   # Smaller hop: ~86 frames
                (1024, 21),  # Larger hop: ~21 frames
            ]

            for hop_length, expected_frames in hop_lengths_and_expected_frames:
                mock_zcr = np.random.rand(1, expected_frames)
                mock_librosa_zcr.return_value = mock_zcr

                result = extractor.extract_zero_crossing_rate(y, hop_length=hop_length)

                # Verify shape
                assert result.shape == (1, expected_frames)