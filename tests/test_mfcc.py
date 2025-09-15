"""
Unit tests for audio_analyzer/spectral/mfcc.py

This module contains comprehensive tests for the MFCCExtractor class,
including all MFCC feature extraction methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock, call
from typing import Dict, Union

# Import the module to test
from audio_analyzer.spectral.mfcc import MFCCExtractor


class TestMFCCExtractorInitialization:
    """Test cases for MFCCExtractor initialization."""

    def test_mfcc_extractor_initialization(self):
        """Test MFCCExtractor initialization."""
        extractor = MFCCExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestMFCCExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.spectral.mfcc.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = MFCCExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.spectral.mfcc.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = MFCCExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestMFCC:
    """Test cases for mfcc method."""

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc')
    def test_mfcc_default_parameters(self, mock_mfcc):
        """Test mfcc with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_mfccs = np.random.rand(20, 10)
        mock_mfcc.return_value = mock_mfccs

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.mfcc(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_mfcc.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                n_mfcc=20,
                dct_type=2,
                norm='ortho',
                lifter=0,
                mel_norm='slaney',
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
                dtype=np.float32
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_mfccs)

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc')
    def test_mfcc_custom_parameters(self, mock_mfcc):
        """Test mfcc with custom parameters."""
        mock_y = np.random.rand(1000)
        mock_sr = 22050
        mock_mfccs = np.random.rand(13, 15)
        mock_mfcc.return_value = mock_mfccs

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.mfcc(
                y=mock_y,
                sr=mock_sr,
                n_mfcc=13,
                dct_type=3,
                norm=None,
                lifter=22,
                n_fft=4096,
                hop_length=1024,
                window='hamming',
                center=False,
                power=1.0,
                n_mels=64,
                fmax=8000,
                htk=True
            )

            # Check that librosa was called with custom parameters
            mock_mfcc.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                n_mfcc=13,
                dct_type=3,
                norm=None,
                lifter=22,
                mel_norm='slaney',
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
                dtype=np.float32
            )

            np.testing.assert_array_equal(result, mock_mfccs)

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc')
    def test_mfcc_with_spectrogram_input(self, mock_mfcc):
        """Test mfcc with log-power Mel spectrogram input."""
        mock_S = np.random.rand(128, 10) - 50  # dB values
        mock_mfccs = np.random.rand(20, 10)
        mock_mfcc.return_value = mock_mfccs

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.mfcc(S=mock_S)

            # Check that librosa was called with spectrogram input
            mock_mfcc.assert_called_once_with(
                S=mock_S,
                n_mfcc=20,
                dct_type=2,
                norm='ortho',
                lifter=0
            )

            np.testing.assert_array_equal(result, mock_mfccs)

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc')
    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_mfcc_exception_handling(self, mock_logger, mock_mfcc):
        """Test mfcc exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_mfcc.side_effect = Exception("Test error")

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.mfcc(mock_y, mock_sr)

            assert "Test error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing MFCC features" in mock_logger.error.call_args[0][0]


class TestDeltaMFCC:
    """Test cases for delta_mfcc method."""

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.delta')
    def test_delta_mfcc_default_parameters(self, mock_delta):
        """Test delta_mfcc with default parameters."""
        mock_mfccs = np.random.rand(20, 50)
        mock_deltas = np.random.rand(20, 50)
        mock_delta.return_value = mock_deltas

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.delta_mfcc(mock_mfccs)

            # Check that librosa delta was called with correct parameters
            mock_delta.assert_called_once_with(
                mock_mfccs,
                width=9,
                order=1,
                axis=-1,
                mode='interp'
            )

            np.testing.assert_array_equal(result, mock_deltas)

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.delta')
    def test_delta_mfcc_custom_parameters(self, mock_delta):
        """Test delta_mfcc with custom parameters."""
        mock_mfccs = np.random.rand(20, 50)
        mock_deltas = np.random.rand(20, 50)
        mock_delta.return_value = mock_deltas

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.delta_mfcc(
                mock_mfccs, width=7, order=2, axis=1, mode='edge'
            )

            # Check that librosa delta was called with custom parameters
            mock_delta.assert_called_once_with(
                mock_mfccs,
                width=7,
                order=2,
                axis=1,
                mode='edge'
            )

            np.testing.assert_array_equal(result, mock_deltas)

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.delta')
    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_delta_mfcc_exception_handling(self, mock_logger, mock_delta):
        """Test delta_mfcc exception handling."""
        mock_mfccs = np.random.rand(20, 50)
        mock_delta.side_effect = Exception("Delta computation error")

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.delta_mfcc(mock_mfccs)

            assert "Delta computation error" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing delta MFCC features" in mock_logger.error.call_args[0][0]


class TestExtractMFCCFeatures:
    """Test cases for extract_mfcc_features method."""

    def setup_method(self):
        """Setup common mock data for all tests in this class."""
        self.mock_y = np.random.rand(1000)
        self.mock_sr = 44100
        self.mock_mfccs = np.random.rand(20, 50)
        self.mock_deltas = np.random.rand(20, 50)
        self.mock_delta2s = np.random.rand(20, 50)

    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.delta_mfcc')
    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc')
    def test_extract_mfcc_features_with_deltas(self, mock_mfcc, mock_delta_mfcc):
        """Test extract_mfcc_features with delta features."""
        mock_mfcc.return_value = self.mock_mfccs
        mock_delta_mfcc.side_effect = [self.mock_deltas, self.mock_delta2s]

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_features(self.mock_y, self.mock_sr)

            # Check that all methods were called
            mock_mfcc.assert_called_once_with(self.mock_y, self.mock_sr)
            assert mock_delta_mfcc.call_count == 2
            mock_delta_mfcc.assert_any_call(self.mock_mfccs, width=9, order=1)
            mock_delta_mfcc.assert_any_call(self.mock_mfccs, width=9, order=2)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 3
            np.testing.assert_array_equal(result['mfcc'], self.mock_mfccs)
            np.testing.assert_array_equal(result['mfcc_delta'], self.mock_deltas)
            np.testing.assert_array_equal(result['mfcc_delta2'], self.mock_delta2s)

    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc')
    def test_extract_mfcc_features_without_deltas(self, mock_mfcc):
        """Test extract_mfcc_features without delta features."""
        mock_mfcc.return_value = self.mock_mfccs

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_features(
                self.mock_y, self.mock_sr,
                include_deltas=False, include_delta_deltas=False
            )

            # Check that only mfcc was called
            mock_mfcc.assert_called_once_with(self.mock_y, self.mock_sr)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 1
            np.testing.assert_array_equal(result['mfcc'], self.mock_mfccs)
            assert 'mfcc_delta' not in result
            assert 'mfcc_delta2' not in result

    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.delta_mfcc')
    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc')
    def test_extract_mfcc_features_only_first_deltas(self, mock_mfcc, mock_delta_mfcc):
        """Test extract_mfcc_features with only first-order deltas."""
        mock_mfcc.return_value = self.mock_mfccs
        mock_delta_mfcc.return_value = self.mock_deltas

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_features(
                self.mock_y, self.mock_sr,
                include_deltas=True, include_delta_deltas=False
            )

            # Check that mfcc and first delta were called
            mock_mfcc.assert_called_once_with(self.mock_y, self.mock_sr)
            mock_delta_mfcc.assert_called_once_with(self.mock_mfccs, width=9, order=1)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 2
            np.testing.assert_array_equal(result['mfcc'], self.mock_mfccs)
            np.testing.assert_array_equal(result['mfcc_delta'], self.mock_deltas)
            assert 'mfcc_delta2' not in result

    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc')
    def test_extract_mfcc_features_with_audio_path(self, mock_mfcc):
        """Test extract_mfcc_features with audio_path parameter."""
        mock_mfcc.return_value = self.mock_mfccs

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_features(
                audio_path="test_audio.wav", include_deltas=False, include_delta_deltas=False
            )

            # Check that load_audio was called instead of get_audio_data
            mock_loader.load_audio.assert_called_once_with("test_audio.wav")
            mock_mfcc.assert_called_once_with(self.mock_y, self.mock_sr)

            assert len(result) == 1
            np.testing.assert_array_equal(result['mfcc'], self.mock_mfccs)

    @patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc')
    def test_extract_mfcc_features_with_kwargs(self, mock_mfcc):
        """Test extract_mfcc_features passes kwargs to mfcc method."""
        mock_mfcc.return_value = self.mock_mfccs

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (self.mock_y, self.mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_features(
                self.mock_y, self.mock_sr, include_deltas=False, include_delta_deltas=False,
                n_mfcc=13, n_mels=64, fmax=8000, hop_length=256
            )

            # Check that kwargs were passed
            mock_mfcc.assert_called_once_with(
                self.mock_y, self.mock_sr, n_mfcc=13, n_mels=64, fmax=8000, hop_length=256
            )


class TestExtractMFCCStatistics:
    """Test cases for extract_mfcc_statistics method."""

    def test_extract_mfcc_statistics_default_axis(self):
        """Test extract_mfcc_statistics with default axis."""
        mock_mfccs = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.float32)

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_statistics(mock_mfccs)

            # Check results
            assert isinstance(result, dict)
            assert len(result) == 4
            assert 'mean' in result
            assert 'std' in result
            assert 'min' in result
            assert 'max' in result

            # Check that values are scalars
            for key, value in result.items():
                assert np.isscalar(value)

            # Check some expected values
            expected_mean = np.array([3.0, 8.0])  # Mean along time axis
            np.testing.assert_array_almost_equal(result['mean'], expected_mean)

    def test_extract_mfcc_statistics_custom_axis(self):
        """Test extract_mfcc_statistics with custom axis."""
        mock_mfccs = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()
            result = extractor.extract_mfcc_statistics(mock_mfccs, axis=0)

            # Check results - should compute along the first axis (MFCC coefficients)
            assert isinstance(result, dict)
            expected_mean = np.array([2.5, 3.5, 4.5])  # Mean along coefficient axis
            np.testing.assert_array_almost_equal(result['mean'], expected_mean)

    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_extract_mfcc_statistics_exception_handling(self, mock_logger):
        """Test extract_mfcc_statistics exception handling."""
        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            # Test with invalid input (empty array)
            with pytest.raises(Exception):
                extractor.extract_mfcc_statistics(np.array([]))

            mock_logger.error.assert_called_once()
            assert "Error computing MFCC statistics" in mock_logger.error.call_args[0][0]


class TestIntegration:
    """Integration tests with real audio files."""

    def test_mfcc_extraction_with_real_audio_file(self, sample_audio_files):
        """Test MFCC extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = MFCCExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test basic MFCCs
        mfccs = extractor.mfcc(y, sr)
        assert isinstance(mfccs, np.ndarray)
        assert mfccs.shape[0] == 20  # Default n_mfcc
        assert mfccs.shape[1] > 0  # Some time frames

        # Test delta features
        delta = extractor.delta_mfcc(mfccs, order=1)
        assert isinstance(delta, np.ndarray)
        assert delta.shape == mfccs.shape

        delta2 = extractor.delta_mfcc(mfccs, order=2)
        assert isinstance(delta2, np.ndarray)
        assert delta2.shape == mfccs.shape

        # Test comprehensive feature extraction
        all_features = extractor.extract_mfcc_features(y, sr)
        assert isinstance(all_features, dict)
        assert len(all_features) == 3  # mfcc, delta, delta2

        for feature_name, features in all_features.items():
            assert isinstance(features, np.ndarray)
            assert features.shape[1] > 0  # Has time frames

        # Test statistics
        stats = extractor.extract_mfcc_statistics(mfccs)
        assert isinstance(stats, dict)
        assert len(stats) == 4
        for stat_name, values in stats.items():
            assert isinstance(values, np.ndarray)
            assert values.shape[0] == 20  # One value per MFCC coefficient

    def test_mfcc_extraction_different_parameters(self, sample_audio_files):
        """Test MFCC extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = MFCCExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different n_mfcc values
        mfccs_13 = extractor.mfcc(y, sr, n_mfcc=13)
        assert mfccs_13.shape[0] == 13

        mfccs_40 = extractor.mfcc(y, sr, n_mfcc=40)
        assert mfccs_40.shape[0] == 40

        # Test with different hop lengths
        mfccs_256 = extractor.mfcc(y, sr, hop_length=256)
        mfccs_1024 = extractor.mfcc(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert mfccs_256.shape[1] > mfccs_1024.shape[1]

        # Test with different DCT types
        mfccs_dct1 = extractor.mfcc(y, sr, dct_type=1, norm=None)  # DCT-1 doesn't support ortho norm
        mfccs_dct3 = extractor.mfcc(y, sr, dct_type=3)

        assert mfccs_dct1.shape[0] == 20
        assert mfccs_dct3.shape[0] == 20


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_mfccs = np.random.rand(20, 10)

        with patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc') as mock_mfcc:
            mock_mfcc.return_value = mock_mfccs

            with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = MFCCExtractor()
                extractor.mfcc(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "MFCC features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_mfccs.shape}" in mock_logger.info.call_args[0][0]

    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_delta_computation_logging(self, mock_logger):
        """Test logging for delta computation."""
        mock_mfccs = np.random.rand(20, 50)
        mock_deltas = np.random.rand(20, 50)

        with patch('audio_analyzer.spectral.mfcc.librosa.feature.delta') as mock_delta:
            mock_delta.return_value = mock_deltas

            with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader_class.return_value = mock_loader

                extractor = MFCCExtractor()
                extractor.delta_mfcc(mock_mfccs, order=2)

                # Check info logging
                mock_logger.info.assert_called_once()
                log_message = mock_logger.info.call_args[0][0]
                assert "Delta MFCC features computed" in log_message
                assert f"shape {mock_deltas.shape}" in log_message
                assert "order=2" in log_message

    @patch('audio_analyzer.spectral.mfcc.logger')
    def test_extract_mfcc_features_final_logging(self, mock_logger):
        """Test final logging in extract_mfcc_features."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100

        with patch('audio_analyzer.spectral.mfcc.MFCCExtractor.mfcc') as mock_mfcc:
            mock_mfcc.return_value = np.random.rand(20, 10)

            with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = MFCCExtractor()
                extractor.extract_mfcc_features(
                    mock_y, mock_sr, include_deltas=False, include_delta_deltas=False
                )

                # Check that final completion logging occurred
                info_calls = mock_logger.info.call_args_list
                assert any("MFCC feature extraction completed" in str(call) for call in info_calls)
                assert any("1 feature sets" in str(call) for call in info_calls)


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc')
    def test_zero_length_audio(self, mock_mfcc):
        """Test behavior with zero-length audio."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_mfcc.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            with pytest.raises(Exception):
                extractor.mfcc(mock_y, mock_sr)

    def test_invalid_dct_parameters(self):
        """Test MFCC with invalid DCT parameters."""
        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            # Test with invalid combination (dct_type=1 doesn't support ortho norm)
            # This should be handled by librosa, but we test that our interface handles it
            with patch('audio_analyzer.spectral.mfcc.librosa.feature.mfcc') as mock_mfcc:
                mock_mfcc.side_effect = Exception("Invalid DCT parameters")

                with pytest.raises(Exception):
                    extractor.mfcc(y=np.random.rand(1000), sr=44100, dct_type=1, norm='ortho')

    def test_delta_with_insufficient_frames(self):
        """Test delta computation with insufficient frames."""
        # Very few frames compared to delta width
        mock_mfccs = np.random.rand(20, 3)  # Only 3 time frames

        with patch('audio_analyzer.spectral.mfcc.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader_class.return_value = mock_loader

            extractor = MFCCExtractor()

            # This should still work as librosa handles it internally
            with patch('audio_analyzer.spectral.mfcc.librosa.feature.delta') as mock_delta:
                mock_delta.return_value = mock_mfccs  # Same shape output
                result = extractor.delta_mfcc(mock_mfccs, width=9)
                assert result.shape == mock_mfccs.shape


if __name__ == "__main__":
    pytest.main([__file__])