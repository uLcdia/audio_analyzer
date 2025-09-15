"""
Unit tests for audio_analyzer/rhythm/fourier_tempogram.py

This module contains comprehensive tests for the FourierTempogramExtractor class,
including all Fourier tempogram computation methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock

# Import the module to test
from audio_analyzer.rhythm.fourier_tempogram import FourierTempogramExtractor


class TestFourierTempogramExtractorInitialization:
    """Test cases for FourierTempogramExtractor initialization."""

    def test_fourier_tempogram_extractor_initialization(self):
        """Test FourierTempogramExtractor initialization."""
        extractor = FourierTempogramExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestFourierTempogramExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = FourierTempogramExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = FourierTempogramExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestFourierTempogramExtraction:
    """Test cases for fourier_tempogram method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_default_parameters(self, mock_fourier_tempogram):
        """Test fourier_tempogram with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_sr = 22050
        # Fourier tempogram shape: (win_length // 2 + 1, n_frames)
        mock_fourier_result = np.random.rand(193, 100).astype(complex)  # 384//2 + 1 = 193
        mock_fourier_tempogram.return_value = mock_fourier_result

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.fourier_tempogram(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_fourier_tempogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                hop_length=512,
                win_length=384,
                center=True,
                window='hann'
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_fourier_result)

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_custom_parameters(self, mock_fourier_tempogram):
        """Test fourier_tempogram with custom parameters."""
        mock_y = np.random.rand(44100)
        mock_sr = 44100
        # Custom win_length=256, so shape is (256//2 + 1, n_frames) = (129, n_frames)
        mock_fourier_result = np.random.rand(129, 150).astype(complex)
        mock_fourier_tempogram.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.fourier_tempogram(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                win_length=256,
                center=False,
                window='hamming'
            )

            # Check that librosa was called with custom parameters
            mock_fourier_tempogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                hop_length=256,
                win_length=256,
                center=False,
                window='hamming'
            )

            np.testing.assert_array_equal(result, mock_fourier_result)

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_with_onset_envelope(self, mock_fourier_tempogram):
        """Test fourier_tempogram with pre-computed onset envelope."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset = np.random.rand(100)
        mock_fourier_result = np.random.rand(193, 100).astype(complex)
        mock_fourier_tempogram.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.fourier_tempogram(
                y=mock_y, sr=mock_sr, onset_envelope=mock_onset
            )

            mock_fourier_tempogram.assert_called_once()
            call_args = mock_fourier_tempogram.call_args[1]
            assert 'onset_envelope' in call_args
            np.testing.assert_array_equal(call_args['onset_envelope'], mock_onset)

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    @patch('audio_analyzer.rhythm.fourier_tempogram.logger')
    def test_fourier_tempogram_exception_handling(self, mock_logger, mock_fourier_tempogram):
        """Test fourier_tempogram exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_fourier_tempogram.side_effect = Exception("Fourier tempogram computation failed")

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.fourier_tempogram(mock_y, mock_sr)

            assert "Fourier tempogram computation failed" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing Fourier tempogram features" in mock_logger.error.call_args[0][0]

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_with_none_sr(self, mock_fourier_tempogram):
        """Test fourier_tempogram with None sampling rate (should use default)."""
        mock_fourier_result = np.random.rand(193, 100).astype(complex)
        mock_fourier_tempogram.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (np.random.rand(1000), None)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.fourier_tempogram()

            # Should use default sampling rate
            mock_fourier_tempogram.assert_called_once()
            call_args = mock_fourier_tempogram.call_args[1]
            assert call_args['sr'] == 22050  # Default fallback


class TestFourierTempogramFromOnset:
    """Test cases for fourier_tempogram_from_onset method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_from_onset(self, mock_fourier_tempogram):
        """Test fourier_tempogram_from_onset method."""
        mock_onset = np.random.rand(200)
        mock_sr = 22050
        mock_fourier_result = np.random.rand(193, 150).astype(complex)
        mock_fourier_tempogram.return_value = mock_fourier_result

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_from_onset(mock_onset, mock_sr)

        # Check that librosa was called with y=None and provided onset
        mock_fourier_tempogram.assert_called_once_with(
            y=None,
            sr=mock_sr,
            onset_envelope=mock_onset,
            hop_length=512,
            win_length=384,
            center=True,
            window='hann'
        )

        np.testing.assert_array_equal(result, mock_fourier_result)

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_from_onset_custom_params(self, mock_fourier_tempogram):
        """Test fourier_tempogram_from_onset with custom parameters."""
        mock_onset = np.random.rand(150)
        mock_sr = 44100
        mock_fourier_result = np.random.rand(129, 120).astype(complex)
        mock_fourier_tempogram.return_value = mock_fourier_result

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_from_onset(
            mock_onset, mock_sr,
            hop_length=256,
            win_length=256,
            center=False,
            window='blackman'
        )

        mock_fourier_tempogram.assert_called_once_with(
            y=None,
            sr=mock_sr,
            onset_envelope=mock_onset,
            hop_length=256,
            win_length=256,
            center=False,
            window='blackman'
        )

        np.testing.assert_array_equal(result, mock_fourier_result)


class TestFourierTempogramMagnitude:
    """Test cases for fourier_tempogram_magnitude method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_fourier_tempogram_magnitude_from_audio(self, mock_fourier_tg):
        """Test fourier_tempogram_magnitude computed from audio."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_complex_tg

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_magnitude(y=mock_y, sr=mock_sr, hop_length=256)

        # Check that fourier_tempogram was called
        mock_fourier_tg.assert_called_once_with(mock_y, mock_sr, hop_length=256)

        # Check that result is magnitude of complex input
        expected_magnitude = np.abs(mock_complex_tg)
        np.testing.assert_array_almost_equal(result, expected_magnitude)

    def test_fourier_tempogram_magnitude_from_precomputed(self):
        """Test fourier_tempogram_magnitude with pre-computed Fourier tempogram."""
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_magnitude(fourier_tempogram=mock_complex_tg)

        # Check that result is magnitude of complex input
        expected_magnitude = np.abs(mock_complex_tg)
        np.testing.assert_array_almost_equal(result, expected_magnitude)


class TestFourierTempogramPhase:
    """Test cases for fourier_tempogram_phase method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_fourier_tempogram_phase_from_audio(self, mock_fourier_tg):
        """Test fourier_tempogram_phase computed from audio."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_complex_tg

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_phase(y=mock_y, sr=mock_sr)

        # Check that fourier_tempogram was called
        mock_fourier_tg.assert_called_once_with(mock_y, mock_sr)

        # Check that result is phase of complex input
        expected_phase = np.angle(mock_complex_tg)
        np.testing.assert_array_almost_equal(result, expected_phase)

    def test_fourier_tempogram_phase_from_precomputed(self):
        """Test fourier_tempogram_phase with pre-computed Fourier tempogram."""
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_phase(fourier_tempogram=mock_complex_tg)

        # Check that result is phase of complex input
        expected_phase = np.angle(mock_complex_tg)
        np.testing.assert_array_almost_equal(result, expected_phase)


class TestFourierTempogramPower:
    """Test cases for fourier_tempogram_power method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_fourier_tempogram_power_from_audio(self, mock_fourier_tg):
        """Test fourier_tempogram_power computed from audio."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_complex_tg

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_power(y=mock_y, sr=mock_sr)

        # Check that fourier_tempogram was called
        mock_fourier_tg.assert_called_once_with(mock_y, mock_sr)

        # Check that result is power (squared magnitude) of complex input
        expected_power = np.abs(mock_complex_tg) ** 2
        np.testing.assert_array_almost_equal(result, expected_power)

    def test_fourier_tempogram_power_from_precomputed(self):
        """Test fourier_tempogram_power with pre-computed Fourier tempogram."""
        # Create complex fourier tempogram
        mock_complex_tg = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)

        extractor = FourierTempogramExtractor()
        result = extractor.fourier_tempogram_power(fourier_tempogram=mock_complex_tg)

        # Check that result is power (squared magnitude) of complex input
        expected_power = np.abs(mock_complex_tg) ** 2
        np.testing.assert_array_almost_equal(result, expected_power)


class TestCompareFourierAutocorrTempograms:
    """Test cases for compare_fourier_autocorr_tempograms method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.tempogram')
    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.onset.onset_strength')
    def test_compare_fourier_autocorr_tempograms(self, mock_onset, mock_fourier_tg, mock_autocorr_tg):
        """Test compare_fourier_autocorr_tempograms method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset_env = np.random.rand(100)
        mock_fourier_result = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_autocorr_result = np.random.rand(384, 100)

        mock_onset.return_value = mock_onset_env
        mock_fourier_tg.return_value = mock_fourier_result
        mock_autocorr_tg.return_value = mock_autocorr_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.compare_fourier_autocorr_tempograms(mock_y, mock_sr)

            # Check that onset was computed
            mock_onset.assert_called_once_with(
                y=mock_y, sr=mock_sr, hop_length=512
            )

            # Check that Fourier tempogram was computed
            mock_fourier_tg.assert_called_once()

            # Check that autocorrelation tempogram was computed
            mock_autocorr_tg.assert_called_once()

            # Check result structure
            assert isinstance(result, dict)
            assert 'fourier_tempogram' in result
            assert 'fourier_magnitude' in result
            assert 'autocorr_tempogram' in result
            assert 'onset_envelope' in result

            # Check array content
            np.testing.assert_array_equal(result['fourier_tempogram'], mock_fourier_result)
            np.testing.assert_array_equal(result['autocorr_tempogram'], mock_autocorr_result)
            np.testing.assert_array_equal(result['onset_envelope'], mock_onset_env)

            # Check that magnitude is computed correctly
            expected_magnitude = np.abs(mock_fourier_result)
            np.testing.assert_array_almost_equal(result['fourier_magnitude'], expected_magnitude)

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.tempogram')
    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_compare_fourier_autocorr_with_provided_onset(self, mock_fourier_tg, mock_autocorr_tg):
        """Test compare_fourier_autocorr_tempograms with provided onset envelope."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset_env = np.random.rand(100)
        mock_fourier_result = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_autocorr_result = np.random.rand(384, 100)

        mock_fourier_tg.return_value = mock_fourier_result
        mock_autocorr_tg.return_value = mock_autocorr_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.compare_fourier_autocorr_tempograms(
                mock_y, mock_sr, onset_envelope=mock_onset_env
            )

            # Should use provided onset envelope
            np.testing.assert_array_equal(result['onset_envelope'], mock_onset_env)


class TestExtractFourierTempogramFeatures:
    """Test cases for extract_fourier_tempogram_features method."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_extract_fourier_tempogram_features_full(self, mock_fourier_tg):
        """Test extract_fourier_tempogram_features with all features enabled."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_fourier_result = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.extract_fourier_tempogram_features(
                mock_y, mock_sr,
                include_magnitude=True,
                include_phase=True,
                include_power=True,
                hop_length=256
            )

            # Check that fourier_tempogram was called
            mock_fourier_tg.assert_called_once_with(mock_y, mock_sr, hop_length=256)

            # Check result structure
            expected_features = 4  # fourier_tempogram + magnitude + phase + power
            assert len(result) == expected_features
            assert 'fourier_tempogram' in result
            assert 'fourier_magnitude' in result
            assert 'fourier_phase' in result
            assert 'fourier_power' in result

            # Check array content
            np.testing.assert_array_equal(result['fourier_tempogram'], mock_fourier_result)

            # Check derived features
            expected_magnitude = np.abs(mock_fourier_result)
            expected_phase = np.angle(mock_fourier_result)
            expected_power = np.abs(mock_fourier_result) ** 2

            np.testing.assert_array_almost_equal(result['fourier_magnitude'], expected_magnitude)
            np.testing.assert_array_almost_equal(result['fourier_phase'], expected_phase)
            np.testing.assert_array_almost_equal(result['fourier_power'], expected_power)

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_extract_fourier_tempogram_features_minimal(self, mock_fourier_tg):
        """Test extract_fourier_tempogram_features with minimal features."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_fourier_result = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.extract_fourier_tempogram_features(
                mock_y, mock_sr,
                include_magnitude=False,
                include_phase=False,
                include_power=False
            )

            # Should only have fourier_tempogram
            assert len(result) == 1
            assert 'fourier_tempogram' in result
            np.testing.assert_array_equal(result['fourier_tempogram'], mock_fourier_result)

    @patch('audio_analyzer.rhythm.fourier_tempogram.FourierTempogramExtractor.fourier_tempogram')
    def test_extract_fourier_tempogram_features_with_audio_path(self, mock_fourier_tg):
        """Test extract_fourier_tempogram_features with audio path."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_fourier_result = np.random.rand(193, 100) + 1j * np.random.rand(193, 100)
        mock_fourier_tg.return_value = mock_fourier_result

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()
            result = extractor.extract_fourier_tempogram_features(
                audio_path="test.wav",
                include_magnitude=False,
                include_phase=False,
                include_power=False
            )

            # Check that load_audio was called
            mock_loader.load_audio.assert_called_once_with("test.wav")

            # Check result
            assert 'fourier_tempogram' in result
            np.testing.assert_array_equal(result['fourier_tempogram'], mock_fourier_result)


class TestIntegration:
    """Integration tests with real audio files."""

    def test_fourier_tempogram_extraction_with_real_audio_file(self, sample_audio_files):
        """Test Fourier tempogram extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = FourierTempogramExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test basic Fourier tempogram
        fourier_tg = extractor.fourier_tempogram(y, sr)
        assert isinstance(fourier_tg, np.ndarray)
        assert fourier_tg.ndim == 2
        assert fourier_tg.dtype == np.complex64 or fourier_tg.dtype == np.complex128
        assert fourier_tg.shape[0] == 193  # Default win_length=384, so 384//2 + 1 = 193
        assert fourier_tg.shape[1] > 0  # Should have time frames

    def test_fourier_tempogram_magnitude_phase_power(self, sample_audio_files):
        """Test Fourier tempogram magnitude, phase, and power with real audio."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = FourierTempogramExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test magnitude
        magnitude = extractor.fourier_tempogram_magnitude(y=y, sr=sr)
        assert isinstance(magnitude, np.ndarray)
        assert magnitude.dtype in [np.float32, np.float64]
        assert np.all(magnitude >= 0)  # Magnitude should be non-negative

        # Test phase
        phase = extractor.fourier_tempogram_phase(y=y, sr=sr)
        assert isinstance(phase, np.ndarray)
        assert phase.dtype in [np.float32, np.float64]
        assert np.all(phase >= -np.pi) and np.all(phase <= np.pi)  # Phase in [-π, π]

        # Test power
        power = extractor.fourier_tempogram_power(y=y, sr=sr)
        assert isinstance(power, np.ndarray)
        assert power.dtype in [np.float32, np.float64]
        assert np.all(power >= 0)  # Power should be non-negative

    def test_fourier_tempogram_different_parameters(self, sample_audio_files):
        """Test Fourier tempogram extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = FourierTempogramExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different window lengths
        ft_384 = extractor.fourier_tempogram(y, sr, win_length=384)
        ft_256 = extractor.fourier_tempogram(y, sr, win_length=256)

        assert ft_384.shape[0] == 193  # 384//2 + 1
        assert ft_256.shape[0] == 129  # 256//2 + 1

        # Test with different hop lengths
        ft_hop_256 = extractor.fourier_tempogram(y, sr, hop_length=256)
        ft_hop_1024 = extractor.fourier_tempogram(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert ft_hop_256.shape[1] > ft_hop_1024.shape[1]

    def test_comprehensive_fourier_tempogram_features(self, sample_audio_files):
        """Test comprehensive Fourier tempogram feature extraction."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = FourierTempogramExtractor()

        # Test comprehensive feature extraction
        features = extractor.extract_fourier_tempogram_features(
            audio_path=audio_path,
            include_phase=True
        )

        assert isinstance(features, dict)
        assert 'fourier_tempogram' in features
        assert 'fourier_magnitude' in features
        assert 'fourier_phase' in features
        assert 'fourier_power' in features

        # Check data types and shapes
        assert isinstance(features['fourier_tempogram'], np.ndarray)
        assert isinstance(features['fourier_magnitude'], np.ndarray)
        assert isinstance(features['fourier_phase'], np.ndarray)
        assert isinstance(features['fourier_power'], np.ndarray)

        # All should have same shape
        base_shape = features['fourier_tempogram'].shape
        assert features['fourier_magnitude'].shape == base_shape
        assert features['fourier_phase'].shape == base_shape
        assert features['fourier_power'].shape == base_shape


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_fourier_result = np.random.rand(193, 100).astype(complex)

        with patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram') as mock_fourier_tg:
            mock_fourier_tg.return_value = mock_fourier_result

            with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = FourierTempogramExtractor()
                extractor.fourier_tempogram(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "Fourier tempogram features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_fourier_result.shape}" in mock_logger.info.call_args[0][0]


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.rhythm.fourier_tempogram.librosa.feature.fourier_tempogram')
    def test_fourier_tempogram_with_empty_audio(self, mock_fourier_tempogram):
        """Test fourier_tempogram with empty audio array."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_fourier_tempogram.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.rhythm.fourier_tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = FourierTempogramExtractor()

            with pytest.raises(Exception):
                extractor.fourier_tempogram(mock_y, mock_sr)

    def test_magnitude_phase_power_consistency(self):
        """Test that magnitude, phase, and power are consistent with each other."""
        # Create complex Fourier tempogram
        real_part = np.random.rand(193, 100)
        imag_part = np.random.rand(193, 100)
        complex_tg = real_part + 1j * imag_part

        extractor = FourierTempogramExtractor()

        magnitude = extractor.fourier_tempogram_magnitude(fourier_tempogram=complex_tg)
        phase = extractor.fourier_tempogram_phase(fourier_tempogram=complex_tg)
        power = extractor.fourier_tempogram_power(fourier_tempogram=complex_tg)

        # Check consistency
        expected_magnitude = np.sqrt(real_part**2 + imag_part**2)
        expected_phase = np.arctan2(imag_part, real_part)
        expected_power = expected_magnitude ** 2

        np.testing.assert_array_almost_equal(magnitude, expected_magnitude)
        np.testing.assert_array_almost_equal(phase, expected_phase)
        np.testing.assert_array_almost_equal(power, expected_power)

    def test_fourier_tempogram_single_frame(self):
        """Test Fourier tempogram with single time frame."""
        # This would typically occur with very short audio
        complex_tg = np.random.rand(193, 1) + 1j * np.random.rand(193, 1)

        extractor = FourierTempogramExtractor()

        magnitude = extractor.fourier_tempogram_magnitude(fourier_tempogram=complex_tg)
        phase = extractor.fourier_tempogram_phase(fourier_tempogram=complex_tg)
        power = extractor.fourier_tempogram_power(fourier_tempogram=complex_tg)

        # Should handle single frame gracefully
        assert magnitude.shape == (193, 1)
        assert phase.shape == (193, 1)
        assert power.shape == (193, 1)


if __name__ == "__main__":
    pytest.main([__file__])