"""
Unit tests for audio_analyzer/rhythm/tempogram.py

This module contains comprehensive tests for the TempogramExtractor class,
including all tempogram computation methods and error handling.
"""

import os
import pytest
import numpy as np
import logging
from unittest.mock import patch, MagicMock

# Import the module to test
from audio_analyzer.rhythm.tempogram import TempogramExtractor


class TestTempogramExtractorInitialization:
    """Test cases for TempogramExtractor initialization."""

    def test_tempogram_extractor_initialization(self):
        """Test TempogramExtractor initialization."""
        extractor = TempogramExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')


class TestTempogramExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.rhythm.tempogram.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempogramExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.rhythm.tempogram.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempogramExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestTempogramExtraction:
    """Test cases for tempogram method."""

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_default_parameters(self, mock_tempogram):
        """Test tempogram with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_sr = 22050
        mock_tempogram_result = np.random.rand(384, 100)  # win_length x n_frames
        mock_tempogram.return_value = mock_tempogram_result

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.tempogram(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_tempogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                hop_length=512,
                win_length=384,
                center=True,
                window='hann',
                norm=np.inf
            )

            # Check return value
            np.testing.assert_array_equal(result, mock_tempogram_result)

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_custom_parameters(self, mock_tempogram):
        """Test tempogram with custom parameters."""
        mock_y = np.random.rand(44100)
        mock_sr = 44100
        mock_tempogram_result = np.random.rand(192, 150)  # Custom win_length x n_frames
        mock_tempogram.return_value = mock_tempogram_result

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.tempogram(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                win_length=192,
                center=False,
                window='hamming',
                norm=2.0
            )

            # Check that librosa was called with custom parameters
            mock_tempogram.assert_called_once_with(
                y=mock_y,
                sr=mock_sr,
                onset_envelope=None,
                hop_length=256,
                win_length=192,
                center=False,
                window='hamming',
                norm=2.0
            )

            np.testing.assert_array_equal(result, mock_tempogram_result)

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_with_onset_envelope(self, mock_tempogram):
        """Test tempogram with pre-computed onset envelope."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset = np.random.rand(100)
        mock_tempogram_result = np.random.rand(384, 100)
        mock_tempogram.return_value = mock_tempogram_result

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.tempogram(
                y=mock_y, sr=mock_sr, onset_envelope=mock_onset
            )

            mock_tempogram.assert_called_once()
            call_args = mock_tempogram.call_args[1]
            assert 'onset_envelope' in call_args
            np.testing.assert_array_equal(call_args['onset_envelope'], mock_onset)

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    @patch('audio_analyzer.rhythm.tempogram.logger')
    def test_tempogram_exception_handling(self, mock_logger, mock_tempogram):
        """Test tempogram exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tempogram.side_effect = Exception("Tempogram computation failed")

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.tempogram(mock_y, mock_sr)

            assert "Tempogram computation failed" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing tempogram features" in mock_logger.error.call_args[0][0]

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_with_none_sr(self, mock_tempogram):
        """Test tempogram with None sampling rate (should use default)."""
        mock_tempogram.return_value = np.random.rand(384, 100)

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (np.random.rand(1000), None)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.tempogram()

            # Should use default sampling rate
            mock_tempogram.assert_called_once()
            call_args = mock_tempogram.call_args[1]
            assert call_args['sr'] == 22050  # Default fallback


class TestTempogramFromOnset:
    """Test cases for tempogram_from_onset method."""

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_from_onset(self, mock_tempogram):
        """Test tempogram_from_onset method."""
        mock_onset = np.random.rand(200)
        mock_sr = 22050
        mock_tempogram_result = np.random.rand(384, 150)
        mock_tempogram.return_value = mock_tempogram_result

        extractor = TempogramExtractor()
        result = extractor.tempogram_from_onset(mock_onset, mock_sr)

        # Check that librosa was called with y=None and provided onset
        mock_tempogram.assert_called_once_with(
            y=None,
            sr=mock_sr,
            onset_envelope=mock_onset,
            hop_length=512,
            win_length=384,
            center=True,
            window='hann',
            norm=np.inf
        )

        np.testing.assert_array_equal(result, mock_tempogram_result)

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_from_onset_custom_params(self, mock_tempogram):
        """Test tempogram_from_onset with custom parameters."""
        mock_onset = np.random.rand(150)
        mock_sr = 44100
        mock_tempogram_result = np.random.rand(256, 120)
        mock_tempogram.return_value = mock_tempogram_result

        extractor = TempogramExtractor()
        result = extractor.tempogram_from_onset(
            mock_onset, mock_sr,
            hop_length=256,
            win_length=256,
            center=False,
            window='blackman'
        )

        mock_tempogram.assert_called_once_with(
            y=None,
            sr=mock_sr,
            onset_envelope=mock_onset,
            hop_length=256,
            win_length=256,
            center=False,
            window='blackman',
            norm=np.inf
        )

        np.testing.assert_array_equal(result, mock_tempogram_result)


class TestTempogramStatistics:
    """Test cases for tempogram_statistics method."""

    def test_tempogram_statistics_default_axis(self):
        """Test tempogram_statistics with default axis (lag axis)."""
        mock_tempogram = np.random.rand(384, 100)

        extractor = TempogramExtractor()
        result = extractor.tempogram_statistics(mock_tempogram)

        # Check result structure
        assert isinstance(result, dict)
        assert 'mean' in result
        assert 'std' in result
        assert 'max' in result
        assert 'argmax' in result

        # Check shapes (should be along axis 0, so result shape is (100,))
        assert result['mean'].shape == (100,)
        assert result['std'].shape == (100,)
        assert result['max'].shape == (100,)
        assert result['argmax'].shape == (100,)

        # Check that argmax values are valid indices
        assert np.all(result['argmax'] < 384)
        assert np.all(result['argmax'] >= 0)

    def test_tempogram_statistics_time_axis(self):
        """Test tempogram_statistics along time axis."""
        mock_tempogram = np.random.rand(384, 100)

        extractor = TempogramExtractor()
        result = extractor.tempogram_statistics(mock_tempogram, axis=1)

        # Check shapes (should be along axis 1, so result shape is (384,))
        assert result['mean'].shape == (384,)
        assert result['std'].shape == (384,)
        assert result['max'].shape == (384,)
        assert result['argmax'].shape == (384,)

        # Check that argmax values are valid indices
        assert np.all(result['argmax'] < 100)
        assert np.all(result['argmax'] >= 0)

    def test_tempogram_statistics_exception_handling(self):
        """Test tempogram_statistics exception handling."""
        # Invalid input that should cause an error
        invalid_tempogram = None

        extractor = TempogramExtractor()

        with pytest.raises(Exception):
            extractor.tempogram_statistics(invalid_tempogram)  # type: ignore


class TestGlobalTempogram:
    """Test cases for global_tempogram method."""

    @patch('audio_analyzer.rhythm.tempogram.librosa.util.normalize')
    @patch('audio_analyzer.rhythm.tempogram.librosa.autocorrelate')
    @patch('audio_analyzer.rhythm.tempogram.librosa.onset.onset_strength')
    def test_global_tempogram_from_audio(self, mock_onset, mock_autocorr, mock_normalize):
        """Test global_tempogram computed from audio."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset_env = np.random.rand(100)
        mock_autocorr_result = np.random.rand(384)
        mock_normalized = np.random.rand(384)

        mock_onset.return_value = mock_onset_env
        mock_autocorr.return_value = mock_autocorr_result
        mock_normalize.return_value = mock_normalized

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.global_tempogram(mock_y, mock_sr)

            # Check that onset strength was computed
            mock_onset.assert_called_once_with(
                y=mock_y, sr=mock_sr, hop_length=512
            )

            # Check that autocorrelation was computed
            mock_autocorr.assert_called_once_with(mock_onset_env, max_size=384)

            # Check that normalization was applied
            mock_normalize.assert_called_once_with(mock_autocorr_result)

            np.testing.assert_array_equal(result, mock_normalized)

    @patch('audio_analyzer.rhythm.tempogram.librosa.util.normalize')
    @patch('audio_analyzer.rhythm.tempogram.librosa.autocorrelate')
    def test_global_tempogram_from_onset(self, mock_autocorr, mock_normalize):
        """Test global_tempogram with pre-computed onset envelope."""
        mock_onset_env = np.random.rand(100)
        mock_autocorr_result = np.random.rand(256)
        mock_normalized = np.random.rand(256)

        mock_autocorr.return_value = mock_autocorr_result
        mock_normalize.return_value = mock_normalized

        extractor = TempogramExtractor()
        result = extractor.global_tempogram(
            onset_envelope=mock_onset_env, hop_length=256, max_size=256
        )

        # Check that autocorrelation was computed with custom max_size
        mock_autocorr.assert_called_once_with(mock_onset_env, max_size=256)
        mock_normalize.assert_called_once_with(mock_autocorr_result)

        np.testing.assert_array_equal(result, mock_normalized)


class TestExtractTempogramFeatures:
    """Test cases for extract_tempogram_features method."""

    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.global_tempogram')
    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram_statistics')
    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram')
    def test_extract_tempogram_features_full(self, mock_tg, mock_stats, mock_global):
        """Test extract_tempogram_features with all features enabled."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050

        mock_tempogram = np.random.rand(384, 100)
        mock_statistics = {
            'mean': np.random.rand(100),
            'std': np.random.rand(100),
            'max': np.random.rand(100),
            'argmax': np.random.randint(0, 384, 100)
        }
        mock_global_ac = np.random.rand(384)

        mock_tg.return_value = mock_tempogram
        mock_stats.return_value = mock_statistics
        mock_global.return_value = mock_global_ac

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.extract_tempogram_features(
                mock_y, mock_sr,
                include_statistics=True,
                include_global=True,
                hop_length=256
            )

            # Check that all methods were called
            mock_tg.assert_called_once_with(mock_y, mock_sr, hop_length=256)
            mock_stats.assert_called_once_with(mock_tempogram)
            mock_global.assert_called_once_with(mock_y, mock_sr, hop_length=256)

            # Check result structure
            expected_features = 1 + len(mock_statistics) + 1  # tempogram + stats + global
            assert len(result) == expected_features
            assert 'tempogram' in result
            assert 'global_autocorr' in result
            for stat_name in mock_statistics.keys():
                assert f'tempogram_{stat_name}' in result

    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram')
    def test_extract_tempogram_features_minimal(self, mock_tg):
        """Test extract_tempogram_features with minimal features."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_tempogram = np.random.rand(384, 100)
        mock_tg.return_value = mock_tempogram

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.extract_tempogram_features(
                mock_y, mock_sr,
                include_statistics=False,
                include_global=False
            )

            # Should only have tempogram
            assert len(result) == 1
            assert 'tempogram' in result
            np.testing.assert_array_equal(result['tempogram'], mock_tempogram)

    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram')
    def test_extract_tempogram_features_with_audio_path(self, mock_tg):
        """Test extract_tempogram_features with audio path."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_tempogram = np.random.rand(384, 100)
        mock_tg.return_value = mock_tempogram

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.extract_tempogram_features(
                audio_path="test.wav",
                include_statistics=False,
                include_global=False
            )

            # Check that load_audio was called
            mock_loader.load_audio.assert_called_once_with("test.wav")

            # Check result
            assert 'tempogram' in result
            np.testing.assert_array_equal(result['tempogram'], mock_tempogram)


class TestCompareLocalGlobalTempogram:
    """Test cases for compare_local_global_tempogram method."""

    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.global_tempogram')
    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram')
    @patch('audio_analyzer.rhythm.tempogram.librosa.onset.onset_strength')
    def test_compare_local_global_tempogram(self, mock_onset, mock_tempogram, mock_global):
        """Test compare_local_global_tempogram method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset_env = np.random.rand(100)
        mock_local_tg = np.random.rand(384, 100)
        mock_global_ac = np.random.rand(384)

        mock_onset.return_value = mock_onset_env
        mock_tempogram.return_value = mock_local_tg
        mock_global.return_value = mock_global_ac

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.compare_local_global_tempogram(mock_y, mock_sr)

            # Check that onset was computed
            mock_onset.assert_called_once_with(
                y=mock_y, sr=mock_sr, hop_length=512
            )

            # Check that local tempogram was computed
            mock_tempogram.assert_called_once()

            # Check that global tempogram was computed
            mock_global.assert_called_once()

            # Check result structure
            assert isinstance(result, dict)
            assert 'local_tempogram' in result
            assert 'global_autocorr' in result
            assert 'mean_local' in result
            assert 'onset_envelope' in result

            # Check array shapes and content
            np.testing.assert_array_equal(result['local_tempogram'], mock_local_tg)
            np.testing.assert_array_equal(result['global_autocorr'], mock_global_ac)
            np.testing.assert_array_equal(result['onset_envelope'], mock_onset_env)
            assert result['mean_local'].shape == (384,)  # Mean along time axis

    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.global_tempogram')
    @patch('audio_analyzer.rhythm.tempogram.TempogramExtractor.tempogram')
    def test_compare_local_global_with_provided_onset(self, mock_tempogram, mock_global):
        """Test compare_local_global_tempogram with provided onset envelope."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_onset_env = np.random.rand(100)
        mock_local_tg = np.random.rand(384, 100)
        mock_global_ac = np.random.rand(384)

        mock_tempogram.return_value = mock_local_tg
        mock_global.return_value = mock_global_ac

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()
            result = extractor.compare_local_global_tempogram(
                mock_y, mock_sr, onset_envelope=mock_onset_env
            )

            # Should use provided onset envelope
            np.testing.assert_array_equal(result['onset_envelope'], mock_onset_env)


class TestIntegration:
    """Integration tests with real audio files."""

    def test_tempogram_extraction_with_real_audio_file(self, sample_audio_files):
        """Test tempogram extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = TempogramExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test basic tempogram
        tempogram = extractor.tempogram(y, sr)
        assert isinstance(tempogram, np.ndarray)
        assert tempogram.ndim == 2
        assert tempogram.shape[0] == 384  # Default win_length
        assert tempogram.shape[1] > 0  # Should have time frames

    def test_tempogram_extraction_different_parameters(self, sample_audio_files):
        """Test tempogram extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempogramExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with different window lengths
        tg_384 = extractor.tempogram(y, sr, win_length=384)
        tg_256 = extractor.tempogram(y, sr, win_length=256)

        assert tg_384.shape[0] == 384
        assert tg_256.shape[0] == 256

        # Test with different hop lengths
        tg_hop_256 = extractor.tempogram(y, sr, hop_length=256)
        tg_hop_1024 = extractor.tempogram(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert tg_hop_256.shape[1] > tg_hop_1024.shape[1]

    def test_comprehensive_tempogram_features(self, sample_audio_files):
        """Test comprehensive tempogram feature extraction."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempogramExtractor()

        # Test comprehensive feature extraction
        features = extractor.extract_tempogram_features(audio_path=audio_path)

        assert isinstance(features, dict)
        assert 'tempogram' in features
        assert 'global_autocorr' in features

        # Check that we have statistics
        stat_keys = ['tempogram_mean', 'tempogram_std', 'tempogram_max', 'tempogram_argmax']
        for key in stat_keys:
            assert key in features

        # Check data types and shapes
        assert isinstance(features['tempogram'], np.ndarray)
        assert isinstance(features['global_autocorr'], np.ndarray)
        assert features['tempogram'].ndim == 2
        assert features['global_autocorr'].ndim == 1


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.rhythm.tempogram.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tempogram_result = np.random.rand(384, 100)

        with patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram') as mock_tempogram:
            mock_tempogram.return_value = mock_tempogram_result

            with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = TempogramExtractor()
                extractor.tempogram(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "Tempogram features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_tempogram_result.shape}" in mock_logger.info.call_args[0][0]


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.rhythm.tempogram.librosa.feature.tempogram')
    def test_tempogram_with_empty_audio(self, mock_tempogram):
        """Test tempogram with empty audio array."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_tempogram.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.rhythm.tempogram.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramExtractor()

            with pytest.raises(Exception):
                extractor.tempogram(mock_y, mock_sr)

    def test_tempogram_statistics_with_single_frame(self):
        """Test tempogram_statistics with single time frame."""
        mock_tempogram = np.random.rand(384, 1)  # Single frame

        extractor = TempogramExtractor()
        result = extractor.tempogram_statistics(mock_tempogram)

        # Should handle single frame gracefully
        assert result['mean'].shape == (1,)
        assert result['std'].shape == (1,)
        # For single frame along axis 0 (lag axis), std is computed across 384 values, not 0
        assert result['std'][0] >= 0.0  # Standard deviation should be non-negative


if __name__ == "__main__":
    pytest.main([__file__])