"""
Unit tests for audio_analyzer/rhythm/tempogram_ratio.py

This module contains comprehensive tests for the TempogramRatioExtractor class,
including all tempogram ratio computation methods and error handling.
"""

import os
import pytest
import numpy as np
import scipy.stats
import logging
from unittest.mock import patch, MagicMock

# Import the module to test
from audio_analyzer.rhythm.tempogram_ratio import TempogramRatioExtractor


class TestTempogramRatioExtractorInitialization:
    """Test cases for TempogramRatioExtractor initialization."""

    def test_tempogram_ratio_extractor_initialization(self):
        """Test TempogramRatioExtractor initialization."""
        extractor = TempogramRatioExtractor()

        # Check that AudioLoader is initialized
        assert extractor._audio_loader is not None
        assert hasattr(extractor._audio_loader, 'load_audio')
        assert hasattr(extractor._audio_loader, 'get_audio_data')

    def test_default_factors(self):
        """Test that default factors are correctly defined."""
        extractor = TempogramRatioExtractor()

        # Check that DEFAULT_FACTORS is defined and has expected length
        assert hasattr(extractor, 'DEFAULT_FACTORS')
        assert len(extractor.DEFAULT_FACTORS) == 13  # As specified in librosa docs

        # Check some specific values
        assert extractor.DEFAULT_FACTORS[0] == 4.0  # Sixteenth note
        assert extractor.DEFAULT_FACTORS[3] == 2.0  # Eighth note
        assert extractor.DEFAULT_FACTORS[6] == 1.0  # Quarter note
        assert extractor.DEFAULT_FACTORS[9] == 0.5  # Half note
        assert extractor.DEFAULT_FACTORS[12] == 0.25  # Whole note


class TestTempogramRatioExtractorAudioHandling:
    """Test cases for audio loading and data handling."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader')
    def test_load_audio(self, mock_audio_loader_class):
        """Test load_audio method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.load_audio.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempogramRatioExtractor()
        y, sr = extractor.load_audio("test_audio.wav", mono=True)

        # Check that AudioLoader.load_audio was called correctly
        mock_loader.load_audio.assert_called_once_with("test_audio.wav", True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

    @patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader')
    def test_get_audio_data(self, mock_audio_loader_class):
        """Test _get_audio_data method."""
        # Setup mock
        mock_loader = MagicMock()
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
        mock_audio_loader_class.return_value = mock_loader

        extractor = TempogramRatioExtractor()
        y, sr = extractor._get_audio_data(mock_y, mock_sr)

        # Check that AudioLoader.get_audio_data was called correctly
        mock_loader.get_audio_data.assert_called_once_with(mock_y, mock_sr)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr


class TestTempogramRatioExtraction:
    """Test cases for tempogram_ratio method."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_default_parameters(self, mock_tempogram_ratio):
        """Test tempogram_ratio with default parameters."""
        # Setup mock data
        mock_y = np.random.rand(22050)  # 1 second at 22050 Hz
        mock_sr = 22050
        mock_tgr_result = np.random.rand(13, 100)  # Default 13 factors x n_frames
        mock_tempogram_ratio.return_value = mock_tgr_result

        # Setup extractor with mocked audio loader
        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.tempogram_ratio(mock_y, mock_sr)

            # Check that librosa was called with correct parameters
            mock_tempogram_ratio.assert_called_once()
            call_args = mock_tempogram_ratio.call_args[1]

            assert call_args['y'] is mock_y
            assert call_args['sr'] == mock_sr
            assert call_args['onset_envelope'] is None
            assert call_args['tg'] is None
            assert call_args['bpm'] is None
            assert call_args['hop_length'] == 512
            assert call_args['win_length'] == 384
            assert call_args['start_bpm'] == 120.0
            assert call_args['std_bpm'] == 1.0
            assert call_args['max_tempo'] == 320.0
            assert call_args['aggregate'] is None
            assert call_args['prior'] is None
            assert call_args['center'] == True
            assert call_args['window'] == 'hann'
            assert call_args['kind'] == 'linear'
            assert call_args['fill_value'] == 0.0
            assert call_args['norm'] == np.inf

            # Check that default factors were used
            np.testing.assert_array_equal(call_args['factors'], extractor.DEFAULT_FACTORS)

            # Check return value
            np.testing.assert_array_equal(result, mock_tgr_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_custom_parameters(self, mock_tempogram_ratio):
        """Test tempogram_ratio with custom parameters."""
        mock_y = np.random.rand(44100)
        mock_sr = 44100
        custom_factors = np.array([2.0, 1.0, 0.5])  # Custom factors
        mock_tgr_result = np.random.rand(3, 150)  # 3 factors x n_frames
        mock_tempogram_ratio.return_value = mock_tgr_result

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.tempogram_ratio(
                y=mock_y,
                sr=mock_sr,
                hop_length=256,
                win_length=256,
                start_bpm=140.0,
                std_bpm=2.0,
                max_tempo=200.0,
                factors=custom_factors,
                aggregate=np.mean,
                center=False,
                window='hamming',
                kind='cubic',
                fill_value=0.5,
                norm=2.0
            )

            # Check that librosa was called with custom parameters
            mock_tempogram_ratio.assert_called_once()
            call_args = mock_tempogram_ratio.call_args[1]

            assert call_args['hop_length'] == 256
            assert call_args['win_length'] == 256
            assert call_args['start_bpm'] == 140.0
            assert call_args['std_bpm'] == 2.0
            assert call_args['max_tempo'] == 200.0
            np.testing.assert_array_equal(call_args['factors'], custom_factors)
            assert call_args['aggregate'] is np.mean
            assert call_args['center'] == False
            assert call_args['window'] == 'hamming'
            assert call_args['kind'] == 'cubic'
            assert call_args['fill_value'] == 0.5
            assert call_args['norm'] == 2.0

            np.testing.assert_array_equal(result, mock_tgr_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_with_precomputed_data(self, mock_tempogram_ratio):
        """Test tempogram_ratio with pre-computed tempogram and BPM."""
        mock_tg = np.random.rand(384, 100)
        mock_bpm = np.random.rand(100) * 50 + 100  # BPM between 100-150
        mock_onset = np.random.rand(100)
        mock_tgr_result = np.random.rand(13, 100)
        mock_tempogram_ratio.return_value = mock_tgr_result

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            # For precomputed data, we don't need audio, just pass through the sr
            mock_loader.get_audio_data.return_value = (None, 22050)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.tempogram_ratio(
                tg=mock_tg, bpm=mock_bpm, onset_envelope=mock_onset, sr=22050
            )

            mock_tempogram_ratio.assert_called_once()
            call_args = mock_tempogram_ratio.call_args[1]

            np.testing.assert_array_equal(call_args['tg'], mock_tg)
            np.testing.assert_array_equal(call_args['bpm'], mock_bpm)
            np.testing.assert_array_equal(call_args['onset_envelope'], mock_onset)

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    @patch('audio_analyzer.rhythm.tempogram_ratio.logger')
    def test_tempogram_ratio_exception_handling(self, mock_logger, mock_tempogram_ratio):
        """Test tempogram_ratio exception handling."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tempogram_ratio.side_effect = Exception("Tempogram ratio computation failed")

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()

            with pytest.raises(Exception) as excinfo:
                extractor.tempogram_ratio(mock_y, mock_sr)

            assert "Tempogram ratio computation failed" in str(excinfo.value)
            mock_logger.error.assert_called_once()
            assert "Error computing tempogram ratio features" in mock_logger.error.call_args[0][0]

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_with_none_sr(self, mock_tempogram_ratio):
        """Test tempogram_ratio with None sampling rate (should use default)."""
        mock_tempogram_ratio.return_value = np.random.rand(13, 100)

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (np.random.rand(1000), None)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.tempogram_ratio()

            # Should use default sampling rate
            mock_tempogram_ratio.assert_called_once()
            call_args = mock_tempogram_ratio.call_args[1]
            assert call_args['sr'] == 22050  # Default fallback


class TestTempogramRatioFromTempogram:
    """Test cases for tempogram_ratio_from_tempogram method."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_from_tempogram(self, mock_tempogram_ratio):
        """Test tempogram_ratio_from_tempogram method."""
        mock_tg = np.random.rand(384, 200)
        mock_sr = 22050
        mock_tgr_result = np.random.rand(13, 150)
        mock_tempogram_ratio.return_value = mock_tgr_result

        extractor = TempogramRatioExtractor()
        result = extractor.tempogram_ratio_from_tempogram(mock_tg, mock_sr)

        # Check that librosa was called with y=None and provided tempogram
        mock_tempogram_ratio.assert_called_once()
        call_args = mock_tempogram_ratio.call_args[1]

        assert call_args['y'] is None
        assert call_args['sr'] == mock_sr
        np.testing.assert_array_equal(call_args['tg'], mock_tg)
        assert call_args['bpm'] is None
        assert call_args['hop_length'] == 512
        assert call_args['start_bpm'] == 120.0
        np.testing.assert_array_equal(call_args['factors'], extractor.DEFAULT_FACTORS)

        np.testing.assert_array_equal(result, mock_tgr_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_from_tempogram_custom_params(self, mock_tempogram_ratio):
        """Test tempogram_ratio_from_tempogram with custom parameters."""
        mock_tg = np.random.rand(256, 150)
        mock_sr = 44100
        mock_bpm = np.random.rand(150) * 40 + 100  # BPM between 100-140
        custom_factors = np.array([4.0, 2.0, 1.0, 0.5, 0.25])
        mock_tgr_result = np.random.rand(5, 120)
        mock_tempogram_ratio.return_value = mock_tgr_result

        extractor = TempogramRatioExtractor()
        result = extractor.tempogram_ratio_from_tempogram(
            mock_tg, mock_sr,
            bpm=mock_bpm,  # Fixed: should be bpm, not bmp
            hop_length=256,
            start_bpm=130.0,
            factors=custom_factors,
            aggregate=np.median,
            kind='quadratic'
        )

        mock_tempogram_ratio.assert_called_once()
        call_args = mock_tempogram_ratio.call_args[1]

        assert call_args['hop_length'] == 256
        assert call_args['start_bpm'] == 130.0  # Fixed: should be start_bpm
        np.testing.assert_array_equal(call_args['factors'], custom_factors)
        assert call_args['aggregate'] is np.median
        assert call_args['kind'] == 'quadratic'


class TestGlobalAndDynamicTempogramRatio:
    """Test cases for global and dynamic tempogram ratio methods."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.tempogram_ratio')
    def test_global_tempogram_ratio(self, mock_tgr):
        """Test global_tempogram_ratio method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_global_result = np.random.rand(13)  # Aggregated result
        mock_tgr.return_value = mock_global_result

        extractor = TempogramRatioExtractor()
        result = extractor.global_tempogram_ratio(mock_y, mock_sr, hop_length=256)

        # Check that tempogram_ratio was called with aggregate=np.mean
        mock_tgr.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            factors=None,
            hop_length=256,
            aggregate=np.mean
        )

        np.testing.assert_array_equal(result, mock_global_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.tempogram_ratio')
    def test_dynamic_tempogram_ratio(self, mock_tgr):
        """Test dynamic_tempogram_ratio method."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_dynamic_result = np.random.rand(13, 100)  # Non-aggregated result
        mock_tgr.return_value = mock_dynamic_result

        extractor = TempogramRatioExtractor()
        result = extractor.dynamic_tempogram_ratio(mock_y, mock_sr, start_bpm=140.0)  # Fixed: start_bpm

        # Check that tempogram_ratio was called with aggregate=None
        mock_tgr.assert_called_once_with(
            y=mock_y,
            sr=mock_sr,
            factors=None,
            start_bpm=140.0,
            aggregate=None
        )

        np.testing.assert_array_equal(result, mock_dynamic_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.tempogram_ratio')
    def test_global_dynamic_with_custom_factors(self, mock_tgr):
        """Test global and dynamic methods with custom factors."""
        custom_factors = np.array([2.0, 1.0, 0.5])
        mock_global_result = np.random.rand(3)
        mock_dynamic_result = np.random.rand(3, 100)

        extractor = TempogramRatioExtractor()

        # Test global with custom factors
        mock_tgr.return_value = mock_global_result
        global_result = extractor.global_tempogram_ratio(None, None, factors=custom_factors)

        mock_tgr.assert_called_with(
            y=None, sr=None, factors=custom_factors, aggregate=np.mean
        )
        np.testing.assert_array_equal(global_result, mock_global_result)

        # Test dynamic with custom factors
        mock_tgr.return_value = mock_dynamic_result
        dynamic_result = extractor.dynamic_tempogram_ratio(None, None, factors=custom_factors)

        # Check the most recent call
        assert mock_tgr.call_count == 2
        last_call_args = mock_tgr.call_args[1]
        assert last_call_args['aggregate'] is None
        np.testing.assert_array_equal(last_call_args['factors'], custom_factors)


class TestFactorDescriptions:
    """Test cases for get_factor_descriptions method."""

    def test_get_factor_descriptions_default(self):
        """Test get_factor_descriptions with default factors."""
        extractor = TempogramRatioExtractor()
        descriptions = extractor.get_factor_descriptions()

        assert len(descriptions) == 13  # Default number of factors
        assert descriptions[0] == "Sixteenth note"
        assert descriptions[3] == "Eighth note"
        assert descriptions[6] == "Quarter note"
        assert descriptions[9] == "Half note"
        assert descriptions[12] == "Whole note"

    def test_get_factor_descriptions_custom(self):
        """Test get_factor_descriptions with custom factors."""
        custom_factors = np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25])
        extractor = TempogramRatioExtractor()
        descriptions = extractor.get_factor_descriptions(custom_factors)

        assert len(descriptions) == 6

        # First factor (8.0) doesn't match any default, should get generic description
        assert "Factor 8.000" in descriptions[0]

        # Other factors that match defaults should get proper descriptions
        assert descriptions[1] == "Sixteenth note"  # 4.0
        assert descriptions[2] == "Eighth note"     # 2.0
        assert descriptions[3] == "Quarter note"    # 1.0
        assert descriptions[4] == "Half note"       # 0.5
        assert descriptions[5] == "Whole note"      # 0.25

    def test_get_factor_descriptions_mixed(self):
        """Test get_factor_descriptions with mix of default and custom factors."""
        mixed_factors = np.array([1.0, 0.5, 3.14159])  # quarter, half, custom
        extractor = TempogramRatioExtractor()
        descriptions = extractor.get_factor_descriptions(mixed_factors)

        assert len(descriptions) == 3
        assert descriptions[0] == "Quarter note"  # 1.0
        assert descriptions[1] == "Half note"     # 0.5
        assert "Factor 3.142" in descriptions[2]  # Custom factor


class TestTempogramRatioStatistics:
    """Test cases for tempogram_ratio_statistics method."""

    def test_tempogram_ratio_statistics_default_axis(self):
        """Test tempogram_ratio_statistics with default axis (time axis)."""
        mock_tgr = np.random.rand(13, 100)  # 13 factors x 100 frames

        extractor = TempogramRatioExtractor()
        result = extractor.tempogram_ratio_statistics(mock_tgr)

        # Check result structure
        assert isinstance(result, dict)
        assert 'mean' in result
        assert 'std' in result
        assert 'max' in result
        assert 'min' in result
        assert 'argmax' in result

        # Check shapes (should be along axis 1, so result shape is (13,))
        assert result['mean'].shape == (13,)
        assert result['std'].shape == (13,)
        assert result['max'].shape == (13,)
        assert result['min'].shape == (13,)
        assert result['argmax'].shape == (13,)

        # Check that argmax values are valid indices
        assert np.all(result['argmax'] < 100)
        assert np.all(result['argmax'] >= 0)

    def test_tempogram_ratio_statistics_factor_axis(self):
        """Test tempogram_ratio_statistics along factor axis."""
        mock_tgr = np.random.rand(13, 100)  # 13 factors x 100 frames

        extractor = TempogramRatioExtractor()
        result = extractor.tempogram_ratio_statistics(mock_tgr, axis=0)

        # Check shapes (should be along axis 0, so result shape is (100,))
        assert result['mean'].shape == (100,)
        assert result['std'].shape == (100,)
        assert result['max'].shape == (100,)
        assert result['min'].shape == (100,)
        assert result['argmax'].shape == (100,)

        # Check that argmax values are valid indices
        assert np.all(result['argmax'] < 13)
        assert np.all(result['argmax'] >= 0)

    def test_tempogram_ratio_statistics_exception_handling(self):
        """Test tempogram_ratio_statistics exception handling."""
        # Invalid input that should cause an error
        invalid_tgr = None

        extractor = TempogramRatioExtractor()

        with pytest.raises(Exception):
            extractor.tempogram_ratio_statistics(invalid_tgr)  # type: ignore


class TestExtractTempogramRatioFeatures:
    """Test cases for extract_tempogram_ratio_features method."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.tempogram_ratio_statistics')
    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.dynamic_tempogram_ratio')
    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.global_tempogram_ratio')
    def test_extract_tempogram_ratio_features_full(self, mock_global, mock_dynamic, mock_stats):
        """Test extract_tempogram_ratio_features with all features enabled."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050

        mock_global_result = np.random.rand(13)
        mock_dynamic_result = np.random.rand(13, 100)
        mock_statistics = {
            'mean': np.random.rand(13),
            'std': np.random.rand(13),
            'max': np.random.rand(13),
            'min': np.random.rand(13),
            'argmax': np.random.randint(0, 100, 13)
        }

        mock_global.return_value = mock_global_result
        mock_dynamic.return_value = mock_dynamic_result
        mock_stats.return_value = mock_statistics

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.extract_tempogram_ratio_features(
                mock_y, mock_sr,
                include_global=True,
                include_dynamic=True,
                include_statistics=True,
                hop_length=256
            )

            # Check that all methods were called
            mock_global.assert_called_once()
            mock_dynamic.assert_called_once()
            mock_stats.assert_called_once_with(mock_dynamic_result)

            # Check result structure
            expected_features = 2 + len(mock_statistics)  # global + dynamic + stats
            assert len(result) == expected_features
            assert 'global_tempogram_ratio' in result
            assert 'dynamic_tempogram_ratio' in result

            for stat_name in mock_statistics.keys():
                assert f'tgr_{stat_name}' in result

            # Check array content
            np.testing.assert_array_equal(result['global_tempogram_ratio'], mock_global_result)
            np.testing.assert_array_equal(result['dynamic_tempogram_ratio'], mock_dynamic_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.global_tempogram_ratio')
    def test_extract_tempogram_ratio_features_minimal(self, mock_global):
        """Test extract_tempogram_ratio_features with minimal features."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_global_result = np.random.rand(13)
        mock_global.return_value = mock_global_result

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.extract_tempogram_ratio_features(
                mock_y, mock_sr,
                include_global=True,
                include_dynamic=False,
                include_statistics=False
            )

            # Should only have global features
            assert len(result) == 1
            assert 'global_tempogram_ratio' in result
            np.testing.assert_array_equal(result['global_tempogram_ratio'], mock_global_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.global_tempogram_ratio')
    def test_extract_tempogram_ratio_features_with_audio_path(self, mock_global):
        """Test extract_tempogram_ratio_features with audio path."""
        mock_y = np.random.rand(22050)
        mock_sr = 22050
        mock_global_result = np.random.rand(13)
        mock_global.return_value = mock_global_result

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.load_audio.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.extract_tempogram_ratio_features(
                audio_path="test.wav",
                include_global=True,
                include_dynamic=False,
                include_statistics=False
            )

            # Check that load_audio was called
            mock_loader.load_audio.assert_called_once_with("test.wav")

            # Check result
            assert 'global_tempogram_ratio' in result
            np.testing.assert_array_equal(result['global_tempogram_ratio'], mock_global_result)

    @patch('audio_analyzer.rhythm.tempogram_ratio.TempogramRatioExtractor.global_tempogram_ratio')
    def test_extract_tempogram_ratio_features_with_custom_factors(self, mock_global):
        """Test extract_tempogram_ratio_features with custom factors."""
        custom_factors = np.array([2.0, 1.0, 0.5])
        mock_global_result = np.random.rand(3)
        mock_global.return_value = mock_global_result

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (np.random.rand(1000), 22050)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()
            result = extractor.extract_tempogram_ratio_features(
                factors=custom_factors,
                include_dynamic=False,
                include_statistics=False
            )

            # Check that custom factors were passed
            mock_global.assert_called_once()
            call_args = mock_global.call_args[1]
            np.testing.assert_array_equal(call_args['factors'], custom_factors)


class TestIntegration:
    """Integration tests with real audio files."""

    def test_tempogram_ratio_extraction_with_real_audio_file(self, sample_audio_files):
        """Test tempogram ratio extraction with a real audio file."""
        # Skip if no audio files available
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        # Use first available audio file
        audio_path = list(sample_audio_files.values())[0]

        extractor = TempogramRatioExtractor()

        # Load audio
        y, sr = extractor.load_audio(audio_path)

        # Test global tempogram ratio
        global_tgr = extractor.global_tempogram_ratio(y, sr)
        assert isinstance(global_tgr, np.ndarray)
        assert global_tgr.ndim == 1
        assert global_tgr.shape[0] == 13  # Default number of factors
        assert np.all(global_tgr >= 0)  # Should be non-negative

        # Test dynamic tempogram ratio
        dynamic_tgr = extractor.dynamic_tempogram_ratio(y, sr)
        assert isinstance(dynamic_tgr, np.ndarray)
        assert dynamic_tgr.ndim == 2
        assert dynamic_tgr.shape[0] == 13  # Default number of factors
        assert dynamic_tgr.shape[1] > 0  # Should have time frames
        # Tempogram ratios should be mostly non-negative, but may have small negative values due to numerical precision
        assert np.all(dynamic_tgr >= -1e-10)  # Allow for small numerical errors

    def test_tempogram_ratio_different_parameters(self, sample_audio_files):
        """Test tempogram ratio extraction with different parameters."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempogramRatioExtractor()
        y, sr = extractor.load_audio(audio_path)

        # Test with custom factors
        custom_factors = np.array([4.0, 2.0, 1.0, 0.5, 0.25])
        custom_tgr = extractor.global_tempogram_ratio(y, sr, factors=custom_factors)
        assert custom_tgr.shape[0] == 5  # Custom number of factors

        # Test with different hop lengths
        tgr_hop_256 = extractor.dynamic_tempogram_ratio(y, sr, hop_length=256)
        tgr_hop_1024 = extractor.dynamic_tempogram_ratio(y, sr, hop_length=1024)

        # More frames with smaller hop length
        assert tgr_hop_256.shape[1] > tgr_hop_1024.shape[1]

    def test_comprehensive_tempogram_ratio_features(self, sample_audio_files):
        """Test comprehensive tempogram ratio feature extraction."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        audio_path = list(sample_audio_files.values())[0]
        extractor = TempogramRatioExtractor()

        # Test comprehensive feature extraction
        features = extractor.extract_tempogram_ratio_features(audio_path=audio_path)

        assert isinstance(features, dict)
        assert 'global_tempogram_ratio' in features
        assert 'dynamic_tempogram_ratio' in features

        # Check that we have statistics
        stat_keys = ['tgr_mean', 'tgr_std', 'tgr_max', 'tgr_min', 'tgr_argmax']
        for key in stat_keys:
            assert key in features

        # Check data types and shapes
        assert isinstance(features['global_tempogram_ratio'], np.ndarray)
        assert isinstance(features['dynamic_tempogram_ratio'], np.ndarray)
        assert features['global_tempogram_ratio'].ndim == 1
        assert features['dynamic_tempogram_ratio'].ndim == 2

    def test_factor_descriptions_integration(self, sample_audio_files):
        """Test factor descriptions with real audio."""
        if not sample_audio_files:
            pytest.skip("No sample audio files available for testing")

        extractor = TempogramRatioExtractor()

        # Test default descriptions
        descriptions = extractor.get_factor_descriptions()
        assert len(descriptions) == 13
        assert all(isinstance(desc, str) for desc in descriptions)

        # Test custom factor descriptions
        custom_factors = np.array([2.0, 1.0, 0.5])
        custom_descriptions = extractor.get_factor_descriptions(custom_factors)
        assert len(custom_descriptions) == 3
        assert "Eighth note" in custom_descriptions[0]
        assert "Quarter note" in custom_descriptions[1]
        assert "Half note" in custom_descriptions[2]


class TestLogging:
    """Test logging functionality."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.logger')
    def test_successful_computation_logging(self, mock_logger):
        """Test that successful computations are logged."""
        mock_y = np.random.rand(1000)
        mock_sr = 44100
        mock_tgr_result = np.random.rand(13, 100)

        with patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio') as mock_tgr:
            mock_tgr.return_value = mock_tgr_result

            with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
                mock_loader_class.return_value = mock_loader

                extractor = TempogramRatioExtractor()
                extractor.tempogram_ratio(mock_y, mock_sr)

                # Check info logging
                mock_logger.info.assert_called_once()
                assert "Tempogram ratio features computed" in mock_logger.info.call_args[0][0]
                assert f"shape {mock_tgr_result.shape}" in mock_logger.info.call_args[0][0]


class TestEdgeCases:
    """Test edge cases and parameter validation."""

    @patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio')
    def test_tempogram_ratio_with_empty_audio(self, mock_tempogram_ratio):
        """Test tempogram_ratio with empty audio array."""
        mock_y = np.array([])
        mock_sr = 44100
        mock_tempogram_ratio.side_effect = Exception("Empty audio")

        with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
            mock_loader = MagicMock()
            mock_loader.get_audio_data.return_value = (mock_y, mock_sr)
            mock_loader_class.return_value = mock_loader

            extractor = TempogramRatioExtractor()

            with pytest.raises(Exception):
                extractor.tempogram_ratio(mock_y, mock_sr)

    def test_tempogram_ratio_statistics_with_single_frame(self):
        """Test tempogram_ratio_statistics with single time frame."""
        mock_tgr = np.random.rand(13, 1)  # Single frame

        extractor = TempogramRatioExtractor()
        result = extractor.tempogram_ratio_statistics(mock_tgr)

        # Should handle single frame gracefully
        assert result['mean'].shape == (13,)
        assert result['std'].shape == (13,)
        assert np.all(result['std'] == 0.0)  # Standard deviation should be 0

    def test_get_factor_descriptions_empty_array(self):
        """Test get_factor_descriptions with empty factor array."""
        empty_factors = np.array([])

        extractor = TempogramRatioExtractor()
        descriptions = extractor.get_factor_descriptions(empty_factors)

        assert len(descriptions) == 0
        assert isinstance(descriptions, list)

    def test_tempogram_ratio_with_prior_distribution(self):
        """Test tempogram_ratio with custom prior distribution."""
        with patch('audio_analyzer.rhythm.tempogram_ratio.librosa.feature.tempogram_ratio') as mock_tgr:
            mock_tgr.return_value = np.random.rand(13, 100)

            with patch('audio_analyzer.rhythm.tempogram_ratio.AudioLoader') as mock_loader_class:
                mock_loader = MagicMock()
                mock_loader.get_audio_data.return_value = (np.random.rand(1000), 22050)
                mock_loader_class.return_value = mock_loader

                prior = scipy.stats.uniform(60, 180)  # uniform over 60-240 BPM
                extractor = TempogramRatioExtractor()
                result = extractor.tempogram_ratio(prior=prior)  # type: ignore

                # Check that prior was passed
                mock_tgr.assert_called_once()
                call_args = mock_tgr.call_args[1]
                assert call_args['prior'] is prior


if __name__ == "__main__":
    pytest.main([__file__])