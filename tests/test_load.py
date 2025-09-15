"""
Unit tests for audio_analyzer/tools/load.py

This module contains comprehensive tests for the audio loading functionality,
including the standalone functions and AudioLoader class.
"""
import os
import pytest
import numpy as np
import tempfile
from unittest.mock import patch, MagicMock
from typing import Tuple

# Import the modules to test
from audio_analyzer.tools.load import load_audio, validate_audio_data, AudioLoader


class TestLoadAudio:
    """Test cases for the load_audio function."""

    def test_load_audio_with_valid_file(self):
        """Test loading a valid audio file."""
        # Use one of the existing audio files
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        y, sr = load_audio(audio_path)

        # Check return types
        assert isinstance(y, np.ndarray)
        assert isinstance(sr, int)

        # Check basic properties
        assert len(y.shape) == 1  # Should be 1D array for mono
        assert sr > 0
        assert len(y) > 0

    def test_load_audio_with_flac_file(self):
        """Test loading a FLAC audio file."""
        audio_path = "extra/music/paranoid_android.flac"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        y, sr = load_audio(audio_path)

        # Check return types
        assert isinstance(y, np.ndarray)
        assert isinstance(sr, int)

        # Check basic properties
        assert len(y.shape) == 1  # Should be 1D array for mono
        assert sr > 0
        assert len(y) > 0

    def test_load_audio_mono_false(self):
        """Test loading audio with mono=False."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        y, sr = load_audio(audio_path, mono=False)

        # Check return types
        assert isinstance(y, np.ndarray)
        assert isinstance(sr, int)

        # For stereo, could be 1D or 2D depending on the file
        assert y.ndim >= 1
        assert sr > 0
        assert len(y) > 0

    def test_load_audio_nonexistent_file(self):
        """Test loading a non-existent audio file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError) as excinfo:
            load_audio("nonexistent_audio_file.wav")

        assert "Audio file not found" in str(excinfo.value)
        assert "nonexistent_audio_file.wav" in str(excinfo.value)

    @patch('audio_analyzer.tools.load.librosa.load')
    def test_load_audio_librosa_exception(self, mock_librosa_load):
        """Test that exceptions from librosa are properly handled."""
        # Mock librosa.load to raise an exception
        mock_librosa_load.side_effect = Exception("Librosa loading error")

        # Create a temporary valid file path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = tmp_file.name

        try:
            with pytest.raises(Exception) as excinfo:
                load_audio(tmp_path)

            assert "Librosa loading error" in str(excinfo.value)
        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @patch('audio_analyzer.tools.load.librosa.load')
    @patch('audio_analyzer.tools.load.os.path.exists')
    def test_load_audio_successful_call(self, mock_exists, mock_librosa_load):
        """Test successful audio loading with mocked librosa."""
        # Mock file existence
        mock_exists.return_value = True

        # Mock librosa.load return values
        mock_y = np.array([1.0, 2.0, 3.0, 4.0])
        mock_sr = 44100
        mock_librosa_load.return_value = (mock_y, mock_sr)

        y, sr = load_audio("test_audio.wav")

        # Check that librosa.load was called with correct parameters
        mock_librosa_load.assert_called_once_with("test_audio.wav", sr=None, mono=True)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr
        assert isinstance(sr, int)


class TestValidateAudioData:
    """Test cases for the validate_audio_data function."""

    def test_validate_audio_data_primary_values(self):
        """Test validation with primary y and sr values."""
        y_primary = np.array([1.0, 2.0, 3.0])
        sr_primary = 44100

        y_result, sr_result = validate_audio_data(y=y_primary, sr=sr_primary)

        np.testing.assert_array_equal(y_result, y_primary)
        assert sr_result == sr_primary

    def test_validate_audio_data_fallback_values(self):
        """Test validation with fallback values when primary is None."""
        y_fallback = np.array([4.0, 5.0, 6.0])
        sr_fallback = 22050

        y_result, sr_result = validate_audio_data(
            y=None, sr=None,
            fallback_y=y_fallback, fallback_sr=sr_fallback
        )

        np.testing.assert_array_equal(y_result, y_fallback)
        assert sr_result == sr_fallback

    def test_validate_audio_data_primary_over_fallback(self):
        """Test that primary values take precedence over fallback."""
        y_primary = np.array([1.0, 2.0, 3.0])
        sr_primary = 44100
        y_fallback = np.array([4.0, 5.0, 6.0])
        sr_fallback = 22050

        y_result, sr_result = validate_audio_data(
            y=y_primary, sr=sr_primary,
            fallback_y=y_fallback, fallback_sr=sr_fallback
        )

        np.testing.assert_array_equal(y_result, y_primary)
        assert sr_result == sr_primary

    def test_validate_audio_data_partial_primary_none(self):
        """Test validation when only one primary value is None."""
        y_primary = np.array([1.0, 2.0, 3.0])
        y_fallback = np.array([4.0, 5.0, 6.0])
        sr_fallback = 22050

        # When sr is None but y is provided, should use fallback
        y_result, sr_result = validate_audio_data(
            y=y_primary, sr=None,
            fallback_y=y_fallback, fallback_sr=sr_fallback
        )

        np.testing.assert_array_equal(y_result, y_fallback)
        assert sr_result == sr_fallback

    def test_validate_audio_data_no_valid_data(self):
        """Test validation when no valid data is provided."""
        with pytest.raises(ValueError) as excinfo:
            validate_audio_data()

        assert "No audio data provided" in str(excinfo.value)
        assert "Load an audio file using 'load_audio()'" in str(excinfo.value)

    def test_validate_audio_data_incomplete_fallback(self):
        """Test validation when fallback data is incomplete."""
        with pytest.raises(ValueError) as excinfo:
            validate_audio_data(
                y=None, sr=None,
                fallback_y=np.array([1.0, 2.0]), fallback_sr=None
            )

        assert "No audio data provided" in str(excinfo.value)


class TestAudioLoader:
    """Test cases for the AudioLoader class."""

    def test_audioloader_initialization(self):
        """Test AudioLoader initialization."""
        loader = AudioLoader()

        # Check initial state
        assert loader._y is None
        assert loader._sr is None
        assert loader.loaded_audio is None

    def test_audioloader_load_audio_success(self):
        """Test successful audio loading with AudioLoader."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        loader = AudioLoader()
        y, sr = loader.load_audio(audio_path)

        # Check return values
        assert isinstance(y, np.ndarray)
        assert isinstance(sr, int)

        # Check internal state
        np.testing.assert_array_equal(loader._y, y)
        assert loader._sr == sr

        # Check loaded_audio property
        loaded_data = loader.loaded_audio
        assert loaded_data is not None
        loaded_y, loaded_sr = loaded_data
        np.testing.assert_array_equal(loaded_y, y)
        assert loaded_sr == sr

    def test_audioloader_load_audio_file_not_found(self):
        """Test AudioLoader with non-existent file."""
        loader = AudioLoader()

        with pytest.raises(FileNotFoundError):
            loader.load_audio("nonexistent_file.wav")

        # Check that internal state remains None
        assert loader._y is None
        assert loader._sr is None
        assert loader.loaded_audio is None

    def test_audioloader_get_audio_data_from_args(self):
        """Test get_audio_data with provided arguments."""
        loader = AudioLoader()

        y_arg = np.array([1.0, 2.0, 3.0])
        sr_arg = 44100

        y_result, sr_result = loader.get_audio_data(y=y_arg, sr=sr_arg)

        np.testing.assert_array_equal(y_result, y_arg)
        assert sr_result == sr_arg

    def test_audioloader_get_audio_data_from_internal(self):
        """Test get_audio_data using internal stored data."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        loader = AudioLoader()
        # Load audio internally
        loader.load_audio(audio_path)

        # Get data without arguments - should use internal data
        y_result, sr_result = loader.get_audio_data()

        np.testing.assert_array_equal(y_result, loader._y)
        assert sr_result == loader._sr

    def test_audioloader_get_audio_data_args_over_internal(self):
        """Test that arguments take precedence over internal data."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        loader = AudioLoader()
        # Load audio internally
        loader.load_audio(audio_path)

        # Provide different arguments
        y_arg = np.array([10.0, 20.0, 30.0])
        sr_arg = 22050

        y_result, sr_result = loader.get_audio_data(y=y_arg, sr=sr_arg)

        # Should get the provided arguments, not internal data
        np.testing.assert_array_equal(y_result, y_arg)
        assert sr_result == sr_arg

    def test_audioloader_get_audio_data_no_data(self):
        """Test get_audio_data when no data is available."""
        loader = AudioLoader()

        with pytest.raises(ValueError) as excinfo:
            loader.get_audio_data()

        assert "No audio data provided" in str(excinfo.value)

    def test_audioloader_clear_audio(self):
        """Test clearing internal audio data."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        loader = AudioLoader()
        # Load audio
        loader.load_audio(audio_path)

        # Verify data is loaded
        assert loader._y is not None
        assert loader._sr is not None
        assert loader.loaded_audio is not None

        # Clear audio
        loader.clear_audio()

        # Verify data is cleared
        assert loader._y is None
        assert loader._sr is None
        assert loader.loaded_audio is None

    def test_audioloader_loaded_audio_property_partial_data(self):
        """Test loaded_audio property when only partial data is available."""
        loader = AudioLoader()

        # Set only y, not sr
        loader._y = np.array([1.0, 2.0, 3.0])
        loader._sr = None

        assert loader.loaded_audio is None

        # Set only sr, not y
        loader._y = None
        loader._sr = 44100

        assert loader.loaded_audio is None

    @patch('audio_analyzer.tools.load.load_audio')
    def test_audioloader_load_audio_calls_standalone_function(self, mock_load_audio):
        """Test that AudioLoader.load_audio calls the standalone load_audio function."""
        # Mock the standalone function
        mock_y = np.array([1.0, 2.0, 3.0])
        mock_sr = 44100
        mock_load_audio.return_value = (mock_y, mock_sr)

        loader = AudioLoader()
        y, sr = loader.load_audio("test_file.wav", mono=False)

        # Check that the standalone function was called with correct args
        mock_load_audio.assert_called_once_with("test_file.wav", False)

        # Check return values
        np.testing.assert_array_equal(y, mock_y)
        assert sr == mock_sr

        # Check internal state
        np.testing.assert_array_equal(loader._y, mock_y)
        assert loader._sr == mock_sr


class TestIntegration:
    """Integration tests for the audio loading functionality."""

    def test_full_workflow_with_real_file(self):
        """Test the complete workflow with a real audio file."""
        audio_path = "extra/music/talk_show_host.wav"

        # Skip if file doesn't exist
        if not os.path.exists(audio_path):
            pytest.skip(f"Test audio file {audio_path} not found")

        # Test standalone function
        y1, sr1 = load_audio(audio_path)

        # Test AudioLoader
        loader = AudioLoader()
        y2, sr2 = loader.load_audio(audio_path)

        # Results should be identical
        np.testing.assert_array_equal(y1, y2)
        assert sr1 == sr2

        # Test validation function
        y3, sr3 = validate_audio_data(y=y1, sr=sr1)
        np.testing.assert_array_equal(y1, y3)
        assert sr1 == sr3

        # Test using loader's get_audio_data
        y4, sr4 = loader.get_audio_data()
        np.testing.assert_array_equal(y1, y4)
        assert sr1 == sr4

    def test_error_propagation(self):
        """Test that errors are properly propagated through the system."""
        # Test with AudioLoader
        loader = AudioLoader()

        with pytest.raises(FileNotFoundError):
            loader.load_audio("nonexistent.wav")

        # Internal state should remain clean
        assert loader.loaded_audio is None

        # get_audio_data should still raise ValueError
        with pytest.raises(ValueError):
            loader.get_audio_data()


if __name__ == "__main__":
    pytest.main([__file__])