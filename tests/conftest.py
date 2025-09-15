"""
Pytest configuration and fixtures for audio_analyzer tests.

This module contains shared fixtures and configuration for pytest.
"""
import os
import pytest
import numpy as np
import tempfile
from pathlib import Path


@pytest.fixture(scope="session")
def project_root():
    """Get the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def sample_audio_files(project_root):
    """Get paths to sample audio files for testing."""
    audio_dir = project_root / "extra" / "music"
    files = {
        "wav": audio_dir / "talk_show_host.wav",
        "flac1": audio_dir / "paranoid_android.flac",
        "flac2": audio_dir / "secunda.flac"
    }

    # Only return files that actually exist
    existing_files = {}
    for name, path in files.items():
        if path.exists():
            existing_files[name] = str(path)

    return existing_files


@pytest.fixture
def temp_audio_file():
    """Create a temporary file for testing (not a real audio file)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_path = tmp_file.name
        # Write some dummy data
        tmp_file.write(b"dummy audio data")

    yield tmp_path

    # Cleanup
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)


@pytest.fixture
def mock_audio_data():
    """Generate mock audio data for testing."""
    return {
        "y": np.array([0.1, 0.2, -0.1, -0.3, 0.5, -0.2, 0.0, 0.4]),
        "sr": 44100,
        "y_stereo": np.array([[0.1, 0.2], [-0.1, -0.3], [0.5, -0.2], [0.0, 0.4]]),
        "sr_low": 22050
    }


@pytest.fixture
def mock_chroma_data():
    """Generate mock chroma feature data for testing."""
    return {
        "chroma_stft": np.random.rand(12, 100),
        "chroma_cqt": np.random.rand(12, 100),
        "chroma_cens": np.random.rand(12, 100),
        "chroma_vqt": np.random.rand(12, 100),
        "chroma_24": np.random.rand(24, 100),  # For testing different n_chroma
    }


@pytest.fixture
def mock_audio_long():
    """Generate longer mock audio data for more realistic chroma testing."""
    # Generate 5 seconds of audio at 44.1kHz
    duration = 5.0
    sr = 44100
    t = np.linspace(0, duration, int(duration * sr), False)
    # Create a simple tone mixture for more realistic chroma testing
    y = (np.sin(2 * np.pi * 440 * t) +  # A4
         0.5 * np.sin(2 * np.pi * 523.25 * t) +  # C5
         0.3 * np.sin(2 * np.pi * 659.25 * t))  # E5
    return {
        "y": y,
        "sr": sr,
        "duration": duration
    }


@pytest.fixture
def nonexistent_file():
    """Get a path to a file that definitely doesn't exist."""
    return "definitely_nonexistent_audio_file_12345.wav"