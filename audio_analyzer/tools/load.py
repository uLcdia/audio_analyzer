import librosa
import numpy as np
import os
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def load_audio(audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    Loads an audio file and returns the audio time series and sampling rate.

    Args:
        audio_path (str): The path to the audio file.
        mono (bool): Whether to convert the audio to mono. Defaults to True.

    Returns:
        Tuple[np.ndarray, int]: A tuple containing the audio time series (y) and
                                the sampling rate (sr) after loading/resampling.

    Raises:
        FileNotFoundError: If the specified audio file does not exist.
        Exception: For other errors during audio loading.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        y, sr = librosa.load(audio_path, sr=None, mono=mono)
        sr = int(sr)
        logger.info(f"Successfully loaded '{os.path.basename(audio_path)}'")
        return y, sr
    except Exception as e:
        logger.error(f"Error loading audio file '{audio_path}': {e}")
        raise


def validate_audio_data(
    y: Optional[np.ndarray] = None,
    sr: Optional[int] = None,
    fallback_y: Optional[np.ndarray] = None,
    fallback_sr: Optional[int] = None
) -> Tuple[np.ndarray, int]:
    """
    Validates and returns audio data, using fallback values if primary values are None.

    This function prioritizes the provided y and sr parameters, but falls back to
    fallback values if the primary ones are None. This is useful for maintaining
    backward compatibility with the original _get_audio_data method.

    Args:
        y (Optional[np.ndarray]): Primary audio time series.
        sr (Optional[int]): Primary sampling rate.
        fallback_y (Optional[np.ndarray]): Fallback audio time series.
        fallback_sr (Optional[int]): Fallback sampling rate.

    Returns:
        Tuple[np.ndarray, int]: The audio time series (y) and sampling rate (sr).

    Raises:
        ValueError: If no valid audio data is provided.
    """
    if y is not None and sr is not None:
        return y, sr
    elif fallback_y is not None and fallback_sr is not None:
        return fallback_y, fallback_sr
    else:
        raise ValueError(
            "No audio data provided. Load an audio file using 'load_audio()' or pass 'y' and 'sr' to the method."
        )


class AudioLoader:
    """
    A class to handle audio loading with internal state management.
    This maintains backward compatibility with the original AudioFeatureExtractor loading behavior.
    """

    def __init__(self):
        """Initialize the AudioLoader."""
        self._y: Optional[np.ndarray] = None
        self._sr: Optional[int] = None

    def load_audio(self, audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
        """
        Loads an audio file and stores it internally while also returning the data.

        Args:
            audio_path (str): The path to the audio file.
            mono (bool): Whether to convert the audio to mono. Defaults to True.

        Returns:
            Tuple[np.ndarray, int]: A tuple containing the audio time series (y) and
                                    the sampling rate (sr) after loading/resampling.

        Raises:
            FileNotFoundError: If the specified audio file does not exist.
            Exception: For other errors during audio loading.
        """
        y, sr = load_audio(audio_path, mono)
        self._y = y
        self._sr = sr
        return y, sr

    def get_audio_data(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Get audio data either from arguments or from the instance's pre-loaded data.
        Prioritizes arguments over instance data.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.

        Returns:
            Tuple[np.ndarray, int]: The audio time series (y) and sampling rate (sr).

        Raises:
            ValueError: If no audio data is provided and none is pre-loaded.
        """
        return validate_audio_data(y, sr, self._y, self._sr)

    @property
    def loaded_audio(self) -> Optional[Tuple[np.ndarray, int]]:
        """
        Get the currently loaded audio data.

        Returns:
            Optional[Tuple[np.ndarray, int]]: The loaded audio data (y, sr) or None if no audio is loaded.
        """
        if self._y is not None and self._sr is not None:
            return self._y, self._sr
        return None

    def clear_audio(self) -> None:
        """Clear the internally stored audio data."""
        self._y = None
        self._sr = None