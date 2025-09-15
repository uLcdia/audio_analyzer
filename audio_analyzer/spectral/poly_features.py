"""
Polynomial Features Extraction Module

This module provides polynomial feature extraction capabilities using librosa.
Fits nth-order polynomials to the columns of spectrograms.
"""

import librosa
import numpy as np
import logging
from typing import Optional, Union, Tuple, Any
from audio_analyzer.tools.load import AudioLoader

logger = logging.getLogger(__name__)


class PolyFeaturesExtractor:
    """
    A class to extract polynomial features from spectrograms.

    Fits nth-order polynomials to the columns of a spectrogram to capture
    the spectral shape and its evolution over time.
    """

    def __init__(self):
        """Initialize the PolyFeaturesExtractor with AudioLoader."""
        self._audio_loader = AudioLoader()

    def load_audio(self, audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
        """
        Load an audio file for polynomial features analysis.

        Args:
            audio_path (str): Path to the audio file.
            mono (bool): Whether to convert to mono. Defaults to True.

        Returns:
            Tuple[np.ndarray, int]: Audio time series and sampling rate.
        """
        return self._audio_loader.load_audio(audio_path, mono)

    def _get_audio_data(
        self, y: Optional[np.ndarray] = None, sr: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Get audio data from arguments or pre-loaded data.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.

        Returns:
            Tuple[np.ndarray, int]: Audio data and sampling rate.
        """
        if y is None or sr is None:
            raise ValueError(
                "Either provide both 'y' and 'sr', or load audio separately"
            )
        return y, sr

    def extract_poly_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        window: Union[str, np.ndarray] = "hann",
        center: bool = True,
        pad_mode: Any = "constant",
        order: int = 1,
        freq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get coefficients of fitting an nth-order polynomial to the columns of a spectrogram.

        Args:
            y (Optional[np.ndarray]): Audio time series. Multi-channel is supported.
            sr (Optional[int]): Audio sampling rate of y.
            S (Optional[np.ndarray]): (optional) spectrogram magnitude.
            n_fft (int): FFT window size. Defaults to 2048.
            hop_length (int): Hop length for STFT. Defaults to 512.
            win_length (Optional[int]): Each frame of audio is windowed by window().
                The window will be of length win_length and then padded with zeros
                to match n_fft. If unspecified, defaults to win_length = n_fft.
            window (Union[str, np.ndarray]): Window specification. Defaults to "hann".
            center (bool): If True, the signal y is padded so that frame t is
                centered at y[t * hop_length]. Defaults to True.
            pad_mode (Any): If center=True, the padding mode to use at the edges
                of the signal. Defaults to "constant".
            order (int): Order of the polynomial to fit. Defaults to 1.
            freq (Optional[np.ndarray]): Center frequencies for spectrogram bins.
                If None, then FFT bin center frequencies are used.

        Returns:
            np.ndarray: Polynomial coefficients for each frame.
                Shape: (..., order+1, t)
                coefficients[..., 0, :] corresponds to the highest degree (order),
                coefficients[..., 1, :] corresponds to the next highest degree (order-1),
                down to the constant term coefficients[..., order, :].

        Raises:
            Exception: For errors during polynomial features computation.

        Examples:
            >>> extractor = PolyFeaturesExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> # Fit linear polynomial (order=1)
            >>> p1 = extractor.extract_poly_features(y=y, sr=sr, order=1)
            >>> # Fit quadratic polynomial (order=2)
            >>> p2 = extractor.extract_poly_features(y=y, sr=sr, order=2)
        """
        try:
            if S is not None:
                # If spectrogram is provided, use default sr
                sr = sr or 22050
            else:
                y, sr = self._get_audio_data(y, sr)

            coefficients = librosa.feature.poly_features(
                y=y,
                sr=sr,
                S=S,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
                pad_mode=pad_mode,
                order=order,
                freq=freq,
            )

            logger.info(f"Polynomial features computed: shape {coefficients.shape}, order {order}")
            return coefficients

        except Exception as e:
            logger.error(f"Error computing polynomial features: {e}")
            raise

    def extract_multiple_orders(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        S: Optional[np.ndarray] = None,
        orders: list[int] = [0, 1, 2],
        **kwargs
    ) -> dict[str, np.ndarray]:
        """
        Extract polynomial features for multiple orders.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            S (Optional[np.ndarray]): Pre-computed spectrogram.
            orders (list[int]): List of polynomial orders to compute.
                Defaults to [0, 1, 2].
            **kwargs: Additional arguments passed to extract_poly_features.

        Returns:
            dict[str, np.ndarray]: Dictionary containing polynomial features
                for each order. Keys are formatted as 'poly_order_{order}'.

        Examples:
            >>> extractor = PolyFeaturesExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> features = extractor.extract_multiple_orders(y=y, sr=sr, orders=[0, 1, 2])
            >>> # Access different orders
            >>> constant = features['poly_order_0']  # Constant (order 0)
            >>> linear = features['poly_order_1']    # Linear (order 1)
            >>> quadratic = features['poly_order_2'] # Quadratic (order 2)
        """
        try:
            features = {}

            for order in orders:
                try:
                    poly_feats = self.extract_poly_features(
                        y=y, sr=sr, S=S, order=order, **kwargs
                    )
                    features[f'poly_order_{order}'] = poly_feats
                    logger.info(f"Polynomial features computed for order {order}")
                except Exception as e:
                    logger.warning(f"Failed to compute polynomial features for order {order}: {e}")
                    features[f'poly_order_{order}'] = None

            logger.info(f"Multiple order polynomial features completed for orders: {orders}")
            return features

        except Exception as e:
            logger.error(f"Error computing multiple order polynomial features: {e}")
            raise

    def extract_poly_statistics(
        self,
        poly_coefficients: np.ndarray,
        axis: int = -1
    ) -> dict[str, np.ndarray]:
        """
        Extract statistical features from polynomial coefficients.

        Args:
            poly_coefficients (np.ndarray): Polynomial coefficients with
                shape (..., order+1, t).
            axis (int): Axis along which to compute statistics (typically time axis).
                Defaults to -1.

        Returns:
            dict[str, np.ndarray]: Dictionary containing statistical features:
                - 'mean': Mean coefficients over time
                - 'std': Standard deviation of coefficients
                - 'min': Minimum coefficient values
                - 'max': Maximum coefficient values
                - 'median': Median coefficient values
                - 'range': Range (max - min) of coefficients

        Examples:
            >>> extractor = PolyFeaturesExtractor()
            >>> y, sr = extractor.load_audio("audio.wav")
            >>> poly_feats = extractor.extract_poly_features(y=y, sr=sr, order=2)
            >>> stats = extractor.extract_poly_statistics(poly_feats)
        """
        try:
            stats = {
                'mean': np.mean(poly_coefficients, axis=axis),
                'std': np.std(poly_coefficients, axis=axis),
                'min': np.min(poly_coefficients, axis=axis),
                'max': np.max(poly_coefficients, axis=axis),
                'median': np.median(poly_coefficients, axis=axis),
                'range': np.max(poly_coefficients, axis=axis) - np.min(poly_coefficients, axis=axis)
            }

            logger.info(f"Polynomial coefficient statistics computed for {len(stats)} measures")
            return stats

        except Exception as e:
            logger.error(f"Error computing polynomial coefficient statistics: {e}")
            raise

    def extract_comprehensive_features(
        self,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
        audio_path: Optional[str] = None,
        orders: list[int] = [0, 1, 2],
        include_statistics: bool = True,
        **kwargs
    ) -> dict[str, Union[np.ndarray, dict]]:
        """
        Extract comprehensive polynomial features including multiple orders and statistics.

        Args:
            y (Optional[np.ndarray]): Audio time series.
            sr (Optional[int]): Sampling rate.
            audio_path (Optional[str]): Path to audio file (alternative to y, sr).
            orders (list[int]): List of polynomial orders to compute.
            include_statistics (bool): Whether to include statistical features.
            **kwargs: Additional arguments passed to extract_poly_features.

        Returns:
            dict[str, Union[np.ndarray, dict]]: Dictionary containing polynomial
                features and optionally statistics for each order.
        """
        if audio_path:
            y_data, sr_data = self._audio_loader.load_audio(audio_path)
        else:
            y_data, sr_data = self._get_audio_data(y, sr)

        features = {}

        # Extract features for multiple orders
        poly_features = self.extract_multiple_orders(
            y=y_data, sr=sr_data, orders=orders, **kwargs
        )
        features.update(poly_features)

        # Include statistics if requested
        if include_statistics:
            for order in orders:
                key = f'poly_order_{order}'
                if key in features and features[key] is not None:
                    stats_key = f'{key}_statistics'
                    try:
                        features[stats_key] = self.extract_poly_statistics(features[key])
                    except Exception as e:
                        logger.warning(f"Failed to compute statistics for {key}: {e}")
                        features[stats_key] = None

        logger.info(f"Comprehensive polynomial feature extraction completed")
        return features


if __name__ == "__main__":
    import os

    # Example usage
    audio_path = "./extra/music/paranoid_android.flac"

    if os.path.exists(audio_path):
        extractor = PolyFeaturesExtractor()

        try:
            print("\n=== Polynomial Features Extraction Demo ===")

            # Load audio
            y, sr = extractor.load_audio(audio_path)
            print(f"Loaded audio: {y.shape}, SR: {sr}")

            # Test different polynomial orders
            print("\n1. Constant polynomial (order=0):")
            p0 = extractor.extract_poly_features(y=y, sr=sr, order=0)
            print(f"   Shape: {p0.shape}")

            print("\n2. Linear polynomial (order=1):")
            p1 = extractor.extract_poly_features(y=y, sr=sr, order=1)
            print(f"   Shape: {p1.shape}")

            print("\n3. Quadratic polynomial (order=2):")
            p2 = extractor.extract_poly_features(y=y, sr=sr, order=2)
            print(f"   Shape: {p2.shape}")

            # Test multiple orders at once
            print("\n4. Multiple orders:")
            multi_features = extractor.extract_multiple_orders(y=y, sr=sr, orders=[0, 1, 2])
            for order_key, features in multi_features.items():
                if features is not None:
                    print(f"   {order_key}: {features.shape}")
                else:
                    print(f"   {order_key}: Failed")

            # Test comprehensive features
            print("\n5. Comprehensive features with statistics:")
            comp_features = extractor.extract_comprehensive_features(y=y, sr=sr)
            for feature_name, features in comp_features.items():
                if isinstance(features, dict):
                    print(f"   {feature_name}: {len(features)} statistics")
                elif features is not None:
                    print(f"   {feature_name}: {features.shape}")
                else:
                    print(f"   {feature_name}: Failed")

        except Exception as e:
            logger.error(f"Demo failed: {e}")
    else:
        print(f"Demo audio file not found: {audio_path}")