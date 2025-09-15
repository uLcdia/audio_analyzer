"""
Compressed Audio Features Module

This module provides quantized and compressed versions of audio features
with lower precision, making them more suitable for general use and machine learning.
"""

from .compressed_spectral import CompressedSpectralExtractor
from .compressed_rhythm import CompressedRhythmExtractor
from .feature_quantizer import FeatureQuantizer
from .temporal_compressor import TemporalCompressor
from .comprehensive_extractor import ComprehensiveCompressedExtractor

__all__ = [
    'CompressedSpectralExtractor',
    'CompressedRhythmExtractor',
    'FeatureQuantizer',
    'TemporalCompressor',
    'ComprehensiveCompressedExtractor'
]