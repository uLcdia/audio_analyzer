# Compressed Audio Features Module

This module provides compressed versions of audio features from the audio_analyzer library, designed for general-purpose applications where the full resolution of spectral and rhythm features is not needed.

## Overview

The original spectral and rhythm modules provide highly detailed features (e.g., per-Hz data at 44.1kHz), which can be too informative and computationally intensive for many applications. This module provides compressed, quantized versions that are:

- **Compact**: Reduced dimensionality and precision
- **Efficient**: Faster to compute and process
- **Practical**: Suitable for machine learning and similarity analysis
- **Configurable**: Multiple compression levels available

## Key Components

### Core Classes

1. **`ComprehensiveCompressedExtractor`** - Unified interface for all compressed features
2. **`CompressedSpectralExtractor`** - Compressed spectral features (chroma, MFCC, spectral shape, etc.)
3. **`CompressedRhythmExtractor`** - Compressed rhythm features (tempo, beat strength, patterns, etc.)
4. **`FeatureQuantizer`** - Quantization utilities (uniform, vector, perceptual)
5. **`TemporalCompressor`** - Temporal compression methods (downsampling, aggregation)

### Compression Techniques

#### 1. **Perceptual Quantization**
- Domain-specific quantization strategies
- Logarithmic quantization for chroma features
- Focus on lower MFCC coefficients for speech/music
- Preserves perceptually important information

#### 2. **Statistical Summarization**
- Mean, standard deviation, min, max
- Median, percentiles, skewness, kurtosis
- Reduces temporal sequences to statistical descriptors

#### 3. **Temporal Compression**
- Downsampling with aggregation (mean, median, max)
- Segment-based compression with overlapping windows
- Adaptive compression based on signal properties
- Multi-resolution analysis

#### 4. **Vector Quantization**
- K-means clustering for feature compression
- Codebook-based representation
- Configurable number of clusters

## Usage Examples

### Basic Usage - Essential Features

```python
from audio_analyzer.compressed import ComprehensiveCompressedExtractor

# Initialize extractor
extractor = ComprehensiveCompressedExtractor()

# Extract essential features (most compact, suitable for most applications)
features = extractor.extract_essential_features(
    audio_path="path/to/audio.wav",
    compression_level='medium'  # 'light', 'medium', 'heavy'
)

# Results include: tempo_bpm, tempo_category, key_signature, chroma_strength,
# essential MFCC features, energy characteristics, spectral shape
print(f"Tempo: {features['tempo_bpm']:.1f} BPM")
print(f"Key: {features['key_signature']}")
print(f"Energy: {features['energy_mean']:.3f}")
```

### Machine Learning Features

```python
# Extract features optimized for classification tasks
ml_features = extractor.extract_classification_features(
    audio_path="path/to/audio.wav",
    compression_level='medium'
)

# Convert to feature vector for ML algorithms
feature_vector = extractor.get_feature_vector(ml_features)
print(f"Feature vector shape: {feature_vector.shape}")

# Use with scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(feature_vector.reshape(1, -1))
# classifier.fit(X_scaled, y)
```

### Audio Similarity Analysis

```python
# Extract features optimized for similarity/retrieval
similarity_features = extractor.extract_similarity_features(
    audio_path="path/to/audio.wav",
    compression_level='heavy'  # Most compressed for similarity
)

# Compare two audio files
audio1_features = extractor.extract_similarity_features("audio1.wav")
audio2_features = extractor.extract_similarity_features("audio2.wav")

# Convert to vectors and compute similarity
vec1 = extractor.get_feature_vector(audio1_features)
vec2 = extractor.get_feature_vector(audio2_features)

from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))
print(f"Similarity: {similarity[0][0]:.3f}")
```

### Individual Feature Extractors

```python
from audio_analyzer.compressed import CompressedSpectralExtractor, CompressedRhythmExtractor

# Load audio
import librosa
y, sr = librosa.load("audio.wav", sr=None, mono=True)

# Extract specific compressed features
spectral_extractor = CompressedSpectralExtractor()
rhythm_extractor = CompressedRhythmExtractor()

# Compressed chroma features
chroma_features = spectral_extractor.extract_compressed_chroma(
    y, sr, compression_level='medium', temporal_resolution=2.0
)
print(f"Key signature: {chroma_features['key_signature']}")

# Compressed tempo features
tempo_features = rhythm_extractor.extract_compressed_tempo(
    y, sr, compression_level='medium'
)
print(f"Tempo: {tempo_features['tempo_bpm']:.1f} BPM")
print(f"Category: {tempo_features['tempo_category']}")
```

## Compression Levels

### Light Compression
- **Temporal resolution**: Higher (1-2 second segments)
- **Quantization**: 8-16 bits
- **Statistical features**: Mean, std, min, max, percentiles
- **Use case**: When you need moderate compression but want to preserve temporal variation

### Medium Compression (Recommended)
- **Temporal resolution**: Medium (2-4 second segments)
- **Quantization**: 6-12 bits
- **Statistical features**: Mean, std, max
- **Use case**: Balanced compression for general-purpose applications

### Heavy Compression
- **Temporal resolution**: Low (global statistics only)
- **Quantization**: 4-8 bits
- **Statistical features**: Mean, std only
- **Use case**: Maximum compression for similarity analysis or when storage/bandwidth is critical

## Feature Types

### Spectral Features
- **Chroma**: 12-dimensional chromagram → Key signature, chroma strength, tonal clarity
- **MFCC**: 13-dimensional MFCCs → Compressed to 4-13 coefficients with deltas
- **Spectral Shape**: Centroid, bandwidth, rolloff, flatness → Statistical summaries
- **Energy**: RMS energy → Voiced/unvoiced ratio, energy statistics
- **Tonal**: Tonnetz features → Harmonic/percussive content

### Rhythm Features
- **Tempo**: BPM estimation → Tempo category, confidence, stability
- **Beat Strength**: Tempogram analysis → Beat clarity, rhythm strength
- **Rhythmic Patterns**: Subdivision analysis → Dominant subdivisions, complexity
- **Meter**: Fourier tempogram → Meter strength, periodicity
- **Onset Density**: Onset detection → Note density, rhythmic activity

## Performance Considerations

### Compression Ratios
- **Original features**: ~1000-5000 dimensions per second
- **Light compression**: ~100-200 dimensions per file
- **Medium compression**: ~50-100 dimensions per file
- **Heavy compression**: ~20-50 dimensions per file

### Speed Improvements
- **Feature extraction**: 2-5x faster than full resolution
- **Storage**: 10-50x smaller feature files
- **ML training**: 5-20x faster due to lower dimensionality

### Recommended Use Cases

| Application | Compression Level | Feature Type |
|------------|------------------|--------------|
| Music recommendation | Heavy | Similarity |
| Genre classification | Medium | Classification |
| Audio search/retrieval | Heavy | Similarity |
| Real-time analysis | Medium-Heavy | Essential |
| Detailed music analysis | Light | Classification |
| Audio fingerprinting | Heavy | Similarity |

## Integration with Original Modules

The compressed features are designed to complement, not replace, the original spectral and rhythm modules:

```python
# For detailed analysis - use original modules
from audio_analyzer.spectral import ChromaExtractor
from audio_analyzer.rhythm import TempoExtractor

# For general-purpose analysis - use compressed modules
from audio_analyzer.compressed import ComprehensiveCompressedExtractor

# Hybrid approach
extractor = ComprehensiveCompressedExtractor()
compressed_features = extractor.extract_essential_features(audio_path)

# If specific feature needs more detail, use original extractor
if compressed_features['tempo_confidence'] < 0.7:
    from audio_analyzer.rhythm import TempoExtractor
    tempo_extractor = TempoExtractor()
    detailed_tempo = tempo_extractor.extract_tempo_features(y, sr)
```

## Error Handling

The compressed extractors include comprehensive error handling:

```python
try:
    features = extractor.extract_essential_features("audio.wav")
except FileNotFoundError:
    print("Audio file not found")
except ValueError as e:
    print(f"Invalid audio data: {e}")
except Exception as e:
    print(f"Feature extraction failed: {e}")
```

## Contributing

When adding new compressed features:

1. **Follow the existing patterns** for quantization and temporal compression
2. **Use perceptual quantization** when domain knowledge is available
3. **Provide multiple compression levels** for flexibility
4. **Include comprehensive error handling** and logging
5. **Add unit tests** for new features
6. **Update documentation** and examples

## Dependencies

- numpy >= 1.21.0
- librosa >= 0.9.0
- scikit-learn >= 1.0.0
- scipy >= 1.7.0
- audio_analyzer (parent package)

## License

Same license as the parent audio_analyzer package.