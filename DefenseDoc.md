---
title: "Mid-Term Defense: Audio Analysis & Similarity Engine"
subtitle: "Hypnosis Music Recommendation System"
author: "Max Caulfield"
date: \today
geometry: "margin=1in"
header-includes:
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead[L]{Hypnosis Music Recommendation System}
  - \fancyhead[R]{Mid-Term Defense}
output: pdf_document
---

## 1. Introduction

Unlike standard music recommenders (e.g., Spotify) that prioritize genre tags or artist popularity, a hypnosis system must prioritize **Acoustic Texture**, **Rhythmic Stability**, and **Harmonic Compatibility**. This document details the implementation of the `audio_analyzer` library, the recommendation logic, and the validation of the system using real-world data.

## 2. System Architecture

The system follows a modular ETL (Extract, Transform, Load) pipeline designed to handle high-fidelity audio files.

```{.mermaid format=pdf}
graph TD
    A[Raw Audio Input] --> B(AudioLoader)

    subgraph "Feature Extraction (audio_analyzer)"
        B --> C[Spectral Extractor]
        B --> D[Rhythm Extractor]
        C --> C1[MFCC / Timbre]
        C --> C2[Chroma / Key]
        C --> C3[Spectral Shape]
        D --> D1[Tempo Stability]
        D --> D2[Onset Density]
    end

    subgraph "Compression Layer"
        C1 & C2 & C3 & D1 & D2 --> E[Feature Quantizer]
        E --> F[Temporal Compressor]
        F --> G[Adaptive Segmentation]
    end

    G --> H{JSON Fingerprint}
    H --> I[Similarity Engine]
    I --> J[Recommendation Matrix]
    I --> K[Visualization]
```

## 3. Methodology: Feature Engineering

To determine if a track is suitable for hypnosis (Induction, Deepening, or Awakening phases), we implemented domain-specific feature extraction logic.

### 3.1 Spectral Analysis (Timbre & Texture)

Located in `audio_analyzer/spectral/`, this module analyzes the "color" of the sound.

* **MFCC (Mel-Frequency Cepstral Coefficients):** We extract 13 coefficients to represent the spectral envelope. Lower coefficients capture the core timbre (e.g., distinguishing a synthesizer drone from a piano).
* **Polynomial Features:** We fit 1st-order polynomials to the spectrogram to measure **Spectral Tilt**. A downward tilt often correlates with warmer, more relaxing sounds suitable for trance induction.
* **Harmonic Strength:** Implemented in `compressed_spectral.py`, this calculates the ratio of tonal energy to noise. This allows the system to distinguish between "Musical Hypnosis" (high harmony) and "Nature Sounds" (rain/white noise).

### 3.2 Rhythmic Analysis (Stability & Density)

Located in `audio_analyzer/rhythm/`, this module focuses on temporal dynamics.

* **Tempo Stability:** Standard BPM is insufficient. We calculate the standard deviation of the dynamic tempo. A high `tempo_stability` score is a prerequisite for the "Deepening" phase to prevent breaking the user's trance.
* **Tempogram Ratio:** We analyze energy at specific metrical subdivisions (1/16th notes vs. 1/4 notes). High energy in rapid subdivisions indicates a "busy" track, which is penalized in the relaxation algorithm.

### 3.3 Data Compression Strategy

Hypnosis tracks are often long, Storing frame-by-frame data is computationally prohibitive.

* **Adaptive Temporal Compression:** Implemented in `temporal_compressor.py`. The system analyzes local variance; if the audio is a steady drone, it increases the segment length (compressing more data). If the audio changes (e.g., voice guidance starts), it decreases segment length to capture detail.
* **Result:** We achieve a **50-100x reduction** in storage size while retaining semantically relevant variance.

## 4. Recommendation Logic: The Weighted Hybrid Metric

The core intelligence resides in `similarity.py`. We rejected a single distance metric in favor of a **Weighted Hybrid Metric** tuned specifically for hypnosis.

The total similarity score $S(a, b)$ is calculated as:

$$ S(a, b) = \sum_{i} w_i \cdot \text{metric}_i(f_a, f_b) $$

| Feature | Weight ($w_i$) | Metric Type | Rationale |
| :--- | :--- | :--- | :--- |
| **MFCC Mean** | **0.25** | Cosine | The "vibe" (smooth vs. rough) is the primary driver of relaxation. |
| **Chroma** | **0.20** | Cosine | Tracks must be in compatible keys to ensure smooth transitions. |
| **Tempo** | **0.15** | Normalized Diff | Matches the speed of entrainment (e.g., 60 BPM vs 120 BPM). |
| **Key Signature**| **0.15** | Binary/Scalar | Groups tracks with the same tonal center. |
| **Energy** | **0.10** | Normalized Diff | Differentiates "Deepening" (Low) vs "Awakening" (High). |
| **Spectral Shape**| **0.15** | Normalized Diff | Filters out tracks that are too bright/piercing. |

## 5. Results & Analysis

We validated the system using a diverse dataset containing Rock (Radiohead), Pop (Lana Del Rey), and Ambient Soundtracks (Skyrim, Life is Strange).

### 5.1 Discriminative Capability Verification

The system successfully differentiated between "Induction/Awakening" tracks (High Energy/Bright) and "Deepening" tracks (Low Energy/Dark) based on extracted feature vectors.

| Metric | *Paranoid Android* (Rock) | *Secunda* (Ambient) | Analysis |
| :--- | :--- | :--- | :--- |
| **Energy Mean** | **0.235** | **0.039** | The ambient track has ~1/6th the physical energy, correctly identified as suitable for deep trance. |
| **Spectral Centroid** | **3476 Hz** | **915 Hz** | *Paranoid Android* is "Bright" (High Hz), while *Secunda* is "Dark" (Low Hz). Hypnosis requires dark timbres (<1000Hz). |
| **Tempo Stability** | **6.02** (Low) | **5.59** (Low) | Both tracks have low stability for different reasons (Math-rock complexity vs. Rubato ambient timing). |
| **Voiced Ratio** | **0.45** | **0.44** | Both contain significant harmonic content (instruments/vocals) vs noise. |

### 5.2 Similarity Matrix & Clustering

Using the 6x6 similarity matrix generated by `visualize_similarity.py`, distinct clusters emerged, validating the hybrid metric's efficacy.

![Test Music Similarity Heatmap](extra/output/visualization/test.png)

![Hypnosis Music Similarity Heatmap](extra/output/visualization/main.png)

#### Cluster A: Pop/Rock (High Energy)

The system grouped Lana Del Rey's *Thunder* with Radiohead's tracks, despite them being different sub-genres.

* *Thunder* vs. *Karma Police*: **0.95 Similarity**
* *Thunder* vs. *Talk Show Host*: **0.88 Similarity**
* **Conclusion:** The system correctly identified the shared production values (drums, vocals, dynamic range) over purely harmonic differences.

#### Cluster B: Ambient/Soundtrack (Deepening)

The system successfully bridged different composers (Jeremy Soule, Jonathan Morali) who share an "Atmospheric" aesthetic.

* *Secunda* (Skyrim) vs. *Max & Chloe* (Life is Strange): **0.92 Similarity**
* **Conclusion:** This is a critical success. It proves the recommender can suggest tracks from different albums that share the same **hypnotic texture**, enabling seamless playlist generation.

#### Cross-Cluster Discrimination

* *Paranoid Android* (Rock) vs. *Secunda* (Ambient): **0.77 Similarity**
* *Max & Chloe* (Ambient) vs. *Karma Police* (Rock): **0.79 Similarity**
* **Conclusion:** While not zero, these are the lowest scores in the matrix. The Pearson correlation for these pairs drops to ~0.50, further emphasizing the difference. The weighted metric successfully prioritizes texture, preventing jarring genre-switches during a session.

### 5.3 Performance Benchmarks

Processing a **390-second** FLAC file (44.1kHz):

* **Execution Time:** 14.13 seconds.
* **Processing Rate:** ~27.6x Real-time.
* **Throughput:** ~1217 kHz/s.

While adequate for batch processing, the extraction time indicates that real-time analysis of uploaded tracks will require asynchronous job queues.

## 6. Challenges & Future Work

### 6.1 Computational Latency

**Challenge:** Extracting comprehensive features (specifically `recurrence_matrix` and `tempogram`) is CPU-intensive.
**Defense:** We have implemented a `--basic-only` flag in `feature_batch_extractor.py` for rapid ingestion, but full accuracy requires the complete pipeline.
**Future Work:** Porting the core FFT loops to GPU (via CuPy) or implementing C++ bindings for the extractor.

### 6.2 BPM Estimation Accuracy

**Challenge:** `librosa` frequently makes octave errors (e.g., detecting 60 BPM as 120 BPM). This is critical for entrainment.
**Defense:** We calculate a `tempo_confidence` metric.
**Future Work:** Implementing a "Pulse Clarity" threshold. If confidence is low, the system will fallback to Energy-based similarity rather than Tempo-based similarity.

### 6.3 Weight Tuning

**Challenge:** The current weights (0.25 MFCC, etc.) are heuristically defined.
**Future Work:** We aim to implement a "Feedback Loop" where user "Likes" adjust these weights dynamically using a Logistic Regression model to fit user preferences.

## 7. Conclusion

The module successfully achieves its goal of extracting meaningful, domain-specific data from raw audio. By combining **Spectral Texture analysis** with **Rhythmic Stability metrics**, we have built a backend capable of distinguishing between a jarring rock song and a soothing ambient track, forming the solid foundation required for the Hypnosis Music Recommendation System.
