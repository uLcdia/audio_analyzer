---
title: "Mid-Term Defense: Acoustic Feature Extraction & Similarity Engine"
subtitle: "Hypnosis Music Recommendation System"
author: "Kasumi"
date: "2024-11-14"
geometry: "margin=2.5cm"
output: pdf_document
---

## 1. Executive Summary

This document details the technical implementation of the **Audio Analysis Subsystem**, the core computational engine driving the Hypnosis Music Recommendation System. While the broader team focuses on user interface and session management, my responsibility lies in the backend intelligence: transforming raw audio signals into meaningful mathematical representations and calculating track compatibility.

The system moves beyond simple metadata-based filtering (Genre/Artist) to implement **Content-Based Filtering**. By analyzing the acoustic properties of audio—specifically **Timbre, Tonality, and Rhythmic Stability**—the system can mathematically determine if a track is suitable for inducing or maintaining a hypnotic trance state.

## 2. System Architecture

The module is built on a modular, Object-Oriented architecture designed for scalability and maintainability. The codebase is organized into three primary domains:

1. **`audio_analyzer.spectral`**: Analyzes frequency content (Timbre/Tone).
2. **`audio_analyzer.rhythm`**: Analyzes temporal dynamics (Pacing/Stability).
3. **`audio_analyzer.compressed`**: Optimization layer for data reduction and storage.

The pipeline follows a strict **Extract-Transform-Load (ETL)** pattern controlled by the root orchestration scripts.

### 2.1 Dependency Injection Pattern

To ensure consistent signal processing, all extraction modules rely on a shared `AudioLoader` tool. This centralized loading mechanism handles sample rate conversion, mono-mixing, and caching, ensuring that all downstream extractors (MFCC, Chroma, Tempo) operate on identical signal data.

## 3. Feature Extraction Methodology

Hypnosis music differs significantly from pop or classical music. It relies less on melody and structure and more on **texture and repetition**. Consequently, the extraction logic prioritizes features that quantify "stability" and "smoothness."

### 3.1 Spectral Analysis (Timbre & Tone)

Located in `audio_analyzer/spectral/`, this module extracts the "color" of the sound.

* **MFCCs (Mel-Frequency Cepstral Coefficients):** Implemented in `mfcc.py`. We extract 20 coefficients but prioritize the lower-order coefficients during comparison. This captures the spectral envelope—effectively distinguishing between the "smooth" sound of a synthesizer pad and the "rough" sound of a distorted guitar.
* **Chromagrams & Tonnetz:** Implemented in `chroma.py` and `tonnetz.py`. These map the harmonic content. For hypnosis, harmonic stability is key. We utilize **CENS (Chroma Energy Normalized Statistics)**, which smooths features over time, allowing the system to match tracks with similar harmonic vibes even if they differ in specific articulation.
* **Spectral Centroid:** Implemented in `spectral.py`. This measures the "brightness" of the sound. Hypnosis induction typically requires lower centroids (warmer, darker sounds) compared to awakening phases.

### 3.2 Rhythmic Analysis (Temporal Dynamics)

Located in `audio_analyzer/rhythm/`, this module analyzes how the sound moves through time.

* **Tempo Stability vs. BPM:** A key innovation in `tempo.py` is the calculation of `tempo_stability` (Mean BPM divided by Standard Deviation). For our use case, a track with a steady 60 BPM is vastly different from a jazz track that fluctuates around 60 BPM. The system prioritizes high stability scores.
* **Onset Density:** Implemented via `tempogram_ratio.py`. We measure the energy at specific metrical subdivisions (16th notes vs. whole notes). High energy in rapid subdivisions indicates "busyness," which is penalized in the similarity metric for relaxation tracks.

## 4. Data Optimization & Compression

A major technical challenge identified early in development was **Data Volume**. Hypnosis tracks often exceed 20 minutes. Storing raw feature matrices (e.g., a $13 \times 129,000$ matrix for a single track) is computationally prohibitive for real-time similarity calculation.

To solve this, I developed the **`audio_analyzer.compressed`** module.

### 4.1 Adaptive Temporal Compression

Implemented in `temporal_compressor.py`, this algorithm does not simply downsample the data. Instead, it uses **Adaptive Segmentation based on Local Variance**.

* **Logic:** If the audio signal is stable (e.g., a 5-minute steady drone), the system increases the compression ratio. If the signal changes (e.g., a voice induction begins), the resolution increases to capture the transition.
* **Result:** We achieve storage reductions of **50x to 100x** while preserving the structural boundaries of the session.

### 4.2 Perceptual Quantization

Implemented in `feature_quantizer.py`.

* **Logarithmic Binning:** For Chroma features, we apply logarithmic compression before quantization, mimicking human hearing. This preserves detail in quiet ambient sections while preventing loud sections from skewing the data.
* **Semantic Abstraction:** Raw data is converted into categorical insights, such as `tempo_category` (0-4) or `key_signature`, enabling fast database queries before heavy vector math is required.

## 5. Recommendation Logic: The Weighted Hybrid Metric

The core intelligence of the recommendation engine resides in `similarity.py`. Unlike generic recommenders that rely heavily on genre tags or collaborative filtering, this system uses a **Weighted Hybrid Distance Metric** tuned specifically for hypnotic induction.

### 5.1 The Algorithm

The similarity score $S(A, B)$ between track $A$ and track $B$ is calculated as a weighted ensemble of vector distances (Cosine) and scalar differences (Normalized Difference).

| Feature Component | Weight | Rationale for Hypnosis Domain |
| :--- | :--- | :--- |
| **MFCC (Timbre)** | **25%** | The primary factor in relaxation is texture. Smooth textures induce trance. |
| **Chroma (Harmony)** | **20%** | Compatible keys allow for seamless mixing between tracks (Harmonic Mixing). |
| **Tempo (Pacing)** | **15%** | Matches the speed of physiological entrainment (e.g., breath rate). |
| **Key Signature** | **15%** | Groups tracks that share a tonal center. |
| **Energy** | **10%** | Differentiates between "Deepening" (Low) and "Awakening" (High). |
| **Spectral Shape** | **15%** | Filters out piercing/sharp frequencies (High Centroid). |

This weighting scheme explicitly prioritizes **Texture and Tone (40% combined)** over Rhythm, reflecting the acoustic priorities of ambient/therapeutic music.

## 6. Validation & Results

The system has been validated using a test dataset comprising Rock tracks (*Radiohead*) and Ambient tracks (*Jeremy Soule*). The results from the ETL pipeline (`feature_batch_extractor.py`) and visualization tools (`visualize_similarity.py`) confirm the system's efficacy.

### 6.1 Quantitative Validation

In the generated similarity matrix (`paranoid_android.json`):

* **Intra-Genre Similarity:** *Paranoid Android* (Rock) vs. *Talk Show Host* (Rock) $\rightarrow$ **0.87 Similarity**.
* **Inter-Genre Similarity:** *Paranoid Android* (Rock) vs. *Secunda* (Ambient) $\rightarrow$ **0.77 Similarity**.

The system successfully identifies that the two rock tracks are sonically closer, despite *Paranoid Android* having complex rhythm changes. This proves that the **Timbre-heavy weighting** correctly overrides rhythmic features when textures align.

### 6.2 Visual Validation

The generated heatmaps (`main.png`) demonstrate distinct block-clustering along the diagonal.

* **Interpretation:** The algorithm naturally groups tracks with similar acoustic properties without needing manual metadata tagging.
* **Metric Distribution:** The histogram analysis shows that **Cosine Similarity** provides the most useful gradient for recommendation, whereas **Euclidean Distance** offers a stricter cutoff. The hybrid approach leverages the strengths of both.

## 7. Conclusion

The Feature Extraction and Similarity subsystem is fully operational. It successfully:

1. **Ingests** variable-length audio files.
2. **Extracts** psychocoustically relevant features (Stability, Texture).
3. **Compresses** data for production-grade scalability.
4. **Computes** similarity based on a therapeutically relevant weighted metric.

This backend provides the necessary data foundation for the frontend team to build dynamic, responsive hypnosis sessions that adapt to the user's state.
