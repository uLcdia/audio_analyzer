import numpy as np
import librosa
import os


class MusicPreciseRanker:
    def __init__(self, audio_dir, weights=None):
        """
        :param audio_dir: Directory where the original audio files are stored.
        :param weights: Dictionary of weights for different feature distances.
        """
        self.audio_dir = audio_dir
        self.weights = weights or {"mfcc": 0.6, "chroma": 0.4}

    def _extract_sequence_features(self, audio_path):
        """
        Extracts time-series features (not averaged).
        To save time, we load a snippet or use beat-synchronous features.
        """
        # Load audio (e.g., center 30 seconds to capture the main theme, saves time)
        y, sr = librosa.load(audio_path, duration=30, offset=15)

        # 1. Timbre: MFCC (e.g., 20 coefficients)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

        # 2. Harmony: Chroma (Pitch classes)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)

        return {"mfcc": mfcc, "chroma": chroma}

    def _compute_dtw_distance(self, feat1, feat2):
        """
        Computes the Dynamic Time Warping distance between two feature matrices.
        """
        # Normalize features before DTW
        feat1_norm = librosa.util.normalize(feat1, axis=1)
        feat2_norm = librosa.util.normalize(feat2, axis=1)

        # Calculate DTW
        D, wp = librosa.sequence.dtw(X=feat1_norm, Y=feat2_norm, metric="euclidean")

        # The distance is the value at the end of the alignment path
        return D[-1, -1] / len(wp)  # Normalized by path length

    def rank(self, query_song_name, coarse_candidates):
        """
        Re-ranks the candidates provided by the coarse ranker.

        :param query_song_name: The filename/name of the query song.
        :param coarse_candidates: List of dictionaries returned by CoarseRanker.
        """
        query_path = os.path.join(self.audio_dir, query_song_name)
        if not os.path.exists(query_path):
            print(f"Audio file {query_path} not found. Cannot re-rank.")
            return coarse_candidates

        # 1. Extract sequence features for the Query
        query_feats = self._extract_sequence_features(query_path)

        reranked_results = []

        # 2. Iterate through Coarse Candidates
        for candidate in coarse_candidates:
            candidate_name = candidate["song_name"]
            candidate_path = os.path.join(self.audio_dir, candidate_name)

            if not os.path.exists(candidate_path):
                # Fallback to coarse distance if audio is missing
                candidate["precise_distance"] = float("inf")
                reranked_results.append(candidate)
                continue

            # Extract sequence features for Candidate
            cand_feats = self._extract_sequence_features(candidate_path)

            # Compute DTW Distances
            dist_mfcc = self._compute_dtw_distance(
                query_feats["mfcc"], cand_feats["mfcc"]
            )
            dist_chroma = self._compute_dtw_distance(
                query_feats["chroma"], cand_feats["chroma"]
            )

            # Fusion
            precise_dist = (self.weights["mfcc"] * dist_mfcc) + (
                self.weights["chroma"] * dist_chroma
            )

            # Update candidate record
            candidate["precise_distance"] = precise_dist
            candidate["dtw_mfcc"] = dist_mfcc
            candidate["dtw_chroma"] = dist_chroma
            reranked_results.append(candidate)

        # 3. Sort by the new precise distance (ascending)
        reranked_results.sort(key=lambda x: x["precise_distance"])

        # 4. Re-assign Rank numbers
        for i, res in enumerate(reranked_results):
            res["precise_rank"] = i + 1

        return reranked_results
