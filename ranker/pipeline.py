from coarse_ranker import MusicCoarseRanker
from precise_ranker import MusicPreciseRanker

# 1. Initialize both rankers
coarse_ranker = MusicCoarseRanker("final_vectors.npy", "final_mapping.json")
precise_ranker = MusicPreciseRanker(audio_dir="./data/audio_files/")

# 2. Step 1: Coarse Recall (Top 20)
print("Executing Coarse Search...")
# Let's say we search by song index 0
coarse_results = coarse_ranker.search_by_song_index(song_index=0, top_k=20)
query_song_name = coarse_ranker.mapping[0]

# 3. Step 2: Precise Re-ranking (Top 20 -> Re-ordered)
print(f"Executing Precise Re-ranking for {query_song_name}...")
precise_results = precise_ranker.rank(query_song_name, coarse_results)

# 4. Output Results
print("\n--- Final Re-ranked Results ---")
for res in precise_results:
    print(
        f"Precise Rank {res['precise_rank']} (was Coarse Rank {res['rank']}): "
        f"{res['song_name']} | Precise Dist: {res['precise_distance']:.4f}"
    )
