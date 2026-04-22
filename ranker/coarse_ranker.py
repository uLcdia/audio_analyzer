import numpy as np
import json
import faiss
import os


class MusicCoarseRanker:
    def __init__(
        self, vector_path="final_vectors.npy", mapping_path="final_mapping.json"
    ):
        """
        初始化粗排检索器
        """
        self.vector_path = vector_path
        self.mapping_path = mapping_path

        # 1. 加载映射列表 (List of song names)
        with open(self.mapping_path, "r", encoding="utf-8") as f:
            self.mapping = json.load(f)

        # 2. 加载向量数据库
        # FAISS 要求数据类型必须是 float32
        self.vectors = np.load(self.vector_path).astype(np.float32)

        # 验证数据一致性
        assert (
            len(self.mapping) == self.vectors.shape[0]
        ), "JSON歌曲数量与NPY向量数量不一致！"

        self.dimension = self.vectors.shape[1]
        self.num_songs = self.vectors.shape[0]

        # 3. 初始化 FAISS 索引
        # 方案A：欧氏距离 (L2 Distance)，值越小越相似
        self.index = faiss.IndexFlatL2(self.dimension)

        # 方案B：余弦相似度 (Cosine Similarity)，如果是拼接的音频特征，余弦通常效果更好
        # 如果要用余弦相似度，请取消下面两行的注释，并注释掉上面的 IndexFlatL2
        # faiss.normalize_L2(self.vectors)
        # self.index = faiss.IndexFlatIP(self.dimension)

        # 将向量加入数据库
        self.index.add(self.vectors)
        print(
            f"成功加载粗排库：共 {self.num_songs} 首歌曲，特征维度 {self.dimension}。"
        )

    def search_by_vector(self, query_vector, top_k=10):
        """
        通过向量进行检索
        """
        query_vector = np.array(query_vector).astype(np.float32)
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)

        # 如果上面使用了余弦相似度(IndexFlatIP)，这里也需要对 query_vector 归一化
        # faiss.normalize_L2(query_vector)

        # 进行检索
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for i in range(top_k):
            idx = indices[0][i]
            dist = distances[0][i]
            if idx != -1:  # FAISS 没找到时会返回 -1
                results.append(
                    {
                        "rank": i + 1,
                        "index": int(idx),
                        "song_name": self.mapping[idx],
                        "distance": float(dist),
                    }
                )
        return results

    def search_by_song_index(self, song_index, top_k=10):
        """
        测试用：输入库中某首歌的索引，找相似的歌
        """
        if song_index < 0 or song_index >= self.num_songs:
            raise ValueError("歌曲索引超出范围")

        query_vector = self.vectors[song_index : song_index + 1]
        # 因为它自己也会被搜出来排第一，所以多搜一个
        results = self.search_by_vector(query_vector, top_k=top_k + 1)

        # 过滤掉它自己
        filtered_results = [res for res in results if res["index"] != song_index][
            :top_k
        ]
        return filtered_results


# ================= 测试代码 =================
if __name__ == "__main__":
    # 实例化工具
    ranker = MusicCoarseRanker(
        vector_path="final_vectors.npy", mapping_path="final_mapping.json"
    )

    print("\n--- 测试案例 1: 寻找与第 0 首歌最相似的 20 首歌 ---")
    target_song = ranker.mapping[0]
    print(f"目标歌曲: [{0}] {target_song}")

    similar_songs = ranker.search_by_song_index(song_index=0, top_k=20)
    for res in similar_songs:
        print(
            f"Rank {res['rank']}: {res['song_name']} (Distance: {res['distance']:.4f})"
        )
