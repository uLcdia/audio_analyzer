import json
import os


class MusicPreciseRanker:
    def __init__(
        self,
        feature_dir="extra/output/features/main",
        similarity_dir="extra/output/similarity/main",
    ):
        """
        初始化精排器，指定详细特征和相似度矩阵的路径
        """
        self.feature_dir = feature_dir
        self.similarity_dir = similarity_dir

    def _load_feature(self, song_name):
        path = os.path.join(self.feature_dir, f"{song_name}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)["features"]
        except FileNotFoundError:
            return None

    def _load_similarity(self, song_name):
        path = os.path.join(self.similarity_dir, f"{song_name}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def calculate_precise_score(self, target_feat, cand_feat, precomputed_sims):
        """
        计算单首候选歌曲的精排基础得分（结合预计算相似度 + 听感规则调整）
        """
        # 1. 基础得分：使用你预计算的 Cosine 相似度 (范围大概在0~1之间，越大越好)
        base_score = precomputed_sims.get("cosine", 0.0)

        penalty = 0.0
        if target_feat and cand_feat:
            # 规则 A: BPM (Tempo) 差异惩罚
            tempo_diff = abs(
                target_feat.get("tempo_bpm", 0) - cand_feat.get("tempo_bpm", 0)
            )
            if tempo_diff > 15:
                penalty += 0.05  # 节奏相差较大，扣分

            # 规则 B: 能量/情绪突变惩罚 (假设 energy_mean 在 0~1 之间)
            energy_diff = abs(
                target_feat.get("energy_mean", 0) - cand_feat.get("energy_mean", 0)
            )
            penalty += energy_diff * 1.5  # 权重可按需调整

            # 规则 C: 人声比例惩罚 (避免纯音乐和人声歌曲混着推)
            voiced_diff = abs(
                target_feat.get("voiced_ratio", 0) - cand_feat.get("voiced_ratio", 0)
            )
            penalty += voiced_diff * 0.2

        # 最终得分 = 基础相似度 - 听感惩罚
        return base_score - penalty

    def rerank(self, target_song_name, coarse_candidates, top_k=3, mmr_lambda=0.6):
        """
        核心精排方法 (带 MMR 多样性打散)
        :param target_song_name: 目标歌曲名
        :param coarse_candidates: 粗排传入的列表 (例如包含 'song_name' 等字典的 List)
        :param top_k: 最终需要输出的推荐数量 (例如 3)
        :param mmr_lambda: 调节相关性与多样性的比例 (0.6表示更看重和目标歌的相似度，0.4看重打散)
        """
        target_feat = self._load_feature(target_song_name)
        target_sims = self._load_similarity(target_song_name)

        # === Step 1: 第一阶段打分 ===
        scored_candidates = []
        for cand in coarse_candidates:
            cand_name = cand["song_name"]
            cand_feat = self._load_feature(cand_name)

            # 从目标歌的相似度 JSON 中找到这首候选歌的预计算相似度
            sim_dict = target_sims.get(f"{cand_name}.json", {})

            # 计算精排得分
            score = self.calculate_precise_score(target_feat, cand_feat, sim_dict)
            scored_candidates.append(
                {"song_name": cand_name, "base_precise_score": score}
            )

        # === Step 2: 第二阶段 MMR 多样性重排 ===
        # 这一步是为了防止把 "Brookside Birds" 和 "Brookside Birds (1)" 同时推出去
        final_recommendations = []
        candidates = scored_candidates.copy()

        while len(final_recommendations) < top_k and candidates:
            if not final_recommendations:
                # 选第一首歌：不用考虑打散，直接挑精排得分最高的
                best_cand = max(candidates, key=lambda x: x["base_precise_score"])
                best_cand["mmr_score"] = best_cand["base_precise_score"]
                final_recommendations.append(best_cand)
                candidates.remove(best_cand)
            else:
                # 选第二、第三首歌：既要得分高，又要和已选的歌不同
                best_mmr_score = -float("inf")
                best_cand = None

                for cand in candidates:
                    cand_name = cand["song_name"]
                    # 读取当前候选歌曲自己的相似度矩阵
                    cand_sims_matrix = self._load_similarity(cand_name)

                    # 寻找当前这首候选歌，与【已经选定的推荐歌曲】之间的最大相似度 (即冗余度)
                    max_sim_to_selected = 0
                    for sel in final_recommendations:
                        sel_name = sel["song_name"]
                        # 两首歌之间的相似度
                        sim_to_sel = cand_sims_matrix.get(f"{sel_name}.json", {}).get(
                            "cosine", 0.0
                        )
                        if sim_to_sel > max_sim_to_selected:
                            max_sim_to_selected = sim_to_sel

                    # MMR 核心公式计算！
                    # lambda * 目标相似度 - (1 - lambda) * 与其他推荐歌的相似度
                    mmr_score = (mmr_lambda * cand["base_precise_score"]) - (
                        (1 - mmr_lambda) * max_sim_to_selected
                    )

                    if mmr_score > best_mmr_score:
                        best_mmr_score = mmr_score
                        best_cand = cand

                best_cand["mmr_score"] = best_mmr_score
                final_recommendations.append(best_cand)
                candidates.remove(best_cand)

        return final_recommendations


# ================= 联合测试代码 =================
if __name__ == "__main__":
    # 假设这是你从 coarse_ranker.py 拿到的数据
    target_song = "10 Hz Alpha Waterfall (Extended Version)"
    coarse_results = [
        {"song_name": "Big River"},
        {"song_name": "The Nature Sounds Society Japan - Stream and Bird"},
        {"song_name": "Brookside Birds"},
        {"song_name": "Brookside Birds (1)"},  # 测试 MMR 能否把它踢开
        {"song_name": "Echoes of Nature - Low Tide"},
        {
            "song_name": "The Nature Sounds Society Japan - Chirping of Cicadas & Stream 2"
        },
        {
            "song_name": "Binaural Beats Golden Sine Solfeggio 963 Hz SI (Divine consciousness-metaphysics) 01"
        },
        {
            "song_name": "Binaural Beats Golden Sine Solfeggio 963 Hz SI (Divine consciousness-metaphysics) 06"
        },
        {"song_name": "Wilderness Rainshower"},
        {"song_name": "Summer Wave 1"},
        {"song_name": "Rain with Pygmy Owl"},
        {"song_name": "The Nature Sounds Society Japan - Sayama Rain 3(Demo)"},
        {"song_name": "The Nature Sounds Society Japan - Rain, Totoro Forest"},
        {"song_name": "The Nature Sounds Society Japan - Sayama Rain 1"},
        {"song_name": "The Nature Sounds Society Japan - Sayama Rain 2(Demo)"},
        {"song_name": "Theta Wave Noise"},
        {"song_name": "Streamside Songbirds"},
        {"song_name": "The Nature Sounds Society Japan - Higurashi, Summer in Japan"},
        {"song_name": "The Nature Sounds Society Japan - Sayama Bird 5"},
        # ... 传入20首
    ]

    precise_ranker = MusicPreciseRanker()

    # 执行精排，最终只要 3 首歌
    final_top_3 = precise_ranker.rerank(target_song, coarse_results, top_k=3)

    print(f"\n为【{target_song}】精选的最终 3 首推荐：")
    for i, res in enumerate(final_top_3):
        print(f"推荐 {i+1}: {res['song_name']} (综合评分: {res['mmr_score']:.4f})")
