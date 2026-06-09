"""FAISS向量存储模块

管理图文特征向量的存储、索引构建与相似度检索。
"""
import json
import logging
from typing import List, Tuple, Optional

import numpy as np
import faiss

import config

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS向量索引管理类"""

    def __init__(self, dim: int = None):
        self.dim = dim or config.CLIP_VECTOR_DIM
        self.index = None
        self.id_map = []  # 位置索引 -> 数据库ID的映射
        self._load()

    def _load(self):
        """从磁盘加载已有索引"""
        import os
        if os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.FAISS_ID_MAP_PATH):
            try:
                self.index = faiss.read_index(config.FAISS_INDEX_PATH)
                with open(config.FAISS_ID_MAP_PATH, "r") as f:
                    self.id_map = json.load(f)
                logger.info(f"加载FAISS索引，共 {self.index.ntotal} 条向量")
            except Exception as e:
                logger.error(f"加载FAISS索引失败: {e}")
                self._init_empty()
        else:
            self._init_empty()

    def _init_empty(self):
        """初始化空索引"""
        # 使用内积相似度（配合L2归一化向量等价于余弦相似度）
        self.index = faiss.IndexFlatIP(self.dim)
        self.id_map = []

    def _rebuild_with_new_dim(self):
        """维度变化时重建索引（旧向量维度不兼容，清空重建）"""
        logger.warning(f"旧索引已丢弃，以新维度 {self.dim} 重建FAISS索引")
        self.index = faiss.IndexFlatIP(self.dim)
        self.id_map = []

    def save(self):
        """持久化索引到磁盘"""
        faiss.write_index(self.index, config.FAISS_INDEX_PATH)
        with open(config.FAISS_ID_MAP_PATH, "w") as f:
            json.dump(self.id_map, f)
        logger.info(f"FAISS索引已保存，共 {self.index.ntotal} 条向量")

    def add_vector(self, image_id: int, vector: np.ndarray):
        """添加一条特征向量

        Args:
            image_id: 数据库中的图片ID
            vector: 归一化特征向量 (dim,)
        """
        vector = vector.astype(np.float32).reshape(1, -1)
        # 检测维度变化，自动重建索引
        if vector.shape[1] != self.dim:
            logger.info(f"FAISS索引维度变化: {self.dim} -> {vector.shape[1]}，重建索引")
            self.dim = vector.shape[1]
            config.CLIP_VECTOR_DIM = self.dim
            self._rebuild_with_new_dim()
        self.index.add(vector)
        self.id_map.append(image_id)

    def add_vectors(self, image_ids: List[int], vectors: np.ndarray):
        """批量添加特征向量

        Args:
            image_ids: 数据库图片ID列表
            vectors: 归一化特征向量数组 (N, dim)
        """
        vectors = vectors.astype(np.float32)
        self.index.add(vectors)
        self.id_map.extend(image_ids)

    def search(self, query_vector: np.ndarray, top_k: int = None,
               threshold: float = None) -> List[Tuple[int, float]]:
        """向量相似度检索

        Args:
            query_vector: 查询向量 (dim,)
            top_k: 返回结果数量
            threshold: 最低相似度阈值

        Returns:
            [(image_id, similarity_score), ...] 按相似度降序排列
        """
        top_k = top_k or config.DEFAULT_TOP_K
        threshold = threshold or config.DEFAULT_SIMILARITY_THRESHOLD

        if self.index.ntotal == 0:
            return []

        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score < threshold:
                continue
            image_id = self.id_map[idx]
            results.append((image_id, float(score)))

        return results

    def remove_vector(self, image_id: int):
        """移除指定图片的向量（重建索引）

        FAISS的IndexFlatIP不支持直接删除，需要重建索引。
        """
        if image_id not in self.id_map:
            return

        # 收集需要保留的向量
        keep_indices = [i for i, mid in enumerate(self.id_map) if mid != image_id]
        if not keep_indices:
            self._init_empty()
            self.save()
            return

        # 重建索引
        all_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        new_vectors = all_vectors[keep_indices].astype(np.float32)
        new_id_map = [self.id_map[i] for i in keep_indices]

        self._init_empty()
        if len(new_vectors) > 0:
            self.index.add(new_vectors)
        self.id_map = new_id_map
        self.save()

    def clear(self):
        """清空所有向量"""
        self._init_empty()
        self.save()

    def get_vector_by_image_id(self, image_id: int) -> Optional[np.ndarray]:
        """根据图片ID获取对应的特征向量

        Args:
            image_id: 数据库图片ID

        Returns:
            特征向量 (dim,)，未找到返回None
        """
        try:
            idx = self.id_map.index(image_id)
            vector = self.index.reconstruct(idx)
            return vector
        except (ValueError, RuntimeError):
            return None

    @property
    def total(self) -> int:
        """当前索引中的向量总数"""
        return self.index.ntotal if self.index else 0
