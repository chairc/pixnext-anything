"""业务服务层

封装核心业务逻辑：数据入库、文字语义检索、图片相似检索、
模型切换、增量更新，统一对接UI层与底层能力。
"""
import os
import logging
from typing import List, Dict, Optional, Callable

from PIL import Image

from core.database import ImageDatabase
from core.vector_store import VectorStore
from core.collector import (
    scan_image_files,
    validate_image,
    extract_image_metadata,
)
from core.ai_engine import (
    generate_semantic_text,
    extract_image_vector,
    extract_text_vector,
)
from core.path_adapter import check_path_validity, repair_all_paths, repair_with_new_root

import config

logger = logging.getLogger(__name__)


class ImageSearchService:
    """
    图片语义检索业务服务类
    """

    def __init__(self):
        self.db = ImageDatabase()
        self.vector_store = VectorStore()
        self.model_mode = "local"  # "local" 或 "cloud"

    def set_model_mode(self, mode: str):
        """
        切换模型模式
        """
        if mode not in ("local", "cloud"):
            raise ValueError(f"不支持的模型模式: {mode}")
        self.model_mode = mode
        logger.info(f"模型模式切换为: {mode}")

    def startup_check(self) -> Dict:
        """
        系统启动时自动校验路径有效性并修复

        Returns:
            校验与修复统计
        """
        error_records, normal_records = check_path_validity(self.db)
        repair_result = {"total": 0, "repaired": 0, "lost": 0}
        if error_records:
            repair_result = repair_all_paths(self.db, self.vector_store)
        return {
            "total_images": len(normal_records) + len(error_records),
            "normal": len(normal_records),
            "error": len(error_records),
            "repair_result": repair_result,
        }

    def ingest_folder(self, folder_path: str,
                      progress_callback: Optional[Callable] = None) -> Dict:
        """批量导入文件夹图片并解析入库

        Args:
            folder_path: 目标文件夹路径
            progress_callback: 进度回调函数 callback(current, total, file_path)

        Returns:
            入库统计 {"total": N, "success": N, "skipped": N, "failed": N}
        """
        existing_paths = self.db.get_all_paths()
        image_paths = scan_image_files(folder_path, existing_paths=existing_paths)

        if not image_paths:
            return {"total": 0, "success": 0, "skipped": 0, "failed": 0, "errors": []}

        total = len(image_paths)
        success = 0
        skipped = 0
        failed = 0
        errors = []

        for i, file_path in enumerate(image_paths):
            if progress_callback:
                progress_callback(i + 1, total, file_path)

            # 校验图片有效性
            if not validate_image(file_path):
                failed += 1
                errors.append(f"{os.path.basename(file_path)}: 图片文件无效或损坏")
                continue

            try:
                # 提取元数据
                metadata = extract_image_metadata(file_path)
                if metadata is None:
                    failed += 1
                    errors.append(f"{os.path.basename(file_path)}: 元数据提取失败")
                    continue

                # 读取图片用于AI解析
                with Image.open(file_path) as img:
                    img_rgb = img.convert("RGB")

                    # 提取特征向量：返回 (vector, short_desc) 元组
                    vector, short_desc = extract_image_vector(img_rgb, mode=self.model_mode)
                    if vector is None:
                        failed += 1
                        errors.append(f"{os.path.basename(file_path)}: 特征向量提取失败")
                        continue

                    # 根据配置选择语义描述文本
                    if config.USE_DETAILED_SEMANTIC_TEXT:
                        # 使用详细描述（展示给用户）
                        semantic_text = generate_semantic_text(img_rgb, mode=self.model_mode)
                    else:
                        # 使用简短描述（extract_image_vector附带的一句话描述）
                        semantic_text = short_desc
                    metadata["semantic_text"] = semantic_text

                # 存入数据库
                image_id = self.db.insert_image(metadata)
                if image_id is None:
                    skipped += 1
                    continue

                # 存入向量库
                self.vector_store.add_vector(image_id, vector)

                success += 1
                logger.info(f"入库成功: {file_path}")

            except Exception as e:
                failed += 1
                err_msg = str(e)
                logger.error(f"入库失败 {file_path}: {err_msg}")
                errors.append(f"{os.path.basename(file_path)}: {err_msg}")

        # 持久化向量索引
        self.vector_store.save()

        result = {
            "total": total, "success": success, "skipped": skipped,
            "failed": failed, "errors": errors,
        }
        logger.info(f"入库完成: {result}")
        return result

    def search_by_text(self, query_text: str, top_k: int = None,
                       threshold: float = None) -> List[Dict]:
        """文字语义搜图

        Args:
            query_text: 用户输入的自然语言描述
            top_k: 返回结果数量
            threshold: 最低相似度阈值

        Returns:
            检索结果列表 [{"id", "file_path", "file_name", "semantic_text",
                         "image_resolution", "similarity"}, ...]
        """
        # 检索前校验路径
        self._quick_path_check()

        # 提取文本向量
        text_vector = extract_text_vector(query_text, mode=self.model_mode)

        # 向量检索
        matches = self.vector_store.search(text_vector, top_k=top_k, threshold=threshold)

        if not matches:
            return []

        # 关联数据库查询详细信息
        image_ids = [mid for mid, _ in matches]
        score_map = {mid: score for mid, score in matches}
        images = self.db.get_images_by_ids(image_ids)

        results = []
        for img in images:
            # 过滤路径异常的图片
            if img.get("path_status") != "normal":
                if not os.path.isfile(img["file_path"]):
                    continue
            results.append({
                "id": img["id"],
                "file_path": img["file_path"],
                "file_name": img["file_name"],
                "semantic_text": img.get("semantic_text", ""),
                "image_resolution": img.get("image_resolution", ""),
                "similarity": round(score_map.get(img["id"], 0), 4),
            })

        # 按相似度降序排列
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results

    def search_by_image(self, query_image: Image.Image, top_k: int = None,
                        threshold: float = None) -> List[Dict]:
        """图片以图搜图

        Args:
            query_image: 用户上传的PIL Image对象
            top_k: 返回结果数量
            threshold: 最低相似度阈值

        Returns:
            检索结果列表
        """
        # 检索前校验路径
        self._quick_path_check()

        # 提取查询图片的特征向量
        query_image = query_image.convert("RGB")
        query_vector, _ = extract_image_vector(query_image, mode=self.model_mode)

        # 向量检索
        matches = self.vector_store.search(query_vector, top_k=top_k, threshold=threshold)

        if not matches:
            return []

        # 关联数据库查询
        image_ids = [mid for mid, _ in matches]
        score_map = {mid: score for mid, score in matches}
        images = self.db.get_images_by_ids(image_ids)

        results = []
        for img in images:
            if img.get("path_status") != "normal":
                if not os.path.isfile(img["file_path"]):
                    continue
            results.append({
                "id": img["id"],
                "file_path": img["file_path"],
                "file_name": img["file_name"],
                "semantic_text": img.get("semantic_text", ""),
                "image_resolution": img.get("image_resolution", ""),
                "similarity": round(score_map.get(img["id"], 0), 4),
            })

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results

    def _quick_path_check(self):
        """检索前快速路径校验（仅检查，不主动修复以避免延迟）"""
        error_records = self.db.get_images_by_status("path_error")
        for record in error_records:
            # 快速检查路径是否已恢复
            if os.path.isfile(record["file_path"]):
                self.db.update_path_status(record["id"], "normal")

    def get_all_images(self) -> List[Dict]:
        """获取所有已入库图片列表"""
        return self.db.get_all_images()

    def get_image_count(self) -> int:
        """获取入库图片总数"""
        return self.db.get_count()

    def delete_image(self, image_id: int):
        """删除指定图片记录及向量"""
        self.db.delete_image(image_id)
        self.vector_store.remove_vector(image_id)

    def clear_all_data(self):
        """清空所有数据"""
        self.db.clear_all()
        self.vector_store.clear()

    def repair_paths(self, new_root: Optional[str] = None) -> Dict:
        """手动触发路径修复

        Args:
            new_root: 可选的新根目录

        Returns:
            修复统计
        """
        check_path_validity(self.db)
        if new_root:
            return repair_with_new_root(self.db, self.vector_store, new_root)
        return repair_all_paths(self.db, self.vector_store)

    def get_path_errors(self) -> List[Dict]:
        """获取所有路径异常的记录"""
        errors = self.db.get_images_by_status("path_error")
        lost = self.db.get_images_by_status("file_lost")
        return errors + lost

    def close(self):
        """关闭服务，释放资源"""
        self.db.close()
