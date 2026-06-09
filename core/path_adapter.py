"""图片路径变更自动适配模块

自动检测并修复因图片移动、重命名、文件夹迁移导致的路径失效问题。
采用文件特征（大小/分辨率/MD5）+ CLIP向量相似度双重校验机制。
"""
import os
import logging
from typing import List, Dict, Optional, Tuple

from core.database import ImageDatabase
from core.vector_store import VectorStore
from core.collector import scan_image_files, extract_image_metadata
from core.ai_engine import extract_image_vector_hf, extract_image_vector_ollama
import config

logger = logging.getLogger(__name__)


def setup_logger():
    """配置路径适配专用日志"""
    file_handler = logging.FileHandler(config.LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)


setup_logger()


def check_path_validity(db: ImageDatabase) -> Tuple[List[Dict], List[Dict]]:
    """检测所有入库图片的路径有效性

    Returns:
        (异常记录列表, 正常记录列表)
    """
    all_images = db.get_all_images()
    error_records = []
    normal_records = []

    for img in all_images:
        if not os.path.isfile(img["file_path"]):
            db.update_path_status(img["id"], "path_error")
            img["path_status"] = "path_error"
            error_records.append(img)
            logger.info(f"路径异常: ID={img['id']}, path={img['file_path']}")
        else:
            if img["path_status"] != "normal":
                db.update_path_status(img["id"], "normal")
            normal_records.append(img)

    if error_records:
        logger.info(f"路径校验完成: {len(error_records)} 条异常, {len(normal_records)} 条正常")
    return error_records, normal_records


def _match_by_basic_features(candidate_path: str, target: Dict) -> bool:
    """基础特征匹配：文件大小 + 分辨率 + MD5

    Args:
        candidate_path: 候选图片路径
        target: 目标异常记录

    Returns:
        是否匹配
    """
    metadata = extract_image_metadata(candidate_path)
    if metadata is None:
        return False

    # 文件大小匹配
    if target.get("file_size") and metadata["file_size"] != target["file_size"]:
        return False

    # 分辨率匹配
    if target.get("image_resolution") and metadata["image_resolution"] != target["image_resolution"]:
        return False

    # MD5匹配（最强校验）
    if target.get("file_md5") and metadata["file_md5"] == target["file_md5"]:
        return True

    # 大小和分辨率都匹配，但MD5不匹配（可能被编辑过），返回False
    return False


def _match_by_vector_similarity(candidate_path: str, target_vector,
                                 threshold: float = None) -> bool:
    """CLIP向量相似度二次校验

    Args:
        candidate_path: 候选图片路径
        target_vector: 目标图片的原始特征向量
        threshold: 相似度阈值

    Returns:
        是否匹配
    """
    import numpy as np
    from PIL import Image

    threshold = threshold or config.PATH_MATCH_VECTOR_THRESHOLD
    try:
        with Image.open(candidate_path) as img:
            img = img.convert("RGB")
            if config.LOCAL_MODEL_SOURCE == "ollama":
                candidate_vector = extract_image_vector_ollama(img)
            else:
                candidate_vector = extract_image_vector_hf(img)

        similarity = float(np.dot(target_vector, candidate_vector))
        return similarity >= threshold
    except Exception as e:
        logger.error(f"向量匹配失败 {candidate_path}: {e}")
        return False


def repair_single_record(record: Dict, db: ImageDatabase,
                         vector_store: VectorStore,
                         search_dirs: Optional[List[str]] = None) -> bool:
    """修复单条路径异常记录

    Args:
        record: 异常图片记录
        db: 数据库实例
        vector_store: 向量存储实例
        search_dirs: 搜索目录列表，为None则使用原路径的父目录链

    Returns:
        是否修复成功
    """
    image_id = record["id"]
    target_vector = vector_store.get_vector_by_image_id(image_id)

    # 确定搜索范围
    if search_dirs is None:
        # 使用原路径的各级父目录作为搜索范围
        original_dir = os.path.dirname(record["file_path"])
        search_dirs = []
        # 向上取3级目录
        d = original_dir
        for _ in range(3):
            if d and os.path.isdir(d):
                search_dirs.append(d)
                parent = os.path.dirname(d)
                if parent == d:
                    break
                d = parent

    # 在搜索范围内查找候选图片
    existing_paths = db.get_all_paths()
    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue

        candidate_paths = scan_image_files(search_dir, existing_paths=existing_paths)

        for candidate_path in candidate_paths:
            # 第一重：基础特征匹配
            if not _match_by_basic_features(candidate_path, record):
                # 如果基础特征不匹配，但有向量数据，尝试向量匹配
                if target_vector is not None:
                    if _match_by_vector_similarity(candidate_path, target_vector):
                        db.update_path(image_id, candidate_path)
                        logger.info(f"路径修复(向量匹配): ID={image_id}, new_path={candidate_path}")
                        return True
                continue

            # 基础特征匹配成功
            if target_vector is not None:
                # 第二重：向量二次校验
                if _match_by_vector_similarity(candidate_path, target_vector):
                    db.update_path(image_id, candidate_path)
                    logger.info(f"路径修复(双重校验): ID={image_id}, new_path={candidate_path}")
                    return True
                else:
                    logger.info(f"向量校验未通过: ID={image_id}, candidate={candidate_path}")
                    continue
            else:
                # 无向量数据，仅基础特征匹配
                db.update_path(image_id, candidate_path)
                logger.info(f"路径修复(特征匹配): ID={image_id}, new_path={candidate_path}")
                return True

    # 未找到匹配，标记为文件丢失
    db.update_path_status(image_id, "file_lost")
    logger.info(f"路径修复失败，标记文件丢失: ID={image_id}, path={record['file_path']}")
    return False


def repair_all_paths(db: ImageDatabase, vector_store: VectorStore,
                     search_dirs: Optional[List[str]] = None) -> Dict:
    """批量修复所有路径异常记录

    Args:
        db: 数据库实例
        vector_store: 向量存储实例
        search_dirs: 指定搜索目录

    Returns:
        修复统计 {"total": N, "repaired": N, "lost": N}
    """
    error_records = db.get_images_by_status("path_error")
    if not error_records:
        return {"total": 0, "repaired": 0, "lost": 0}

    repaired = 0
    lost = 0

    for record in error_records:
        success = repair_single_record(record, db, vector_store, search_dirs)
        if success:
            repaired += 1
        else:
            lost += 1

    result = {"total": len(error_records), "repaired": repaired, "lost": lost}
    logger.info(f"批量路径修复完成: {result}")
    return result


def repair_with_new_root(db: ImageDatabase, vector_store: VectorStore,
                         new_root: str) -> Dict:
    """指定新根目录批量修复路径（适配整文件夹迁移场景）

    Args:
        db: 数据库实例
        vector_store: 向量存储实例
        new_root: 新的图片根目录

    Returns:
        修复统计
    """
    if not os.path.isdir(new_root):
        logger.warning(f"新根目录不存在: {new_root}")
        return {"total": 0, "repaired": 0, "lost": 0}

    return repair_all_paths(db, vector_store, search_dirs=[new_root])
