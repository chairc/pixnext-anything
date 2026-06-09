"""图片采集与预处理模块

负责本地文件夹图片资源的批量扫描、读取、格式校验与预处理。
支持递归遍历、损坏文件过滤、图像标准化、增量扫描。
"""
import os
import hashlib
import logging
from typing import List, Dict, Optional

from PIL import Image
import numpy as np

import config

logger = logging.getLogger(__name__)


def scan_image_files(folder_path: str, existing_paths: Optional[set] = None) -> List[str]:
    """
    递归扫描指定目录下所有支持的图片文件路径

    Args:
        folder_path: 目标文件夹路径
        existing_paths: 已入库的图片路径集合，用于增量扫描过滤

    Returns:
        图片文件绝对路径列表
    """
    if not os.path.isdir(folder_path):
        logger.warning(f"目录不存在: {folder_path}")
        return []

    image_paths = []
    existing_paths = existing_paths or set()

    for root, _, files in os.walk(folder_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in config.SUPPORTED_IMAGE_EXTENSIONS:
                continue
            full_path = os.path.abspath(os.path.join(root, fname))
            # 增量扫描：跳过已入库且路径有效的图片
            if full_path in existing_paths:
                continue
            image_paths.append(full_path)

    logger.info(f"扫描目录 {folder_path}，发现 {len(image_paths)} 张新图片")
    return image_paths


def validate_image(file_path: str) -> bool:
    """
    校验图片文件是否有效（非损坏、非空）

    Args:
        file_path: 图片文件路径

    Returns:
        是否为有效图片
    """
    try:
        if not os.path.isfile(file_path):
            return False
        if os.path.getsize(file_path) == 0:
            return False
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def preprocess_image(file_path: str) -> Optional[np.ndarray]:
    """
    图片预处理：读取并标准化图像数据

    将图片转换为RGB模式，等比缩放至最大边长以内，返回numpy数组。

    Args:
        file_path: 图片文件路径

    Returns:
        预处理后的图像numpy数组，失败返回None
    """
    try:
        with Image.open(file_path) as img:
            img = img.convert("RGB")
            # 等比缩放
            max_size = config.IMAGE_MAX_SIZE
            w, h = img.size
            if max(w, h) > max_size:
                ratio = max_size / max(w, h)
                new_w, new_h = int(w * ratio), int(h * ratio)
                img = img.resize((new_w, new_h), Image.LANCZOS)
            return np.array(img)
    except Exception as e:
        logger.error(f"预处理图片失败 {file_path}: {e}")
        return None


def compute_file_md5(file_path: str) -> Optional[str]:
    """
    计算文件MD5哈希值

    Args:
        file_path: 文件路径

    Returns:
        MD5哈希字符串，失败返回None
    """
    try:
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception as e:
        logger.error(f"计算MD5失败 {file_path}: {e}")
        return None


def extract_image_metadata(file_path: str) -> Optional[Dict]:
    """
    提取图片元数据信息

    Args:
        file_path: 图片文件路径

    Returns:
        包含元数据的字典，失败返回None
    """
    if not validate_image(file_path):
        return None

    try:
        file_stat = os.stat(file_path)
        with Image.open(file_path) as img:
            width, height = img.size

        return {
            "file_path": os.path.abspath(file_path),
            "file_name": os.path.basename(file_path),
            "file_size": file_stat.st_size,
            "image_resolution": f"{width}x{height}",
            "file_md5": compute_file_md5(file_path),
        }
    except Exception as e:
        logger.error(f"提取元数据失败 {file_path}: {e}")
        return None
