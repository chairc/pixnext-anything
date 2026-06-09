"""AI语义解析模块 - 统一接口层

提供三个统一接口，根据 mode 参数自动路由到对应引擎：
- generate_semantic_text: 生成图像语义描述
- extract_image_vector: 提取图像特征向量
- extract_text_vector: 提取文本特征向量

支持的推理模式：
- "local": 本地模型（HuggingFace 或 Ollama，由 config.LOCAL_MODEL_SOURCE 控制）
- "cloud": 云端API（OpenAI 兼容格式）
"""
import logging

import numpy as np
from PIL import Image

import config
from core.engines import (
    generate_semantic_text_hf,
    extract_image_vector_hf,
    extract_text_vector_hf,
    generate_semantic_text_ollama,
    extract_image_vector_ollama,
    extract_text_vector_ollama,
    generate_semantic_text_cloud,
    extract_image_vector_cloud,
    extract_text_vector_cloud,
)

logger = logging.getLogger(__name__)


def _is_ollama() -> bool:
    """判断本地模型是否使用 Ollama"""
    return config.LOCAL_MODEL_SOURCE == "ollama"


def generate_semantic_text(image: Image.Image, mode: str = "local") -> str:
    """生成图像语义描述文本（统一接口）

    Args:
        image: PIL Image对象
        mode: "local" 或 "cloud"

    Returns:
        语义描述文本
    """
    if mode == "local":
        # 本地模型根据配置选择 HuggingFace 或 Ollama
        if _is_ollama():
            return generate_semantic_text_ollama(image)
        else:
            return generate_semantic_text_hf(image)
    elif mode == "cloud":
        return generate_semantic_text_cloud(image)
    else:
        raise ValueError(f"不支持的模型模式: {mode}")


def extract_image_vector(image: Image.Image, mode: str = "local") -> tuple[np.ndarray, str]:
    """
    提取图像特征向量（统一接口）

    Args:
        image: PIL Image对象
        mode: "local" 或 "cloud"

    Returns:
        (归一化特征向量, 一句话简短描述) 元组
    """
    if mode == "local":
        # 本地模型根据配置选择 HuggingFace 或 Ollama
        if _is_ollama():
            return extract_image_vector_ollama(image)
        else:
            return extract_image_vector_hf(image)
    elif mode == "cloud":
        return extract_image_vector_cloud(image)
    else:
        raise ValueError(f"不支持的模型模式: {mode}")


def extract_text_vector(text: str, mode: str = "local") -> np.ndarray:
    """提取文本特征向量（统一接口）

    Args:
        text: 文本描述
        mode: "local" 或 "cloud"

    Returns:
        归一化特征向量
    """
    if mode == "local":
        # 本地模型根据配置选择 HuggingFace 或 Ollama
        if _is_ollama():
            return extract_text_vector_ollama(text)
        else:
            return extract_text_vector_hf(text)
    elif mode == "cloud":
        return extract_text_vector_cloud(text)
    else:
        raise ValueError(f"不支持的模型模式: {mode}")
