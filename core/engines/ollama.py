"""Ollama 本地模型引擎

使用 Ollama 服务进行多模态推理和文本嵌入。
"""
import logging

import numpy as np
from PIL import Image
from typing import Tuple

import config
from core.engines.base import image_to_base64

logger = logging.getLogger(__name__)

# ============ 客户端缓存 ============
_client = None


def _get_client():
    """获取 Ollama 客户端实例"""
    global _client
    if _client is None:
        try:
            import ollama
            _client = ollama.Client(host=config.OLLAMA_BASE_URL)
            logger.info(f"Ollama 客户端已连接: {config.OLLAMA_BASE_URL}")
        except Exception as e:
            logger.error(f"连接 Ollama 失败: {e}")
            raise
    return _client


def generate_semantic_text_ollama(image: Image.Image) -> str:
    """
    使用 Ollama 多模态模型生成图像语义描述文本
    """
    client = _get_client()
    b64_img = image_to_base64(image)

    response = client.chat(
        model=config.OLLAMA_LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": "请直接并详细描述这张图片的内容，包括场景、物体、颜色、动作等关键信息，限制500字。",
                "images": [b64_img],
            }
        ],
    )
    desc_text = response["message"]["content"]
    logger.info(f"Ollama semantic_text描述: {desc_text}")
    return desc_text


def extract_image_vector_ollama(image: Image.Image) -> tuple[np.ndarray, str]:
    """
    使用 Ollama 提取图像特征向量

    策略：先用多模态模型生成简短描述，再用嵌入模型编码为向量。

    Returns:
        (特征向量, 一句话简短描述) 元组
    """
    client = _get_client()
    b64_img = image_to_base64(image)

    # 生成简短描述用于向量化
    response = client.chat(
        model=config.OLLAMA_LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": "用一句话简要描述这张图片的核心内容。",
                "images": [b64_img],
            }
        ],
    )
    desc_short_text = response["message"]["content"]

    # 用嵌入模型将描述文本转为向量
    logger.info(f"Ollama image_vector描述: {desc_short_text}")
    vector = extract_text_vector_ollama(desc_short_text)
    return vector, desc_short_text


def extract_text_vector_ollama(text: str) -> np.ndarray:
    """
    使用 Ollama 嵌入模型提取文本特征向量
    """
    client = _get_client()

    response = client.embeddings(
        model=config.OLLAMA_EMBED_MODEL,
        prompt=text,
    )
    vector = np.array(response["embedding"], dtype=np.float32)

    # 自动更新向量维度
    if config.CLIP_VECTOR_DIM != len(vector):
        logger.info(f"检测到嵌入维度变化: {config.CLIP_VECTOR_DIM} -> {len(vector)}")
        config.CLIP_VECTOR_DIM = len(vector)

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector
