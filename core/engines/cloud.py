"""云端API引擎

使用 OpenAI 兼容格式的云端API进行多模态推理和文本嵌入。
"""
import logging

import numpy as np
from PIL import Image
from openai import OpenAI

import config
from core.engines.base import image_to_base64

logger = logging.getLogger(__name__)

# ============ 客户端缓存 ============
_client = None


def _get_client():
    """获取 OpenAI 客户端实例"""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.CLOUD_API_KEY,
            base_url=config.CLOUD_API_BASE_URL,
        )
        logger.info(f"OpenAI 客户端已初始化: {config.CLOUD_API_BASE_URL}")
    return _client


def generate_semantic_text_cloud(image: Image.Image) -> str:
    """
    使用云端API生成图像语义描述文本，用于展示图片内容
    """
    b64_img = image_to_base64(image)
    client = _get_client()

    try:
        response = client.chat.completions.create(
            model=config.CLOUD_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "请直接并详细描述这张图片的内容，包括场景、物体、颜色、动作等关键信息，限制500字。"
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                }
            ],
            max_tokens=1024,
        )
        desc_text = response.choices[0].message.content
        if not desc_text:
            logger.warning("云端LLM返回空描述")
            return ""
        logger.info(f"云端LLM semantic_text描述: {desc_text}")
        return desc_text
    except Exception as e:
        logger.error(f"云端LLM调用失败: {e}")
        return ""


def extract_image_vector_cloud(image: Image.Image) -> tuple[np.ndarray, str]:
    """
    云端模式下提取图像特征向量，用于相似度检索

    策略：先用云端LLM生成简短描述，再用Embedding API编码为向量。
    - 若配置了云端Embedding模型，则用云端Embedding提取向量
    - 若未配置云端Embedding模型，则用本地Embedding模型提取向量

    Returns:
        (特征向量, 一句话简短描述) 元组
    """
    # 先用云端LLM生成简短描述
    b64_img = image_to_base64(image)
    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=config.CLOUD_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "用一句话简要描述这张图片的核心内容。"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_img}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=200,
        )
        desc_text = response.choices[0].message.content
        if not desc_text:
            logger.warning("云端LLM image_vector返回空描述，回退到本地模型")
            vector, fallback_desc = _fallback_image_vector(image)
            return vector, fallback_desc
        logger.info(f"云端LLM image_vector描述: {desc_text}")
        
        # 优先使用云端Embedding，未配置则使用本地Embedding
        if _has_embed_config():
            # 云端Embedding
            vector = _extract_text_vector(desc_text)
        else:
            # 本地Embedding
            vector = _fallback_text_vector(desc_text)
        return vector, desc_text
    except Exception as e:
        logger.error(f"云端LLM调用失败，回退到本地模型: {e}")
        vector, fallback_desc = _fallback_image_vector(image)
        return vector, fallback_desc


def extract_text_vector_cloud(text: str) -> np.ndarray:
    """
    云端模式下提取文本特征向量

    使用云端Embedding API，若未配置则回退到本地模型。
    """
    if not _has_embed_config():
        return _fallback_text_vector(text)

    return _extract_text_vector(text)


def _has_embed_config() -> bool:
    """
    检查是否配置了云端Embedding模型
    """
    return hasattr(config, 'CLOUD_EMBED_MODEL') and bool(config.CLOUD_EMBED_MODEL)


def _extract_text_vector(text: str) -> np.ndarray:
    """
    使用云端Embedding API提取文本特征向量
    """
    client = _get_client()
    try:
        response = client.embeddings.create(
            model=config.CLOUD_EMBED_MODEL,
            input=text,
        )
        vector = np.array(response.data[0].embedding, dtype=np.float32)

        # 自动更新向量维度
        if config.CLIP_VECTOR_DIM != len(vector):
            logger.info(f"云端Embedding维度: {config.CLIP_VECTOR_DIM} -> {len(vector)}")
            config.CLIP_VECTOR_DIM = len(vector)

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector
    except Exception as e:
        logger.error(f"云端Embedding调用失败: {e}")
        return None


def _fallback_image_vector(image: Image.Image) -> tuple[np.ndarray, str]:
    """
    未配置云端Embedding时，回退到本地模型提取图像向量

    Returns:
        (特征向量, 一句话简短描述) 元组
    """
    from core.engines.ollama import extract_image_vector_ollama
    from core.engines.huggingface import extract_image_vector_hf

    logger.warning("未配置云端Embedding模型，回退到本地模型")
    if config.LOCAL_MODEL_SOURCE == "ollama":
        return extract_image_vector_ollama(image)
    return extract_image_vector_hf(image)


def _fallback_text_vector(text: str) -> np.ndarray:
    """
    未配置云端Embedding时，回退到本地模型提取文本向量
    """
    from core.engines.ollama import extract_text_vector_ollama
    from core.engines.huggingface import extract_text_vector_hf

    logger.warning("未配置云端Embedding模型，回退到本地模型")
    if config.LOCAL_MODEL_SOURCE == "ollama":
        return extract_text_vector_ollama(text)
    return extract_text_vector_hf(text)
