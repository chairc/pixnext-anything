"""HuggingFace 本地模型引擎

使用 LLaVA 进行图像语义描述，CLIP 进行向量编码。
"""
import logging

import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)

# ============ 模型缓存 ============
_llm_model = None
_llm_processor = None
_clip_model = None
_clip_processor = None


def _load_llm():
    """懒加载 HuggingFace 本地 LLaVA 多模态大模型"""
    global _llm_model, _llm_processor
    if _llm_model is not None:
        return _llm_model, _llm_processor

    try:
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        logger.info(f"加载 HuggingFace LLaVA 模型: {config.LOCAL_LLM_MODEL} ...")
        _llm_processor = AutoProcessor.from_pretrained(config.LOCAL_LLM_MODEL)
        _llm_model = LlavaForConditionalGeneration.from_pretrained(
            config.LOCAL_LLM_MODEL,
            torch_dtype="auto",
            device_map="auto",
        )
        logger.info("HuggingFace LLaVA 模型加载完成")
        return _llm_model, _llm_processor
    except Exception as e:
        logger.error(f"加载 HuggingFace LLaVA 模型失败: {e}")
        raise


def _load_clip():
    """懒加载 HuggingFace 本地 CLIP 向量编码模型"""
    global _clip_model, _clip_processor
    if _clip_model is not None:
        return _clip_model, _clip_processor

    try:
        from transformers import CLIPModel, CLIPProcessor
        logger.info(f"加载 HuggingFace CLIP 模型: {config.LOCAL_CLIP_MODEL} ...")
        _clip_processor = CLIPProcessor.from_pretrained(config.LOCAL_CLIP_MODEL)
        _clip_model = CLIPModel.from_pretrained(config.LOCAL_CLIP_MODEL)
        logger.info("HuggingFace CLIP 模型加载完成")
        return _clip_model, _clip_processor
    except Exception as e:
        logger.error(f"加载 HuggingFace CLIP 模型失败: {e}")
        raise


def generate_semantic_text_hf(image: Image.Image) -> str:
    """使用 HuggingFace LLaVA 模型生成图像语义描述文本"""
    model, processor = _load_llm()
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": "请直接并详细描述这张图片的内容，包括场景、物体、颜色、动作等关键信息，限制500字。"
                },
            ],
        },
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=256)
    generated_text = processor.decode(output[0], skip_special_tokens=True)
    if "assistant" in generated_text.lower():
        generated_text = generated_text.split("assistant")[-1].strip()
    return generated_text


def extract_image_vector_hf(image: Image.Image) -> tuple[np.ndarray, str]:
    """
    使用 HuggingFace 提取图像特征向量

    策略：先用LLaVA生成简短描述，再用CLIP提取图像向量。

    Returns:
        (特征向量, 一句话简短描述) 元组
    """
    # 先用LLaVA生成简短描述
    model, processor = _load_llm()
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": "用一句话简要描述这张图片的核心内容。"
                },
            ],
        },
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=100)
    desc_short_text = processor.decode(output[0], skip_special_tokens=True)
    if "assistant" in desc_short_text.lower():
        desc_short_text = desc_short_text.split("assistant")[-1].strip()

    # 用CLIP提取图像向量
    clip_model, clip_processor = _load_clip()
    clip_inputs = clip_processor(images=image, return_tensors="pt")
    features = clip_model.get_image_features(**clip_inputs)
    vector = features.detach().cpu().numpy().flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    logger.info(f"HuggingFace image_vector描述: {desc_short_text}")
    return vector, desc_short_text


def extract_text_vector_hf(text: str) -> np.ndarray:
    """
    使用 HuggingFace CLIP 模型提取文本特征向量
    """
    model, processor = _load_clip()
    inputs = processor(text=text, return_tensors="pt", padding=True)
    features = model.get_text_features(**inputs)
    vector = features.detach().cpu().numpy().flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector
