"""AI引擎模块

提供多种AI推理后端：
- HuggingFace: 本地 LLaVA + CLIP 模型
- Ollama: 本地 Ollama 服务
- Cloud: 云端API（OpenAI兼容格式）
"""

from core.engines.huggingface import (
    generate_semantic_text_hf,
    extract_image_vector_hf,
    extract_text_vector_hf,
)
from core.engines.ollama import (
    generate_semantic_text_ollama,
    extract_image_vector_ollama,
    extract_text_vector_ollama,
)
from core.engines.cloud import (
    generate_semantic_text_cloud,
    extract_image_vector_cloud,
    extract_text_vector_cloud,
)

__all__ = [
    # HuggingFace
    "generate_semantic_text_hf",
    "extract_image_vector_hf",
    "extract_text_vector_hf",
    # Ollama
    "generate_semantic_text_ollama",
    "extract_image_vector_ollama",
    "extract_text_vector_ollama",
    # Cloud
    "generate_semantic_text_cloud",
    "extract_image_vector_cloud",
    "extract_text_vector_cloud",
]
