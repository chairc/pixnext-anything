"""AI引擎公共工具函数"""
import base64
import io

from PIL import Image

import config


def image_to_base64(image: Image.Image) -> str:
    """
    将 PIL Image 转为 Base64 编码字符串
    """
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=config.IMAGE_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
