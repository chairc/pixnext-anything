"""系统全局配置文件"""
import os

# ============ 基础路径配置 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "image_store.db")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
FAISS_ID_MAP_PATH = os.path.join(DATA_DIR, "faiss_id_map.json")
LOG_PATH = os.path.join(DATA_DIR, "path_adapter.log")

# 确保数据目录存在
os.makedirs(DATA_DIR, exist_ok=True)

# ============ 支持的图片格式 ============
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ============ 图像预处理配置 ============
IMAGE_MAX_SIZE = 1024  # 最大边长，超过则等比缩放
IMAGE_QUALITY = 85  # JPEG压缩质量

# ============ 模型配置 ============
# 本地模型来源: "huggingface" 或 "ollama"
LOCAL_MODEL_SOURCE = "ollama"

# HuggingFace模型名称
LOCAL_LLM_MODEL = "llava-hf/llava-1.5-7b-hf"
LOCAL_CLIP_MODEL = "openai/clip-vit-base-patch32"

# Ollama模型配置
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "")
OLLAMA_LLM_MODEL = "qwen3-vl:2b"
OLLAMA_EMBED_MODEL = "bge-m3:latest"

# CLIP向量维度
CLIP_VECTOR_DIM = 512

# ============ 云端API配置 ============
CLOUD_API_PROVIDER = "openai"
CLOUD_API_KEY = os.environ.get("CLOUD_API_KEY", "")
CLOUD_API_BASE_URL = os.environ.get("CLOUD_API_BASE_URL", "")
CLOUD_MODEL_NAME = os.environ.get("CLOUD_MODEL_NAME", "")

# 云端Embedding配置（用于向量提取，需支持 OpenAI 兼容的 /v1/embeddings 接口）
CLOUD_EMBED_API_KEY = os.environ.get("CLOUD_EMBED_API_KEY", "")
CLOUD_EMBED_API_BASE_URL = os.environ.get("CLOUD_EMBED_API_BASE_URL", "")
CLOUD_EMBED_MODEL = os.environ.get("CLOUD_EMBED_MODEL", "")
CLOUD_EMBED_DIM = int(os.environ.get("CLOUD_EMBED_DIM", "1024"))

# ============ 检索配置 ============
DEFAULT_TOP_K = 20  # 默认返回结果数
DEFAULT_SIMILARITY_THRESHOLD = 0.3  # 最低相似度阈值
PATH_MATCH_VECTOR_THRESHOLD = 0.98  # 路径修复向量匹配阈值

# ============ 语义描述配置 ============
# True: 使用详细描述（调用generate_semantic_text，耗时较长但描述更丰富）
# False: 使用简短描述（extract_image_vector附带的一句话描述，速度快）
USE_DETAILED_SEMANTIC_TEXT = False

# ============ SQLite表名 ============
IMAGE_TABLE_NAME = "pixnext_image"
