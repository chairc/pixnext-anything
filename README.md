# PixNext Anything - 图片语义智能检索系统

一个基于AI的图片语义智能检索系统，支持通过文字描述或上传图片来搜索相似图片。

## 功能特性

- **文字搜图**：输入自然语言描述，AI理解语义后检索匹配图片
- **图片搜图**：上传图片，基于视觉特征检索相似图片
- **多模型支持**：支持HuggingFace、Ollama、云端API三种AI引擎
- **向量检索**：使用FAISS进行高效的向量相似度检索
- **Streamlit UI**：美观的Web界面，操作简单直观
- **批量导入**：支持批量导入文件夹中的图片

## 系统架构

```
pixnext-anything/
├── app.py              # Streamlit主界面
├── config.py           # 全局配置
├── core/               # 核心功能模块
│   ├── engines/        # AI引擎实现
│   │   ├── base.py     # 引擎基类
│   │   ├── huggingface.py
│   │   ├── ollama.py
│   │   └── cloud.py
│   ├── ai_engine.py    # 引擎工厂
│   ├── collector.py    # 图片采集器
│   ├── database.py     # SQLite数据库
│   ├── vector_store.py # FAISS向量存储
│   └── service.py      # 业务服务层
├── data/               # 数据存储目录
├── start.bat           # Windows启动脚本
├── start.sh            # Linux/Mac启动脚本
└── requirements.txt    # Python依赖
```

## 快速开始

### 环境要求

- Python 3.8+
- Ollama（本地模型模式）或云端API密钥

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动系统

**Windows:**
```bash
start.bat
```

**Linux/Mac:**
```bash
chmod +x start.sh
./start.sh
```

**手动启动:**
```bash
streamlit run app.py
```

## 配置说明

编辑 `config.py` 文件进行配置：

### AI引擎选择

```python
# 本地模型来源: "huggingface" 或 "ollama"
LOCAL_MODEL_SOURCE = "ollama"
```

### Ollama配置

```python
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_LLM_MODEL = "qwen3-vl:2b"
OLLAMA_EMBED_MODEL = "bge-m3:latest"
```

### 云端API配置

```python
CLOUD_API_PROVIDER = "openai"
CLOUD_API_KEY = "your-api-key"
CLOUD_API_BASE_URL = "https://api.example.com/v1"
CLOUD_MODEL_NAME = "model-name"
```

## 使用指南

1. 启动系统后，在浏览器中打开 `http://localhost:8501`
2. 在侧边栏选择AI引擎模式
3. 点击"导入文件夹"添加图片目录
4. 等待系统建立索引
5. 在搜索框输入文字描述或上传图片进行检索

## 技术栈

- **前端**：Streamlit
- **AI模型**：CLIP、LLaVA、Qwen-VL、BGE-M3
- **向量检索**：FAISS
- **数据库**：SQLite
- **图像处理**：OpenCV、Pillow

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 许可。