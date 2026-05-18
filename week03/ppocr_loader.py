"""
PP-OCRv5 Loader 使用示例

展示如何在 LlamaIndex 中使用 PP-OCRv5 图片识别 Loader。
"""

import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels

from base import PPOCRv5Loader
from llama_index.core import SummaryIndex

load_dotenv()
api_key = os.getenv('DASHSCOPE_API_KEY')
print(f"-- debug -- openai api key is {api_key[0:10]}******")

Settings.llm = OpenAILike(
    model="qwen-plus",
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=api_key,
    is_chat_model=True
)

Settings.embed_model = DashScopeEmbedding(
    model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3,
    embed_batch_size=6,
    embed_input_length=8192
)

# ============================================
# 方式1: 直接使用 PPOCRv5Loader
# ============================================

# 初始化 Loader（支持多种语言：ch, en, japan, korean 等）
loader = PPOCRv5Loader(
    lang='ch',           # 中文识别
    use_gpu=False,       # 是否使用 GPU
    use_angle_cls=True   # 是否启用方向分类器
)

# 单张图片识别
image_path = "./data/1.png"
documents = loader.load_data(image_path)

for doc in documents:
    print(f"识别文字: {doc.text}")
    print(f"元信息: {doc.extra_info}")

# ============================================
# 方式2: 批量处理多张图片
# ============================================

image_paths = [
    "./data/1.png",
    "./data/2.png"
]
documents = loader.load_data(image_paths)

# ============================================
# 方式3: 每个文字框独立创建 Document
# ============================================

documents_per_box = loader.load_data_per_box(image_path)
for doc in documents_per_box:
    print(f"文字: {doc.text}, 置信度: {doc.extra_info.get('confidence')}")

# ============================================
# 方式4: 获取详细 OCR 结果
# ============================================

ocr_result = loader.detect_and_recognize(image_path)
print(f"完整文字: {ocr_result['full_text']}")
print(f"文字块数量: {ocr_result['num_blocks']}")

for block in ocr_result['text_blocks']:
    print(f"  文字: {block['text']}, 置信度: {block['confidence']:.2f}")

# ============================================
# 方式5: 与 LlamaIndex 索引集成
# ============================================

# 创建文档索引
index = SummaryIndex.from_documents(documents)

# 创建查询引擎
query_engine = index.as_query_engine()

# 查询
response = query_engine.query("图片中有什么内容？")
print(response)

# 查询图片1
response = query_engine.query("控制层面路由传播方向？")
print(response)

# 查询图片2
response = query_engine.query("路由88.88.26.0/24的下一跳出接口？")
print(response)

# ============================================
# 方式6: 在 SimpleDirectoryReader 中使用
# ============================================

# 如果你将图片放在一个目录下，可以这样使用
# from llama_index.core import SimpleDirectoryReader
# 
# documents = SimpleDirectoryReader(
#     "./images",
#     file_extractor={
#         ".png": loader,
#         ".jpg": loader,
#         ".jpeg": loader
#     }
# ).load_data()
if __name__ == "__main__":
    # 使用示例
    # query_engine = build_image_rag_pipeline("./images", lang='ch')
    # response = query_engine.query("图片中的文字内容是什么？")
    # print(response)
    pass
print("使用示例完成！")
