import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels

# 增加调试日志
import logging
import sys
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger("llama_index").addHandler(logging.StreamHandler(stream=sys.stdout))

load_dotenv()
api_key = os.getenv('DASHSCOPE_API_KEY')
print(f"-- debug -- openai api key is {api_key[0:10]}******")

from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.schema import Document

Settings.llm = OpenAILike(
    model="qwen-plus",
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=api_key,
    is_chat_model=True
)

doc = Document(
    id_='f3165b8b-deb0-40b0-b5d2-6224480a17d8',
    text=("""
    ### 第七条 事假  
    1. 员工因私事必须本人处理的，可申请事假。  
    2. 事假需提前申请并获直属主管批准，紧急情况可事后补办手续。  
    3. 事假为无薪假，按日扣除相应工资。  
    4. 每月事假原则上不超过3天，全年累计不超过15天，特殊情况需经人力资源部及公司领导审批。
    """
    ),
    metadata={"title": "Vacation Questions"}
)

# Token 切片
"""
splitter = TokenTextSplitter(
    chunk_size=16,
    chunk_overlap=0,
    separator="\n"
)
nodes = splitter.get_nodes_from_documents([doc])
for node in nodes:
    print(node.text)
    print(node.metadata)
"""

# 句子切片
"""
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser import SentenceWindowNodeParser
sentence_splitter = SentenceSplitter(
    chunk_size=256,
    chunk_overlap=0
)
#evaluate_splitter(sentence_splitter, documents, question, ground_truth, "Sentence")

nodes = sentence_splitter.get_nodes_from_documents([doc])
for node in nodes:
    print(node.text)
    print(node.metadata)
"""

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser import SentenceWindowNodeParser
# 新版本需要从postprocessor导入,而不是node_parser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

# ==================== 句子窗口切片完整流程 ====================
"""
# 1. 创建句子窗口解析器
sentence_window_splitter = SentenceWindowNodeParser.from_defaults(
    window_size=6,                    # 窗口大小（前后各3个句子）
    window_metadata_key="window",     # 窗口文本存储的metadata键
    original_text_metadata_key="original_text",  # 原始文本存储的metadata键
)

Settings.embed_model = DashScopeEmbedding(
    model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3,
    embed_batch_size=6,
    embed_input_length=8192
)

# 2. 使用解析器切分文档
nodes = sentence_window_splitter.get_nodes_from_documents([doc])
for node in nodes:
    print(node.text)
    print(node.metadata)

# 3. 打印切分结果（展示每个node的文本和metadata）
print("=" * 60)
print("句子窗口切片结果：")
print("=" * 60)
for i, node in enumerate(nodes):
    print(f"\n--- Node {i+1} ---")
    print(f"文本内容: {node.text.strip()}")
    print(f"窗口内容: {node.metadata.get('window', 'N/A')[:100]}...")  # 只显示前100字符
    print(f"原始文本: {node.metadata.get('original_text', 'N/A')[:100]}...")
    print(f"元数据: {node.metadata}")

# 4. 创建索引（使用窗口化的nodes）
print("\n" + "=" * 60)
print("创建向量索引...")
print("=" * 60)
index = VectorStoreIndex(nodes)
#index = VectorStoreIndex.from_documents([doc])

# 5. 创建查询引擎（配置后处理器）
query_engine = index.as_query_engine(
    similarity_top_k=5,
    streaming=True,
    node_postprocessors=[
        MetadataReplacementPostProcessor(
            target_metadata_key="window"  # 查询时用window内容替换原始文本
        )
    ]
)

# 6. 测试查询
print("\n" + "=" * 60)
print("测试查询：")
print("=" * 60)
question = "事假有什么规定？"
print(f"问题: {question}")
response = query_engine.query(question)
print(f"回答: {response}")
"""

# ==================== 语义切片完整流程 ====================
from llama_index.core.node_parser import SemanticSplitterNodeParser
#from llama_index.core import Settings
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels
Settings.embed_model = DashScopeEmbedding(
    model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3,
    embed_batch_size=6,
    embed_input_length=8192
)

semantic_splitter = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=Settings.embed_model
)
nodes = semantic_splitter.get_nodes_from_documents([doc])
for node in nodes:
    print(node.text)
    print(node.metadata)