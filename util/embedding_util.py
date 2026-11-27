"""DashScope text embedding utility for semantic similarity."""
# 模块文档字符串：本模块提供基于阿里云DashScope的文本嵌入（text embedding）工具，
# 用于心理咨询AI系统中SEAOGraph的实体节点语义匹配，计算文本间的语义相似度。

from __future__ import annotations  # 启用延迟注解求值，允许在类型提示中使用尚未定义的类型
import os  # 导入操作系统接口模块，用于读取环境变量
from typing import List, Optional  # 导入类型提示工具，List用于标注列表类型，Optional用于标注可选类型

from dotenv import load_dotenv  # 从dotenv库导入load_dotenv函数，用于从.env文件加载环境变量

load_dotenv()  # 加载项目根目录下的.env文件中的环境变量到当前进程环境中

_DASHSCOPE_KEY = os.getenv("DASHSCOPE_API_KEY", "")  # 从环境变量中获取DashScope API密钥，若未设置则默认为空字符串（优雅降级的关键：无key时不会报错）


def get_embedding(text: str) -> List[float]:
    # 函数功能：调用阿里云DashScope的text-embedding-v3模型，将输入文本转换为高维向量表示
    # 参数text：待嵌入的文本字符串
    # 返回值：浮点数列表，表示文本的嵌入向量；若API密钥缺失或调用失败，则返回空列表（优雅降级）
    """Return a text embedding vector using DashScope text-embedding-v3.
    Returns empty list if key is unavailable or call fails.
    """
    if not _DASHSCOPE_KEY:  # 检查API密钥是否为空——若未配置密钥，直接返回空列表，实现优雅降级
        return []  # 降级策略：无API密钥时返回空列表，调用方可据此判断嵌入功能不可用
    try:  # 使用try-except包裹整个API调用过程，捕获任何可能的异常（网络错误、SDK未安装等）
        import dashscope  # 延迟导入dashscope SDK，作为可选依赖——仅在实际调用时才需要安装此库
        from dashscope import TextEmbedding  # 从dashscope中导入TextEmbedding类，用于调用文本嵌入API
        dashscope.api_key = _DASHSCOPE_KEY  # 设置dashscope SDK的全局API密钥，用于后续API请求的身份认证
        resp = TextEmbedding.call(  # 调用DashScope文本嵌入API，发起HTTP请求获取文本的向量表示
            model=TextEmbedding.Models.text_embedding_v3,  # 指定使用text-embedding-v3模型，这是阿里云提供的高质量文本嵌入模型
            input=text,  # 传入待嵌入的文本内容
        )  # API调用结束，resp为响应对象，包含状态码和输出结果
        if resp.status_code == 200:  # 检查HTTP响应状态码是否为200（成功）
            return resp.output["embeddings"][0]["embedding"]  # 从响应中提取嵌入向量：output字典 -> embeddings列表 -> 第一个结果 -> embedding向量
    except Exception:  # 捕获所有异常（包括ImportError、网络超时、解析错误等）
        pass  # 静默忽略异常，不向上抛出，确保嵌入功能不可用时不会影响系统其他部分的正常运行
    return []  # 兜底返回：若API调用失败或返回非200状态码，返回空列表（优雅降级）


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    # 函数功能：计算两个向量之间的余弦相似度，衡量它们在方向上的接近程度
    # 参数v1：第一个浮点数向量
    # 参数v2：第二个浮点数向量
    # 返回值：余弦相似度值，范围为[-1, 1]，1表示完全相同，0表示正交无关，-1表示完全相反；异常时返回0.0
    """Cosine similarity between two vectors."""
    if not v1 or not v2:  # 检查两个向量是否为空列表——若任一为空（例如嵌入获取失败导致的降级），直接返回0.0
        return 0.0  # 向量为空时返回0.0，表示无法计算相似度
    try:  # 使用try-except包裹numpy计算过程，numpy同样作为可选依赖处理
        import numpy as np  # 延迟导入numpy库，用于高效的向量数学运算
        a, b = np.array(v1), np.array(v2)  # 将Python列表转换为numpy数组，以便使用向量化运算
        denom = (np.linalg.norm(a) * np.linalg.norm(b))  # 计算分母：两个向量的L2范数（模长）的乘积
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0  # 若分母大于0，返回点积除以模长乘积（即余弦相似度）；若分母为0（零向量），返回0.0避免除零错误
    except Exception:  # 捕获所有异常（如numpy未安装、维度不匹配等）
        return 0.0  # 异常时返回0.0，确保不会因计算错误导致系统崩溃


def semantic_similarity(text1: str, text2: str) -> float:
    # 函数功能：端到端的文本语义相似度计算——先获取两段文本的嵌入向量，再计算余弦相似度
    # 用于SEAOGraph中的实体节点匹配，判断两个文本在语义层面的相近程度
    # 参数text1：第一段待比较的文本
    # 参数text2：第二段待比较的文本
    # 返回值：语义相似度值，范围为0到1之间；若嵌入功能不可用则返回0.0
    """End-to-end semantic similarity between two strings (0-1)."""
    e1 = get_embedding(text1)  # 调用get_embedding获取第一段文本的嵌入向量
    e2 = get_embedding(text2)  # 调用get_embedding获取第二段文本的嵌入向量
    return cosine_similarity(e1, e2)  # 计算并返回两个嵌入向量的余弦相似度，作为文本语义相似度的度量
