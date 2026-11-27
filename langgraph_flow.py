"""
LangGraph 情感反映流水线模块 (langgraph_flow.py)

本模块是心理咨询AI系统的核心编排层，对应设计文档第4章（系统架构）和第11章（流水线设计）。

整体架构：
    使用 LangGraph 的 StateGraph 构建一条包含5个节点的顺序处理流水线，
    每轮对话（来访者发言）都会依次经过以下处理阶段：

    1. extract_seao   → 信息提取层：从来访者发言中提取 S(情境)/E(情绪)/A(行为)/O(结果) 结构化信息
    2. update_graph   → 动态SEAO因果图引擎：将提取结果合并到因果图谱，并运行图算法检测结构性模式
    3. detect_patterns → 心理动力学模式识别引擎：借助LLM识别深层心理动力学模式
    4. plan_intervention → 干预规划层：基于模式和工作记忆，决定是否/如何进行情感反映
    5. generate_response → 语言生成层：生成咨询师的自然语言回应，并定期更新长程案例概念化

双轨记忆架构（对应设计文档第9章）：
    - WorkingMemory（工作记忆）：每轮更新，包含 window_of_tolerance（耐受窗口）、
      defensive_level（防御水平）、client_receptivity（来访者接受度）等实时状态
    - CaseFormulation（长程案例概念化）：每5轮通过LLM更新，保存对来访者问题的整体理解

LLM调用：
    使用 DeepSeek API（OpenAI 兼容协议），每个节点有独立的 System Prompt 和 User Prompt。

调试支持：
    每个节点生成 DebugEntry，记录完整的 LLM 输入/输出，用于前端调试面板展示。
    debug_log 字段通过 Annotated[List, operator.add] 实现跨节点自动累加。
"""

from __future__ import annotations  # 启用延迟类型注解求值，使类型提示中可以使用前向引用

import json
import os
import asyncio
from typing import Any, Dict, List, Optional, TypedDict, Annotated
import operator  # 用于 Annotated 中指定 debug_log 的归并策略（列表拼接）

from dotenv import load_dotenv  # 从 .env 文件加载环境变量（如 API 密钥）
from openai import OpenAI  # OpenAI 兼容客户端，用于调用 DeepSeek API

# 导入 SEAO 因果图引擎和 JSON 解析工具
from seao_graph import SEAOGraph, extract_json_from_text

# 导入数据模型：工作记忆、检测到的模式、干预目标、调试条目
from models import WorkingMemory, DetectedPattern, InterventionGoal, DebugEntry

# 导入各节点的 System Prompt 和 User Prompt 模板
from prompts import (
    SEAO_EXTRACTION_SYSTEM, SEAO_EXTRACTION_PROMPT,       # 节点1: SEAO提取
    PATTERN_DETECTION_SYSTEM, PATTERN_DETECTION_PROMPT,   # 节点3: 模式识别
    INTERVENTION_PLANNING_SYSTEM, INTERVENTION_PLANNING_PROMPT,  # 节点4: 干预规划
    RESPONSE_GENERATION_SYSTEM, RESPONSE_GENERATION_PROMPT,      # 节点5: 回应生成
    CASE_FORMULATION_PROMPT,  # 案例概念化更新的 Prompt 模板
)

# 加载 .env 文件中的环境变量（主要是 DEEPSEEK_API_KEY）
load_dotenv()

# ── LLM 客户端初始化 ─────────────────────────────────────────────────────
# 创建 OpenAI 兼容客户端，指向 DeepSeek API 端点
# DeepSeek API 遵循 OpenAI 协议，因此可以直接使用 OpenAI SDK
_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # 从环境变量获取 API 密钥
    base_url="https://api.deepseek.com",     # DeepSeek API 的基础 URL
)


def llm_call(system: str, user: str, model: str = "deepseek-chat",
             temperature: float = 0.3) -> str:
    """
    同步 LLM 调用函数，返回模型生成的文本。

    这是所有节点共用的底层 LLM 调用接口。
    每个节点通过传入不同的 system prompt 和 user prompt 来实现各自的功能。

    参数:
        system: System Prompt，定义 LLM 扮演的角色和任务要求
        user: User Prompt，包含当前轮次的具体输入信息
        model: 模型名称，默认使用 deepseek-chat
        temperature: 生成温度，值越低输出越确定性（提取类任务用低值，生成类任务用高值）

    返回:
        LLM 生成的文本内容
    """
    resp = _client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},  # 系统角色提示
            {"role": "user", "content": user},       # 用户输入提示
        ],
        temperature=temperature,
        max_tokens=20000,  # 限制最大输出 token 数
    )
    # 返回第一个候选回复的文本内容，若为 None 则返回空字符串
    return resp.choices[0].message.content or ""


# ── LangGraph 状态定义 ───────────────────────────────────────────────────
# ConversationState 是 LangGraph 流水线的核心状态容器。
# 使用 TypedDict 定义，所有节点通过读写此状态进行数据传递。
# 每个节点接收完整状态作为输入，返回需要更新的字段子集。

class ConversationState(TypedDict):
    # === 核心对话数据 ===
    messages: List[Dict[str, str]]           # 完整对话历史，每条消息格式为 {role: "user"/"assistant", content: "..."}
    turn_count: int                          # 当前对话轮次计数

    # === SEAO 因果图（序列化为字典以兼容 LangGraph 的状态管理）===
    graph_dict: Dict[str, Any]               # SEAOGraph 的序列化字典表示

    # === 工作记忆（序列化为字典，对应设计文档第9章的短程记忆）===
    working_memory: Dict[str, Any]           # WorkingMemory 的序列化字典表示，每轮更新

    # === 长程案例概念化（对应设计文档第9章的长程记忆）===
    case_formulation: str                    # 案例概念化文本，每5轮通过 LLM 更新

    # === 各节点的单轮输出（在节点间传递中间结果）===
    extraction_result: Dict[str, Any]        # 节点1输出：SEAO 提取结果
    patterns_result: List[Dict[str, Any]]    # 节点3输出：识别到的心理动力学模式列表
    intervention_plan: Dict[str, Any]        # 节点4输出：干预计划
    final_response: str                      # 节点5输出：最终生成的咨询师回应

    # === 调试日志 ===
    # 使用 Annotated[List, operator.add] 声明归并策略：
    # 每个节点返回的 debug_log 列表会通过 operator.add（列表拼接）自动累加，
    # 而非覆盖。这样流水线结束时，debug_log 包含所有节点的调试信息。
    debug_log: Annotated[List[Dict[str, Any]], operator.add]


# ── 辅助工具函数 ─────────────────────────────────────────────────────────

def _get_graph(state: ConversationState) -> SEAOGraph:
    """
    从状态中反序列化 SEAO 因果图对象。

    graph_dict 以字典形式存储在 LangGraph 状态中（因为 LangGraph 要求状态可序列化），
    每次需要操作图谱时，先通过此函数还原为 SEAOGraph 实例。
    """
    return SEAOGraph.from_dict(state.get("graph_dict") or {})


def _fmt_messages(messages: List[Dict], n: int = 5) -> str:
    """
    将最近 n 轮对话格式化为可读文本，供 LLM Prompt 使用。

    参数:
        messages: 完整对话历史列表
        n: 最近几轮对话（每轮包含来访者+咨询师各一条，共 n*2 条消息）

    返回:
        格式化后的对话文本，角色标签使用中文（来访者/咨询师）
    """
    # 取最近 n*2 条消息（n 轮对话）
    recent = messages[-n*2:] if len(messages) > n*2 else messages
    lines = []
    for m in recent:
        # 将 role 转换为中文标签
        role = "来访者" if m["role"] == "user" else "咨询师"
        lines.append(f"{role}: {m['content']}")
    return "\n".join(lines)


def _latest_user_message(messages: List[Dict]) -> str:
    """
    从对话历史中提取最新一条来访者消息。

    从后向前遍历消息列表，找到第一条 role 为 "user" 的消息。
    这是当前轮次需要处理的来访者发言。
    """
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"]
    return ""


# ── 节点1: SEAO 信息提取（对应设计文档第4章"信息提取层"）──────────────────
# 功能：从来访者最新发言中提取 S(情境)/E(情绪)/A(行为)/O(结果) 结构化信息，
#       包括新的图节点、边以及本轮摘要。
# 输入：对话历史、当前图谱摘要
# 输出：extraction_result（包含 new_nodes, new_edges, turn_summary）

def node_extract_seao(state: ConversationState) -> dict:
    # 从状态中恢复 SEAO 因果图，并设置当前轮次
    graph = _get_graph(state)
    graph.turn = state.get("turn_count", 0)

    # 获取来访者最新消息和最近对话上下文
    latest = _latest_user_message(state["messages"])
    recent_dialogue = _fmt_messages(state["messages"], n=5)
    # 获取当前图谱的文本摘要，作为 LLM 的上下文信息
    graph_summary = graph.get_summary()

    # 构造 User Prompt：填入图谱摘要、近期对话和最新消息
    prompt = SEAO_EXTRACTION_PROMPT.format(
        graph_summary=graph_summary,
        recent_dialogue=recent_dialogue,
        latest_message=latest,
    )

    # 调用 LLM 进行 SEAO 提取，使用较低温度(0.2)以获得更稳定的结构化输出
    raw = llm_call(SEAO_EXTRACTION_SYSTEM, prompt, temperature=0.2)
    # 从 LLM 输出中解析 JSON 结构（LLM 可能在 JSON 外包裹其他文本）
    extraction = extract_json_from_text(raw)

    # 构建调试条目（DebugEntry），记录本节点的完整输入输出，供前端调试面板展示
    debug = DebugEntry(
        node_name="① SEAO提取",
        summary=(f"提取 {len(extraction.get('new_nodes', []))} 个节点，"
                 f"{len(extraction.get('new_edges', []))} 条边"),
        llm_system=SEAO_EXTRACTION_SYSTEM,  # 记录 System Prompt
        llm_user=prompt,                     # 记录 User Prompt
        llm_output=raw,                      # 记录 LLM 原始输出
        extra={"turn_summary": extraction.get("turn_summary", ""),
               "parsed_json": extraction},   # 记录解析后的 JSON
    )

    # 返回需要更新的状态字段
    # debug_log 以列表形式返回，LangGraph 会通过 operator.add 自动累加
    return {
        "extraction_result": extraction,
        "debug_log": [debug.model_dump()],
    }


# ── 节点2: 图谱更新（对应设计文档第4章"动态SEAO因果图引擎"）──────────────
# 功能：将节点1提取的 SEAO 信息合并到因果图谱中，
#       然后运行图算法（如环路检测、中心性分析等）检测结构性模式。
# 输入：extraction_result、当前 graph_dict
# 输出：更新后的 graph_dict
# 注意：此节点不调用 LLM，仅执行图数据结构操作和算法检测

def node_update_graph(state: ConversationState) -> dict:
    # 从状态中恢复 SEAO 因果图
    graph = _get_graph(state)
    graph.turn = state.get("turn_count", 0)
    # 获取节点1的提取结果
    extraction = state.get("extraction_result", {})

    # 将提取到的新节点和新边应用到图谱中，返回实际新增的节点数和边数
    new_n, new_e = graph.apply_extraction(extraction)
    # 运行所有图算法检测（如环路检测、情绪簇分析等），返回检测到的结构性模式
    algo_patterns = graph.run_all_detections()

    # 构建调试条目，记录图谱更新的详细信息
    debug = DebugEntry(
        node_name="② 图谱更新",
        summary=f"新增{new_n}节点，{new_e}边，共{len(graph._nodes)}节点/{len(graph._edges)}边，检测到{len(algo_patterns)}个算法模式",
        extra={
            "total_nodes": len(graph._nodes),   # 当前图谱总节点数
            "total_edges": len(graph._edges),   # 当前图谱总边数
            # 算法检测到的结构性模式列表
            "algo_patterns": [{"type": p.pattern_type, "desc": p.description, "note": p.clinical_note} for p in algo_patterns],
            # 所有节点的详细信息（用于前端可视化）
            "all_nodes": [{"id": n.id, "type": n.node_type.value, "desc": n.description, "conf": n.confidence}
                          for n in graph._nodes.values()],
            # 所有边的详细信息（用于前端可视化）
            "all_edges": [{"id": e.id, "type": e.edge_type.value, "src": e.source_id, "tgt": e.target_id, "conf": e.confidence}
                          for e in graph._edges.values()],
        },
    )

    # 将更新后的图谱重新序列化为字典存入状态
    return {
        "graph_dict": graph.to_dict(),
        "debug_log": [debug.model_dump()],
    }


# ── 节点3: 心理动力学模式识别（对应设计文档第4章"心理动力学模式识别引擎"）──
# 功能：基于图谱中的结构信息和算法检测结果，
#       使用 LLM 识别更深层的心理动力学模式（如防御机制、核心信念、关系模式等）。
# 输入：graph_dict（图谱）、图谱中已有的算法检测模式
# 输出：patterns_result（LLM识别的模式列表）

def node_detect_patterns(state: ConversationState) -> dict:
    # 从状态中恢复图谱并获取摘要
    graph = _get_graph(state)
    graph_summary = graph.get_summary()

    # 格式化算法检测到的结构性模式（来自节点2），作为 LLM 的参考输入
    # 最多取最近10个模式，避免 Prompt 过长
    algo_patterns_text = "\n".join(
        f"- {p.pattern_type}: {p.description}"
        for p in graph.patterns[-10:]
    ) or "暂无算法检测到的结构性模式"

    # 构造 User Prompt：填入图谱摘要和算法模式
    prompt = PATTERN_DETECTION_PROMPT.format(
        graph_summary=graph_summary,
        algorithmic_patterns=algo_patterns_text,
    )

    # 调用 LLM 进行深层模式识别，温度稍高(0.4)以允许更灵活的推理
    raw = llm_call(PATTERN_DETECTION_SYSTEM, prompt, temperature=0.4)
    result = extract_json_from_text(raw)

    # 从 LLM 输出中提取模式列表
    patterns = result.get("patterns", [])

    # 构建调试条目
    debug = DebugEntry(
        node_name="③ 模式识别",
        summary=f"LLM识别 {len(patterns)} 个模式 | 核心脆弱点：{result.get('core_vulnerability', '未识别')}",
        llm_system=PATTERN_DETECTION_SYSTEM,
        llm_user=prompt,
        llm_output=raw,
        extra={
            "patterns": patterns,                                      # 识别到的模式列表
            "core_vulnerability": result.get("core_vulnerability", ""),  # 核心心理脆弱点
            "overall_formulation": result.get("overall_formulation", ""),  # 整体心理动力学概念化
            "key_gaps": result.get("key_gaps", []),                     # 信息空白/需要进一步探索的领域
        },
    )

    return {
        "patterns_result": patterns,
        "debug_log": [debug.model_dump()],
    }


# ── 节点4: 干预规划（对应设计文档第4章"干预规划层"）─────────────────────────
# 功能：综合模式识别结果、工作记忆状态和当前对话情境，
#       决定是否进行情感反映，以及选择具体的干预技术、深度和目标。
# 输入：patterns_result、working_memory、graph_dict、当前消息
# 输出：intervention_plan（干预计划）、更新后的 working_memory
# 关键决策：should_do_emotion_reflection（是否执行情感反映）

def node_plan_intervention(state: ConversationState) -> dict:
    # 从状态中恢复图谱
    graph = _get_graph(state)

    # 恢复工作记忆（对应设计文档第9章的短程记忆）
    # 包含 window_of_tolerance、defensive_level、client_receptivity 等状态
    wm_data = state.get("working_memory") or {}
    wm = WorkingMemory(**wm_data) if wm_data else WorkingMemory()

    # 获取来访者最新消息和图谱摘要
    latest = _latest_user_message(state["messages"])
    graph_summary = graph.get_summary(max_nodes=10)

    # 格式化节点3识别到的心理动力学模式，最多取前5个
    patterns = state.get("patterns_result", [])
    patterns_text = "\n".join(
        f"- [{p.get('pattern_type','')}] {p.get('description','')} (优先级={p.get('priority',0.5):.1f})"
        for p in patterns[:5]
    ) or "暂无识别到的模式"

    # 获取当前活跃的干预目标描述
    active_goal_desc = "无" if not wm.current_goal else (
        f"{wm.current_goal.goal_type}: {wm.current_goal.description}"
    )

    # 构造 User Prompt：填入来访者消息、图谱摘要、模式信息和工作记忆状态
    prompt = INTERVENTION_PLANNING_PROMPT.format(
        latest_message=latest,
        graph_summary=graph_summary,
        patterns_summary=patterns_text,
        window_of_tolerance=wm.window_of_tolerance,      # 耐受窗口状态
        defensive_level=f"{wm.defensive_level:.1f}",      # 防御水平（0-1）
        receptivity=f"{wm.client_receptivity:.1f}",        # 来访者接受度（0-1）
        active_goal=active_goal_desc,                      # 当前活跃的干预目标
        last_technique=wm.last_technique or "无",          # 上一轮使用的技术
    )

    # 调用 LLM 生成干预计划
    raw = llm_call(INTERVENTION_PLANNING_SYSTEM, prompt, temperature=0.3)
    plan = extract_json_from_text(raw)

    # 根据干预计划更新工作记忆
    # 更新上一次使用的技术
    wm.last_technique = plan.get("technique", wm.last_technique)
    # 如果决定执行情感反映且指定了目标类型，则创建新的干预目标
    if plan.get("should_do_emotion_reflection") and plan.get("goal_type"):
        wm.current_goal = InterventionGoal(
            goal_type=plan["goal_type"],                       # 目标类型（如 DEEPEN_AWARENESS）
            description=plan.get("goal_description", ""),      # 目标描述
            target_nodes=plan.get("target_node_ids", []),      # 目标图节点ID列表
            technique=plan.get("technique", "FEELING_REFLECTION"),  # 干预技术
            created_turn=state.get("turn_count", 0),           # 创建时的轮次
            estimated_turns=plan.get("estimated_turns", 2),    # 预计完成轮次
        )

    # 构建调试条目
    debug = DebugEntry(
        node_name="④ 干预规划",
        summary=(
            f"{'[执行情感反映]' if plan.get('should_do_emotion_reflection') else '[不做情感反映]'} "
            f"目标={plan.get('goal_type','—')} 技术={plan.get('technique','—')} "
            f"深度={plan.get('depth_level','—')}"
        ),
        llm_system=INTERVENTION_PLANNING_SYSTEM,
        llm_user=prompt,
        llm_output=raw,
        extra=plan,  # 将完整的干预计划存入调试信息
    )

    # 返回干预计划和更新后的工作记忆
    return {
        "intervention_plan": plan,
        "working_memory": wm.model_dump(),  # 将 WorkingMemory 序列化为字典存入状态
        "debug_log": [debug.model_dump()],
    }


# ── 节点5: 回应生成（对应设计文档第4章"语言生成层"）─────────────────────────
# 功能：根据干预计划生成咨询师的自然语言回应，
#       同时定期（每5轮）更新长程案例概念化。
# 输入：intervention_plan、graph_dict、对话历史
# 输出：final_response（咨询师回应）、case_formulation（案例概念化）
# 特殊逻辑：
#   - 从图谱中提取高强度低表达度的情绪节点，作为回应的重点关注对象
#   - 每5轮调用一次额外的 LLM 更新案例概念化（设计文档第9章的长程记忆）

def node_generate_response(state: ConversationState) -> dict:
    # 从状态中恢复图谱和干预计划
    graph = _get_graph(state)
    plan = state.get("intervention_plan", {})
    latest = _latest_user_message(state["messages"])
    recent_dialogue = _fmt_messages(state["messages"], n=4)

    # 构建目标节点描述：将干预计划中指定的目标节点ID转换为可读描述
    target_ids = plan.get("target_node_ids", [])
    target_descs = []
    for nid in target_ids:
        n = graph._nodes.get(nid)
        if n:
            target_descs.append(f"{n.node_type.value}: {n.description}")
    # 如果没有指定目标节点，提示 LLM 自行选取
    target_nodes_desc = "；".join(target_descs) if target_descs else "（从图谱中选取最相关的情感节点）"

    # 提取图谱中的关键信息：高强度(>0.5)且低表达度(<0.6)的情绪(E)节点
    # 这些节点代表来访者感受强烈但尚未充分表达的情绪，是情感反映的重要靶点
    key_info_parts = []
    for n in graph._nodes.values():
        from models import ENode  # 导入情绪节点类型
        if isinstance(n, ENode) and n.intensity > 0.5 and n.explicitness < 0.6:
            key_info_parts.append(
                f"E[{n.primary_label}] 强度={n.intensity:.1f} 表达度={n.explicitness:.1f} "
                f"意识层={n.consciousness_level.value}"
            )
    # 最多取前5个关键情绪节点
    key_graph_info = "\n".join(key_info_parts[:5]) or "（暂无高强度低表达度的情绪节点）"

    # 构造回应生成的 User Prompt
    prompt = RESPONSE_GENERATION_PROMPT.format(
        latest_message=latest,                                         # 来访者最新消息
        recent_dialogue=recent_dialogue,                               # 近期对话上下文
        goal_description=plan.get("goal_description", "提供情感反映"),  # 干预目标描述
        technique=plan.get("technique", "FEELING_REFLECTION"),         # 干预技术
        depth_level=plan.get("depth_level", "FEELING"),                # 反映深度级别
        certainty=plan.get("certainty", "TENTATIVE"),                  # 确定性程度（试探性/肯定性）
        target_nodes_desc=target_nodes_desc,                           # 目标节点描述
        key_graph_info=key_graph_info,                                 # 关键情绪节点信息
    )

    # 调用 LLM 生成咨询师回应，温度较高(0.6)以获得更自然、更有变化的语言表达
    response_text = llm_call(RESPONSE_GENERATION_SYSTEM, prompt, temperature=0.6)

    # === 长程案例概念化更新（对应设计文档第9章的长程记忆）===
    # 每5轮更新一次案例概念化，或在尚未建立概念化时也进行更新
    turn = state.get("turn_count", 0)
    cf_system = "你是心理咨询督导，用专业简洁的语言更新案例概念化。直接输出文字，无需标签。"
    cf_prompt = ""
    case_formulation = state.get("case_formulation", "")
    if turn % 5 == 0 or not case_formulation:
        # 构造案例概念化更新 Prompt，传入现有概念化、图谱摘要和本轮摘要
        cf_prompt = CASE_FORMULATION_PROMPT.format(
            existing_formulation=case_formulation or "（尚未建立）",
            graph_summary=graph.get_summary(max_nodes=8),
            turn_summary=state.get("extraction_result", {}).get("turn_summary", ""),
        )
        # 调用 LLM 生成/更新案例概念化
        case_formulation = llm_call(cf_system, cf_prompt, temperature=0.4)

    # 构建调试条目
    debug = DebugEntry(
        node_name="⑤ 回应生成",
        summary=f"技术={plan.get('technique','—')} | 回应长度={len(response_text)}字",
        llm_system=RESPONSE_GENERATION_SYSTEM,
        llm_user=prompt,
        llm_output=response_text,
        extra={
            "case_formulation": case_formulation,              # 当前案例概念化内容
            "cf_system": cf_system if cf_prompt else "",       # 案例概念化的 System Prompt（仅在本轮更新时记录）
            "cf_prompt": cf_prompt,                            # 案例概念化的 User Prompt（仅在本轮更新时记录）
            "cf_output": case_formulation if cf_prompt else "",  # 案例概念化的 LLM 输出（仅在本轮更新时记录）
        },
    )

    return {
        "final_response": response_text,        # 咨询师回应文本
        "case_formulation": case_formulation,   # 更新后的案例概念化
        "debug_log": [debug.model_dump()],
    }


# ── 构建 LangGraph 流水线 ────────────────────────────────────────────────
# 使用 LangGraph 的 StateGraph 构建5节点顺序流水线。
# 流水线拓扑：START → extract_seao → update_graph → detect_patterns → plan_intervention → generate_response → END
# 每个节点接收完整的 ConversationState，返回需要更新的字段子集。
# LangGraph 框架负责状态的自动合并（普通字段覆盖，debug_log 通过 operator.add 累加）。

from langgraph.graph import StateGraph, START, END


def build_graph():
    """
    构建并编译 LangGraph 状态图。

    创建一个包含5个处理节点的顺序流水线：
    1. extract_seao     - SEAO 信息提取
    2. update_graph     - 因果图谱更新与算法检测
    3. detect_patterns  - 心理动力学模式识别
    4. plan_intervention - 干预规划决策
    5. generate_response - 咨询师回应生成

    返回:
        编译后的可执行 LangGraph 图（CompiledGraph）
    """
    # 创建状态图构建器，绑定 ConversationState 类型
    builder = StateGraph(ConversationState)

    # 注册5个处理节点，每个节点对应一个处理函数
    builder.add_node("extract_seao", node_extract_seao)          # 节点1: 信息提取
    builder.add_node("update_graph", node_update_graph)          # 节点2: 图谱更新
    builder.add_node("detect_patterns", node_detect_patterns)    # 节点3: 模式识别
    builder.add_node("plan_intervention", node_plan_intervention)  # 节点4: 干预规划
    builder.add_node("generate_response", node_generate_response)  # 节点5: 回应生成

    # 定义节点间的边（顺序连接），形成线性流水线
    builder.add_edge(START, "extract_seao")              # 入口 → 节点1
    builder.add_edge("extract_seao", "update_graph")     # 节点1 → 节点2
    builder.add_edge("update_graph", "detect_patterns")  # 节点2 → 节点3
    builder.add_edge("detect_patterns", "plan_intervention")   # 节点3 → 节点4
    builder.add_edge("plan_intervention", "generate_response")  # 节点4 → 节点5
    builder.add_edge("generate_response", END)           # 节点5 → 出口

    # 编译状态图为可执行的 CompiledGraph 对象
    return builder.compile()


# ── 主处理入口 ───────────────────────────────────────────────────────────
# 在模块加载时构建并编译 LangGraph 流水线（单例模式）
# 后续所有对话轮次复用同一个编译后的图实例
emotion_graph = build_graph()


def process_message(
    user_message: str,
    conversation_history: List[Dict],
    graph_dict: Dict,
    working_memory: Dict,
    case_formulation: str,
    turn_count: int,
) -> tuple[str, List[Dict], Dict, Dict, str]:
    """
    处理一条来访者消息，执行完整的 LangGraph 流水线。

    这是外部调用的主入口函数。将来访者消息和当前会话状态传入流水线，
    依次经过5个节点处理后，返回咨询师回应和更新后的各项状态。

    参数:
        user_message: 来访者的最新消息文本
        conversation_history: 之前的对话历史（不包含当前消息）
        graph_dict: SEAO 因果图的序列化字典
        working_memory: 工作记忆的序列化字典
        case_formulation: 当前的案例概念化文本
        turn_count: 当前对话轮次编号

    返回:
        五元组 (response, debug_log, updated_graph_dict, updated_wm, updated_cf)：
        - response: 咨询师的回应文本
        - debug_log: 所有节点的调试信息列表（5个 DebugEntry）
        - updated_graph_dict: 更新后的 SEAO 因果图字典
        - updated_wm: 更新后的工作记忆字典
        - updated_cf: 更新后的案例概念化文本
    """
    # 将当前来访者消息追加到对话历史中
    messages = conversation_history + [{"role": "user", "content": user_message}]

    # 构造 LangGraph 流水线的初始状态
    initial_state: ConversationState = {
        "messages": messages,
        "turn_count": turn_count,
        "graph_dict": graph_dict,
        "working_memory": working_memory,
        "case_formulation": case_formulation,
        # 以下为各节点的输出字段，初始化为空值
        "extraction_result": {},
        "patterns_result": [],
        "intervention_plan": {},
        "final_response": "",
        "debug_log": [],  # 调试日志初始为空列表，各节点执行时通过 operator.add 自动累加
    }

    # 调用 LangGraph 流水线执行完整的5节点处理流程
    # invoke() 是同步执行，依次运行 extract_seao → update_graph → detect_patterns
    # → plan_intervention → generate_response，返回最终状态
    final_state = emotion_graph.invoke(initial_state)

    # 从最终状态中提取并返回各项结果
    # 注意：assistant 回应消息的追加由调用方（如 Flask 路由）负责
    return (
        final_state["final_response"],      # 咨询师回应
        final_state["debug_log"],           # 完整调试日志（包含5个节点的 DebugEntry）
        final_state["graph_dict"],          # 更新后的因果图
        final_state["working_memory"],      # 更新后的工作记忆
        final_state["case_formulation"],    # 更新后的案例概念化
    )
