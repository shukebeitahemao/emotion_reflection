"""
SEAO 图谱引擎（SEAOGraph Engine）

本模块是心理咨询AI系统的核心图谱管理引擎，负责构建和维护来访者的
S-E-A-O（刺激-情绪-行为-结果）心理动力学图谱。

整体架构说明：
─────────────────────────────────────────────────────────────────
1. 图谱数据结构：基于 networkx 有向图（DiGraph）存储节点和边，
   节点类型包括：S(刺激)、E(情绪)、A(行为)、O(结果)、
   IO(内部客体)、SCH(图式)、HIS(历史链)。

2. 节点去重机制：通过模糊匹配（>50%词语重叠）判定为同一节点，
   避免图谱中产生大量语义相似的重复节点。

3. 边的强化机制：相同源-目标-类型的边会被合并并增强置信度，
   体现"反复出现的关联更可靠"的临床直觉。

4. 模式检测引擎（对应设计文档第7章"心理动力学模式识别引擎"）：
   - 循环检测：识别 O→S 的症状维持循环（6.1模式）
   - 矛盾情感：识别 CONFLICTS_WITH 边连接的冲突情绪
   - 强迫行为：识别频率为 compulsive 的 A 节点
   - 继发性获益：识别 SECONDARY_GAIN 边揭示的隐性收益

5. LLM集成：提供文本摘要（供LLM上下文）、JSON序列化（LangGraph状态）、
   LLM提取结果应用等功能，实现图谱与大语言模型的无缝协作。

6. 前端可视化：提供 vis-network 格式的数据输出，支持图谱的可视化渲染。
─────────────────────────────────────────────────────────────────
"""

from __future__ import annotations  # 启用PEP 604风格的类型注解（允许 X | Y 语法）
import json  # JSON序列化/反序列化
import re  # 正则表达式，用于从LLM文本中提取JSON
from typing import Any, Dict, List, Optional, Set, Tuple  # 类型注解

import networkx as nx  # 图论库，提供有向图、环检测等算法

# 从 models 模块导入所有 SEAO 数据模型
from models import (
    BaseNode, SNode, ENode, ANode, ONode, IONode, SchemaNode,  # 各类型节点模型
    HistoricalChainNode, GraphEdge,  # 历史链节点和边模型
    NodeType, EdgeType,  # 节点类型枚举和边类型枚举
    DetectedPattern, NarrativeGap,  # 检测到的模式和叙述空白模型
)


# ── 辅助工具 ───────────────────────────────────────────────────────────────

# 节点类型字符串到节点类类的映射表
# 用于根据 LLM 提取的类型字符串动态实例化对应的节点对象
NODE_CLS = {
    "S": SNode,      # Stimulus - 刺激节点（外部事件、内部想法等触发因素）
    "E": ENode,      # Emotion - 情绪节点（来访者的情感反应）
    "A": ANode,      # Action - 行为节点（来访者的应对行为）
    "O": ONode,      # Outcome - 结果节点（行为产生的后果）
    "IO": IONode,    # Internal Object - 内部客体节点（内化的重要他人表征）
    "SCH": SchemaNode,         # Schema - 图式节点（核心信念和认知模式）
    "HIS": HistoricalChainNode,  # Historical Chain - 历史链节点（过往经历的时间序列）
}


def _make_node(data: dict) -> BaseNode:
    """
    工厂函数：根据字典数据创建对应类型的节点实例。

    设计决策：
    - 支持多种字段名（node_type / type），兼容不同版本的LLM提取格式
    - 当 node_type 意外为 dict 时（LLM偶尔输出嵌套结构），取其 value 字段
    - 创建失败时降级为最基本的 SNode，确保不因单个节点解析失败而中断整个流程

    参数:
        data: 包含节点属性的字典，至少应包含 description 和 node_type/type 字段

    返回:
        对应类型的 BaseNode 子类实例
    """
    # 获取节点类型，兼容 "node_type" 和 "type" 两种字段名，默认为 "S"（刺激）
    t = data.get("node_type") or data.get("type", "S")
    # 防御性处理：LLM 有时会输出 {"value": "E"} 这样的嵌套结构
    if isinstance(t, dict):
        t = t.get("value", "S")
    # 根据类型字符串查找对应的节点类，未知类型默认使用 SNode
    cls = NODE_CLS.get(t.upper(), SNode)
    # 浅拷贝数据字典，避免修改原始输入
    data = {k: v for k, v in data.items()}
    # 统一将 node_type 转为大写，确保枚举匹配
    data["node_type"] = t.upper()
    try:
        # 尝试用 Pydantic 模型的构造函数创建节点实例
        return cls(**data)
    except Exception:
        # 降级处理：创建失败时返回一个最小化的 SNode，保证系统鲁棒性
        return SNode(description=data.get("description", ""), node_type="S")


# ── SEAOGraph 核心类 ───────────────────────────────────────────────────────

class SEAOGraph:
    """
    SEAO图谱管理器：封装 networkx 有向图，管理心理动力学图谱的全部操作。

    核心职责：
    1. 节点/边的增删改查（带智能去重）
    2. 心理动力学模式的算法检测（循环、矛盾、强迫、继发性获益）
    3. 为LLM生成图谱文本摘要
    4. JSON序列化/反序列化（LangGraph状态管理要求）
    5. vis-network可视化数据输出

    所有修改操作返回 self 以支持链式调用。
    """

    def __init__(self):
        """
        初始化空的SEAO图谱。

        数据结构说明：
        - self.g: networkx有向图，用于图算法（环检测等），节点/边存储为图的属性
        - self._nodes: 节点ID到节点对象的映射，提供O(1)的节点查找
        - self._edges: 边ID到边对象的映射，提供O(1)的边查找
        - self.patterns: 已检测到的心理动力学模式列表
        - self.gaps: 叙述空白列表（来访者叙述中缺失但临床上重要的信息）
        - self.turn: 当前对话轮次计数器，用于追踪节点/边的时序信息
        """
        self.g: nx.DiGraph = nx.DiGraph()           # networkx 有向图实例
        self._nodes: Dict[str, BaseNode] = {}       # 节点存储：{node_id: BaseNode}
        self._edges: Dict[str, GraphEdge] = {}      # 边存储：{edge_id: GraphEdge}
        self.patterns: List[DetectedPattern] = []    # 已识别的心理模式
        self.gaps: List[NarrativeGap] = []           # 叙述空白
        self.turn: int = 0                           # 当前对话轮次

    # ── 节点操作 ────────────────────────────────────────────────────────

    def add_or_update_node(self, node: BaseNode) -> str:
        """
        添加新节点或更新已有节点，返回节点ID。

        核心逻辑：
        1. 先通过 _find_similar_node 检查是否已存在语义相似的节点
        2. 若找到相似节点 → 更新（增强置信度，更新最后提及轮次）
        3. 若未找到 → 新增节点到图谱

        对于 E（情绪）节点的特殊处理：
        - 如果新节点的显性程度(explicitness)更高，则用新节点的标签覆盖旧标签
        - 这反映了"来访者更明确地表达情绪时，应更新情绪标签"的临床逻辑

        参数:
            node: 要添加或更新的节点对象

        返回:
            节点的ID（新建节点返回其自动生成的ID，已有节点返回现有ID）
        """
        # 尝试查找语义相似的已有节点
        existing = self._find_similar_node(node)
        if existing:
            # ---- 更新已有节点 ----
            # 每次被重新提及时，置信度增加0.1，上限1.0
            # 反映"反复出现的元素更可靠"的临床原则
            existing.confidence = min(1.0, existing.confidence + 0.1)
            # 更新最后被提及的轮次
            existing.last_mentioned_turn = self.turn
            # E节点特殊逻辑：更新情绪标签和意识层级
            if isinstance(node, ENode) and isinstance(existing, ENode):
                # 只有当新节点的显性程度更高时才更新标签
                # 例如：来访者从"不太舒服"变为明确说"我很愤怒"
                if node.explicitness > existing.explicitness:
                    existing.primary_label = node.primary_label
                    existing.consciousness_level = node.consciousness_level
            # 同步更新 networkx 图中的节点数据
            self.g.nodes[existing.id]["data"] = existing.model_dump()
            return existing.id
        else:
            # ---- 添加全新节点 ----
            # 记录首次出现和最后提及的轮次
            node.first_appeared_turn = self.turn
            node.last_mentioned_turn = self.turn
            # 存入节点字典
            self._nodes[node.id] = node
            # 同步添加到 networkx 图中，附带节点数据和类型属性
            self.g.add_node(node.id, data=node.model_dump(), node_type=node.node_type.value)
            return node.id

    def _find_similar_node(self, node: BaseNode) -> Optional[BaseNode]:
        """
        在图谱中查找与给定节点语义相似的已有节点。

        模糊匹配算法：
        1. 首先过滤出相同类型的节点（S只与S比较，E只与E比较）
        2. 计算描述文本的词语重叠率：|交集| / min(|集合1|, |集合2|)
           - 使用 min 而非 max 作为分母，使短描述更容易匹配到长描述
           - 阈值 >0.5 表示超过半数的词重叠即认为是同一概念
        3. E节点额外逻辑：如果 primary_label 完全相同，也视为同一节点
           例如：两个E节点都标注为"焦虑"，即使描述文字不同也应合并

        参数:
            node: 需要查找相似项的新节点

        返回:
            找到的相似节点，或 None
        """
        for nid, n in self._nodes.items():
            # 不同类型的节点不可能是"同一个"，跳过
            if n.node_type != node.node_type:
                continue
            # 基于词语重叠的模糊匹配
            w1 = set(n.description.lower().split())       # 已有节点的词集合
            w2 = set(node.description.lower().split())    # 新节点的词集合
            if w1 and w2:
                # 计算重叠率：交集大小 / 两个集合中较小的那个的大小
                overlap = len(w1 & w2) / min(len(w1), len(w2))
                # 超过50%的词重叠，认为描述的是同一概念
                if overlap > 0.5:
                    return n
            # E节点的额外匹配规则：按情绪标签精确匹配
            # 例如两个节点都是"愤怒"情绪，即使描述不同（"对老板的愤怒" vs "工作中的愤怒"）
            if isinstance(n, ENode) and isinstance(node, ENode):
                if n.primary_label and node.primary_label and n.primary_label == node.primary_label:
                    return n
        return None

    def add_edge(self, edge: GraphEdge) -> str:
        """
        添加新边或强化已有边，返回边ID。

        边的强化机制：
        - 如果已存在相同 source_id + target_id + edge_type 的边，
          则不创建新边，而是增强已有边的置信度（+0.1），并合并证据列表
        - 这体现了"反复出现的关联关系更可靠"的原则

        LOOPS_BACK 边的特殊处理：
        - 当添加 LOOPS_BACK 类型的边时，同时更新源节点（O节点）的
          loops_back_to 属性，标记该结果节点指向哪个刺激节点
        - 这对应设计文档6.1模式中"结果成为新的刺激"的循环机制

        参数:
            edge: 要添加的边对象

        返回:
            边的ID
        """
        # 遍历已有边，查找是否存在相同的源-目标-类型组合
        for eid, e in self._edges.items():
            if e.source_id == edge.source_id and e.target_id == edge.target_id and e.edge_type == edge.edge_type:
                # ---- 强化已有边 ----
                # 置信度递增，反映关联被反复确认
                e.confidence = min(1.0, e.confidence + 0.1)
                # 更新最后确认轮次
                e.last_confirmed_turn = self.turn
                # 合并证据：只添加不重复的新证据
                e.evidence.extend([ev for ev in edge.evidence if ev not in e.evidence])
                return eid

        # ---- 添加全新边 ----
        # 记录边的时序信息
        edge.first_established_turn = self.turn
        edge.last_confirmed_turn = self.turn
        # 存入边字典
        self._edges[edge.id] = edge

        # 只有当源节点和目标节点都存在于图谱中时，才在 networkx 图中创建边
        # 防止悬空边（dangling edge）的产生
        if edge.source_id in self._nodes and edge.target_id in self._nodes:
            self.g.add_edge(
                edge.source_id, edge.target_id,
                edge_id=edge.id,
                edge_type=edge.edge_type.value,
                confidence=edge.confidence,
            )
            # LOOPS_BACK 边的特殊处理：标记 O→S 的循环回路
            # 对应设计文档6.1模式：行为的结果(O)成为新的刺激(S)，形成症状维持循环
            if edge.edge_type == EdgeType.LOOPS_BACK:
                o_node = self._nodes.get(edge.source_id)
                if isinstance(o_node, ONode):
                    # 在 O 节点上记录它回路到哪个 S 节点
                    o_node.loops_back_to = edge.target_id
        return edge.id

    # ── 模式检测（算法层面的心理动力学模式识别） ───────────────────────

    def detect_cycles(self) -> List[DetectedPattern]:
        """
        检测图谱中的循环模式（对应设计文档6.1模式：输出-输入循环 / 症状维持循环）。

        算法原理：
        - 使用 networkx 的 simple_cycles 算法查找有向图中的所有简单环
        - 简单环（simple cycle）是指不重复经过任何节点的闭合路径
        - 只保留长度 >= 2 的环（单节点自环通常无临床意义）

        临床意义：
        - S→E→A→O→S 的循环代表"症状维持循环"
        - 例如：焦虑(S) → 恐惧(E) → 回避(A) → 社交能力退化(O) → 更多焦虑(S)
        - 识别这些循环是打破来访者恶性循环的第一步

        返回:
            检测到的循环模式列表
        """
        patterns = []
        try:
            # 使用 networkx 的简单环检测算法
            cycles = list(nx.simple_cycles(self.g))
            for cycle in cycles:
                # 过滤掉过短的环（长度<2的环无临床意义）
                if len(cycle) >= 2:
                    # 提取环中每个节点的描述（截取前30字符），用于生成可读的模式描述
                    node_descs = [self._nodes[n].description[:30] for n in cycle if n in self._nodes]
                    patterns.append(DetectedPattern(
                        pattern_type="CYCLE_LOOP",
                        involved_nodes=cycle,
                        confidence=0.8,  # 算法检测到的环给予较高初始置信度
                        first_detected_turn=self.turn,
                        description=f"循环链条：{'→'.join(node_descs)}",
                        clinical_note="符合6.1模式：行为结果成为新的刺激，形成自我维持的循环",
                    ))
        except Exception:
            # 图为空或结构异常时静默处理，不影响其他模式检测
            pass
        return patterns

    def detect_ambivalence(self) -> List[DetectedPattern]:
        """
        检测矛盾情感模式：查找通过 CONFLICTS_WITH 边相连的节点对。

        临床意义：
        - 矛盾情感（ambivalence）指来访者对同一对象或情境同时持有相反的情感
        - 例如：对母亲既爱又恨，对离职既渴望又恐惧
        - 矛盾情感常导致来访者"卡住"（stuck），无法做出决定或采取行动
        - 识别矛盾情感有助于咨询师帮助来访者整合冲突的内在体验

        返回:
            检测到的矛盾情感模式列表
        """
        patterns = []
        for eid, edge in self._edges.items():
            # 只关注 CONFLICTS_WITH（冲突）类型的边
            if edge.edge_type == EdgeType.CONFLICTS_WITH:
                src = self._nodes.get(edge.source_id)  # 冲突的一方
                tgt = self._nodes.get(edge.target_id)  # 冲突的另一方
                if src and tgt:
                    patterns.append(DetectedPattern(
                        pattern_type="AMBIVALENCE",
                        involved_nodes=[edge.source_id, edge.target_id],
                        involved_edges=[eid],
                        confidence=edge.confidence,  # 置信度继承自边本身
                        first_detected_turn=self.turn,
                        description=f"矛盾情感：{src.description[:20]} ↔ {tgt.description[:20]}",
                        clinical_note="同一刺激激活相互冲突的情绪，来访者可能在振荡或麻痹中",
                    ))
        return patterns

    def detect_compulsive_actions(self) -> List[DetectedPattern]:
        """
        检测强迫性行为模式：查找频率标记为 "compulsive" 的 A（行为）节点。

        临床意义：
        - 强迫性行为（compulsive action）是来访者无法控制的反复行为
        - 通常指向深层的核心图式（schema）在强力维持这种行为
        - 也可能与早期创伤经历相关（创伤后的强迫性重复）
        - 识别强迫行为有助于咨询师探索背后的驱动力

        返回:
            检测到的强迫行为模式列表
        """
        patterns = []
        for nid, node in self._nodes.items():
            # 只检查 A（行为）类型的节点，且其历史频率为 "compulsive"（强迫性）
            if isinstance(node, ANode) and node.historical_frequency.value == "compulsive":
                patterns.append(DetectedPattern(
                    pattern_type="COMPULSIVE_ACTION",
                    involved_nodes=[nid],
                    confidence=node.confidence,  # 置信度继承自节点本身
                    first_detected_turn=self.turn,
                    description=f"强迫性行为：{node.description[:40]}",
                    clinical_note="来访者无法控制的反复行为，提示核心图式强力维持或早期创伤",
                ))
        return patterns

    def detect_secondary_gain(self) -> List[DetectedPattern]:
        """
        检测继发性获益模式：查找 SECONDARY_GAIN 类型的边。

        临床意义：
        - 继发性获益（secondary gain）指症状或问题行为带来的未被意识到的好处
        - 例如：频繁生病(行为) → 获得家人关注(获益)
        - 继发性获益是理解来访者"为什么无法改变"的关键线索
        - 置信度打 0.8 折扣，因为继发性获益通常是推测性的，需要进一步验证

        返回:
            检测到的继发性获益模式列表
        """
        patterns = []
        for eid, edge in self._edges.items():
            # 只关注 SECONDARY_GAIN（继发性获益）类型的边
            if edge.edge_type == EdgeType.SECONDARY_GAIN:
                src = self._nodes.get(edge.source_id)  # 症状/行为（获益的来源）
                tgt = self._nodes.get(edge.target_id)  # 获益内容
                if src and tgt:
                    patterns.append(DetectedPattern(
                        pattern_type="SECONDARY_GAIN",
                        involved_nodes=[edge.source_id, edge.target_id],
                        involved_edges=[eid],
                        # 置信度 = 边置信度 × 0.8，因为继发性获益具有推测性质
                        confidence=edge.confidence * 0.8,
                        first_detected_turn=self.turn,
                        description=f"继发性获益：{src.description[:20]} → {tgt.description[:20]}",
                        clinical_note="症状/行为存在未被意识到的正向收益，是理解来访者无法改变的关键",
                    ))
        return patterns

    def run_all_detections(self) -> List[DetectedPattern]:
        """
        运行所有模式检测算法，并将结果合并到图谱的模式列表中。

        去重逻辑：
        - 使用 (pattern_type, sorted(involved_nodes)) 作为唯一键
        - 相同类型且涉及相同节点集合的模式只保留第一次检测到的版本
        - 这避免了每轮对话都重复记录相同的模式

        返回:
            合并去重后的完整模式列表
        """
        # 收集本轮所有检测结果
        all_p: List[DetectedPattern] = []
        all_p.extend(self.detect_cycles())              # 循环检测
        all_p.extend(self.detect_ambivalence())          # 矛盾情感检测
        all_p.extend(self.detect_compulsive_actions())   # 强迫行为检测
        all_p.extend(self.detect_secondary_gain())       # 继发性获益检测

        # 构建已有模式的去重键集合
        existing_keys = {(p.pattern_type, tuple(sorted(p.involved_nodes))) for p in self.patterns}
        # 只添加尚未记录的新模式
        for p in all_p:
            key = (p.pattern_type, tuple(sorted(p.involved_nodes)))
            if key not in existing_keys:
                self.patterns.append(p)
                existing_keys.add(key)
        return self.patterns

    # ── 图谱摘要生成（供LLM上下文使用） ────────────────────────────────

    def get_summary(self, max_nodes: int = 20) -> str:
        """
        生成图谱的文本摘要，作为LLM的上下文输入。

        摘要结构：
        1. 按类型分组列出节点（每类最多 max_nodes 个，按置信度降序排列）
        2. 列出所有边关系（最多30条）
        3. 列出最近检测到的模式（最多5条）
        4. 列出叙述空白（最多3条）

        不同类型节点的展示信息不同：
        - E节点：显示情绪标签和意识层级（显性/隐性/潜意识）
        - A节点：显示行为频率
        - 其他节点：仅显示描述和置信度

        参数:
            max_nodes: 每种类型最多展示的节点数量，默认20

        返回:
            格式化的文本摘要字符串
        """
        lines = [f"当前SEAO图谱（第{self.turn}轮）："]

        # ---- 按类型分组展示节点 ----
        by_type: Dict[str, List[BaseNode]] = {}
        for n in self._nodes.values():
            by_type.setdefault(n.node_type.value, []).append(n)

        for t, nodes in by_type.items():
            # 按置信度降序排列，只取前 max_nodes 个（高置信度的节点优先展示）
            nodes_sorted = sorted(nodes, key=lambda n: -n.confidence)[:max_nodes]
            lines.append(f"\n[{t}节点]")
            for n in nodes_sorted:
                conf_str = f"conf={n.confidence:.1f}"
                if isinstance(n, ENode):
                    # E节点额外展示：情绪标签（如"愤怒"）和意识层级（如"implicit"）
                    lines.append(f"  #{n.id}: {n.description[:40]} | {n.primary_label} | {n.consciousness_level.value} | {conf_str}")
                elif isinstance(n, ANode):
                    # A节点额外展示：行为频率（如"compulsive"）
                    lines.append(f"  #{n.id}: {n.description[:40]} | freq={n.historical_frequency.value} | {conf_str}")
                else:
                    # 其他节点：仅展示描述和置信度
                    lines.append(f"  #{n.id}: {n.description[:40]} | {conf_str}")

        # ---- 展示边关系 ----
        lines.append(f"\n[边关系]（共{len(self._edges)}条）")
        # 最多展示30条边，避免摘要过长消耗LLM的上下文窗口
        for e in list(self._edges.values())[:30]:
            src = self._nodes.get(e.source_id)
            tgt = self._nodes.get(e.target_id)
            if src and tgt:
                lines.append(f"  {src.description[:20]} --[{e.edge_type.value}]--> {tgt.description[:20]} (conf={e.confidence:.1f})")

        # ---- 展示已识别的心理模式 ----
        if self.patterns:
            lines.append(f"\n[已识别模式]")
            # 只展示最近5条模式，避免信息过载
            for p in self.patterns[-5:]:
                lines.append(f"  {p.pattern_type}: {p.description[:60]}")

        # ---- 展示叙述空白 ----
        if self.gaps:
            lines.append(f"\n[叙述空白]")
            # 只展示最近3条空白，这些是咨询师下一步应优先探索的方向
            for g in self.gaps[-3:]:
                lines.append(f"  [{g.clinical_significance}] {g.gap_type}: {g.potential_content[:40]}")

        return "\n".join(lines)

    # ── 序列化（LangGraph状态必须JSON可序列化） ──────────────────────

    def to_dict(self) -> dict:
        """
        将图谱序列化为纯字典格式。

        LangGraph 要求所有状态数据必须是 JSON 可序列化的，
        因此不能直接存储 networkx 图或 Pydantic 模型对象。
        使用 Pydantic 的 model_dump() 方法将每个节点/边/模式/空白转为字典。

        返回:
            包含 nodes, edges, patterns, gaps, turn 的字典
        """
        return {
            "nodes": {nid: n.model_dump() for nid, n in self._nodes.items()},
            "edges": {eid: e.model_dump() for eid, e in self._edges.items()},
            "patterns": [p.model_dump() for p in self.patterns],
            "gaps": [g.model_dump() for g in self.gaps],
            "turn": self.turn,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SEAOGraph":
        """
        从字典数据反序列化重建图谱（类方法，返回新的 SEAOGraph 实例）。

        重建过程：
        1. 恢复 turn 计数器
        2. 重建所有节点（使用 _make_node 工厂函数），同步到 _nodes 字典和 networkx 图
        3. 重建所有边（使用 GraphEdge 构造），同步到 _edges 字典和 networkx 图
        4. 重建模式和叙述空白列表

        边的重建使用 try/except 包裹，因为边数据可能引用已删除的节点，
        此时静默跳过该边，保证整体重建不中断。

        参数:
            data: 由 to_dict() 生成的字典

        返回:
            重建的 SEAOGraph 实例
        """
        g = cls()  # 创建空图谱实例
        g.turn = data.get("turn", 0)  # 恢复对话轮次

        # ---- 重建节点 ----
        for nid, nd in data.get("nodes", {}).items():
            node = _make_node(nd)         # 使用工厂函数创建节点对象
            node.id = nid                 # 恢复原始节点ID（覆盖自动生成的ID）
            g._nodes[nid] = node          # 存入节点字典
            # 同步到 networkx 图
            g.g.add_node(nid, data=nd, node_type=nd.get("node_type", "S"))

        # ---- 重建边 ----
        for eid, ed in data.get("edges", {}).items():
            try:
                edge = GraphEdge(**ed)    # 从字典数据构造边对象
                edge.id = eid             # 恢复原始边ID
                g._edges[eid] = edge      # 存入边字典
                # 只有当源和目标节点都存在时，才在 networkx 图中添加边
                if edge.source_id in g._nodes and edge.target_id in g._nodes:
                    g.g.add_edge(edge.source_id, edge.target_id,
                                 edge_id=eid, edge_type=edge.edge_type.value)
            except Exception:
                # 边数据损坏或引用了不存在的节点类型时，静默跳过
                pass

        # ---- 重建模式和叙述空白 ----
        g.patterns = [DetectedPattern(**p) for p in data.get("patterns", [])]
        g.gaps = [NarrativeGap(**gp) for gp in data.get("gaps", [])]
        return g

    def to_vis_data(self) -> dict:
        """
        将图谱转换为 vis-network 前端可视化所需的数据格式。

        vis-network 是一个 JavaScript 图可视化库，需要 nodes 和 edges 两个数组。
        每个节点/边对象通过其 to_vis() 方法转换为 vis-network 所需的格式
        （包含 id, label, color, shape 等可视化属性）。

        过滤逻辑：只包含源节点和目标节点都存在于图谱中的边，
        避免前端渲染时出现悬空边。

        返回:
            {"nodes": [...], "edges": [...]} 格式的字典
        """
        vis_nodes = [n.to_vis() for n in self._nodes.values()]
        # 过滤掉悬空边（源或目标节点不存在的边）
        vis_edges = [e.to_vis() for e in self._edges.values()
                     if e.source_id in self._nodes and e.target_id in self._nodes]
        return {"nodes": vis_nodes, "edges": vis_edges}

    # ── LLM提取结果集成 ────────────────────────────────────────────────

    def apply_extraction(self, extraction: dict) -> Tuple[int, int]:
        """
        将LLM的SEAO提取结果应用到图谱中。

        这是图谱构建的核心入口：LLM分析来访者的对话后，输出一个JSON结构
        （包含 new_nodes, new_edges, narrative_gaps），本方法将其解析并
        合并到图谱中。

        处理流程：
        1. 遍历 new_nodes，用 _make_node 创建节点对象，通过 add_or_update_node
           添加（自动去重和强化）
        2. 维护 id_map（临时ID → 真实ID 的映射），因为 LLM 输出的是临时ID，
           而 add_or_update_node 可能返回已有节点的ID
        3. 遍历 new_edges，通过 id_map 解析真实的源/目标节点ID
        4. 当 id_map 中找不到节点时，尝试通过描述文本模糊匹配已有节点
        5. 最后处理 narrative_gaps（叙述空白）

        参数:
            extraction: LLM输出的提取结果字典，结构为：
                {
                    "new_nodes": [{type, description, ...}, ...],
                    "new_edges": [{source_id, target_id, edge_type, ...}, ...],
                    "narrative_gaps": [{gap_type, potential_content, ...}, ...]
                }

        返回:
            (new_nodes, new_edges) 元组，分别为新增的节点数和边数
        """
        new_nodes = 0
        new_edges = 0
        id_map: Dict[str, str] = {}  # LLM输出的临时ID → 图谱中的真实ID

        # ---- 处理新节点 ----
        for nd in extraction.get("new_nodes", []):
            # 从LLM输出中提取节点属性，为每个字段提供合理的默认值
            # 这确保即使LLM输出不完整，也能创建有效的节点
            node = _make_node({
                "node_type": nd.get("type", nd.get("node_type", "S")),
                "description": nd.get("description", ""),
                "entity": nd.get("entity", nd.get("description", "")),
                "aspect": nd.get("aspect"),
                "primary_label": nd.get("primary_label", nd.get("label", "")),
                "source_type": nd.get("source_type", "external_person"),
                "temporal_context": nd.get("temporal_context", "current"),
                "consciousness_level": nd.get("consciousness_level", "explicit"),
                "authenticity": nd.get("authenticity", "genuine"),
                "action_level": nd.get("action_level", "behavioral"),
                "intentionality": nd.get("intentionality", "deliberate"),
                "historical_frequency": nd.get("historical_frequency", "occasional"),
                "confidence": nd.get("confidence", 0.7),    # 默认置信度0.7（中等偏高）
                "valence": nd.get("valence", 0.0),           # 效价默认中性
                "arousal": nd.get("arousal", 0.5),            # 唤醒度默认中等
                "intensity": nd.get("intensity", 0.5),        # 强度默认中等
                "explicitness": nd.get("explicitness", 0.7),  # 显性度默认较高
            })
            temp_id = nd.get("id", "")        # LLM分配的临时ID
            real_id = self.add_or_update_node(node)  # 添加到图谱，获取真实ID
            if temp_id:
                # 记录临时ID到真实ID的映射，后续边创建时需要用到
                id_map[temp_id] = real_id
            new_nodes += 1

        # ---- 处理新边 ----
        for ed in extraction.get("new_edges", []):
            try:
                # 第一步：通过 id_map 将LLM的临时ID转换为图谱中的真实ID
                src = id_map.get(ed.get("source_id", ""), ed.get("source_id", ""))
                tgt = id_map.get(ed.get("target_id", ""), ed.get("target_id", ""))

                # 第二步：如果通过ID找不到节点，尝试通过描述文本模糊匹配
                # 这是一种容错机制，处理LLM输出的ID与图谱中ID不一致的情况
                if src not in self._nodes:
                    src = self._find_node_by_desc(ed.get("source_description", ""))
                if tgt not in self._nodes:
                    tgt = self._find_node_by_desc(ed.get("target_description", ""))

                # 如果源或目标节点都找不到，跳过这条边
                if not src or not tgt:
                    continue

                # 解析边类型，无法识别的类型默认为 TRIGGERS（触发）
                edge_type_str = ed.get("edge_type", "TRIGGERS").upper()
                try:
                    et = EdgeType(edge_type_str)
                except ValueError:
                    # 未知的边类型降级为 TRIGGERS
                    et = EdgeType.TRIGGERS

                # 创建边对象
                edge = GraphEdge(
                    source_id=src,
                    target_id=tgt,
                    edge_type=et,
                    confidence=ed.get("confidence", 0.7),
                    strength=ed.get("strength", 0.7),
                    evidence=[ed.get("evidence", "")][:3],  # 证据列表最多保留3条
                )
                self.add_edge(edge)
                new_edges += 1
            except Exception:
                # 单条边的处理失败不影响其他边
                pass

        # ---- 处理叙述空白 ----
        # 叙述空白指来访者叙述中缺失但临床上重要的信息
        # 例如：提到了行为但没有描述触发刺激（missing_S），
        #       或者描述了情境但没有表达情绪（missing_E）
        for gp in extraction.get("narrative_gaps", []):
            self.gaps.append(NarrativeGap(
                gap_type=gp.get("gap_type", "missing_E"),
                potential_content=gp.get("potential_content", ""),
                clinical_significance=gp.get("clinical_significance", "medium"),
                suggested_clarification=gp.get("suggested_clarification", ""),
            ))

        return new_nodes, new_edges

    def _find_node_by_desc(self, desc: str) -> Optional[str]:
        """
        通过描述文本模糊查找节点ID。

        当 apply_extraction 中通过ID找不到节点时，使用此方法作为后备方案。
        遍历所有节点，计算描述文本的词语重叠率，返回最佳匹配。

        与 _find_similar_node 的区别：
        - _find_similar_node 接受节点对象，限定同类型匹配，阈值 >0.5
        - _find_node_by_desc 接受字符串，不限类型，阈值 >0.4（更宽松）
        - 本方法用于边的源/目标节点查找，跨类型匹配是必要的
          （例如：边的源可能是S节点，目标可能是E节点）

        参数:
            desc: 要查找的描述文本

        返回:
            最佳匹配节点的ID，或 None（无匹配时）
        """
        if not desc:
            return None
        desc_lower = desc.lower()
        best_id = None      # 最佳匹配的节点ID
        best_score = 0.0    # 最佳匹配的重叠分数
        for nid, n in self._nodes.items():
            w1 = set(n.description.lower().split())   # 已有节点的词集合
            w2 = set(desc_lower.split())               # 查询文本的词集合
            if w1 and w2:
                # 计算词语重叠率
                score = len(w1 & w2) / min(len(w1), len(w2))
                if score > best_score:
                    best_score = score
                    best_id = nid
        # 阈值 0.4：比 _find_similar_node 的 0.5 更宽松，
        # 因为边引用的描述可能与节点描述有更大差异
        return best_id if best_score > 0.4 else None


# ── 独立工具函数 ────────────────────────────────────────────────────────

def extract_json_from_text(text: str) -> dict:
    """
    从LLM响应文本中鲁棒地提取JSON对象。

    LLM输出的JSON可能包裹在各种格式中（markdown代码块、额外文字等），
    本函数使用多级回退策略来尽可能地提取出有效的JSON：

    提取策略（按优先级）：
    1. 先尝试匹配 ```json ... ``` 代码块（最常见的LLM输出格式）
    2. 再尝试匹配 ``` ... ``` 通用代码块
    3. 尝试直接解析整个文本为JSON
    4. 最后使用正则匹配最外层的 { ... }（最宽松的策略）

    如果所有策略都失败，返回空字典 {} 而非抛出异常，
    确保调用方可以安全地处理提取失败的情况。

    参数:
        text: LLM的原始响应文本

    返回:
        提取到的JSON字典，提取失败则返回空字典
    """
    import json  # 局部导入（虽然模块级已导入，这里保持原代码的写法不变）

    # 策略1 & 2：尝试从 markdown 代码块中提取
    # 先尝试 ```json 格式（更精确），再尝试通用 ``` 格式
    for pattern in [r'```json\s*([\s\S]*?)\s*```', r'```\s*([\s\S]*?)\s*```']:
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                # 代码块内容不是有效JSON，继续尝试下一个策略
                pass

    # 策略3：尝试将整个文本直接解析为JSON
    # 适用于LLM直接输出纯JSON（无额外文字）的情况
    try:
        return json.loads(text)
    except Exception:
        pass

    # 策略4：使用正则匹配最外层的花括号 { ... }
    # 这是最宽松的策略，能处理"前面有解释文字，后面跟JSON"的情况
    # 注意：[\s\S]* 是贪婪匹配，会匹配到文本中最后一个 }，
    # 确保捕获完整的嵌套JSON结构
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass

    # 所有策略都失败，返回空字典作为安全的降级结果
    return {}
