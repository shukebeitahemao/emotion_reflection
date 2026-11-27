"""v2 数据模型：实体层 / SEAO 事件层 / 边 / Mention / Assertion / TemporalRef。

所有可变属性都放到 Mention.snapshot 或 EdgeAssertion 中（append-only），
节点和边本身的 `cached_current` 字段只是聚合视图，由图引擎在每次 append 后重算。
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


# ── ID 生成 ─────────────────────────────────────────────────────────────────

def _gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# ── 时间引用 ─────────────────────────────────────────────────────────────────

class TemporalRef(BaseModel):
    """指向事件发生的时间（referent time），与叙事时间（narrative time）正交。"""
    time_type: Literal[
        "current", "recent", "past", "childhood", "anticipated", "atemporal"
    ] = "current"
    approximate_period: Optional[str] = None  # 例："5岁前"、"大学时期"、"上周"
    is_ongoing: bool = False
    is_recurring: bool = False


# ── Mention / Assertion：append-only 存储单元 ───────────────────────────────

class Mention(BaseModel):
    """节点的一次提及 / 一次观察。"""
    narrative_time: int                              # 第几轮
    referent_time: TemporalRef = Field(default_factory=TemporalRef)
    evidence_quote: str = ""                         # 原话片段
    source: Literal["extracted", "hypothesized", "confirmed", "refuted"] = "extracted"
    change_reason: Optional[str] = None              # 与上一次 mention 差异的原因
    snapshot: Dict[str, Any] = Field(default_factory=dict)  # 本次估计的可变属性集


class EdgeAssertion(BaseModel):
    """边的一次断言。"""
    narrative_time: int
    referent_time: TemporalRef = Field(default_factory=TemporalRef)
    strength: float = 0.7
    certainty: float = 0.7
    change_reason: Optional[str] = None
    evidence_quote: str = ""
    source: Literal["extracted", "hypothesized", "confirmed", "refuted"] = "extracted"


# ── 实体层（Entity Layer） ───────────────────────────────────────────────────

class EntityNode(BaseModel):
    """所有实体节点的基类。实体独立于任何事件存在，是 SEAO 节点的主体/对象锚点。"""
    id: str
    entity_type: Literal["SELF", "PERSON", "IO", "THING"]
    canonical_label: str                # 规范名称（"妻子"）
    aliases: List[str] = Field(default_factory=list)  # 别名（"她"、"老婆"）
    mentions: List[Mention] = Field(default_factory=list)

    def identity_keys(self) -> List[str]:
        """用于去重的候选键（canonical + 所有 alias，小写去空白）。"""
        keys = [self.canonical_label.strip().lower()]
        keys.extend(a.strip().lower() for a in self.aliases if a.strip())
        return keys


class SelfNode(EntityNode):
    entity_type: Literal["SELF"] = "SELF"


class PersonNode(EntityNode):
    entity_type: Literal["PERSON"] = "PERSON"
    relation_to_self: Optional[str] = None     # "妻子"、"母亲"、"上司"
    is_current: bool = True                    # 是否仍在来访者当前生活
    demographic: Optional[Dict[str, Any]] = None  # 年龄段、性别等（若披露）


class InternalObjectNode(EntityNode):
    """Internal Object：对 Person 的心理表征。同一 Person 可对应多个 IO（内摄分裂）。"""
    entity_type: Literal["IO"] = "IO"
    represents_person_id: Optional[str] = None  # 指向对应 PersonNode
    primary_valence: Literal["idealized", "devalued", "ambivalent", "realistic"] = "ambivalent"
    formation_period: Optional[str] = None
    functional_role: Optional[str] = None       # "内在批评者"


class ThingNode(EntityNode):
    entity_type: Literal["THING"] = "THING"
    thing_category: Literal["place", "object", "institution", "abstract"] = "abstract"


EntityNodeUnion = Union[SelfNode, PersonNode, InternalObjectNode, ThingNode]


# ── SEAO 事件层 ─────────────────────────────────────────────────────────────

class BaseSEAONode(BaseModel):
    """S/E/A/O 节点的共同基类。"""
    id: str
    node_type: Literal["S", "E", "A", "O"]
    abstraction_level: Literal["CONCRETE", "THEME"] = "CONCRETE"
    status: Literal["CONFIRMED", "HYPOTHESIZED", "REFUTED"] = "CONFIRMED"
    event_anchor_ids: List[str] = Field(default_factory=list)
    mentions: List[Mention] = Field(default_factory=list)
    cached_current: Optional[Dict[str, Any]] = None  # 由图引擎维护，不持久化为事实

    def identity_key(self) -> str:
        raise NotImplementedError


class SNode(BaseSEAONode):
    """刺激节点。三种形态：实体型 / 事件型 / 内在型。"""
    node_type: Literal["S"] = "S"
    entity_ref: Optional[str] = None           # -> EntityNode.id
    aspect: Optional[str] = None               # 实体的某个侧面
    atemporal_description: Optional[str] = None  # 非实体型描述

    def identity_key(self) -> str:
        if self.atemporal_description:
            return f"S|desc:{self.atemporal_description}|lv:{self.abstraction_level}"
        ent = self.entity_ref or "None"
        asp = self.aspect or "None"
        return f"S|ent:{ent}|asp:{asp}|lv:{self.abstraction_level}"


class ENode(BaseSEAONode):
    """情绪节点。所有者通过 HAS_EMOTION 边表达，不在属性里。"""
    node_type: Literal["E"] = "E"
    primary_label: str
    secondary_labels: List[str] = Field(default_factory=list)

    def identity_key(self) -> str:
        return f"E|label:{self.primary_label}|lv:{self.abstraction_level}"

    def consciousness_trajectory(self) -> List[tuple]:
        """返回 (narrative_time, consciousness_level) 序列，用于模式识别观察意识层次随对话推进的变化。"""
        out: List[tuple] = []
        for m in self.mentions:
            lv = m.snapshot.get("consciousness_level")
            if lv:
                out.append((m.narrative_time, lv))
        return out


class ANode(BaseSEAONode):
    """行为节点。施动者/受动者通过边表达。"""
    node_type: Literal["A"] = "A"
    action_verb: str

    def identity_key(self) -> str:
        return f"A|verb:{self.action_verb}|lv:{self.abstraction_level}"


class ONode(BaseSEAONode):
    """结果节点。"""
    node_type: Literal["O"] = "O"
    outcome_description: str

    def identity_key(self) -> str:
        return f"O|desc:{self.outcome_description}"


SEAONodeUnion = Union[SNode, ENode, ANode, ONode]


# ── 元层：SchemaNode ────────────────────────────────────────────────────────

class SchemaNode(BaseModel):
    """跨多节点/边的图式模式（由模式识别层推断产生，不在 extraction 阶段创建）。

    只能通过 EVIDENCED_BY 边连接到具体节点；不参与 TRIGGERS/LEADS_TO 等基础流边。
    """
    id: str
    node_type: Literal["SCHEMA"] = "SCHEMA"
    name: str                                          # 图式名称："世界不可信任"
    maintenance_type: Literal[
        "avoidance", "overcompensation", "surrender"
    ] = "avoidance"
    evidence_nodes: List[str] = Field(default_factory=list)
    evidence_edges: List[str] = Field(default_factory=list)
    contradicting_nodes: List[str] = Field(default_factory=list)
    activation_count: int = 0
    first_detected_turn: int = 0
    mentions: List[Mention] = Field(default_factory=list)

    def identity_key(self) -> str:
        return f"SCHEMA|name:{self.name}"


# ── 边 ──────────────────────────────────────────────────────────────────────

class GraphEdge(BaseModel):
    id: str
    source_id: str
    target_id: str
    edge_type: str
    layer: str = ""                            # 由 EDGE_SCHEMA 自动填充
    assertions: List[EdgeAssertion] = Field(default_factory=list)
    cached_current: Optional[Dict[str, Any]] = None

    def identity_key(self) -> str:
        return f"{self.source_id}|{self.edge_type}|{self.target_id}"


# ── 事件锚点 ─────────────────────────────────────────────────────────────────

class EventAnchor(BaseModel):
    """将同一时刻发生的多个节点关联到一起的轻量分组，不作为节点。"""
    anchor_id: str
    client_description: str                    # 来访者对事件的原话指代（"上周那次吵架"）
    referent_time: TemporalRef = Field(default_factory=TemporalRef)
    created_at_turn: int = 0


# ── 提取结果结构（LLM 输出的强类型版本） ─────────────────────────────────────

class NodeSpec(BaseModel):
    """LLM 返回的单个节点规格。tmp_id 用于本轮内引用，existing_id 用于指定已有节点。"""
    tmp_id: str
    node_type: Literal["S", "E", "A", "O"]
    existing_id: Optional[str] = None
    abstraction_level: Literal["CONCRETE", "THEME"] = "CONCRETE"
    status: Literal["CONFIRMED", "HYPOTHESIZED", "REFUTED"] = "CONFIRMED"

    # S 节点字段
    s_entity_ref: Optional[str] = None
    s_aspect: Optional[str] = None
    s_atemporal_description: Optional[str] = None
    # E 节点字段
    e_primary_label: Optional[str] = None
    e_secondary_labels: List[str] = Field(default_factory=list)
    # A 节点字段
    a_action_verb: Optional[str] = None
    # O 节点字段
    o_description: Optional[str] = None

    mention: Dict[str, Any] = Field(default_factory=dict)


class EntitySpec(BaseModel):
    tmp_id: str
    entity_type: Literal["PERSON", "IO", "THING"]
    canonical_label: str
    aliases: List[str] = Field(default_factory=list)
    relation_to_self: Optional[str] = None
    represents_person_id: Optional[str] = None
    primary_valence: Optional[str] = None
    thing_category: Optional[str] = None


class EdgeSpec(BaseModel):
    source_id: str                              # tmp_id 或已有 real id
    target_id: str
    edge_type: str
    existing_edge_id: Optional[str] = None
    assertion: Dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    summary: str = ""
    new_entities: List[EntitySpec] = Field(default_factory=list)
    new_or_updated_nodes: List[NodeSpec] = Field(default_factory=list)
    new_or_updated_edges: List[EdgeSpec] = Field(default_factory=list)
    event_anchor: Optional[Dict[str, Any]] = None
