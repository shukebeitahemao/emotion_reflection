"""边类型 schema：定义每条边的 domain / range / layer，在 add_edge 时强制校验。

分为 5 个 layer：
  - flow            ：SEAO 基础事件流（TRIGGERS / LEADS_TO / PRODUCES / LOOPS_BACK / REFLECTS_AS）
  - entity_binding  ：节点到实体的归属与指向（HAS_EMOTION 等）
  - abstraction     ：抽象层级（INSTANCE_OF / SPECIALIZES）
  - event_grouping  ：事件锚点共现
  - temporal_link   ：跨时间链接（REMEMBERED_AS）
  - defense         ：防御机制（仅 3 条）
  - relational      ：关系模式（仅 3 条）
  - structural      ：结构性（仅 3 条）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Set


@dataclass
class EdgeSchemaSpec:
    edge_type: str
    src_types: Set[str]
    tgt_types: Set[str]
    layer: str
    symmetric: bool = False
    description: str = ""


# 类型集合
ENTITY_TYPES: Set[str] = {"SELF", "PERSON", "IO", "THING"}
SEAO_TYPES: Set[str] = {"S", "E", "A", "O"}
SCHEMA_TYPES: Set[str] = {"SCHEMA"}
ALL_TYPES: Set[str] = ENTITY_TYPES | SEAO_TYPES | SCHEMA_TYPES


EDGE_SCHEMA: Dict[str, EdgeSchemaSpec] = {
    # ─────────── 基础流边 ───────────
    "TRIGGERS": EdgeSchemaSpec(
        "TRIGGERS", {"S"}, {"E"}, "flow",
        description="刺激触发情绪"),
    "LEADS_TO": EdgeSchemaSpec(
        "LEADS_TO", {"E"}, {"A"}, "flow",
        description="情绪引发行为"),
    "PRODUCES": EdgeSchemaSpec(
        "PRODUCES", {"A"}, {"O"}, "flow",
        description="行为产生结果"),
    "LOOPS_BACK": EdgeSchemaSpec(
        "LOOPS_BACK", {"O"}, {"S"}, "flow",
        description="结果成为新刺激（症状维持环）"),
    "REFLECTS_AS": EdgeSchemaSpec(
        "REFLECTS_AS", {"E", "A", "O"}, {"S"}, "flow",
        description="自身情绪/行为/结果成为新刺激（二次焦虑等）"),

    # ─────────── 实体绑定边 ───────────
    "HAS_EMOTION": EdgeSchemaSpec(
        "HAS_EMOTION", ENTITY_TYPES, {"E"}, "entity_binding",
        description="情绪的所有者"),
    "DIRECTED_AT": EdgeSchemaSpec(
        "DIRECTED_AT", {"E"}, ENTITY_TYPES | {"S"}, "entity_binding",
        description="情绪的指向对象（可选）"),
    "PERFORMED_BY": EdgeSchemaSpec(
        "PERFORMED_BY", {"A"}, ENTITY_TYPES, "entity_binding",
        description="行为的施动者"),
    "DIRECTED_TOWARD": EdgeSchemaSpec(
        "DIRECTED_TOWARD", {"A"}, ENTITY_TYPES | {"S"}, "entity_binding",
        description="行为的受动者（可选）"),
    "AFFECTS": EdgeSchemaSpec(
        "AFFECTS", {"O"}, ENTITY_TYPES, "entity_binding",
        description="结果的影响对象"),
    "REPRESENTS": EdgeSchemaSpec(
        "REPRESENTS", {"IO"}, {"PERSON"}, "entity_binding",
        description="内摄表征指向真实他人"),

    # ─────────── 抽象层级边 ───────────
    "INSTANCE_OF": EdgeSchemaSpec(
        "INSTANCE_OF", SEAO_TYPES, SEAO_TYPES, "abstraction",
        description="具体节点是主题节点的实例（约束：src/tgt 必须同 node_type）"),
    "SPECIALIZES": EdgeSchemaSpec(
        "SPECIALIZES", {"S"}, {"S"}, "abstraction",
        description="细粒度 S 专化粗粒度 S"),

    # ─────────── 事件分组 & 时间链接 ───────────
    "CO_OCCURS_WITH": EdgeSchemaSpec(
        "CO_OCCURS_WITH", SEAO_TYPES, SEAO_TYPES, "event_grouping", symmetric=True,
        description="同一事件锚点内的节点共现"),
    "REMEMBERED_AS": EdgeSchemaSpec(
        "REMEMBERED_AS", {"S"}, {"S"}, "temporal_link",
        description="当下刺激唤起历史刺激的记忆"),

    # ─────────── 防御机制边（仅 3 条） ───────────
    "DEFENSE_SUPPRESSES": EdgeSchemaSpec(
        "DEFENSE_SUPPRESSES", {"A"}, {"E"}, "defense",
        description="某行为压制/屏蔽某情绪"),
    "DEFENSE_TRANSFORMS": EdgeSchemaSpec(
        "DEFENSE_TRANSFORMS", {"E"}, {"E"}, "defense",
        description="某情绪被转化为另一情绪（反向形成/置换/合理化的情绪层）"),
    "DEFENSE_DISOWNS": EdgeSchemaSpec(
        "DEFENSE_DISOWNS", ENTITY_TYPES, {"E"}, "defense",
        description="来访者否认自己拥有某情绪（否认/压抑/投射的归属层）"),

    # ─────────── 关系模式边（仅 3 条） ───────────
    "PROJECTS_ONTO": EdgeSchemaSpec(
        "PROJECTS_ONTO", {"E"}, {"IO"}, "relational",
        description="来访者把自身情绪归属给内部客体"),
    "RE_ENACTS": EdgeSchemaSpec(
        "RE_ENACTS", {"S", "A"}, {"S", "A"}, "relational",
        description="当前关系/行为重演历史模式（约束：src/tgt 同 node_type）"),
    "COREGULATES": EdgeSchemaSpec(
        "COREGULATES", {"A"}, {"E"}, "relational",
        description="他人行为调节来访者情绪（依附调节）"),

    # ─────────── 结构性边（仅 3 条） ───────────
    "CONFLICTS_WITH": EdgeSchemaSpec(
        "CONFLICTS_WITH", {"E"}, {"E"}, "structural", symmetric=True,
        description="两个情绪相互对立"),
    "MAINTAINS": EdgeSchemaSpec(
        "MAINTAINS", {"O"}, {"E", "A"}, "structural",
        description="某后果维持某情绪或行为"),
    "SECONDARY_GAIN": EdgeSchemaSpec(
        "SECONDARY_GAIN", {"A"}, {"O"}, "structural",
        description="症状/行为的隐性正向后果"),

    # ─────────── 元层边 ───────────
    "EVIDENCED_BY": EdgeSchemaSpec(
        "EVIDENCED_BY", SCHEMA_TYPES, SEAO_TYPES | ENTITY_TYPES, "meta",
        description="Schema 引用具体节点作为证据（不参与 flow 分析）"),
}


def validate_edge(edge_type: str, src_node_type: str, tgt_node_type: str) -> bool:
    """校验边的类型组合是否合法。"""
    spec = EDGE_SCHEMA.get(edge_type)
    if not spec:
        return False
    if src_node_type not in spec.src_types:
        return False
    if tgt_node_type not in spec.tgt_types:
        return False
    # 特殊约束：INSTANCE_OF 和 RE_ENACTS 两端必须同 node_type
    if edge_type in ("INSTANCE_OF", "RE_ENACTS"):
        if src_node_type != tgt_node_type:
            return False
    return True


def edge_schema_prompt_text() -> str:
    """生成注入到 LLM 提示词的 schema 说明。按 layer 分组。"""
    groups: Dict[str, list] = {}
    for spec in EDGE_SCHEMA.values():
        groups.setdefault(spec.layer, []).append(spec)

    layer_display = [
        ("flow", "基础流边"),
        ("entity_binding", "实体绑定边"),
        ("abstraction", "抽象层级边"),
        ("event_grouping", "事件分组边"),
        ("temporal_link", "时间链接边"),
        ("defense", "防御机制边"),
        ("relational", "关系模式边"),
        ("structural", "结构性边"),
        ("meta", "元层边"),
    ]

    lines: list[str] = []
    for layer_key, layer_name in layer_display:
        specs = groups.get(layer_key, [])
        if not specs:
            continue
        lines.append(f"\n▸ {layer_name}")
        for s in specs:
            src = "|".join(sorted(s.src_types))
            tgt = "|".join(sorted(s.tgt_types))
            sym = "（对称）" if s.symmetric else ""
            lines.append(f"  {s.edge_type}: {{{src}}} → {{{tgt}}}{sym} — {s.description}")
    return "\n".join(lines)


def all_edge_types() -> list[str]:
    return list(EDGE_SCHEMA.keys())
