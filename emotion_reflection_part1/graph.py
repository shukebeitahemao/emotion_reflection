"""SEAOGraphV2 —— v2 架构的图引擎。

核心职责：
1. 维护实体层、SEAO 事件层、边集合、事件锚点四份数据
2. 提供身份键精确匹配去重（identity_key）
3. 在 add_edge 时强制 EDGE_SCHEMA 校验
4. append mention / assertion 后自动重算 cached_current
5. 提供 summary_text / vis_data / full_dump 三种视图
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .edge_schema import EDGE_SCHEMA, validate_edge
from .models import (
    ANode, BaseSEAONode, ENode, EdgeAssertion, EntityNode, EntityNodeUnion,
    EventAnchor, GraphEdge, InternalObjectNode, Mention, ONode, PersonNode,
    SchemaNode, SNode, SelfNode, SEAONodeUnion, TemporalRef, ThingNode, _gen_id,
)


class SEAOGraphV2:
    """v2 图引擎。"""

    def __init__(self) -> None:
        self.entities: Dict[str, EntityNode] = {}
        self.nodes: Dict[str, BaseSEAONode] = {}
        self.schemas: Dict[str, SchemaNode] = {}
        self.edges: Dict[str, GraphEdge] = {}
        self.event_anchors: Dict[str, EventAnchor] = {}
        # 每个图谱都有且只有一个 Self 实体
        self.self_id = _gen_id("ent")
        self.entities[self.self_id] = SelfNode(
            id=self.self_id, canonical_label="来访者", aliases=["我", "自己"]
        )

    # ── 查询 ───────────────────────────────────────────────────────────────

    def get_self(self) -> SelfNode:
        return self.entities[self.self_id]  # type: ignore[return-value]

    def get_node_type(self, node_id: str) -> Optional[str]:
        """返回节点类型。实体返回 entity_type，SEAO 返回 node_type，Schema 返回 "SCHEMA"。"""
        if node_id in self.entities:
            return self.entities[node_id].entity_type
        if node_id in self.nodes:
            return self.nodes[node_id].node_type
        if node_id in self.schemas:
            return "SCHEMA"
        return None

    def find_entity_by_label(self, label: str) -> Optional[str]:
        """按 canonical_label 或 alias 精确匹配（忽略大小写/首尾空白）。"""
        key = label.strip().lower()
        if not key:
            return None
        for ent_id, ent in self.entities.items():
            if key in ent.identity_keys():
                return ent_id
        return None

    def find_seao_by_identity(self, identity_key: str) -> Optional[str]:
        """按 identity_key 精确匹配 SEAO 节点。"""
        for nid, node in self.nodes.items():
            if node.identity_key() == identity_key:
                return nid
        return None

    def find_edge_by_identity(self, src: str, edge_type: str, tgt: str) -> Optional[str]:
        """查找已有边。对 symmetric=True 的边类型，方向无关。"""
        spec = EDGE_SCHEMA.get(edge_type)
        symmetric = bool(spec and spec.symmetric)
        for eid, edge in self.edges.items():
            if edge.edge_type != edge_type:
                continue
            if edge.source_id == src and edge.target_id == tgt:
                return eid
            if symmetric and edge.source_id == tgt and edge.target_id == src:
                return eid
        return None

    # ── 创建/修改 ──────────────────────────────────────────────────────────

    def add_entity(self, ent: EntityNode) -> str:
        if not ent.id:
            ent.id = _gen_id("ent")
        self.entities[ent.id] = ent
        return ent.id

    def add_seao_node(self, node: BaseSEAONode) -> str:
        if not node.id:
            node.id = _gen_id("n")
        self.nodes[node.id] = node
        self._recompute_node_cache(node)
        return node.id

    def add_schema_node(self, schema: SchemaNode) -> str:
        if not schema.id:
            schema.id = _gen_id("sch")
        self.schemas[schema.id] = schema
        return schema.id

    def find_schema_by_identity(self, identity_key: str) -> Optional[str]:
        for sid, sch in self.schemas.items():
            if sch.identity_key() == identity_key:
                return sid
        return None

    def add_edge(self, edge: GraphEdge) -> str:
        """添加边。强制 EDGE_SCHEMA 类型校验，非法边抛 TypeError。"""
        src_type = self.get_node_type(edge.source_id)
        tgt_type = self.get_node_type(edge.target_id)
        if src_type is None or tgt_type is None:
            raise ValueError(
                f"边端点节点不存在: src={edge.source_id} ({src_type}), "
                f"tgt={edge.target_id} ({tgt_type})"
            )
        if not validate_edge(edge.edge_type, src_type, tgt_type):
            raise TypeError(
                f"非法边: {edge.edge_type} 不能从 {src_type} 指向 {tgt_type}"
            )
        edge.layer = EDGE_SCHEMA[edge.edge_type].layer
        if not edge.id:
            edge.id = _gen_id("edg")
        self.edges[edge.id] = edge
        self._recompute_edge_cache(edge)
        return edge.id

    def append_node_mention(self, node_id: str, mention: Mention) -> None:
        """为节点追加一次 mention，并重算 cache。实体与 Schema 节点也支持。"""
        if node_id in self.nodes:
            self.nodes[node_id].mentions.append(mention)
            self._recompute_node_cache(self.nodes[node_id])
        elif node_id in self.entities:
            self.entities[node_id].mentions.append(mention)
        elif node_id in self.schemas:
            self.schemas[node_id].mentions.append(mention)

    def merge_entity_aliases(self, entity_id: str, new_aliases: List[str]) -> List[str]:
        """把新别名合并进已有实体；返回实际新增的别名列表。"""
        ent = self.entities.get(entity_id)
        if not ent:
            return []
        existing = {ent.canonical_label.strip().lower()}
        existing.update(a.strip().lower() for a in ent.aliases if a and a.strip())
        added: List[str] = []
        for a in new_aliases or []:
            if not a or not a.strip():
                continue
            if a.strip().lower() in existing:
                continue
            ent.aliases.append(a.strip())
            existing.add(a.strip().lower())
            added.append(a.strip())
        return added

    def append_edge_assertion(self, edge_id: str, assertion: EdgeAssertion) -> None:
        if edge_id not in self.edges:
            return
        self.edges[edge_id].assertions.append(assertion)
        self._recompute_edge_cache(self.edges[edge_id])

    def register_event_anchor(self, anchor: EventAnchor) -> str:
        self.event_anchors[anchor.anchor_id] = anchor
        return anchor.anchor_id

    # ── 缓存派生属性重算 ───────────────────────────────────────────────────

    def _recompute_node_cache(self, node: BaseSEAONode) -> None:
        if not node.mentions:
            node.cached_current = None
            return
        recent = node.mentions[-3:]
        cached: Dict[str, Any] = {
            "last_seen_turn": node.mentions[-1].narrative_time,
            "mention_count": len(node.mentions),
            "status": node.status,
        }

        def wavg(values: List[float]) -> float:
            if not values:
                return 0.0
            weights = list(range(1, len(values) + 1))
            return sum(v * w for v, w in zip(values, weights)) / sum(weights)

        def monotonic_forward(values: List[str], order: List[str]) -> str:
            if not values:
                return order[0]
            idxs = [order.index(v) for v in values if v in order]
            return order[max(idxs)] if idxs else order[0]

        if isinstance(node, ENode):
            cached["intensity"] = wavg([m.snapshot.get("intensity", 0.5) for m in recent])
            cached["explicitness"] = wavg([m.snapshot.get("explicitness", 0.5) for m in recent])
            # somatic 不在"显性化"单调链上，作为并行通道单独记录
            chain = ["unconscious", "implicit", "preconscious", "explicit"]
            levels = [m.snapshot.get("consciousness_level") for m in node.mentions]
            chain_levels = [lv for lv in levels if lv in chain]
            if chain_levels:
                idxs = [chain.index(lv) for lv in chain_levels]
                cached["consciousness_level"] = chain[max(idxs)]
            elif any(lv == "somatic" for lv in levels):
                cached["consciousness_level"] = "somatic"
            else:
                cached["consciousness_level"] = "implicit"
            cached["has_somatic_channel"] = any(lv == "somatic" for lv in levels)
            cached["authenticity"] = node.mentions[-1].snapshot.get("authenticity", "genuine")
            cached["valence"] = wavg([m.snapshot.get("valence", 0.0) for m in recent])
            cached["arousal"] = wavg([m.snapshot.get("arousal", 0.5) for m in recent])
        elif isinstance(node, ANode):
            cached["historical_frequency"] = monotonic_forward(
                [m.snapshot.get("historical_frequency", "occasional") for m in node.mentions],
                ["first_time", "occasional", "habitual", "compulsive"],
            )
            cached["intentionality"] = node.mentions[-1].snapshot.get("intentionality", "deliberate")
            cached["action_level"] = node.mentions[-1].snapshot.get("action_level", "behavioral")
        elif isinstance(node, ONode):
            cached["reality_status"] = node.mentions[-1].snapshot.get("reality_status", "perceived")
            cached["valence"] = wavg([m.snapshot.get("valence", 0.0) for m in recent])
            cached["is_secondary_gain"] = any(
                m.snapshot.get("is_secondary_gain", False) for m in node.mentions
            )
            cached["client_acknowledged"] = node.mentions[-1].snapshot.get(
                "client_acknowledged", True
            )
        elif isinstance(node, SNode):
            cached["source_type"] = node.mentions[-1].snapshot.get("source_type")
            cached["temporal_context"] = node.mentions[-1].snapshot.get("temporal_context", "current")
            cached["cultural_weight"] = node.mentions[-1].snapshot.get("cultural_weight")

        node.cached_current = cached

    def _recompute_edge_cache(self, edge: GraphEdge) -> None:
        if not edge.assertions:
            edge.cached_current = None
            return
        recent = edge.assertions[-3:]
        weights = list(range(1, len(recent) + 1))
        wsum = sum(weights)
        edge.cached_current = {
            "strength": sum(a.strength * w for a, w in zip(recent, weights)) / wsum,
            "certainty": sum(a.certainty * w for a, w in zip(recent, weights)) / wsum,
            "last_asserted_turn": edge.assertions[-1].narrative_time,
            "assertion_count": len(edge.assertions),
            "is_currently_active": True,
        }

    # ── 视图 ───────────────────────────────────────────────────────────────

    def _ent_display(self, ent_id: str) -> str:
        ent = self.entities.get(ent_id)
        return ent.canonical_label if ent else ent_id

    def _seao_display(self, node: BaseSEAONode) -> str:
        if isinstance(node, SNode):
            parts: List[str] = []
            if node.entity_ref:
                parts.append(self._ent_display(node.entity_ref))
            if node.aspect:
                parts.append(f"({node.aspect})")
            if node.atemporal_description:
                parts.append(node.atemporal_description)
            return " ".join(parts) or "（空）"
        if isinstance(node, ENode):
            return node.primary_label
        if isinstance(node, ANode):
            return node.action_verb
        if isinstance(node, ONode):
            return node.outcome_description
        return node.id

    def node_label(self, node_id: str) -> str:
        if node_id in self.entities:
            return self.entities[node_id].canonical_label
        if node_id in self.nodes:
            return self._seao_display(self.nodes[node_id])
        if node_id in self.schemas:
            return f"[SCHEMA] {self.schemas[node_id].name}"
        return node_id

    def summary_text(self, max_items_per_group: int = 30) -> str:
        """生成用于 LLM prompt 的紧凑图谱摘要。"""
        lines = ["── 图谱状态 ──", "", "【实体】"]
        for ent_id, ent in self.entities.items():
            extra = ""
            if isinstance(ent, PersonNode) and ent.relation_to_self:
                extra = f"，关系={ent.relation_to_self}"
            elif isinstance(ent, InternalObjectNode):
                extra = f"，valence={ent.primary_valence}"
                if ent.represents_person_id:
                    extra += f"，represents={ent.represents_person_id}"
            elif isinstance(ent, ThingNode):
                extra = f"，category={ent.thing_category}"
            lines.append(f"  {ent_id}  {ent.entity_type}: {ent.canonical_label}{extra}")

        lines.append("")
        lines.append("【SEAO 节点】")
        count = 0
        for nid, node in self.nodes.items():
            count += 1
            if count > max_items_per_group:
                lines.append(f"  ...（省略 {len(self.nodes) - max_items_per_group} 个）")
                break
            tag = f"[{node.node_type}{'*THEME*' if node.abstraction_level == 'THEME' else ''}]"
            cache_str = ""
            if node.cached_current:
                cache_fields = []
                if isinstance(node, ENode):
                    cache_fields.append(f"int={node.cached_current.get('intensity', 0):.1f}")
                    cache_fields.append(f"exp={node.cached_current.get('explicitness', 0):.1f}")
                    cache_fields.append(f"cl={node.cached_current.get('consciousness_level', '?')}")
                elif isinstance(node, ANode):
                    cache_fields.append(f"freq={node.cached_current.get('historical_frequency', '?')}")
                if cache_fields:
                    cache_str = " {" + " ".join(cache_fields) + "}"
            status_str = "" if node.status == "CONFIRMED" else f" ({node.status})"
            lines.append(f"  {nid}  {tag} {self._seao_display(node)}{cache_str}{status_str}")

        lines.append("")
        lines.append("【边】")
        count = 0
        for eid, edge in self.edges.items():
            count += 1
            if count > max_items_per_group:
                lines.append(f"  ...（省略 {len(self.edges) - max_items_per_group} 条）")
                break
            src = self.node_label(edge.source_id)
            tgt = self.node_label(edge.target_id)
            lines.append(
                f"  {eid}  [{edge.layer}] {src} --{edge.edge_type}--> {tgt}"
            )

        if self.event_anchors:
            lines.append("")
            lines.append("【事件锚点】")
            for aid, anchor in list(self.event_anchors.items())[-5:]:
                lines.append(f"  {aid}: {anchor.client_description} ({anchor.referent_time.time_type})")

        return "\n".join(lines)

    def entity_roster_text(self) -> str:
        """完整列出所有实体（不省略）作为 prompt 中的 entity roster。"""
        lines: List[str] = []
        for ent_id, ent in self.entities.items():
            extras = []
            if ent.aliases:
                extras.append("别名=[" + ", ".join(ent.aliases) + "]")
            if isinstance(ent, PersonNode) and ent.relation_to_self:
                extras.append(f"关系={ent.relation_to_self}")
            elif isinstance(ent, InternalObjectNode):
                extras.append(f"valence={ent.primary_valence}")
                if ent.functional_role:
                    extras.append(f"角色={ent.functional_role}")
            elif isinstance(ent, ThingNode):
                extras.append(f"category={ent.thing_category}")
            extra = (" " + "，".join(extras)) if extras else ""
            lines.append(f"  {ent_id}  {ent.entity_type}: {ent.canonical_label}{extra}")
        return "\n".join(lines) if lines else "  （暂无实体，请先创建必要实体）"

    def active_nodes_text(self, recent_turns: int = 3, narrative_time: int = 0) -> str:
        """列出最近 N 轮被 mention 的 SEAO 节点，供 LLM 做增量判断。"""
        threshold = max(0, narrative_time - recent_turns)
        lines: List[str] = []
        for nid, node in self.nodes.items():
            last = node.cached_current.get("last_seen_turn", 0) if node.cached_current else 0
            if last < threshold:
                continue
            tag = f"[{node.node_type}{'*' if node.abstraction_level == 'THEME' else ''}]"
            lines.append(f"  {nid}  {tag} {self._seao_display(node)} (last_turn={last})")
        return "\n".join(lines) if lines else "  （暂无最近活跃节点）"

    # ── vis-network 可视化数据 ─────────────────────────────────────────────

    def to_vis_data(self) -> Dict[str, Any]:
        colors = {
            "SELF": "#7B68EE", "PERSON": "#6495ED", "IO": "#9370DB", "THING": "#95A5A6",
            "S": "#4A90E2", "E": "#E74C3C", "A": "#27AE60", "O": "#F39C12",
        }
        shapes = {
            "SELF": "star", "PERSON": "dot", "IO": "diamond", "THING": "square",
            "S": "box", "E": "ellipse", "A": "triangle", "O": "hexagon",
        }
        layer_colors = {
            "flow": "#7F8C8D",
            "entity_binding": "#16A085",
            "abstraction": "#F39C12",
            "event_grouping": "#BDC3C7",
            "temporal_link": "#8E44AD",
            "defense": "#E67E22",
            "relational": "#3498DB",
            "structural": "#E91E63",
            "meta": "#9333EA",
        }
        # 高级边（动力学解释层）统一以虚线呈现，不同 layer 用不同 dash pattern
        # 加上独立的颜色已足够区分，dash pattern 进一步强化视觉分组
        advanced_dash_patterns = {
            "defense":    [8, 4],          # 中等虚线
            "relational": [2, 4],          # 点线
            "structural": [10, 3, 2, 3],   # 长短交替
            "meta":       [4, 4],          # 均匀细虚线
        }

        vis_nodes: List[Dict[str, Any]] = []
        vis_edges: List[Dict[str, Any]] = []

        # 实体节点
        for ent_id, ent in self.entities.items():
            label_short = ent.canonical_label[:12] + ("…" if len(ent.canonical_label) > 12 else "")
            title_lines = [f"[{ent.entity_type}] {ent.canonical_label}"]
            if ent.aliases:
                title_lines.append("别名：" + ", ".join(ent.aliases))
            if isinstance(ent, PersonNode) and ent.relation_to_self:
                title_lines.append(f"关系：{ent.relation_to_self}")
            if isinstance(ent, InternalObjectNode):
                title_lines.append(f"valence：{ent.primary_valence}")
                if ent.represents_person_id:
                    title_lines.append(f"对应：{ent.represents_person_id}")
            vis_nodes.append({
                "id": ent_id,
                "label": f"[{ent.entity_type}] {label_short}",
                "title": "\n".join(title_lines),
                "color": colors.get(ent.entity_type, "#999"),
                "shape": shapes.get(ent.entity_type, "dot"),
                "node_kind": "ENTITY",
                "entity_type": ent.entity_type,
            })

        # SEAO 节点
        for nid, node in self.nodes.items():
            disp = self._seao_display(node)
            label_short = disp[:14] + ("…" if len(disp) > 14 else "")
            theme_marker = "*" if node.abstraction_level == "THEME" else ""
            status_marker = {"HYPOTHESIZED": "?", "REFUTED": "✗", "CONFIRMED": ""}.get(node.status, "")
            label = f"[{node.node_type}{theme_marker}{status_marker}] {label_short}"
            title_lines = [
                f"[{node.node_type}] {disp}",
                f"abstraction: {node.abstraction_level}",
                f"status: {node.status}",
            ]
            if node.cached_current:
                for k, v in node.cached_current.items():
                    if isinstance(v, float):
                        title_lines.append(f"{k}: {v:.2f}")
                    else:
                        title_lines.append(f"{k}: {v}")
            opacity = 0.55 if node.status == "HYPOTHESIZED" else (0.4 if node.status == "REFUTED" else 1.0)
            vis_nodes.append({
                "id": nid,
                "label": label,
                "title": "\n".join(title_lines),
                "color": colors.get(node.node_type, "#ccc"),
                "shape": shapes.get(node.node_type, "dot"),
                "borderWidth": 3 if node.abstraction_level == "THEME" else 1,
                "opacity": opacity,
                "node_kind": "SEAO",
                "node_type": node.node_type,
                "abstraction_level": node.abstraction_level,
                "status": node.status,
            })

        # 边
        for eid, edge in self.edges.items():
            color = layer_colors.get(edge.layer, "#888")
            spec = EDGE_SCHEMA.get(edge.edge_type)
            symmetric = spec.symmetric if spec else False
            strength = 0.7
            certainty = 0.7
            if edge.cached_current:
                strength = edge.cached_current.get("strength", strength)
                certainty = edge.cached_current.get("certainty", certainty)
            evidence = edge.assertions[-1].evidence_quote if edge.assertions else ""
            title = (
                f"{edge.edge_type} [{edge.layer}]\n"
                f"strength={strength:.2f} certainty={certainty:.2f}\n"
                f"{evidence[:60]}"
            )
            # 虚线策略：
            #   - 高级边（defense / relational / structural / meta）总是虚线，
            #     用 layer 专属的 dash pattern 进一步区分
            #   - 基础边仅在 certainty 较低时用默认虚线，提示不确定性
            if edge.layer in advanced_dash_patterns:
                dashes: Any = advanced_dash_patterns[edge.layer]
            else:
                dashes = True if certainty < 0.5 else False
            vis_edges.append({
                "id": eid,
                "from": edge.source_id,
                "to": edge.target_id,
                "label": edge.edge_type,
                "color": {"color": color, "opacity": max(0.3, certainty)},
                "arrows": {
                    "to": {"enabled": True},
                    "from": {"enabled": symmetric},
                },
                "dashes": dashes,
                "width": 1 + strength * 2,
                "title": title,
                "layer": edge.layer,
                "edge_type": edge.edge_type,
            })

        return {"nodes": vis_nodes, "edges": vis_edges}

    # ── 完整 dump（用于 JSONL 审计） ───────────────────────────────────────

    def full_dump(self) -> Dict[str, Any]:
        return {
            "entities": {
                eid: ent.model_dump() for eid, ent in self.entities.items()
            },
            "nodes": {
                nid: node.model_dump() for nid, node in self.nodes.items()
            },
            "schemas": {
                sid: sch.model_dump() for sid, sch in self.schemas.items()
            },
            "edges": {
                eid: edge.model_dump() for eid, edge in self.edges.items()
            },
            "event_anchors": {
                aid: anc.model_dump() for aid, anc in self.event_anchors.items()
            },
            "self_id": self.self_id,
        }
