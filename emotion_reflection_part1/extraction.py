"""提取流水线：四阶段处理
    1. LLM 增量提取（带案例概述 + entity roster + schema）
    2. Resolution 兜底（身份键 + 语义相似度回退）
    3. 抽象识别（已由 prompt 约束在阶段 1 产出，此处只做强制校验）
    4. 图更新（append mentions / assertions + 重算缓存）

对应 v2 设计 §7。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .edge_schema import EDGE_SCHEMA, edge_schema_prompt_text, validate_edge
from .graph import SEAOGraphV2
from .llm_client import DeepSeekClient, extract_json_from_text
from .models import (
    ANode, BaseSEAONode, ENode, EdgeAssertion, EntityNode, EventAnchor,
    GraphEdge, InternalObjectNode, Mention, ONode, PersonNode, SNode, TemporalRef,
    ThingNode, _gen_id,
)
from .prompts import EXTRACTION_PROMPT, EXTRACTION_SYSTEM


# ══════════════════════════════════════════════════════════════════════════
# 对话格式化
# ══════════════════════════════════════════════════════════════════════════

def format_recent_dialogue(history: List[Dict[str, str]], n_turns: int = 4) -> str:
    """把最近 n_turns 轮对话（user/assistant 各算一轮）格式化为文本。"""
    # history 中每条是 {"role": "求助者"/"支持者", "content": "..."}
    recent = history[-(n_turns * 2):] if len(history) > n_turns * 2 else history
    lines: List[str] = []
    for m in recent:
        role = m.get("role", "")
        content = m.get("content", "")
        lines.append(f"  {role}：{content}")
    return "\n".join(lines) if lines else "  （无）"


# ══════════════════════════════════════════════════════════════════════════
# 提取流水线
# ══════════════════════════════════════════════════════════════════════════

class ExtractionPipeline:
    """v2 信息提取流水线。

    使用：
        pipeline = ExtractionPipeline(llm=DeepSeekClient())
        result = pipeline.run(graph, latest_message, recent_dialogue, narrative_time)
    """

    def __init__(
        self,
        llm: Optional[DeepSeekClient] = None,
        embedding_func=None,
        max_hypothesized_per_turn: int = 2,
    ) -> None:
        self.llm = llm or DeepSeekClient()
        self.embedding = embedding_func   # 可选：callable(text) -> List[float]
        self.max_hypothesized_per_turn = max_hypothesized_per_turn

    # ── Stage 1: LLM extraction ─────────────────────────────────────────

    def _build_prompt(
        self,
        graph: SEAOGraphV2,
        latest_message: str,
        recent_dialogue_text: str,
        narrative_time: int,
        case_summary: str,
    ) -> str:
        return EXTRACTION_PROMPT.format(
            case_summary=case_summary or "（首轮，尚未建立）",
            entity_roster=graph.entity_roster_text(),
            active_nodes=graph.active_nodes_text(recent_turns=4, narrative_time=narrative_time),
            edge_schema_text=edge_schema_prompt_text(),
            recent_dialogue=recent_dialogue_text,
            latest_message=latest_message,
            narrative_time=narrative_time,
        )

    def _llm_extract(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        raw = self.llm.call(EXTRACTION_SYSTEM, prompt, temperature=0.2)
        parsed = extract_json_from_text(raw)
        return raw, parsed

    # ── Stage 2: Resolution ─────────────────────────────────────────────

    def _resolve_entity(
        self, graph: SEAOGraphV2, ent_spec: Dict[str, Any]
    ) -> Optional[str]:
        """按 canonical_label / aliases 精确匹配已有实体。"""
        label = (ent_spec.get("canonical_label") or "").strip()
        if label:
            hit = graph.find_entity_by_label(label)
            if hit:
                return hit
        for alias in ent_spec.get("aliases", []) or []:
            hit = graph.find_entity_by_label(alias)
            if hit:
                return hit
        return None

    def _create_entity(
        self,
        graph: SEAOGraphV2,
        ent_spec: Dict[str, Any],
        id_map: Optional[Dict[str, str]] = None,
    ) -> str:
        """创建新实体。若传入 id_map，则 represents_person_id 中的 tmp_id 会被解析。"""
        et = (ent_spec.get("entity_type") or "").upper()
        label = ent_spec.get("canonical_label") or "未命名"
        aliases = ent_spec.get("aliases") or []
        if et == "PERSON":
            ent = PersonNode(
                id=_gen_id("ent"),
                canonical_label=label,
                aliases=list(aliases),
                relation_to_self=ent_spec.get("relation_to_self"),
                demographic=ent_spec.get("demographic") or None,
            )
        elif et == "IO":
            represents = ent_spec.get("represents_person_id")
            # 本轮内 tmp_id 前向引用：通过 id_map 回填到真实 id
            if represents and id_map and represents in id_map:
                represents = id_map[represents]
            # 如果仍是未知 id（不在图里），置空以免留下悬挂引用
            if represents and graph.get_node_type(represents) != "PERSON":
                represents = None
            ent = InternalObjectNode(
                id=_gen_id("ent"),
                canonical_label=label,
                aliases=list(aliases),
                represents_person_id=represents,
                primary_valence=(ent_spec.get("primary_valence") or "ambivalent"),
                formation_period=ent_spec.get("formation_period"),
                functional_role=ent_spec.get("functional_role"),
            )
        elif et == "THING":
            ent = ThingNode(
                id=_gen_id("ent"),
                canonical_label=label,
                aliases=list(aliases),
                thing_category=(ent_spec.get("thing_category") or "abstract"),
            )
        else:
            # 未知类型：跳过
            return ""
        return graph.add_entity(ent)

    def _build_seao_node(
        self,
        node_spec: Dict[str, Any],
        id_map: Dict[str, str],
        graph: Optional[SEAOGraphV2] = None,
    ) -> Optional[BaseSEAONode]:
        nt = (node_spec.get("node_type") or "").upper()
        level = node_spec.get("abstraction_level") or "CONCRETE"
        status = node_spec.get("status") or "CONFIRMED"
        common = dict(id=_gen_id("n"), abstraction_level=level, status=status)
        # 共指解析提示：LLM 对"他/她/那个人"填写 coreference_resolved_to
        coref = node_spec.get("coreference_resolved_to")
        if coref and coref in id_map:
            coref = id_map[coref]
        if nt == "S":
            ent_ref = node_spec.get("s_entity_ref")
            if ent_ref and ent_ref in id_map:
                ent_ref = id_map[ent_ref]
            # 若未显式给 entity_ref，但 coref 指向一个实体，用它补全
            if not ent_ref and coref and graph is not None:
                if graph.get_node_type(coref) in {"SELF", "PERSON", "IO", "THING"}:
                    ent_ref = coref
            return SNode(
                **common,
                entity_ref=ent_ref or None,
                aspect=node_spec.get("s_aspect") or None,
                atemporal_description=node_spec.get("s_atemporal_description") or None,
            )
        if nt == "E":
            label = node_spec.get("e_primary_label") or ""
            if not label:
                return None
            return ENode(
                **common,
                primary_label=label,
                secondary_labels=list(node_spec.get("e_secondary_labels") or []),
            )
        if nt == "A":
            verb = node_spec.get("a_action_verb") or ""
            if not verb:
                return None
            return ANode(**common, action_verb=verb)
        if nt == "O":
            desc = node_spec.get("o_description") or ""
            if not desc:
                return None
            return ONode(**common, outcome_description=desc)
        return None

    def _resolve_seao_node(
        self, graph: SEAOGraphV2, candidate: BaseSEAONode
    ) -> Optional[str]:
        """精确 identity_key 匹配。"""
        return graph.find_seao_by_identity(candidate.identity_key())

    def _semantic_resolve(
        self, graph: SEAOGraphV2, candidate: BaseSEAONode
    ) -> Optional[str]:
        """Embedding 语义兜底（若提供了 embedding_func）。

        阈值策略（对应 v2 §7.5 B）：
          - ≥ 0.95：高置信度，直接接受
          - 0.85–0.95：top-1 交给轻量 LLM 复核，确认才合并（防止错合并到错误实体上）
          - < 0.85：不合并
        """
        if not self.embedding:
            return None
        try:
            query_text = candidate.identity_key()
            query_vec = self.embedding(query_text)
            if not query_vec:
                return None
            best_id: Optional[str] = None
            best_score = 0.0
            best_node: Optional[BaseSEAONode] = None
            for nid, node in graph.nodes.items():
                if node.node_type != candidate.node_type:
                    continue
                node_vec = self.embedding(node.identity_key())
                if not node_vec:
                    continue
                sim = _cosine(query_vec, node_vec)
                if sim > best_score:
                    best_score = sim
                    best_id = nid
                    best_node = node
            if best_id is None or best_node is None:
                return None
            if best_score >= 0.95:
                return best_id
            if best_score >= 0.85:
                if self._llm_verify_coreference(candidate, best_node):
                    return best_id
        except Exception:
            pass
        return None

    def _llm_verify_coreference(
        self, candidate: BaseSEAONode, existing: BaseSEAONode
    ) -> bool:
        """让 LLM 判断两个节点是否同一个。失败或异常时保守返回 False（不合并）。"""
        try:
            prompt = (
                "判断下面两个 SEAO 节点是否指代同一个概念/事件，只输出 YES 或 NO。\n"
                f"候选：{candidate.identity_key()}\n"
                f"已有：{existing.identity_key()}\n"
                "判断标准：语义内核完全一致（同一情绪词/动作/刺激主体），"
                "可以是不同表述但不能是不同主题或不同主体。"
            )
            resp = self.llm.call(
                system="你是严格的共指判断器。只输出 YES 或 NO。",
                user=prompt,
                temperature=0.0,
                max_tokens=4,
            )
            return resp.strip().upper().startswith("YES")
        except Exception:
            return False

    # ── Stage 3: Abstraction recognition ────────────────────────────────

    def _cap_hypothesized(
        self, node_specs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """每轮 hypothesized 节点数量硬性封顶（v2 §7.4）。"""
        result: List[Dict[str, Any]] = []
        hyp_count = 0
        for spec in node_specs:
            is_hyp = spec.get("status") == "HYPOTHESIZED" or spec.get("source") == "hypothesized"
            if is_hyp:
                if hyp_count >= self.max_hypothesized_per_turn:
                    continue
                hyp_count += 1
            result.append(spec)
        return result

    # ── Stage 4: Graph update ───────────────────────────────────────────

    def _build_mention(
        self, spec: Dict[str, Any], narrative_time: int
    ) -> Mention:
        m_raw = spec.get("mention") or {}
        ref_time = m_raw.get("referent_time") or {"time_type": "current"}
        # 清理 snapshot 中 prompt 模板残留的提示键（以 _ 开头）
        snap = {
            k: v for k, v in (m_raw.get("snapshot") or {}).items()
            if not str(k).startswith("_")
        }
        source = spec.get("source") or ("hypothesized" if spec.get("status") == "HYPOTHESIZED" else "extracted")
        return Mention(
            narrative_time=narrative_time,
            referent_time=TemporalRef(**{k: v for k, v in ref_time.items() if v is not None}),
            evidence_quote=m_raw.get("evidence_quote", ""),
            source=source,  # type: ignore[arg-type]
            change_reason=m_raw.get("change_reason"),
            snapshot=snap,
        )

    def _build_assertion(
        self, spec: Dict[str, Any], narrative_time: int
    ) -> EdgeAssertion:
        a_raw = spec.get("assertion") or {}
        ref_time = a_raw.get("referent_time") or {"time_type": "current"}
        return EdgeAssertion(
            narrative_time=narrative_time,
            referent_time=TemporalRef(**{k: v for k, v in ref_time.items() if v is not None}),
            strength=float(a_raw.get("strength", 0.7)),
            certainty=float(a_raw.get("certainty", 0.7)),
            change_reason=a_raw.get("change_reason"),
            evidence_quote=a_raw.get("evidence_quote", ""),
            source=a_raw.get("source") or "extracted",
        )

    # ── 主入口 ──────────────────────────────────────────────────────────

    def run(
        self,
        graph: SEAOGraphV2,
        latest_message: str,
        recent_dialogue_text: str,
        narrative_time: int,
        case_summary: str = "",
    ) -> Dict[str, Any]:
        """运行一次完整的提取流水线，就地修改 graph。

        返回调试包：原始 prompt、LLM 输出、解析后的 JSON、id_map、应用日志。
        """
        prompt = self._build_prompt(
            graph, latest_message, recent_dialogue_text, narrative_time, case_summary
        )
        raw, parsed = self._llm_extract(prompt)

        id_map: Dict[str, str] = {}
        apply_log: List[str] = []

        # ── 实体 ──
        # 分两轮创建以支持同轮内 IO.represents_person_id 的 tmp_id 前向引用：
        #   Pass 1: 处理 PERSON / THING / 已命中实体，填 id_map
        #   Pass 2: 处理 IO（此时 Person 的 tmp→real 已可查）
        raw_ent_specs = parsed.get("new_entities", []) or []
        io_specs: List[Dict[str, Any]] = []
        for ent_spec in raw_ent_specs:
            tmp = ent_spec.get("tmp_id") or ""
            et = (ent_spec.get("entity_type") or "").upper()
            # 先尝试匹配已有实体（对 IO 也做：若同 canonical 已存在，合并）
            real = self._resolve_entity(graph, ent_spec)
            if real:
                # 合并新别名 + 给已有实体追加一次 mention
                added = graph.merge_entity_aliases(real, ent_spec.get("aliases") or [])
                mention_payload = ent_spec.get("mention") or {}
                graph.append_node_mention(
                    real,
                    Mention(
                        narrative_time=narrative_time,
                        evidence_quote=mention_payload.get("evidence_quote", ""),
                        snapshot=mention_payload.get("snapshot") or {},
                        source="extracted",
                    ),
                )
                msg = f"[=实体] 已有 {real} 匹配 {ent_spec.get('canonical_label')}"
                if added:
                    msg += f"，合并别名 {added}"
                apply_log.append(msg)
                if tmp:
                    id_map[tmp] = real
                continue
            if et == "IO":
                # 延后到 Pass 2（等 Person 的 id_map 完整）
                io_specs.append(ent_spec)
                continue
            real = self._create_entity(graph, ent_spec, id_map)
            if real:
                apply_log.append(
                    f"[+实体] {real} {ent_spec.get('entity_type')}: {ent_spec.get('canonical_label')}"
                )
                if tmp:
                    id_map[tmp] = real

        for ent_spec in io_specs:
            tmp = ent_spec.get("tmp_id") or ""
            real = self._create_entity(graph, ent_spec, id_map)
            if real:
                apply_log.append(
                    f"[+实体] {real} IO: {ent_spec.get('canonical_label')}"
                    + (f" → {ent_spec.get('represents_person_id')}"
                       if ent_spec.get("represents_person_id") else "")
                )
                if tmp:
                    id_map[tmp] = real

        # ── SEAO 节点（先做 hypothesized 封顶） ──
        node_specs = self._cap_hypothesized(parsed.get("new_or_updated_nodes", []) or [])
        for node_spec in node_specs:
            tmp = node_spec.get("tmp_id") or ""
            existing_id = node_spec.get("existing_id")
            if existing_id and existing_id in graph.nodes:
                real = existing_id
                apply_log.append(
                    f"[=节点] 使用已有 {real} (LLM 指定)"
                )
            else:
                candidate = self._build_seao_node(node_spec, id_map, graph)
                if candidate is None:
                    apply_log.append(
                        f"[跳过] 节点规格不完整 tmp={tmp} type={node_spec.get('node_type')}"
                    )
                    continue
                hit = self._resolve_seao_node(graph, candidate)
                if hit:
                    real = hit
                    apply_log.append(
                        f"[=节点] 身份键匹配到 {real} key={candidate.identity_key()}"
                    )
                else:
                    hit2 = self._semantic_resolve(graph, candidate)
                    if hit2:
                        real = hit2
                        apply_log.append(
                            f"[~节点] 语义匹配到 {real} key={candidate.identity_key()}"
                        )
                    else:
                        real = graph.add_seao_node(candidate)
                        apply_log.append(
                            f"[+节点] 新建 {real} {candidate.node_type} {candidate.abstraction_level} key={candidate.identity_key()}"
                        )
            if tmp:
                id_map[tmp] = real
            # append mention
            mention = self._build_mention(node_spec, narrative_time)
            graph.append_node_mention(real, mention)

        # ── 事件锚点 ──
        anchor_data = parsed.get("event_anchor") or {}
        anchor_id: Optional[str] = None
        desc = (anchor_data.get("client_description") or "").strip()
        if desc:
            ref_time_d = anchor_data.get("referent_time") or {"time_type": "current"}
            anchor_id = _gen_id("evt")
            anchor = EventAnchor(
                anchor_id=anchor_id,
                client_description=desc,
                referent_time=TemporalRef(**{k: v for k, v in ref_time_d.items() if v is not None}),
                created_at_turn=narrative_time,
            )
            graph.register_event_anchor(anchor)
            apply_log.append(f"[+事件] {anchor_id}: {desc}")
            # 把本轮新增节点都打上锚点
            for tmp, real in id_map.items():
                if real in graph.nodes and anchor_id not in graph.nodes[real].event_anchor_ids:
                    graph.nodes[real].event_anchor_ids.append(anchor_id)

        # ── 边 ──
        for edge_spec in parsed.get("new_or_updated_edges", []) or []:
            src_raw = edge_spec.get("source_id", "")
            tgt_raw = edge_spec.get("target_id", "")
            src = id_map.get(src_raw, src_raw)
            tgt = id_map.get(tgt_raw, tgt_raw)
            edge_type = edge_spec.get("edge_type", "")

            if edge_type not in EDGE_SCHEMA:
                apply_log.append(f"[跳过边] 未知边类型 {edge_type}")
                continue
            # 端点存在性
            if graph.get_node_type(src) is None or graph.get_node_type(tgt) is None:
                apply_log.append(
                    f"[跳过边] 端点不存在 {src_raw}({src}) --{edge_type}--> {tgt_raw}({tgt})"
                )
                continue
            # 类型校验
            if not validate_edge(edge_type, graph.get_node_type(src), graph.get_node_type(tgt)):
                apply_log.append(
                    f"[跳过边] 类型不匹配 {edge_type} {graph.get_node_type(src)} -> {graph.get_node_type(tgt)}"
                )
                continue

            existing_eid = edge_spec.get("existing_edge_id")
            if existing_eid and existing_eid in graph.edges:
                real_eid = existing_eid
                apply_log.append(f"[=边] 使用已有 {real_eid}")
            else:
                hit = graph.find_edge_by_identity(src, edge_type, tgt)
                if hit:
                    real_eid = hit
                    apply_log.append(f"[=边] 身份键匹配 {real_eid}")
                else:
                    try:
                        edge = GraphEdge(
                            id=_gen_id("edg"),
                            source_id=src,
                            target_id=tgt,
                            edge_type=edge_type,
                        )
                        real_eid = graph.add_edge(edge)
                        apply_log.append(
                            f"[+边] {real_eid} {src} --{edge_type}--> {tgt}"
                        )
                    except (TypeError, ValueError) as exc:
                        apply_log.append(f"[跳过边] 添加失败: {exc}")
                        continue

            assertion = self._build_assertion(edge_spec, narrative_time)
            graph.append_edge_assertion(real_eid, assertion)

        return {
            "prompt": prompt,
            "llm_system": EXTRACTION_SYSTEM,
            "llm_output_raw": raw,
            "parsed": parsed,
            "id_map": id_map,
            "apply_log": apply_log,
            "event_anchor_id": anchor_id,
            "summary": parsed.get("summary", ""),
        }


# ══════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════

def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
