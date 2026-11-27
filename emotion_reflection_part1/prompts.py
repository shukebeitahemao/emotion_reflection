"""提取提示词。对应 v2 设计 §7 信息提取层。

输入组成：案例概述 + entity roster + 最近活跃节点 + 边 schema + 抽象规则 + 最近对话 + 最新话语
输出：严格 JSON，含 new_entities / new_or_updated_nodes / new_or_updated_edges / event_anchor / summary
"""

EXTRACTION_SYSTEM = """你是心理咨询案例概念化助手，擅长从来访者的话语中提取结构化的 SEAO（刺激-情绪-行为-后果）图谱。

严格要求：
1. 输出必须是合法 JSON，不含任何额外说明文字
2. 使用已有实体 ID（如 ent_abc123）而不创建重复实体
3. 情绪节点必须通过 HAS_EMOTION 边表明所有者
4. 行为节点必须通过 PERFORMED_BY 边表明施动者
5. 隐含的、推测的情感/关系必须标记 source="hypothesized"，每轮此类节点最多 2 条
6. 对共指代词（他/她/那个人），在节点规格里指明 coreference_resolved_to 字段
7. 同一心理主题的 2+ 个具体行为，必须同时创建 concrete 节点、theme 节点、INSTANCE_OF 边
"""


EXTRACTION_PROMPT = """【案例概述】
{case_summary}

【已有实体列表】（请尽量使用已有 id）
{entity_roster}

【最近活跃 SEAO 节点】
{active_nodes}

【边类型 schema】（只能使用下列边类型，source/target 必须匹配 schema 定义）
{edge_schema_text}

【抽象规则】
当本轮识别到 2 个以上节点共享同一心理主题时，必须同时输出：
1. 每个 concrete 节点（abstraction_level="CONCRETE"）
2. 一个 theme 节点（abstraction_level="THEME"）
3. INSTANCE_OF 边连接 concrete → theme

【Guess 规则】
- 对于来访者未直接说出但隐含/暗示的节点和关系，设置 source="hypothesized"，status="HYPOTHESIZED"
- 每轮 hypothesized 节点硬性上限为 2
- 即使看似明显，只要来访者没有明说，就必须标记为 hypothesized

【最近对话】
{recent_dialogue}

【来访者最新话语】（本轮重点提取对象，narrative_time={narrative_time}）
"{latest_message}"

【任务】
从来访者最新话语中识别：新增或更新的实体、SEAO 节点、边，以及可能的事件锚点。
只提取本轮新出现或被本轮补充/修正的信息；无新信息则返回空列表。

输出严格遵循以下 JSON 结构：
{{
  "summary": "本轮核心动力学 1-2 句",
  "new_entities": [
    {{
      "tmp_id": "te1",
      "entity_type": "PERSON | IO | THING",
      "canonical_label": "规范名称",
      "aliases": ["别名1", "别名2"],
      "relation_to_self": "仅PERSON：妻子/母亲/上司/同事等",
      "represents_person_id": "仅IO：指向对应Person的id",
      "primary_valence": "仅IO：idealized|devalued|ambivalent|realistic",
      "thing_category": "仅THING：place|object|institution|abstract"
    }}
  ],
  "new_or_updated_nodes": [
    {{
      "tmp_id": "t1",
      "node_type": "S|E|A|O",
      "existing_id": null,
      "abstraction_level": "CONCRETE|THEME",
      "status": "CONFIRMED|HYPOTHESIZED",
      "coreference_resolved_to": "当话语中使用他/她/那个人等代词时，填写最可能的实体id（可为本轮tmp_id）；S 节点在未填 s_entity_ref 时会用它自动补全",

      "s_entity_ref": "仅S：指向已有实体id或本轮tmp_id，若无实体留空",
      "s_aspect": "仅S：实体的具体侧面，如'冷淡的语气'",
      "s_atemporal_description": "仅S：非实体刺激如'洪水灾害'",

      "e_primary_label": "仅E：精确情绪词，如'羞耻'、'愤怒'",
      "e_secondary_labels": ["仅E：复合情绪的次要成分"],

      "a_action_verb": "仅A：动词短语，如'反复解释'、'砸桌子'",

      "o_description": "仅O：结果描述",

      "mention": {{
        "evidence_quote": "触发本次识别的原话片段",
        "referent_time": {{
          "time_type": "current|recent|past|childhood|anticipated|atemporal",
          "approximate_period": "可选：如'5岁前'、'上周'",
          "is_ongoing": false,
          "is_recurring": false
        }},
        "change_reason": "若是对旧状态的更新，说明原因",
        "snapshot": {{
          "_E节点可填": "intensity(0-1), explicitness(0-1), consciousness_level(explicit|preconscious|implicit|unconscious|somatic), authenticity(genuine|defended|performed|masked), valence(-1~1), arousal(0-1)",
          "_A节点可填": "action_level(behavioral|cognitive|somatic|relational|defensive), intentionality(deliberate|automatic|compelled), historical_frequency(first_time|occasional|habitual|compulsive)",
          "_S节点可填": "source_type(external_person|external_event|internal_memory|internal_object|self|abstract|somatic), temporal_context(current|historical|anticipated)",
          "_O节点可填": "valence(-1~1), reality_status(objective|perceived|anticipated|fantasized), client_acknowledged(bool), is_secondary_gain(bool)"
        }}
      }}
    }}
  ],
  "new_or_updated_edges": [
    {{
      "source_id": "已有id或本轮tmp_id（可以是实体或SEAO节点）",
      "target_id": "已有id或本轮tmp_id",
      "edge_type": "必须是schema中定义的边类型",
      "existing_edge_id": null,
      "assertion": {{
        "evidence_quote": "原话片段",
        "referent_time": {{"time_type": "current", "is_ongoing": false, "is_recurring": false}},
        "strength": 0.7,
        "certainty": 0.8,
        "change_reason": null,
        "source": "extracted|hypothesized"
      }}
    }}
  ],
  "event_anchor": {{
    "client_description": "本轮描述的事件（如'上周那次吵架'）或留空字符串",
    "referent_time": {{"time_type": "past", "approximate_period": "上周", "is_ongoing": false, "is_recurring": false}}
  }}
}}

关键约束再次强调：
- snapshot 中的可填字段请按节点类型填写，不适用的字段省略
- 边的 source/target 类型必须符合 EDGE_SCHEMA，违反则该边会被丢弃
- 每条边都要填写 assertion 字段
- tmp_id 只在本轮内有效，id_map 将在解析阶段映射到真实 id
"""


CASE_SUMMARY_SYSTEM = """你是心理咨询督导，以简洁精确的文字维护来访者的案例概述。直接输出文字，不要标签或 JSON。"""


CASE_SUMMARY_PROMPT = """【现有案例概述】
{existing_summary}

【最新图谱摘要】
{graph_summary}

【本轮核心动力学摘要】
{turn_summary}

【任务】
生成更新后的案例概述（≤200 字），用于下次提取时注入 prompt。要点：
1. 核心情感议题
2. 主要防御模式或人际重演
3. 当前需要关注的关键空白或悖论
4. 治疗进展方向（若已显现）

直接输出更新后的概述文字，不含前后缀。
"""
