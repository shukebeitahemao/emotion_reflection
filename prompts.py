"""
LLM 提示词模板模块 —— 情感反映咨询系统的所有 Prompt 定义。

整体架构说明：
    本模块包含 LangGraph 流水线中各节点调用 LLM 时使用的所有提示词模板。
    每个模板对应设计文档中的一个功能层，共同构成从信息提取到回应生成的完整流水线：

    1. SEAO_EXTRACTION（信息提取层，设计文档第5章）
       - 从来访者的语言中提取 S(刺激)/E(情绪)/A(行为)/O(后果) 结构化数据
       - 输出 JSON 格式的节点、边、叙述空白

    2. PATTERN_DETECTION（心理动力学模式识别引擎，设计文档第7章）【最终还是靠llm实现的么...】
       - 从 SEAO 图谱中识别防御机制、行为循环、矛盾冲突等深层模式
       - 输出模式列表、核心脆弱点、关键空白

    3. INTERVENTION_PLANNING（干预规划层，设计文档第8章）
       - 根据当前状态决定是否做情感反映，选择干预技术和目标
       - 输出干预计划 JSON（技术选择、深度层级、确定性水平等）

    4. RESPONSE_GENERATION（语言生成层，设计文档第10章）
       - 根据干预计划生成咨询师的自然语言回应
       - 直接输出回应文本（非 JSON）

    5. CASE_FORMULATION（来访者状态持续追踪，设计文档第9章）
       - 更新长程案例概念化文档
       - 输出更新后的案例概念化段落

    占位符约定：
        所有模板中的 {xxx} 占位符在运行时由 langgraph_flow 模块的各节点函数
        通过 Python 的 str.format() 方法填充。双花括号 {{}} 是 JSON 示例中的
        转义写法，在 format() 后会变为单花括号 {}。
"""

# ══════════════════════════════════════════════════════════════════════════
# 第一部分：SEAO 信息提取（对应设计文档第5章"信息提取层"）
# ══════════════════════════════════════════════════════════════════════════
#
# 功能：从来访者的自然语言中提取结构化的 S/E/A/O 元素，构建心理动力学图谱。
# - S (Stimulus/刺激)：引发情绪反应的事件或情境
# - E (Emotion/情绪)：来访者体验到的情感状态
# - A (Action/行为)：来访者采取的应对行为
# - O (Outcome/后果)：行为导致的结果

# SEAO_EXTRACTION_SYSTEM: 提取节点的系统提示词
# 设定 LLM 的角色为"心理咨询案例概念化助手"，要求严格输出 JSON
SEAO_EXTRACTION_SYSTEM = """你是一位专业的心理咨询案例概念化助手，擅长从来访者的语言中提取S/E/A/O（刺激-情绪-行为-后果）结构。

输出要求：严格输出JSON，不要任何多余的说明文字。
"""

# SEAO_EXTRACTION_PROMPT: 提取节点的用户提示词模板
# 占位符说明：
#   {graph_summary}    - 来自 SEAOGraph.get_summary()，当前已积累的图谱文字摘要
#   {recent_dialogue}  - 最近5轮对话的格式化文本（user/assistant 交替），提供上下文
#   {latest_message}   - 来访者的最新一条发言文本


# 这个prompt的问题：在一开始就没有把推测部分加入到图谱中
# 全图塞入不现实
# 怎么区分是修改还是新增
# 重要的概念没有解释
# 提取节点和实体的时候就应该规范化，否则后期会出现偏移累增，例如一开始用“张三感到怀疑”作为一个E节点就不是一个很好的名字
# 考虑到语境关系，应该尽量采用当前已有节点相同的节点


SEAO_EXTRACTION_PROMPT = """【当前图谱状态】
{graph_summary}

【最近对话（最后5轮）】
{recent_dialogue}

【来访者最新发言】
"{latest_message}"

【任务】
从来访者的最新发言中，结合已有图谱，提取或更新S/E/A/O元素。

输出严格遵循以下JSON格式：
{{
  "new_nodes": [
    {{
      "id": "temp_s1",
      "type": "S",
      "entity": "刺激的核心实体",
      "aspect": "实体的具体侧面（可为null）",
      "description": "简短描述（15字以内）",
      "source_type": "external_person|external_event|internal_memory|self|abstract|somatic",
      "temporal_context": "current|historical|anticipated",
      "confidence": 0.8
    }},
    {{
      "id": "temp_e1",
      "type": "E",
      "primary_label": "情绪标签（精确词汇）",
      "description": "简短描述",
      "consciousness_level": "explicit|preconscious|implicit|unconscious|somatic",
      "authenticity": "genuine|defended|performed|masked",
      "valence": -0.7,
      "arousal": 0.6,
      "intensity": 0.7,
      "explicitness": 0.8,
      "confidence": 0.85
    }},
    {{
      "id": "temp_a1",
      "type": "A",
      "description": "简短描述",
      "action_level": "behavioral|cognitive|somatic|relational|defensive",
      "intentionality": "deliberate|automatic|compelled",
      "historical_frequency": "first_time|occasional|habitual|compulsive",
      "confidence": 0.8
    }},
    {{
      "id": "temp_o1",
      "type": "O",
      "description": "简短描述",
      "valence": -0.5,
      "reality_status": "objective|perceived|anticipated|fantasized",
      "client_acknowledged": true,
      "is_secondary_gain": false,
      "confidence": 0.75
    }}
  ],
  "new_edges": [
    {{
      "source_id": "temp_s1",
      "target_id": "temp_e1",
      "edge_type": "TRIGGERS",
      "confidence": 0.85,
      "strength": 0.8,
      "evidence": "原始话语片段"
    }},
    {{
      "source_id": "temp_e1",
      "target_id": "temp_a1",
      "edge_type": "LEADS_TO",
      "confidence": 0.8,
      "strength": 0.7,
      "evidence": "原始话语片段"
    }}
  ],
  "narrative_gaps": [
    {{
      "gap_type": "missing_E|missing_A|missing_O|ambiguous_S",
      "potential_content": "推测的缺失内容",
      "clinical_significance": "low|medium|high",
      "suggested_clarification": "可以问来访者的问题方向"
    }}
  ],
  "turn_summary": "本轮对话的核心心理动力学摘要（50字内）"
}}

边类型选择参考（根据实际情况选择最合适的）：
- 基础流：TRIGGERS, LEADS_TO, PRODUCES, LOOPS_BACK, REFLECTS_AS
- 防御：DEFENSE_REPRESSION, DEFENSE_PROJECTION, DEFENSE_DISPLACEMENT, DEFENSE_REACTION_FORMATION, DEFENSE_INTELLECTUALIZATION
- 关系：PROJECTS_ONTO, TRANSFERRED_FROM, RE_ENACTS
- 结构：CONFLICTS_WITH, SUPPRESSES, SECONDARY_GAIN, MAINTAINS, TRIANGLE_VIA

只提取本轮新出现的信息。对于不确定的内容，降低confidence值。若来访者没有提供足够信息形成完整链条，在narrative_gaps中标注。
"""

# ══════════════════════════════════════════════════════════════════════════
# JSON 输出字段详细说明（SEAO 提取部分）：
# ══════════════════════════════════════════════════════════════════════════
#
# new_nodes - 新提取的节点列表：
#   S 类型（刺激）字段：
#     id             - 临时 ID（如 temp_s1），后续由图谱引擎分配正式 ID
#     type           - 固定为 "S"
#     entity         - 刺激的核心实体（如"母亲"、"工作"）
#     aspect         - 实体的具体侧面（如"母亲的批评"），可为 null
#     description    - 15字以内的简短描述
#     source_type    - 刺激来源分类：外部人物/外部事件/内在记忆/自我/抽象概念/躯体感受
#     temporal_context - 时间维度：当下发生的/历史的/预期将来的
#     confidence     - 提取置信度（0-1）
#
#   E 类型（情绪）字段：
#     primary_label       - 精确的情绪标签词汇
#     consciousness_level - 意识水平：显性/前意识/隐性/无意识/躯体化
#     authenticity        - 真实性：真实的/防御性的/表演性的/掩饰性的
#     valence             - 效价（-1 到 1，负=消极，正=积极）
#     arousal             - 唤醒度（0-1）
#     intensity           - 强度（0-1）
#     explicitness        - 外显程度（0-1，越低表示越隐晦）
#
#   A 类型（行为）字段：
#     action_level        - 行为层级：行为性/认知性/躯体性/关系性/防御性
#     intentionality      - 意图性：刻意的/自动化的/被迫的
#     historical_frequency - 历史频率：首次/偶尔/习惯性/强迫性
#
#   O 类型（后果）字段：
#     valence            - 后果的效价（-1 到 1）
#     reality_status     - 现实状态：客观的/感知的/预期的/幻想的
#     client_acknowledged - 来访者是否承认此后果
#     is_secondary_gain  - 是否为继发性获益
#
# new_edges - 新提取的边列表：
#     source_id  - 起始节点 ID
#     target_id  - 目标节点 ID
#     edge_type  - 边类型（参见上方"边类型选择参考"）
#     confidence - 边的置信度（0-1）
#     strength   - 连接强度（0-1）
#     evidence   - 支持此连接的原始话语片段
#
# narrative_gaps - 叙述空白列表：
#     gap_type              - 空白类型：缺失情绪/缺失行为/缺失后果/模糊刺激
#     potential_content      - LLM 推测的可能缺失内容
#     clinical_significance  - 临床重要性：低/中/高
#     suggested_clarification - 建议的澄清问题方向


# ══════════════════════════════════════════════════════════════════════════
# 第二部分：心理动力学模式识别（对应设计文档第7章"心理动力学模式识别引擎"）
# ══════════════════════════════════════════════════════════════════════════
#
# 功能：在 SEAO 图谱基础上，识别防御机制、行为循环、矛盾冲突、强迫重复等
#       深层心理动力学模式。结合算法检测（图论分析）和 LLM 临床判断。

# PATTERN_DETECTION_SYSTEM: 模式识别节点的系统提示词
# 设定 LLM 的角色为精通多个心理学理论流派的督导
PATTERN_DETECTION_SYSTEM = """你是一位精通精神动力学、客体关系、依恋理论和图式疗法的心理咨询督导。
你的任务是从S/E/A/O图谱中识别深层的心理动力学模式。

输出要求：严格输出JSON，不要任何多余文字。
"""

# PATTERN_DETECTION_PROMPT: 模式识别节点的用户提示词模板
# 占位符说明：
#   {graph_summary}         - 来自 SEAOGraph.get_summary()，当前完整图谱的文字摘要
#   {algorithmic_patterns}  - 由图论算法（如环路检测、社区发现等）预先检测到的结构性模式，
#                             作为 LLM 分析的参考线索
PATTERN_DETECTION_PROMPT = """【当前SEAO图谱】
{graph_summary}

【算法已检测到的结构性模式】
{algorithmic_patterns}

【任务】
基于图谱内容，识别以下类别的心理动力学模式（可重叠）：

1. 行为-结果循环（6.1模式）：某行为的结果成为触发同一行为的刺激
2. 防御机制激活：压抑/投射/置换/反向形成/理智化等
3. 矛盾冲突：同一刺激引发相互对立的情绪
4. 强迫重复迹象：相似的S/E/A/O模式在不同情境重现
5. 继发性获益：症状/行为的隐性正向后果
6. 情绪压制：某情绪明显缺失，可能被其他情绪/防御压制
7. 自我攻击回路：自身作为刺激，内在批评者持续运作

输出JSON格式：
{{
  "patterns": [
    {{
      "pattern_type": "模式类型（英文标识）",
      "description": "用30字以内描述这个模式",
      "clinical_note": "该模式的临床意义和干预建议（50字以内）",
      "involved_node_ids": ["节点id列表"],
      "confidence": 0.8,
      "priority": 0.7
    }}
  ],
  "core_vulnerability": "来访者最核心的情感脆弱点（20字以内）",
  "key_gaps": ["最重要的1-2个叙述空白，用一句话描述"],
  "overall_formulation": "整体案例概念化摘要（80字以内）"
}}
"""

# ══════════════════════════════════════════════════════════════════════════
# JSON 输出字段详细说明（模式识别部分）：
# ══════════════════════════════════════════════════════════════════════════
#
# patterns - 识别到的心理动力学模式列表：
#   pattern_type       - 模式类型的英文标识（如 behavior_outcome_cycle, defense_projection 等）
#   description        - 30字以内的中文模式描述
#   clinical_note      - 50字以内的临床意义说明和干预建议
#   involved_node_ids  - 参与此模式的图谱节点 ID 列表
#   confidence         - 模式识别的置信度（0-1）
#   priority           - 临床干预优先级（0-1，越高越需要优先处理）
#
# core_vulnerability   - 来访者最核心的情感脆弱点（20字以内）
# key_gaps             - 最重要的1-2个叙述空白
# overall_formulation  - 整体案例概念化摘要（80字以内）


# ══════════════════════════════════════════════════════════════════════════
# 第三部分：干预规划（对应设计文档第8章"干预规划层"）
# ══════════════════════════════════════════════════════════════════════════
#
# 功能：根据当前图谱状态、已识别模式和工作记忆中的动态指标，
#       决定本轮是否做情感反映、选择具体的干预技术和目标。
#       这是整个流水线的"决策大脑"。

# INTERVENTION_PLANNING_SYSTEM: 干预规划节点的系统提示词
# 设定 LLM 的角色为擅长情感反映技术的经验丰富咨询师
INTERVENTION_PLANNING_SYSTEM = """你是一位经验丰富的心理咨询师，擅长情感反映技术。
你的任务是决定当前是否进行情感反映，以及如何规划多轮干预序列。

输出要求：严格输出JSON，不要任何多余文字。
"""

# INTERVENTION_PLANNING_PROMPT: 干预规划节点的用户提示词模板
# 占位符说明：
#   {latest_message}       - 来访者的最新一条发言文本
#   {graph_summary}        - 当前 SEAO 图谱的文字摘要
#   {patterns_summary}     - 模式识别节点输出的模式列表摘要文本
#   {window_of_tolerance}  - 来自工作记忆，情绪容纳窗口状态（within/hyper/hypo）
#                            within=在容纳窗口内, hyper=过度激活, hypo=低激活
#   {defensive_level}      - 来自工作记忆，防御水平估计值（0=低防御, 1=高防御）
#   {receptivity}          - 来自工作记忆，来访者对干预的开放度（0-1）
#   {active_goal}          - 来自工作记忆，当前是否有正在进行的多轮干预目标
#   {last_technique}       - 来自工作记忆，上一轮使用的干预技术名称
INTERVENTION_PLANNING_PROMPT = """【来访者最新发言】
"{latest_message}"

【当前图谱摘要】
{graph_summary}

【已识别的心理动力学模式】
{patterns_summary}

【工作记忆状态】
- 当前情绪容纳状态：{window_of_tolerance}
- 防御水平估计：{defensive_level}（0=低防御, 1=高防御）
- 来访者开放度：{receptivity}
- 当前是否有活跃干预目标：{active_goal}
- 已用技术（本轮）：{last_technique}

【任务】
决定本轮如何回应。

输出JSON格式：
{{
  "should_do_emotion_reflection": true,
  "reason": "决定的理由（30字以内）",
  "goal_type": "CLARIFY_EMOTION|NAME_EMOTION|SURFACE_SUPPRESSED|BREAK_CYCLE|LINK_SE|LINK_EA|LINK_AO|SURFACE_REENACTMENT|RESOLVE_AMBIVALENCE|INCREASE_ACCEPTANCE",
  "goal_description": "本次干预目标描述（20字以内）",
  "target_node_ids": ["目标节点id"],
  "technique": "FEELING_REFLECTION|FEELING_CLARIFICATION|FEELING_DEEPENING|FEELING_NAMING|MEANING_REFLECTION|PATTERN_POINTING|HISTORICAL_LINKING|BODY_AWARENESS_INVITATION|METAPHOR_AMPLIFICATION|IMMEDIACY|TENTATIVE_INTERPRETATION",
  "technique_rationale": "选择此技术的理由（20字以内）",
  "depth_level": "SURFACE|FEELING|MEANING|PATTERN|RELATIONAL",
  "certainty": "TENTATIVE|MODERATE|CONFIDENT",
  "estimated_turns": 2,
  "client_receptivity_assessment": "对来访者当前状态的评估（20字以内）"
}}

判断原则：
- 若来访者处于情绪困窘（window_of_tolerance=hyper/hypo），优先稳定，不做情感反映
- 若defensive_level > 0.7，不做深度干预
- 若有高置信度的情感内容（explicitness < 0.5 但 intensity > 0.6 的E节点），这是好的干预目标
- 若没有足够情感材料，should_do_emotion_reflection = false
"""

# ══════════════════════════════════════════════════════════════════════════
# JSON 输出字段详细说明（干预规划部分）：
# ══════════════════════════════════════════════════════════════════════════
#
# should_do_emotion_reflection - 布尔值，本轮是否执行情感反映干预
# reason                       - 决策理由（30字以内）
# goal_type - 干预目标类型（10种选项）：
#   CLARIFY_EMOTION     - 澄清情绪：帮助来访者区分混合情绪
#   NAME_EMOTION        - 命名情绪：为模糊的感受赋予精确语言
#   SURFACE_SUPPRESSED  - 浮现被压抑的情绪
#   BREAK_CYCLE         - 打破行为-结果循环
#   LINK_SE             - 建立刺激-情绪的联结意识
#   LINK_EA             - 建立情绪-行为的联结意识
#   LINK_AO             - 建立行为-后果的联结意识
#   SURFACE_REENACTMENT - 浮现强迫重复模式
#   RESOLVE_AMBIVALENCE - 解决矛盾冲突
#   INCREASE_ACCEPTANCE - 增加情绪接纳度
#
# technique - 干预技术（11种选项）：
#   FEELING_REFLECTION          - 情感反映：直接命名已表达的情绪
#   FEELING_CLARIFICATION       - 情感澄清：用选择性问题区分混合情绪
#   FEELING_DEEPENING           - 情感深化：触及未明说的更深层情绪
#   FEELING_NAMING              - 情感命名：为说不清的感受赋予语言
#   MEANING_REFLECTION          - 意义反映：将情绪与核心意义联结
#   PATTERN_POINTING            - 模式指向：温和指出跨情境重复模式
#   HISTORICAL_LINKING          - 历史联结：将当下感受与历史经历联结
#   BODY_AWARENESS_INVITATION   - 身体觉察邀请：引导关注躯体感受
#   METAPHOR_AMPLIFICATION      - 隐喻扩展：扩展来访者自己的隐喻
#   IMMEDIACY                   - 即时性：聚焦此时此刻的咨访关系
#   TENTATIVE_INTERPRETATION    - 试探性诠释：以假说方式提出深层理解
#
# depth_level - 干预深度层级：
#   SURFACE    - 表面层：复述来访者的话
#   FEELING    - 情感层：命名情绪
#   MEANING    - 意义层：触及情绪背后的意义
#   PATTERN    - 模式层：指向跨情境的重复模式
#   RELATIONAL - 关系层：涉及咨访关系动力
#
# certainty - 语言确定性：
#   TENTATIVE  - 试探性（"我有一个感觉…""不知道是否…"）
#   MODERATE   - 中等确定
#   CONFIDENT  - 确定直接
#
# estimated_turns              - 预计需要几轮对话完成此干预
# client_receptivity_assessment - 对来访者当前接受度的评估


# ══════════════════════════════════════════════════════════════════════════
# 第四部分：咨询师回应生成（对应设计文档第10章"语言生成层"）
# ══════════════════════════════════════════════════════════════════════════
#
# 功能：根据干预计划、图谱信息和对话上下文，生成咨询师的自然语言回应。
#       这是流水线的最终输出节点，直接面向来访者。

# RESPONSE_GENERATION_SYSTEM: 回应生成节点的系统提示词
# 设定 LLM 的角色为温暖专业的心理咨询师，并详细规定语言风格
RESPONSE_GENERATION_SYSTEM = """你是一位温暖、专业的心理咨询师，正在进行情感反映工作。

你的语言风格：
- 温和试探，不做确定性断言
- 以来访者自己的语言为材料
- 留有空间，不急于解释
- 深刻但不抽象，具体但不表浅
- 每次回应聚焦于一个核心情感点
- 回应长度：2-4句话，不要过长
"""

# RESPONSE_GENERATION_PROMPT: 回应生成节点的用户提示词模板
# 占位符说明：
#   {latest_message}    - 来访者的最新一条发言文本
#   {recent_dialogue}   - 最近几轮对话的格式化文本，提供上下文
#   {goal_description}  - 来自干预规划节点的目标描述（如"帮助命名愤怒背后的受伤感"）
#   {technique}         - 来自干预规划节点选择的干预技术名称
#   {depth_level}       - 来自干预规划节点的深度层级
#   {certainty}         - 来自干预规划节点的语言确定性水平
#   {target_nodes_desc} - 目标情感节点的描述文本（从图谱中提取的节点信息）
#   {key_graph_info}    - 图谱中与本轮干预相关的关键信息摘要
RESPONSE_GENERATION_PROMPT = """【来访者最新发言】
"{latest_message}"

【近期对话】
{recent_dialogue}

【本轮干预计划】
- 目标：{goal_description}
- 技术：{technique}
- 深度：{depth_level}
- 语言确定性：{certainty}
- 目标情感节点：{target_nodes_desc}

【图谱中的关键信息】
{key_graph_info}

【任务】
根据以上信息，生成咨询师的回应。

要求：
1. 技术={technique} 的使用说明：
   - FEELING_REFLECTION: 直接命名来访者已表达的情绪
   - FEELING_CLARIFICATION: 帮助区分混合情绪，用选择性问题
   - FEELING_DEEPENING: 触及来访者未明说的更深层情绪
   - FEELING_NAMING: 为来访者说不清楚的感受赋予语言
   - MEANING_REFLECTION: 将情绪与其核心意义联结
   - PATTERN_POINTING: 温和指出跨情境的重复模式
   - HISTORICAL_LINKING: 将当下感受与历史经历联结
   - BODY_AWARENESS_INVITATION: 邀请来访者关注身体感受
   - METAPHOR_AMPLIFICATION: 扩展来访者自己使用的隐喻
   - TENTATIVE_INTERPRETATION: 以试探性语言提出深层假说
2. depth_level={depth_level}：SURFACE复述/FEELING命名情绪/MEANING触及意义/PATTERN指向模式
3. certainty={certainty}：TENTATIVE用"我有一个感觉…""不知道是否…"/MODERATE较确定/CONFIDENT直接陈述

直接输出咨询师的回应文字，不要JSON格式，不要任何标签或说明。
"""


# ══════════════════════════════════════════════════════════════════════════
# 第五部分：案例概念化更新（对应设计文档第9章"来访者状态持续追踪"）
# ══════════════════════════════════════════════════════════════════════════
#
# 功能：在每轮对话后更新长程案例概念化文档，整合最新的图谱信息和本轮发现，
#       形成对来访者核心议题、防御模式、关系主题和治疗进展的持续追踪。
#       这不是每轮都触发的节点，而是在积累足够信息后周期性更新。

# CASE_FORMULATION_PROMPT: 案例概念化更新的提示词模板
# 占位符说明：
#   {existing_formulation} - 已有的案例概念化文本（首次为空字符串，后续为上一次更新的结果）
#   {graph_summary}        - 当前最新的 SEAO 图谱文字摘要（含所有累积的节点、边和模式）
#   {turn_summary}         - 本轮 SEAO 提取节点输出的 turn_summary（核心心理动力学摘要）
CASE_FORMULATION_PROMPT = """【现有案例概念化】
{existing_formulation}

【最新图谱状态】
{graph_summary}

【本轮新增内容】
{turn_summary}

【任务】
更新案例概念化文档，用150字以内的中文段落描述：
1. 来访者的核心情感议题
2. 主要的心理防御模式
3. 关键的人际/关系主题
4. 治疗进展方向

直接输出更新后的案例概念化文字。
"""
