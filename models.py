"""
SEAO 图数据模型 (SEAO Graph Data Models)

本模块定义了心理咨询AI系统的核心数据结构，基于 SEAO 框架（Stimulus-Emotion-Action-Outcome）。
SEAO 是心理动力学分析的最小可解释单元，描述了一条完整的心理过程链路：

    S(刺激) → E(情绪) → A(行为) → O(后果)

除基础的 SEAO 四节点外，模型还包含：
    - IONode (内部客体节点)：来访者对重要他人的内心表征
    - SchemaNode (图式节点)：跨情境重复激活的 SEAO 模板，反映深层认知结构
    - HistoricalChainNode (历史链条节点)：用于强迫重复检测和移情识别的历史锚点

边(Edge)分为四大类，约30种：
    - 基础 SEAO 流边：描述 S→E→A→O 的因果流转
    - 防御机制变换边：描述各类心理防御机制（压抑、投射、否认等）
    - 关系/跨人模式边：描述投射性认同、内摄、移情等关系动力
    - 结构性关系边：描述冲突、压制、维持等结构关系

高层模型包括：
    - DetectedPattern：检测到的心理动力学模式（如强迫重复、防御模式等）
    - NarrativeGap：叙述空白，来访者叙述中被省略/回避的部分
    - InterventionGoal：干预目标，咨询师当前的工作方向
    - WorkingMemory：工作记忆，维护当前会话的动态状态
    - DebugEntry：调试条目，记录 LLM 调用的输入输出用于追溯
"""

from pydantic import BaseModel, Field  # Pydantic 数据验证与序列化框架
from typing import Optional, List, Literal, Dict, Any  # 类型注解工具
from enum import Enum  # 枚举类型基类
import uuid  # 用于生成唯一标识符


def _id() -> str:
    """生成8位短UUID作为节点/边的唯一标识符。截取前8位以保持可读性，同时在单次会话范围内碰撞概率极低。"""
    return str(uuid.uuid4())[:8]


# ── Enums ──────────────────────────────────────────────────────────────────
# 以下枚举定义了 SEAO 图中所有节点类型、边类型及各类属性的合法取值


class NodeType(str, Enum):
    """
    节点类型枚举。定义图中所有可能的节点种类。
    继承 str 使枚举值可直接用于 JSON 序列化。
    """
    S = "S"       # 刺激节点(Stimulus)：触发情绪反应的事件、人物或内在记忆
    E = "E"       # 情绪节点(Emotion)：由刺激引发的情感体验
    A = "A"       # 行为节点(Action)：情绪驱动下的行为、认知或躯体反应
    O = "O"       # 后果节点(Outcome)：行为产生的结果，可能反馈为新的刺激
    IO = "IO"     # 内部客体节点(Internal Object)：来访者对重要他人的内心表征/心理意象
    SCH = "SCH"   # 图式节点(Schema)：跨情境反复激活的 SEAO 模板，代表深层认知-情感模式
    HIS = "HIS"   # 历史链条节点(Historical Chain)：历史锚点，用于追踪强迫重复和移情关系


class EdgeType(str, Enum):
    """
    边类型枚举。定义图中所有可能的连接关系，共约30种。
    边不仅描述因果关系，更承载了心理动力学的核心概念（防御机制、移情、投射等）。
    """

    # ---- 基础 SEAO 流边：描述 S→E→A→O 的标准因果链路 ----
    TRIGGERS = "TRIGGERS"            # 触发：S→E，刺激触发情绪
    LEADS_TO = "LEADS_TO"            # 导致：E→A，情绪导致行为
    PRODUCES = "PRODUCES"            # 产生：A→O，行为产生后果
    LOOPS_BACK = "LOOPS_BACK"        # 回环：O→S，后果作为新刺激重新触发循环（恶性循环的关键边）
    REFLECTS_AS = "REFLECTS_AS"      # 反映为：用于情绪在不同层面的映射（如躯体化表现）

    # ---- 防御机制变换边：描述精神分析理论中的心理防御机制 ----
    # 防御机制是自我(ego)为应对焦虑而无意识采用的心理策略
    DEFENSE_REPRESSION = "DEFENSE_REPRESSION"                      # 压抑：将痛苦的想法/记忆推入无意识
    DEFENSE_PROJECTION = "DEFENSE_PROJECTION"                      # 投射：将自己不可接受的想法/情感归于他人
    DEFENSE_DISPLACEMENT = "DEFENSE_DISPLACEMENT"                  # 置换：将情绪从原始对象转移到替代对象
    DEFENSE_REACTION_FORMATION = "DEFENSE_REACTION_FORMATION"      # 反向形成：表现出与内心真实感受相反的态度
    DEFENSE_INTELLECTUALIZATION = "DEFENSE_INTELLECTUALIZATION"    # 理智化：用抽象思考代替情感体验，回避情感接触
    DEFENSE_RATIONALIZATION = "DEFENSE_RATIONALIZATION"            # 合理化：为不可接受的行为/情感编造合理解释
    DEFENSE_SUBLIMATION = "DEFENSE_SUBLIMATION"                    # 升华：将不可接受的冲动转化为社会可接受的活动（成熟防御）
    DEFENSE_DENIAL = "DEFENSE_DENIAL"                              # 否认：拒绝承认现实中令人痛苦的事实
    DEFENSE_SPLITTING = "DEFENSE_SPLITTING"                        # 分裂：将自己或他人视为全好或全坏，无法整合（边缘性防御）
    DEFENSE_UNDOING = "DEFENSE_UNDOING"                            # 抵消：通过象征性行为"抵消"不可接受的想法或行为

    # ---- 关系/跨人模式边：描述人际关系动力学和移情模式 ----
    PROJECTS_ONTO = "PROJECTS_ONTO"          # 投射到：将内部情感/特质投射到他人身上（投射性认同的一部分）
    INTROJECTS_FROM = "INTROJECTS_FROM"      # 内摄自：将他人的特质/态度内化为自身的一部分
    RE_INDUCES = "RE_INDUCES"                # 再诱发：在关系中诱发对方产生与过去关系相似的反应（投射性认同的人际效应）
    TRANSFERRED_FROM = "TRANSFERRED_FROM"    # 移情自：当前关系模式源自过去的重要关系（移情的核心边）
    RE_ENACTS = "RE_ENACTS"                  # 再扮演：在当前关系中重演过去的关系模式（强迫重复）
    SCHEMA_ACTIVATES = "SCHEMA_ACTIVATES"    # 图式激活：某个刺激/情境激活了潜在的认知图式
    SCHEMA_INSTANCE_OF = "SCHEMA_INSTANCE_OF"  # 图式实例：当前 SEAO 链路是某个图式的具体实例化

    # ---- 结构性关系边：描述心理结构之间的静态/动态关系 ----
    CONFLICTS_WITH = "CONFLICTS_WITH"        # 冲突：两个节点之间存在心理冲突（如愿望与禁忌的冲突）
    SUPPRESSES = "SUPPRESSES"                # 压制：一个心理内容主动压制另一个
    MODULATES = "MODULATES"                  # 调节：一个节点调节/影响另一个节点的强度或表达
    SECONDARY_GAIN = "SECONDARY_GAIN"        # 继发性获益：症状为来访者带来的间接好处（如获得关注、回避责任）
    MAINTAINS = "MAINTAINS"                  # 维持：某个因素维持/固化了某种病理模式
    DISSOCIATED_FROM = "DISSOCIATED_FROM"    # 解离自：两个心理内容之间存在解离关系（意识与体验的断裂）
    TRIANGLE_VIA = "TRIANGLE_VIA"            # 三角化经由：通过引入第三方来分散二元关系中的张力
    COREGULATES = "COREGULATES"              # 共调节：两个节点相互调节（如依恋关系中的情感共调节）


class ConsciousnessLevel(str, Enum):
    """
    意识层次枚举。这是 ENode 最核心的属性，直接决定咨询师的干预策略。
    不同意识层次需要截然不同的工作方式：
    - 显意识内容可直接讨论
    - 前意识内容可通过提问引入觉察
    - 无意识内容需要通过解释性干预逐步触达
    """
    EXPLICIT = "explicit"            # 显意识：来访者明确表达、清楚觉察到的情绪
    PRECONSCIOUS = "preconscious"    # 前意识：来访者尚未主动觉察但经提示可以意识到的情绪
    IMPLICIT = "implicit"            # 隐含：从言语/行为中推断出但来访者未直接表达的情绪
    UNCONSCIOUS = "unconscious"      # 无意识：来访者完全未觉察的深层情感，通常需要较长时间的治疗才能触达
    SOMATIC = "somatic"              # 躯体化：以身体症状形式表达的情绪（如焦虑表现为胃痛、心悸等）


class Authenticity(str, Enum):
    """
    情绪真实性枚举。评估来访者表达的情绪是否真实反映其内在体验。
    在临床中，识别情绪的真实性是理解防御机制的重要线索。
    """
    GENUINE = "genuine"      # 真实：情绪表达与内在体验一致
    DEFENDED = "defended"    # 防御性：情绪经过防御机制加工/削弱后的表达
    PERFORMED = "performed"  # 表演性：为满足社会期待或人际目的而展示的情绪
    MASKED = "masked"        # 掩饰性：用一种情绪掩盖另一种真实情绪（如用愤怒掩盖脆弱）


class SourceType(str, Enum):
    """
    刺激来源类型枚举。标识 SNode 中刺激的来源渠道。
    不同来源的刺激在临床上有不同的意义和处理方式。
    """
    EXTERNAL_PERSON = "external_person"    # 外部人物：来自具体他人的刺激（如伴侣的一句话）
    EXTERNAL_EVENT = "external_event"      # 外部事件：来自外界事件的刺激（如工作变动、丧失）
    INTERNAL_MEMORY = "internal_memory"    # 内部记忆：由记忆引发的刺激（如突然想起过去的创伤）
    INTERNAL_OBJECT = "internal_object"    # 内部客体：来自内化的他人表征的刺激（如"脑海中母亲的声音"）
    SELF = "self"                          # 自体：来自自我评价/自我观察的刺激（如自我批评）
    ABSTRACT = "abstract"                  # 抽象：来自抽象概念的刺激（如对死亡的恐惧、存在焦虑）
    SOMATIC = "somatic"                    # 躯体：来自身体感觉的刺激（如疼痛、不适触发情绪反应）


class ActionLevel(str, Enum):
    """
    行为层次枚举。标识 ANode 中行为发生的层面。
    行为不仅是外显动作，也包括认知活动、躯体反应和关系模式。
    """
    BEHAVIORAL = "behavioral"    # 外显行为：可观察的具体行动（如摔门、哭泣、回避）
    COGNITIVE = "cognitive"      # 认知行为：内在的思维活动（如反刍、灾难化思维、自我对话）
    SOMATIC = "somatic"          # 躯体行为：身体层面的反应（如肌肉紧张、心跳加速、过度换气）
    RELATIONAL = "relational"    # 关系行为：人际互动中的行为模式（如讨好、退缩、攻击）
    DEFENSIVE = "defensive"      # 防御行为：心理防御机制层面的应对（如理智化、否认、投射）


class Intentionality(str, Enum):
    """
    意向性枚举。描述行为的主观意愿程度。
    意向性越低（automatic → compelled），行为越可能与无意识动力有关。
    """
    DELIBERATE = "deliberate"    # 主动有意：来访者有意识地选择和执行的行为
    AUTOMATIC = "automatic"      # 自动化：习惯性、不假思索的行为反应
    COMPELLED = "compelled"      # 强迫性：来访者感到被迫做出、无法控制的行为


class HistoricalFrequency(str, Enum):
    """
    历史频率枚举。描述某种行为在来访者历史中出现的频率。
    频率越高越提示深层模式，compulsive 是强迫重复的最强指标。
    """
    FIRST_TIME = "first_time"    # 首次出现：该行为是来访者第一次做出
    OCCASIONAL = "occasional"    # 偶尔出现：该行为偶尔发生，不构成固定模式
    HABITUAL = "habitual"        # 习惯性：该行为已成为习惯，有一定的模式化倾向
    COMPULSIVE = "compulsive"    # 强迫性：该行为反复不可控地出现，是强迫重复(repetition compulsion)的最强指标


# ── Node Models ────────────────────────────────────────────────────────────
# 以下定义 SEAO 图中各类节点的数据模型


class BaseNode(BaseModel):
    """
    所有节点的基类。定义所有节点共有的通用属性。
    所有具体节点类型（SNode, ENode, ANode, ONode 等）均继承此类。
    """
    id: str = Field(default_factory=_id)        # 节点唯一标识符，自动生成8位短UUID
    node_type: NodeType                          # 节点类型，由子类指定具体值
    description: str                             # 节点的自然语言描述，记录该节点代表的具体内容
    confidence: float = 0.7                      # 置信度(0~1)，表示系统对该节点识别准确性的信心程度
    first_appeared_turn: int = 0                 # 该节点首次出现的对话轮次编号
    last_mentioned_turn: int = 0                 # 该节点最近一次被提及的对话轮次编号

    def to_vis(self) -> dict:
        """
        将节点转换为 vis-network 前端可视化库所需的格式。
        用于在前端实时渲染 SEAO 图的交互式可视化。
        不同节点类型使用不同颜色和形状以便于视觉区分。
        """
        # 节点颜色映射：每种节点类型对应一个直观的颜色
        colors = {
            NodeType.S: "#4A90E2",   # 刺激节点：蓝色（中性，代表输入）
            NodeType.E: "#E74C3C",   # 情绪节点：红色（代表情感的热度）
            NodeType.A: "#27AE60",   # 行为节点：绿色（代表行动/输出）
            NodeType.O: "#F39C12",   # 后果节点：橙色（代表结果/反馈）
            NodeType.IO: "#9B59B6",  # 内部客体节点：紫色（代表内在心理世界）
            NodeType.SCH: "#F1C40F", # 图式节点：黄色/金色（代表深层模式的重要性）
            NodeType.HIS: "#95A5A6", # 历史链条节点：灰色（代表过去/历史）
        }
        # 节点形状映射：不同形状进一步增强节点类型的视觉辨识度
        shapes = {
            NodeType.S: "box",            # 刺激：方形（事件/事实的方正感）
            NodeType.E: "ellipse",        # 情绪：椭圆（流动、柔和的情感）
            NodeType.A: "diamond",        # 行为：菱形（决策/行动的尖锐感）
            NodeType.O: "hexagon",        # 后果：六边形（结果的多面性）
            NodeType.IO: "circle",        # 内部客体：圆形（完整的人物意象）
            NodeType.SCH: "star",         # 图式：星形（核心模式的突出性）
            NodeType.HIS: "triangleDown", # 历史链条：倒三角（指向过去/根源）
        }
        # 标签截断：超过20字符时截断并加省略号，保持图面整洁
        label = self.description[:20] + ("…" if len(self.description) > 20 else "")
        return {
            "id": self.id,                                          # 节点ID，前端用于定位和交互
            "label": f"[{self.node_type.value}] {label}",          # 显示标签：[类型] 描述摘要
            "title": self.description,                              # 鼠标悬停时显示的完整描述
            "color": colors.get(self.node_type, "#ccc"),           # 节点颜色，未知类型使用灰色
            "shape": shapes.get(self.node_type, "box"),            # 节点形状，未知类型使用方形
            "opacity": max(0.3, self.confidence),                  # 透明度：置信度越低越透明，最低0.3保证可见
            "node_type": self.node_type.value,                     # 节点类型值，供前端过滤/分组使用
        }


class SNode(BaseNode):
    """
    刺激节点 (Stimulus Node)。
    SEAO 链路的起点，表示触发来访者情绪反应的刺激源。
    刺激可以是外部事件/人物，也可以是内在的记忆、自我评价或躯体感受。
    """
    node_type: NodeType = NodeType.S                                          # 固定为刺激类型
    entity: str = ""                                                          # 刺激涉及的实体名称（如人名、事件名）
    aspect: Optional[str] = None                                              # 实体的具体方面（如"妈妈的批评"中的"批评"）
    source_type: SourceType = SourceType.EXTERNAL_PERSON                      # 刺激来源类型，标识刺激从何处产生
    temporal_context: Literal["current", "historical", "anticipated"] = "current"  # 时间语境：current=当下发生/historical=过去记忆/anticipated=对未来的预期
    needs_clarification: bool = False                                         # 是否需要进一步澄清，True 时提示咨询师追问细节
    cultural_weight: List[str] = []                                           # 文化权重标签列表，标记该刺激涉及的文化因素（如"孝道"、"面子"等）


class ENode(BaseNode):
    """
    情绪节点 (Emotion Node)。
    SEAO 链路的核心，表示来访者体验到的情感状态。
    包含多维度的情绪描述，基于 Russell 情感环形模型 (Circumplex Model) 的维度，
    以及意识层次、真实性等临床关键属性。
    """
    node_type: NodeType = NodeType.E                                                    # 固定为情绪类型
    primary_label: str = ""                                                             # 主要情绪标签（如"愤怒"、"悲伤"、"焦虑"）
    secondary_labels: List[str] = []                                                    # 次要/伴随情绪标签列表（如愤怒背后的"受伤"和"恐惧"）
    valence: float = 0.0                                                                # 效价(-1~1)：Russell模型维度，负值=不愉快，正值=愉快
    arousal: float = 0.5                                                                # 唤醒度(0~1)：Russell模型维度，低=平静/麻木，高=激动/亢奋
    dominance: float = 0.0                                                              # 控制感(-1~1)：Russell模型扩展维度，负值=无力/被支配，正值=掌控/主导
    consciousness_level: ConsciousnessLevel = ConsciousnessLevel.EXPLICIT               # 意识层次：最核心属性，直接决定干预策略的选择
    authenticity: Authenticity = Authenticity.GENUINE                                    # 真实性：评估情绪表达是否反映真实内在体验
    intensity: float = 0.5                                                              # 强度(0~1)：情绪体验的强烈程度
    explicitness: float = 0.7                                                           # 外显度(0~1)：情绪在来访者表达中的明确程度，低值提示需要咨询师主动探索
    ambivalence_partners: List[str] = []                                                # 矛盾情感伙伴：与该情绪构成矛盾体的其他 ENode ID列表（如爱与恨的并存）


class ANode(BaseNode):
    """
    行为节点 (Action Node)。
    表示来访者在情绪驱动下做出的行为反应。
    行为不仅包括外显动作，也包括认知活动、躯体反应、关系模式和防御行为。
    """
    node_type: NodeType = NodeType.A                                                            # 固定为行为类型
    action_level: ActionLevel = ActionLevel.BEHAVIORAL                                          # 行为层次：标识行为发生在哪个层面
    intentionality: Intentionality = Intentionality.DELIBERATE                                  # 意向性：行为的主观意愿程度，越低越提示无意识动力
    historical_frequency: HistoricalFrequency = HistoricalFrequency.OCCASIONAL                  # 历史频率：行为在来访者生活中出现的频率，compulsive为强迫重复最强指标
    defense_type: Optional[str] = None                                                          # 防御类型：若该行为实质上是一种防御机制，记录其类型名称
    status: Literal["past", "current", "anticipated", "hypothetical"] = "past"                  # 行为状态：past=已发生/current=正在发生/anticipated=预期将发生/hypothetical=假设性的


class ONode(BaseNode):
    """
    后果节点 (Outcome Node)。
    SEAO 链路的终点，表示行为产生的结果。
    后果可能回环为新的刺激，形成自我维持的心理循环。
    """
    node_type: NodeType = NodeType.O                                                                          # 固定为后果类型
    valence: float = 0.0                                                                                      # 效价(-1~1)：后果的正面/负面程度
    reality_status: Literal["objective", "perceived", "anticipated", "fantasized"] = "perceived"              # 现实状态：objective=客观事实/perceived=来访者主观感知/anticipated=预期中的/fantasized=幻想中的
    client_acknowledged: bool = True                                                                          # 来访者是否已承认/认知到该后果
    is_secondary_gain: bool = False                                                                           # 是否构成继发性获益：症状为来访者带来的间接好处（如生病获得照顾、回避令人焦虑的场景）
    loops_back_to: Optional[str] = None                                                                       # 回环指向的 SNode ID：若不为 None，表示该后果会作为新刺激重新触发循环


class IONode(BaseNode):
    """
    内部客体节点 (Internal Object Node)。
    表示来访者对重要他人的内心表征/心理意象。
    在客体关系理论中，内部客体是早期关系经验内化后形成的心理结构，
    深刻影响来访者的自我体验和人际关系模式。
    """
    node_type: NodeType = NodeType.IO                                                                          # 固定为内部客体类型
    represents_person: str = ""                                                                                # 所代表的人物（如"母亲"、"前任"、"理想化的父亲"）
    formation_period: str = ""                                                                                 # 形成时期（如"幼年"、"青春期"、"第一段恋爱"）
    primary_valence: Literal["idealized", "devalued", "ambivalent", "realistic"] = "ambivalent"                # 主要情感色调：idealized=理想化/devalued=贬低/ambivalent=矛盾/realistic=现实
    functional_role: str = ""                                                                                  # 功能角色：该内部客体在来访者心理中扮演的角色（如"内在批评者"、"缺席的保护者"）


class SchemaNode(BaseNode):
    """
    图式节点 (Schema Node)。
    表示跨情境重复激活的 SEAO 模板。
    图式是 Jeffrey Young 图式治疗理论中的核心概念，代表早期形成的、
    自我维持的深层认知-情感模式（如"被抛弃图式"、"缺陷/羞耻图式"）。
    """
    node_type: NodeType = NodeType.SCH                                                                       # 固定为图式类型
    name: str = ""                                                                                            # 图式名称（如"emotional_deprivation"、"abandonment"）
    activation_threshold: float = 0.5                                                                         # 激活阈值(0~1)：低阈值意味着该图式容易被触发，提示更深的核心问题
    activation_count: int = 0                                                                                 # 激活次数：在本次会话中该图式被触发的累计次数，次数越高越说明其核心地位
    maintenance_type: Literal["avoidance", "overcompensation", "surrender"] = "surrender"                     # 维持方式：avoidance=回避(逃避触发情境)/overcompensation=过度补偿(反向行为)/surrender=屈服(被动接受图式)
    template_nodes: List[str] = []                                                                            # 模板节点ID列表：该图式包含的典型 SEAO 节点集合


class HistoricalChainNode(BaseNode):
    """
    历史链条节点 (Historical Chain Node)。
    作为历史事件/关系的锚点，用于追踪强迫重复和识别移情关系。
    通过将当前的 SEAO 链路与历史锚点关联，系统可以检测来访者
    是否在不同关系/情境中重复着相同的动力学模式。
    """
    node_type: NodeType = NodeType.HIS                                          # 固定为历史链条类型
    period: str = ""                                                             # 历史时期描述（如"童年5-8岁"、"高中阶段"、"第一段婚姻"）
    relationship_context: str = ""                                               # 关系背景：该历史时期的核心关系情境（如"与酗酒父亲的关系"）
    core_pattern_summary: str = ""                                               # 核心模式摘要：该历史阶段反复出现的 SEAO 模式的简要描述
    reenactment_count: int = 0                                                   # 再现次数：该历史模式在当前会话/关系中被重演的次数，用于量化强迫重复的程度


# ── Edge Model ─────────────────────────────────────────────────────────────
# 边模型定义了图中节点之间的连接关系


class GraphEdge(BaseModel):
    """
    图边模型 (Graph Edge)。
    描述两个节点之间的有向关系，是 SEAO 图的核心连接结构。
    边不仅承载因果关系，更编码了防御机制、移情、投射等心理动力学核心概念。
    """
    id: str = Field(default_factory=_id)          # 边的唯一标识符，自动生成8位短UUID
    source_id: str                                 # 源节点ID：边的起始节点
    target_id: str                                 # 目标节点ID：边的终止节点
    edge_type: EdgeType                            # 边类型：指定该边代表的具体关系种类
    confidence: float = 0.7                        # 置信度(0~1)：系统对该边存在性判断的信心程度
    strength: float = 0.7                          # 强度(0~1)：该关系连接的强弱程度，影响可视化中的线宽
    valence_inverted: bool = False                 # 效价是否反转：True 表示经过防御机制处理后情感极性被翻转（如反向形成中爱→恨）
    target_substituted: bool = False               # 目标是否被替换：True 表示经过置换等防御后，行为/情绪的对象发生了转移
    original_target: Optional[str] = None          # 原始目标节点ID：当 target_substituted=True 时，记录防御机制置换前的真实目标
    first_established_turn: int = 0                # 该边首次建立的对话轮次编号
    last_confirmed_turn: int = 0                   # 该边最近一次被证据支持的对话轮次编号
    evidence: List[str] = []                       # 证据列表：支持该边存在的具体来访者语句或观察记录

    def to_vis(self) -> dict:
        """
        将边转换为 vis-network 前端可视化库所需的格式。
        不同类型的边使用不同颜色渲染，便于在图中识别不同的心理动力学关系。
        """
        # 收集所有包含 "DEFENSE" 的边类型，归为防御机制类
        defense_types = {e for e in EdgeType if "DEFENSE" in e.value}
        # 关系/跨人模式边集合
        relational_types = {
            EdgeType.PROJECTS_ONTO, EdgeType.INTROJECTS_FROM, EdgeType.RE_INDUCES,
            EdgeType.TRANSFERRED_FROM, EdgeType.RE_ENACTS, EdgeType.SCHEMA_ACTIVATES,
        }
        # 结构性关系边集合
        structural_types = {
            EdgeType.CONFLICTS_WITH, EdgeType.SUPPRESSES, EdgeType.SECONDARY_GAIN,
            EdgeType.MAINTAINS, EdgeType.DISSOCIATED_FROM, EdgeType.TRIANGLE_VIA,
        }
        # 根据边类型分配颜色
        if self.edge_type in defense_types:
            color = "#E67E22"      # 橙色：防御机制边，提示无意识防御过程
        elif self.edge_type in relational_types:
            color = "#3498DB"      # 蓝色：关系模式边，提示人际动力学
        elif self.edge_type in structural_types:
            color = "#E91E63"      # 粉红色：结构性关系边，提示心理结构间的张力
        else:
            color = "#7F8C8D"      # 灰色：基础 SEAO 流边，标准因果链路

        # 双向边判定：冲突和解离关系本质上是双向的
        is_bidirectional = self.edge_type in {EdgeType.CONFLICTS_WITH, EdgeType.DISSOCIATED_FROM}
        return {
            "id": self.id,                                                                        # 边ID，前端用于定位和交互
            "from": self.source_id,                                                               # vis-network 要求的源节点字段名
            "to": self.target_id,                                                                 # vis-network 要求的目标节点字段名
            "label": self.edge_type.value,                                                        # 边标签：显示边类型名称
            "color": {"color": color, "opacity": max(0.3, self.confidence)},                      # 颜色和透明度：置信度低则更透明
            "arrows": {"to": {"enabled": True}, "from": {"enabled": is_bidirectional}},           # 箭头方向：双向边两端都有箭头
            "dashes": self.confidence < 0.5,                                                      # 虚线样式：置信度低于0.5时使用虚线，提示该关系尚不确定
            "title": f"{self.edge_type.value} (conf={self.confidence:.2f})\n{'; '.join(self.evidence[:2])}",  # 悬停提示：显示边类型、置信度和前两条证据
            "width": 1 + self.strength * 2,                                                       # 线宽：基础宽度1 + 强度*2，强关系显示为粗线
        }


# ── Higher-level models ────────────────────────────────────────────────────
# 以下为更高层次的分析模型，基于 SEAO 图进行模式识别和干预规划


class DetectedPattern(BaseModel):
    """
    检测到的心理动力学模式 (Detected Pattern)。
    系统通过分析 SEAO 图的拓扑结构，自动识别出的临床显著模式。
    包括但不限于：强迫重复、防御模式聚集、移情再现、恶性循环等。
    """
    pattern_type: str                          # 模式类型名称（如"repetition_compulsion"、"defense_cluster"、"transference"）
    involved_nodes: List[str] = []             # 涉及的节点ID列表：构成该模式的所有节点
    involved_edges: List[str] = []             # 涉及的边ID列表：构成该模式的所有边
    confidence: float = 0.7                    # 置信度(0~1)：系统对该模式识别的信心程度
    first_detected_turn: int = 0               # 首次检测到该模式的对话轮次编号
    description: str = ""                      # 模式描述：对该模式的自然语言解释
    clinical_note: str = ""                    # 临床备注：给咨询师的临床意义说明和可能的干预建议


class NarrativeGap(BaseModel):
    """
    叙述空白 (Narrative Gap)。
    标记来访者叙述中被省略、回避或含糊处理的部分。
    叙述空白往往是临床上最有价值的线索——来访者不说什么，
    有时比说什么更重要（可能指向压抑、否认或创伤区域）。
    """
    gap_type: str                              # 空白类型（如"emotional_absence"情感缺失、"temporal_jump"时间跳跃、"person_omission"人物省略）
    related_nodes: List[str] = []              # 相关节点ID列表：与该空白邻近的已有节点
    potential_content: str = ""                 # 潜在内容：系统推测该空白可能涉及的心理内容
    clinical_significance: Literal["low", "medium", "high"] = "medium"    # 临床重要性：low=可忽略/medium=值得探索/high=很可能涉及核心问题
    suggested_clarification: str = ""          # 建议澄清话语：推荐咨询师用于探索该空白的具体提问或回应方式


class InterventionGoal(BaseModel):
    """
    干预目标 (Intervention Goal)。
    描述咨询师当前或计划中的工作方向和具体技术选择。
    系统根据 SEAO 图的分析结果，动态生成和调整干预目标。
    """
    id: str = Field(default_factory=_id)       # 目标唯一标识符
    goal_type: str                             # 目标类型（如"awareness"提升觉察、"affect_deepening"情感深化、"pattern_interruption"模式打断）
    target_nodes: List[str] = []               # 目标节点ID列表：该干预计划针对的具体节点
    description: str = ""                      # 目标描述：对干预方向的自然语言说明
    priority: float = 0.5                      # 优先级(0~1)：越高表示越需要优先处理
    status: Literal["planned", "active", "paused", "achieved", "abandoned"] = "planned"  # 目标状态：planned=计划中/active=进行中/paused=暂停/achieved=已达成/abandoned=已放弃
    progress: float = 0.0                      # 进度(0~1)：当前完成程度
    technique: str = "FEELING_REFLECTION"      # 使用的咨询技术（如"FEELING_REFLECTION"情感反映、"INTERPRETATION"解释、"CONFRONTATION"面质等）
    created_turn: int = 0                      # 创建该目标的对话轮次编号
    estimated_turns: int = 3                   # 预估完成所需的对话轮次数


class WorkingMemory(BaseModel):
    """
    工作记忆 (Working Memory)。
    维护当前会话的动态状态信息，是系统实时决策的核心依据。
    工作记忆在每轮对话中更新，帮助系统追踪来访者的即时状态、
    治疗进展和关系动力，从而做出当下最合适的回应。
    """
    active_node_ids: List[str] = []                                                    # 当前活跃节点ID列表：本轮对话中正在讨论/涉及的节点
    current_goal: Optional[InterventionGoal] = None                                    # 当前干预目标：系统正在执行的干预计划
    last_technique: Optional[str] = None                                               # 上一轮使用的咨询技术：用于避免重复和调整节奏
    last_response_type: Optional[str] = None                                           # 上一轮回应类型：用于保持对话的多样性和自然流动
    client_receptivity: float = 0.5                                                    # 来访者接受度(0~1)：来访者对当前干预方向的开放/接受程度
    defensive_level: float = 0.3                                                       # 防御水平(0~1)：来访者当前的防御强度，高防御时需要更温和的干预
    window_of_tolerance: Literal["within", "hyper", "hypo"] = "within"                 # 耐受窗口状态：within=在耐受窗口内(最佳工作状态)/hyper=过度激活(焦虑、激动)/hypo=低激活(麻木、解离)
    turn_count: int = 0                                                                # 当前对话轮次计数


class DebugEntry(BaseModel):
    """
    调试条目 (Debug Entry)。
    记录每次 LLM 调用的完整输入输出，用于系统调试、质量监控和临床督导回顾。
    在出现异常回应或需要复盘时，可通过调试条目追溯系统的决策过程。
    """
    node_name: str                             # 节点/模块名称：标识是哪个处理步骤产生的调用（如"emotion_extractor"、"response_generator"）
    summary: str                               # 摘要：该步骤结果的简要描述
    llm_system: str = ""                       # 完整的系统提示词(system prompt)：发送给 LLM 的系统指令
    llm_user: str = ""                         # 完整的用户提示词(user prompt)：发送给 LLM 的用户输入
    llm_output: str = ""                       # 完整的 LLM 原始输出：LLM 返回的原始文本
    extra: Dict[str, Any] = {}                 # 额外信息字典：存储任何附加的调试数据（如耗时、token数、中间变量等）
