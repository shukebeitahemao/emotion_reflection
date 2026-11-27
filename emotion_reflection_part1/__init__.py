"""emotion_reflection_part1 —— v2 架构的信息提取子系统。

按照 design/emotion_refelection_claude_v2.md 实现：
- 实体层（Self / Person / IO / Thing）
- SEAO 事件层（S / E / A / O 节点 + 抽象层级）
- 边类型系统（基础 / 抽象 / 防御 / 关系 / 结构）
- Append-only mentions / assertions + 缓存派生属性
- 四阶段提取流水线（LLM 提取 → Resolution → 抽象识别 → 图更新）
"""
