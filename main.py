"""
FastAPI 后端服务器 —— 情感反映咨询系统的核心入口。

整体架构说明：
    本模块是基于 FastAPI 框架构建的 Web 服务器，承担以下职责：
    1. WebSocket 实时通信：通过 /ws/{session_id} 端点与前端建立长连接，
       支持 chat（对话）、reset（重置会话）、get_graph（获取图谱）三种消息类型。
    2. 流式进度推送：利用 threading.Thread 在后台线程中运行 LangGraph 流水线，
       通过 queue.Queue 将每个节点的完成进度（node_progress）异步推送给前端，
       最终推送 turn_complete 事件携带完整的咨询师回应和图谱数据。
    3. 会话状态管理：使用内存字典 _sessions 存储每个会话的对话历史、SEAO图谱、
       工作记忆、案例概念化等状态（仅适用于单机演示场景）。
    4. REST API：提供图谱数据和案例概念化的 HTTP GET 接口。
    5. 静态文件服务：托管前端 HTML/JS/CSS 文件。

依赖关系：
    - langgraph_flow 模块：提供 emotion_graph（LangGraph 编译后的流水线）和 ConversationState（状态模型）
    - seao_graph 模块：提供 SEAOGraph 类，用于将图谱字典转换为可视化数据
    - prompts 模块：所有 LLM 提示词模板（本模块不直接使用，由 langgraph_flow 内部调用）
"""

# 启用 annotations 特性，允许使用 Python 3.10+ 的类型注解语法（如 X | None）
from __future__ import annotations

# ── 标准库导入 ──────────────────────────────────────────────────────────────
import json          # JSON 序列化/反序列化，用于 WebSocket 消息的解析与构建
import os            # 操作系统相关（虽然本文件未直接使用，但保留供扩展）
import asyncio       # 异步 I/O 框架，用于在主事件循环中以非阻塞方式轮询队列
import threading     # 多线程支持，用于在后台线程中运行 LangGraph 流水线（避免阻塞事件循环）
import queue as queue_module  # 线程安全队列，别名为 queue_module 以避免与变量名冲突
from pathlib import Path      # 路径操作工具，用于定位静态文件目录
from typing import Dict, Any, List  # 类型注解辅助

# ── 第三方库导入 ────────────────────────────────────────────────────────────
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # FastAPI 框架核心组件
from fastapi.staticfiles import StaticFiles    # 静态文件挂载中间件
from fastapi.responses import FileResponse     # 直接返回文件内容的响应类
from fastapi.middleware.cors import CORSMiddleware  # 跨域资源共享中间件
from dotenv import load_dotenv  # 从 .env 文件加载环境变量（如 API 密钥等）

# 加载项目根目录下的 .env 文件中的环境变量（例如 OPENAI_API_KEY 等）
load_dotenv()

# ── 创建 FastAPI 应用实例 ──────────────────────────────────────────────────
# title 参数会显示在自动生成的 API 文档（/docs）页面标题中
app = FastAPI(title="情感反映系统")

# ── 配置 CORS 中间件 ──────────────────────────────────────────────────────
# 允许所有来源、所有方法、所有请求头的跨域访问
# 这是开发/演示用的宽松配置，生产环境应限制 allow_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # 允许任意前端域名访问
    allow_methods=["*"],     # 允许所有 HTTP 方法（GET, POST, PUT, DELETE 等）
    allow_headers=["*"],     # 允许所有请求头
)

# ── 静态文件配置 ──────────────────────────────────────────────────────────
# STATIC_DIR 指向与本文件同级的 static/ 目录，存放前端 HTML/JS/CSS 等资源
STATIC_DIR = Path(__file__).parent / "static"
# 如果 static 目录不存在则自动创建，避免挂载失败
STATIC_DIR.mkdir(exist_ok=True)

# 将 /static 路径映射到 STATIC_DIR 目录，使前端可以通过 /static/xxx 访问静态资源
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """根路径处理器：返回前端主页面 index.html。"""
    return FileResponse(str(STATIC_DIR / "index.html"))


# ── 会话状态存储（内存字典，仅适用于单机演示） ─────────────────────────────

# _sessions: 以 session_id 为键的字典，存储每个会话的完整状态
# 注意：这是内存存储，服务器重启后数据丢失；生产环境应替换为 Redis/数据库
_sessions: Dict[str, Dict[str, Any]] = {}

def _get_session(sid: str) -> Dict[str, Any]:
    """
    获取指定会话的状态字典。若会话不存在则创建并初始化。

    参数:
        sid: 会话唯一标识符（由前端生成并传入）

    返回:
        会话状态字典，包含以下字段：
        - messages: 对话历史列表，每条消息格式为 {"role": "user"/"assistant", "content": "..."}
        - graph_dict: SEAO图谱的字典表示，累积存储所有提取到的 S/E/A/O 节点和边
        - working_memory: 工作记忆字典，存储防御水平、来访者开放度、情绪容纳窗口等动态指标
        - case_formulation: 案例概念化文本，随对话推进不断更新的长程分析摘要
        - turn_count: 对话轮次计数器，从 0 开始递增
    """
    if sid not in _sessions:
        _sessions[sid] = {
            "messages": [],           # 对话历史（user/assistant 交替）
            "graph_dict": {},         # SEAO 图谱的序列化字典（节点+边+模式）
            "working_memory": {},     # 工作记忆：防御水平、开放度、情绪窗口等动态指标
            "case_formulation": "",   # 案例概念化文本：核心议题、防御模式、关系主题、治疗方向
            "turn_count": 0,          # 当前对话轮次（每次用户发言+咨询师回应算一轮）
        }
    return _sessions[sid]


# ── WebSocket 端点 ────────────────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """
    WebSocket 主端点：处理前端与后端之间的实时双向通信。

    路径参数:
        session_id: 会话唯一标识符，用于隔离不同用户/会话的状态

    支持的消息类型（由前端发送的 JSON 消息中的 "type" 字段决定）：
        1. "chat"      - 用户发送对话消息，触发 LangGraph 流水线处理
        2. "reset"     - 重置当前会话的所有状态
        3. "get_graph" - 请求当前 SEAO 图谱的完整可视化数据

    流式处理机制：
        当收到 "chat" 消息时，会在后台线程中启动 LangGraph 流水线，
        流水线通过 stream_mode="updates" 逐节点执行。每个节点完成后，
        通过线程安全队列（queue.Queue）将进度事件传回主协程，
        主协程再通过 WebSocket 推送给前端，实现实时进度展示。
    """
    # 接受 WebSocket 连接（完成握手）
    await websocket.accept()
    # 获取或创建该会话的状态
    session = _get_session(session_id)

    try:
        # 主消息循环：持续接收前端发来的消息
        while True:
            # 等待接收前端发送的文本消息（JSON 字符串）
            data = await websocket.receive_text()
            # 将 JSON 字符串解析为 Python 字典
            msg = json.loads(data)

            # ── 消息类型 1：chat（用户对话） ──────────────────────────
            if msg.get("type") == "chat":
                # 提取用户输入的文本内容，去除首尾空白
                user_text = msg.get("content", "").strip()
                # 空消息则跳过，不做任何处理
                if not user_text:
                    continue

                # 通知前端"处理已开始"，前端可据此显示加载动画
                await websocket.send_json({
                    "type": "processing_start",      # 事件类型：处理开始
                    "turn": session["turn_count"] + 1,  # 当前轮次编号
                })

                # 构建 LangGraph 流水线的初始状态（ConversationState）
                # 将历史消息与当前用户消息合并，形成完整的对话上下文
                messages = session["messages"] + [{"role": "user", "content": user_text}]
                initial_state = {
                    "messages": messages,                          # 完整对话历史（含本轮用户消息）
                    "turn_count": session["turn_count"] + 1,       # 新的轮次编号
                    "graph_dict": session["graph_dict"],           # 已有的 SEAO 图谱（传入供增量更新）
                    "working_memory": session["working_memory"],   # 已有的工作记忆状态
                    "case_formulation": session["case_formulation"],# 已有的案例概念化文本
                    "extraction_result": {},   # 本轮 SEAO 提取结果（由提取节点填充）
                    "patterns_result": [],     # 本轮模式识别结果（由模式检测节点填充）
                    "intervention_plan": {},   # 本轮干预计划（由干预规划节点填充）
                    "final_response": "",      # 最终咨询师回应文本（由回应生成节点填充）
                    "debug_log": [],           # 调试日志列表，记录每个节点的处理摘要
                }

                # ── 流式执行机制 ─────────────────────────────────────
                # 创建线程安全队列，用于后台线程向主协程传递进度事件
                # 使用队列而非直接在线程中操作 WebSocket，是因为 WebSocket
                # 发送操作是协程方法，不能在普通线程中直接调用
                notify_q: queue_module.Queue = queue_module.Queue()

                def _stream_pipeline():
                    """
                    后台线程函数：执行 LangGraph 流水线并将进度事件放入队列。

                    流程：
                    1. 导入 emotion_graph（编译后的 LangGraph 状态图）和 ConversationState
                    2. 使用 stream_mode="updates" 逐节点流式执行
                    3. 每个节点完成时，将 node_progress 事件放入队列
                    4. 所有节点完成后，将 __done__ 事件（含最终状态）放入队列
                    5. 若发生异常，将 __error__ 事件放入队列
                    """
                    try:
                        # 延迟导入 langgraph_flow 模块（避免循环导入，且仅在需要时加载）
                        from langgraph_flow import emotion_graph, ConversationState
                        # accumulated: 累积状态字典，随每个节点的输出不断更新
                        accumulated: Dict[str, Any] = dict(initial_state)
                        # debug_log: 收集所有节点产生的调试日志条目
                        debug_log: List[Dict[str, Any]] = []

                        # emotion_graph.stream() 以 stream_mode="updates" 方式逐节点执行
                        # 每次 yield 一个 event 字典：{节点名: 该节点输出的状态更新}
                        for event in emotion_graph.stream(
                            ConversationState(**initial_state),  # 将初始状态字典转为 Pydantic 模型
                            stream_mode="updates",               # 更新模式：每个节点完成后 yield 其输出
                        ):
                            # 遍历事件中的每个节点及其输出
                            for node_name, updates in event.items():
                                # 跳过 LangGraph 内部节点（以 __ 开头的系统节点）
                                if node_name.startswith("__"):
                                    continue
                                # 将该节点的输出合并到累积状态中
                                for k, v in updates.items():
                                    if k == "debug_log":
                                        # debug_log 是列表，用 extend 追加而非覆盖
                                        debug_log.extend(v)
                                    else:
                                        # 其他字段直接覆盖更新
                                        accumulated[k] = v
                                # 构建并发送本节点的进度通知
                                # 从 debug_log 中提取该节点的处理摘要
                                new_entries = updates.get("debug_log", [])
                                summary = new_entries[0].get("summary", "") if new_entries else ""
                                # 将 node_progress 事件放入队列，主协程会转发给前端
                                notify_q.put({
                                    "type": "node_progress",  # 事件类型：节点进度
                                    "node": node_name,        # 完成的节点名称（如 extract, detect_patterns 等）
                                    "summary": summary,       # 该节点的处理摘要文本
                                })

                        # 所有节点执行完毕，将最终累积状态放入队列
                        accumulated["debug_log"] = debug_log
                        notify_q.put({"type": "__done__", "state": accumulated, "debug_log": debug_log})
                    except Exception as exc:
                        # 流水线执行过程中发生异常，将错误信息放入队列
                        notify_q.put({"type": "__error__", "message": str(exc)})

                # 在守护线程中启动流水线执行（daemon=True 表示主线程退出时自动终止）
                threading.Thread(target=_stream_pipeline, daemon=True).start()

                # ── 轮询队列，转发进度事件到 WebSocket ──────────────
                # final_state: 流水线执行完毕后的最终状态
                final_state: Dict[str, Any] | None = None
                # debug_log: 收集所有调试日志
                debug_log: List[Dict[str, Any]] = []
                while True:
                    try:
                        # 非阻塞地尝试从队列中获取事件
                        item = notify_q.get_nowait()
                    except queue_module.Empty:
                        # 队列为空时，异步等待 50ms 后重试（避免忙等待占用 CPU）
                        await asyncio.sleep(0.05)
                        continue

                    if item["type"] == "node_progress":
                        # 收到节点进度事件，直接转发给前端 WebSocket
                        await websocket.send_json({
                            "type": "node_progress",    # 前端据此更新进度条/状态指示
                            "node": item["node"],       # 节点名称
                            "summary": item["summary"], # 节点处理摘要
                        })
                    elif item["type"] == "__done__":
                        # 流水线执行完毕，保存最终状态并跳出轮询循环
                        final_state = item["state"]
                        debug_log = item["debug_log"]
                        break
                    elif item["type"] == "__error__":
                        # 流水线执行出错，将错误信息发送给前端
                        await websocket.send_json({"type": "error", "message": item["message"]})
                        break

                # 如果没有获取到最终状态（发生了错误），跳过后续处理
                if final_state is None:
                    continue

                # 从最终状态中提取各项结果
                response = final_state["final_response"]       # 咨询师回应文本
                new_graph = final_state["graph_dict"]          # 更新后的 SEAO 图谱
                new_wm = final_state["working_memory"]         # 更新后的工作记忆
                new_cf = final_state["case_formulation"]       # 更新后的案例概念化

                # ── 更新会话状态 ─────────────────────────────────────
                # 将本轮的用户消息和咨询师回应追加到对话历史
                session["messages"].append({"role": "user", "content": user_text})
                session["messages"].append({"role": "assistant", "content": response})
                # 更新图谱、工作记忆、案例概念化和轮次计数
                session["graph_dict"] = new_graph
                session["working_memory"] = new_wm
                session["case_formulation"] = new_cf
                session["turn_count"] += 1

                # ── 构建图谱可视化数据 ───────────────────────────────
                # 延迟导入 SEAOGraph（避免启动时加载不必要的依赖）
                from seao_graph import SEAOGraph
                # 从字典重建 SEAOGraph 对象
                g = SEAOGraph.from_dict(new_graph)
                # 转换为前端 vis.js 可视化库所需的 nodes/edges 数据格式
                vis_data = g.to_vis_data()

                # ── 发送本轮完整结果给前端 ───────────────────────────
                await websocket.send_json({
                    "type": "turn_complete",                     # 事件类型：本轮处理完成
                    "turn": session["turn_count"],               # 当前轮次编号
                    "response": response,                        # 咨询师的回应文本
                    "debug_log": debug_log,                      # 各节点的调试日志（供前端调试面板展示）
                    "graph": vis_data,                           # 图谱可视化数据（nodes + edges）
                    "graph_stats": {                              # 图谱统计信息
                        "nodes": len(g._nodes),                  #   节点总数
                        "edges": len(g._edges),                  #   边总数
                        "patterns": len(g.patterns),             #   已识别的心理动力学模式数
                    },
                    "case_formulation": new_cf,                  # 更新后的案例概念化文本
                    "working_memory": {                          # 工作记忆关键指标（供前端状态面板展示）
                        "defensive_level": new_wm.get("defensive_level", 0.3),       # 防御水平（0-1）
                        "client_receptivity": new_wm.get("client_receptivity", 0.5), # 来访者开放度（0-1）
                        "window_of_tolerance": new_wm.get("window_of_tolerance", "within"),  # 情绪容纳窗口状态
                        "current_goal": (                        # 当前活跃的干预目标类型
                            new_wm.get("current_goal", {}).get("goal_type")
                            if new_wm.get("current_goal") else None
                        ),
                        "last_technique": new_wm.get("last_technique"),  # 上一轮使用的干预技术
                    },
                })

            # ── 消息类型 2：reset（重置会话） ─────────────────────────
            elif msg.get("type") == "reset":
                # 将该会话的所有状态恢复为初始值
                _sessions[session_id] = {
                    "messages": [],           # 清空对话历史
                    "graph_dict": {},         # 清空 SEAO 图谱
                    "working_memory": {},     # 清空工作记忆
                    "case_formulation": "",   # 清空案例概念化
                    "turn_count": 0,          # 重置轮次计数
                }
                # 重新获取（刚重置的）会话状态引用
                session = _get_session(session_id)
                # 通知前端重置已完成
                await websocket.send_json({"type": "reset_complete"})

            # ── 消息类型 3：get_graph（获取图谱数据） ─────────────────
            elif msg.get("type") == "get_graph":
                # 从会话状态中的图谱字典重建 SEAOGraph 对象
                from seao_graph import SEAOGraph
                g = SEAOGraph.from_dict(session["graph_dict"])
                # 返回完整的图谱数据：可视化数据 + 已识别模式 + 叙述空白
                await websocket.send_json({
                    "type": "graph_data",
                    "graph": g.to_vis_data(),                              # vis.js 格式的节点/边数据
                    "patterns": [p.model_dump() for p in g.patterns],      # 已识别的心理动力学模式列表
                    "gaps": [gp.model_dump() for gp in g.gaps],            # 叙述空白列表（缺失的 S/E/A/O）
                })

    except WebSocketDisconnect:
        # 客户端正常断开 WebSocket 连接，无需特殊处理
        pass
    except Exception as e:
        # 捕获所有未预期的异常，尝试将错误信息发送给前端
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            # 如果发送错误信息也失败了（例如连接已断开），静默忽略
            pass


# ── REST API 端点 ────────────────────────────────────────────────────────

@app.get("/api/session/{session_id}/graph")
async def get_graph(session_id: str):
    """
    获取指定会话的完整 SEAO 图谱数据（REST 接口）。

    返回内容包括：
    - vis: vis.js 格式的可视化数据（节点和边）
    - patterns: 已识别的心理动力学模式列表
    - gaps: 叙述空白列表（来访者尚未提及的关键信息）
    - summary: 图谱的文字摘要
    """
    session = _get_session(session_id)
    from seao_graph import SEAOGraph
    g = SEAOGraph.from_dict(session["graph_dict"])
    return {
        "vis": g.to_vis_data(),                            # 前端可视化数据
        "patterns": [p.model_dump() for p in g.patterns],  # 已识别模式（Pydantic 模型转字典）
        "gaps": [gp.model_dump() for gp in g.gaps],        # 叙述空白（Pydantic 模型转字典）
        "summary": g.get_summary(),                        # 图谱文字摘要
    }


@app.get("/api/session/{session_id}/formulation")
async def get_formulation(session_id: str):
    """
    获取指定会话的案例概念化文本（REST 接口）。

    案例概念化是对来访者核心议题、防御模式、关系主题和治疗方向的长程分析摘要，
    随每轮对话不断更新。
    """
    session = _get_session(session_id)
    return {"case_formulation": session.get("case_formulation", "")}


# ── 开发模式启动入口 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    # 使用 uvicorn 启动 ASGI 服务器
    # - "main:app" 表示从 main.py 中加载名为 app 的 FastAPI 实例
    # - host="0.0.0.0" 监听所有网络接口（允许外部访问）
    # - port=8000 监听 8000 端口
    # - reload=True 开启热重载（代码修改后自动重启，仅用于开发环境）
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
