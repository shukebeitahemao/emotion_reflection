"""测试用 FastAPI 服务器。

端点：
- GET  /                                   → 前端页面
- GET  /api/csv/list                       → 列出 test/*.csv
- GET  /api/csv/{filename}/sessions        → 列出某 CSV 的 session 概要
- WS   /ws/run                             → 对 session 跑流水线，逐帧流式推送
- GET  /api/runs                           → 列出已保存的 JSONL
- GET  /api/runs/{run_id}                  → 读取某个 JSONL 的全部帧

支持两种启动方式：
  1) 模块方式：python -m emotion_reflection_part1.server
  2) 脚本方式：python emotion_reflection_part1/server.py
"""
from __future__ import annotations

# ── 脚本直跑 bootstrap ─────────────────────────────────────────────────────
# 当以 `python server.py` 方式运行时，__package__ 为 None，相对导入会失败。
# 此处把父目录加入 sys.path 并设置 __package__，让相对导入照常工作。
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    __package__ = "emotion_reflection_part1"

import asyncio
import json
import queue as queue_module
import threading
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .extraction import ExtractionPipeline
from .llm_client import DeepSeekClient
from .session_runner import (
    SessionRunner, get_session_turns, list_sessions, load_csv, load_run,
)


BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "test"
STATIC_DIR = BASE_DIR / "static"
RUNS_DIR = TEST_DIR / "runs"

TEST_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(title="情感反映 v2 提取测试台")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── 工具 ────────────────────────────────────────────────────────────────────

def _safe_csv_path(filename: str) -> Path:
    """阻止路径穿越。只允许 test/ 目录下的 .csv 文件。"""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="只支持 .csv 文件")
    path = TEST_DIR / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"CSV 不存在: {filename}")
    return path


# ── 页面 ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


# ── CSV / Session 查询 ─────────────────────────────────────────────────────

@app.get("/api/csv/list")
async def api_csv_list() -> Dict[str, Any]:
    csvs = sorted(p.name for p in TEST_DIR.glob("*.csv"))
    return {"files": csvs}


@app.get("/api/csv/{filename}/sessions")
async def api_sessions(filename: str) -> Dict[str, Any]:
    path = _safe_csv_path(filename)
    rows = load_csv(path)
    return {"filename": filename, "sessions": list_sessions(rows)}


@app.get("/api/csv/{filename}/session/{session_id}")
async def api_session_turns(filename: str, session_id: str) -> Dict[str, Any]:
    path = _safe_csv_path(filename)
    rows = load_csv(path)
    turns = get_session_turns(rows, session_id)
    if not turns:
        raise HTTPException(status_code=404, detail=f"session {session_id} 不存在")
    return {"session_id": session_id, "turns": turns}


# ── JSONL 审计 ──────────────────────────────────────────────────────────────

@app.get("/api/runs")
async def api_runs() -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for p in sorted(RUNS_DIR.glob("*.jsonl"), reverse=True):
        try:
            stat = p.stat()
            items.append({
                "run_id": p.stem,
                "filename": p.name,
                "size": stat.st_size,
                "mtime": int(stat.st_mtime),
            })
        except Exception:
            continue
    return {"runs": items}


@app.get("/api/runs/{run_id}")
async def api_run_detail(run_id: str) -> Dict[str, Any]:
    if "/" in run_id or "\\" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="非法 run_id")
    path = RUNS_DIR / f"{run_id}.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"run {run_id} 不存在")
    frames = load_run(path)
    return {"run_id": run_id, "frame_count": len(frames), "frames": frames}


# ── WebSocket：流式运行 ────────────────────────────────────────────────────

@app.websocket("/ws/run")
async def ws_run(ws: WebSocket) -> None:
    """前端发送 {type:"start", csv, session_id, max_turns?}，后端逐帧推送。"""
    await ws.accept()
    pipeline_singleton: ExtractionPipeline | None = None

    try:
        while True:
            data = await ws.receive_text()
            try:
                msg = json.loads(data)
            except Exception:
                await ws.send_json({"type": "error", "message": "非法 JSON"})
                continue

            if msg.get("type") != "start":
                await ws.send_json({"type": "error", "message": "未知消息类型"})
                continue

            csv_name = msg.get("csv") or ""
            session_id = str(msg.get("session_id") or "")
            max_turns = msg.get("max_turns")

            try:
                path = _safe_csv_path(csv_name)
            except HTTPException as exc:
                await ws.send_json({"type": "error", "message": exc.detail})
                continue

            rows = load_csv(path)
            turns = get_session_turns(rows, session_id)
            if not turns:
                await ws.send_json({"type": "error", "message": f"session {session_id} 不存在"})
                continue

            await ws.send_json({
                "type": "run_start",
                "csv": csv_name,
                "session_id": session_id,
                "total_turns": len(turns),
            })

            # 懒创建 LLM client（此刻需要 API Key）
            if pipeline_singleton is None:
                try:
                    pipeline_singleton = ExtractionPipeline(llm=DeepSeekClient())
                except Exception as exc:
                    await ws.send_json({"type": "error", "message": f"LLM 初始化失败：{exc}"})
                    continue

            runner = SessionRunner(pipeline=pipeline_singleton, out_dir=RUNS_DIR)

            # 在后台线程跑 pipeline，主协程轮询 frame_queue 推送
            frame_queue: queue_module.Queue = queue_module.Queue()
            done_flag: Dict[str, Any] = {"done": False, "result": None, "error": None}

            def _on_frame(frame: Dict[str, Any]) -> None:
                frame_queue.put(frame)

            def _worker() -> None:
                try:
                    result = runner.run_session(
                        session_id=session_id,
                        turns=turns,
                        on_frame=_on_frame,
                        max_turns=max_turns,
                    )
                    done_flag["result"] = result
                except Exception as exc:
                    done_flag["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    done_flag["done"] = True

            threading.Thread(target=_worker, daemon=True).start()

            # 推送帧
            while True:
                try:
                    frame = frame_queue.get_nowait()
                    await ws.send_json({"type": "frame", "frame": frame})
                except queue_module.Empty:
                    if done_flag["done"]:
                        # 把队列残留推完
                        while not frame_queue.empty():
                            try:
                                frame = frame_queue.get_nowait()
                                await ws.send_json({"type": "frame", "frame": frame})
                            except queue_module.Empty:
                                break
                        break
                    await asyncio.sleep(0.05)

            if done_flag["error"]:
                await ws.send_json({"type": "error", "message": done_flag["error"]})
            else:
                result = done_flag["result"] or {}
                await ws.send_json({
                    "type": "run_complete",
                    "run_id": result.get("run_id"),
                    "jsonl_path": result.get("jsonl_path"),
                })

    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("emotion_reflection_part1.server:app", host="0.0.0.0", port=8100, reload=True)
