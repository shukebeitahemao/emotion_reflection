"""从 CSV 读入对话数据，按 session_id 逐轮跑提取流水线，输出 JSONL 审计日志。

CSV 格式：session_id, role, content （role ∈ {求助者, 支持者}）
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .extraction import ExtractionPipeline, format_recent_dialogue
from .graph import SEAOGraphV2
from .llm_client import DeepSeekClient


def load_csv(csv_path: Path) -> List[Dict[str, str]]:
    """把 CSV 读成有序 turn 列表，每条 {session_id, role, content}。

    用 utf-8-sig 编码自动剥掉 Excel 导出时可能带的 BOM 前缀，
    否则第一个列名会变成 '\\ufeffsession_id' 导致字段读不出来。
    """
    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "session_id": (r.get("session_id") or "").strip(),
                "role": (r.get("role") or "").strip(),
                "content": (r.get("content") or "").strip(),
            })
    return rows


def list_sessions(rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """按 session_id 聚合返回摘要：id、轮次数、首条话语预览。"""
    by_sid: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_sid.setdefault(r["session_id"], []).append(r)
    out: List[Dict[str, Any]] = []
    for sid, turns in by_sid.items():
        first_client = next((t["content"] for t in turns if t["role"] == "求助者"), "")
        out.append({
            "session_id": sid,
            "turns": len(turns),
            "first_client_utterance": first_client[:80],
        })
    # 按 session_id（尝试数字排序）
    def _sort_key(x: Dict[str, Any]) -> tuple:
        try:
            return (0, int(x["session_id"]))
        except Exception:
            return (1, x["session_id"])
    out.sort(key=_sort_key)
    return out


def get_session_turns(
    rows: List[Dict[str, str]], session_id: str
) -> List[Dict[str, str]]:
    return [r for r in rows if r["session_id"] == session_id]


class SessionRunner:
    """针对单个 session 跑提取，每轮一帧，流式产出 JSONL。"""

    def __init__(
        self,
        pipeline: Optional[ExtractionPipeline] = None,
        out_dir: Optional[Path] = None,
    ) -> None:
        self.pipeline = pipeline or ExtractionPipeline(llm=DeepSeekClient())
        self.out_dir = out_dir or (Path(__file__).resolve().parent / "test" / "runs")
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def run_session(
        self,
        session_id: str,
        turns: List[Dict[str, str]],
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
        max_turns: Optional[int] = None,
    ) -> Dict[str, Any]:
        """运行整段 session，每轮一帧写入 JSONL。

        参数：
            session_id: 用于命名输出文件
            turns: 该 session 的所有 role+content 记录（保持 CSV 顺序）
            on_frame: 每生成一帧立即回调（供前端流式更新）
            max_turns: 处理前 N 条 turn 后停止（None = 处理全部）

        返回：
            {"run_id", "jsonl_path", "frames": [...]}
        """
        run_id = f"{session_id}_{int(time.time())}"
        jsonl_path = self.out_dir / f"{run_id}.jsonl"

        graph = SEAOGraphV2()
        dialogue_history: List[Dict[str, str]] = []  # {role, content}
        frames: List[Dict[str, Any]] = []
        narrative_time = 0
        case_summary = ""

        turn_list = turns[:max_turns] if max_turns else turns

        with open(jsonl_path, "w", encoding="utf-8") as fout:
            for idx, turn in enumerate(turn_list):
                role = turn["role"]
                content = turn["content"]

                frame: Dict[str, Any] = {
                    "frame_index": idx,
                    "session_id": session_id,
                    "csv_row": idx,
                    "role": role,
                    "content": content,
                }

                # 仅对求助者话语做提取
                if role == "求助者":
                    narrative_time += 1
                    recent_text = format_recent_dialogue(dialogue_history, n_turns=4)
                    try:
                        res = self.pipeline.run(
                            graph=graph,
                            latest_message=content,
                            recent_dialogue_text=recent_text,
                            narrative_time=narrative_time,
                            case_summary=case_summary,
                        )
                        frame.update({
                            "narrative_time": narrative_time,
                            "extraction_prompt": res["prompt"],
                            "llm_system": res["llm_system"],
                            "llm_output_raw": res["llm_output_raw"],
                            "extraction_parsed": res["parsed"],
                            "id_map": res["id_map"],
                            "apply_log": res["apply_log"],
                            "turn_summary": res.get("summary", ""),
                            "error": None,
                        })
                    except Exception as exc:
                        frame.update({
                            "narrative_time": narrative_time,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                else:
                    frame["narrative_time"] = narrative_time  # 支持者不递增
                    frame["note"] = "（支持者话语，不触发提取）"

                # 图谱快照 + vis 数据
                frame["graph_full_dump"] = graph.full_dump()
                frame["graph_vis"] = graph.to_vis_data()
                frame["graph_summary_text"] = graph.summary_text(max_items_per_group=30)

                # 加入对话历史（供下一轮 prompt）
                dialogue_history.append({"role": role, "content": content})

                # 持久化 + 回调
                fout.write(json.dumps(frame, ensure_ascii=False) + "\n")
                fout.flush()
                frames.append(frame)
                if on_frame is not None:
                    try:
                        on_frame(frame)
                    except Exception:
                        pass

        return {
            "run_id": run_id,
            "jsonl_path": str(jsonl_path),
            "frames": frames,
        }


def load_run(jsonl_path: Path) -> List[Dict[str, Any]]:
    """从 JSONL 文件重建帧列表，用于审计。"""
    frames: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                frames.append(json.loads(line))
            except Exception:
                continue
    return frames
