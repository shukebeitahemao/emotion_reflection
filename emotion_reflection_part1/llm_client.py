"""LLM 客户端封装。复用主项目 .env 中的 DEEPSEEK_API_KEY。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI

# 载入 emotion_reflection/.env 中的密钥（本模块在 emotion_reflection/emotion_reflection_part1/ 下）
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


class DeepSeekClient:
    """DeepSeek Chat API 的同步封装。"""

    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> None:
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                f"DEEPSEEK_API_KEY 未设置。已尝试从 {_ENV_PATH} 加载。"
            )
        self._client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def call(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )
        return resp.choices[0].message.content or ""


def extract_json_from_text(text: str) -> Dict[str, Any]:
    """鲁棒地从 LLM 文本中提取首个 JSON 对象。"""
    # 1. Code block
    for pattern in (r"```json\s*([\s\S]*?)\s*```", r"```\s*([\s\S]*?)\s*```"):
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
    # 2. Full text
    try:
        return json.loads(text)
    except Exception:
        pass
    # 3. Greedy outer object
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {}
