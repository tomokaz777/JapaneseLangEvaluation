"""
日本語ドキュメントのLLMチェック（LangGraph）

入力: 1行の日本語（文/文節）
出力: prompts/japanese_revision_prompts.txt に定義された Node を順番に適用し、
      Node名ごとの判定・理由を列として返す。

プロンプトは可変（Node数・文面が変わる）なので、ファイルから動的に読み込んで
LangGraphを組み立てる。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict, Optional, Dict, Any, Callable
import json
import os
import re

import pandas as pd
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage


PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompts", "japanese_revision_prompts.txt")


def load_revision_prompts(path: str = PROMPT_FILE) -> list[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    blocks: list[str] = []
    cur: list[str] = []
    for line in text.splitlines():
        if line.strip() == "-プロンプト":
            if cur:
                blocks.append("\n".join(cur).strip())
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur).strip())

    # 空ブロック除去
    return [b for b in blocks if b.strip()]


@dataclass(frozen=True)
class PromptNode:
    name: str
    prompt: str


def load_nodes(path: str = PROMPT_FILE) -> list[PromptNode]:
    """
    prompts/japanese_revision_prompts.txt を以下の形式で読み込む:

    -Node_A
    ...本文...
    -Node_B
    ...本文...

    先頭の '-' 以降を Node名 として扱う（可変）。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    header_re = re.compile(r"^\s*-\s*([A-Za-z0-9_]+)\s*$")
    nodes: list[PromptNode] = []
    cur_name: Optional[str] = None
    cur_lines: list[str] = []

    def _flush():
        nonlocal cur_name, cur_lines, nodes
        if cur_name is None:
            return
        body = "\n".join(cur_lines).strip()
        if body:
            nodes.append(PromptNode(name=cur_name, prompt=body))
        cur_name = None
        cur_lines = []

    for line in text.splitlines():
        m = header_re.match(line.strip())
        if m:
            _flush()
            cur_name = m.group(1)
            cur_lines = []
            continue
        cur_lines.append(line)
    _flush()

    if not nodes:
        raise ValueError("No nodes found in prompts/japanese_revision_prompts.txt (expected lines like '-Node_A').")
    return nodes


class JPCheckState(TypedDict, total=False):
    row_index: int
    page: int
    jp: str

    results: Dict[str, Dict[str, Any]]


def _invoke_json(llm: ChatOpenAI, prompt: str) -> Dict[str, Any]:
    resp = llm.invoke([HumanMessage(content=prompt)])
    content = (resp.content or "").strip()
    try:
        return json.loads(content)
    except Exception:
        return {"_raw": content, "_parse_error": True}


def _wrap_prompt_for_row(base_prompt: str, jp: str, page: int, row_index: int, mode: str) -> str:
    # mode は旧実装互換のために残しているが、現行では常に「合否＋理由」のJSON出力に統一する。
    header = f"""あなたは日本語テクニカルライター兼校正者です。
対象文（1行）に対して、以下の指示（元プロンプト）を適用してください。
対象文はドキュメント全体の一部であり、章・見出しは便宜上 "PAGE {page} / ROW {row_index}" とします。

対象文:
{jp}

元プロンプト:
{base_prompt}
"""

    schema = """出力は必ず JSON のみ。

{
  "decision": "PASS|FAIL|REVIEW",
  "reason": "日本語で簡潔に（1〜2文）"
}
"""
    return header + "\n" + schema


def make_node(node: PromptNode, llm: ChatOpenAI):
    def _node_fn(state: JPCheckState) -> JPCheckState:
        prompt = _wrap_prompt_for_row(
            node.prompt,
            state["jp"],
            state.get("page", 1),
            state.get("row_index", -1),
            "judge",
        )
        result = _invoke_json(llm, prompt)
        results = state.get("results") or {}
        results[node.name] = result
        state["results"] = results
        return state

    return _node_fn


def build_graph(llm: ChatOpenAI, nodes: list[PromptNode]):
    g = StateGraph(JPCheckState)

    # LangGraphのノードIDは英数/アンダースコアに寄せる
    def _node_id(name: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
        return safe or "NODE"

    node_ids: list[str] = []
    for n in nodes:
        nid = _node_id(n.name)
        # 重複回避
        base = nid
        k = 2
        while nid in node_ids:
            nid = f"{base}_{k}"
            k += 1
        node_ids.append(nid)
        g.add_node(nid, make_node(n, llm))

    g.set_entry_point(node_ids[0])
    for a, b in zip(node_ids, node_ids[1:]):
        g.add_edge(a, b)
    g.add_edge(node_ids[-1], END)
    return g.compile()


def run_on_dataframe(
    df: pd.DataFrame,
    api_key: Optional[str],
    model: str = "gpt-4o-mini",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    jp_col = "Japanese (Japan)"
    page_col = "PAGE"
    if jp_col not in df.columns:
        raise ValueError(f"Required column '{jp_col}' is missing.")
    if page_col not in df.columns:
        df[page_col] = 1

    llm = ChatOpenAI(model=model, temperature=0.0, api_key=api_key) if api_key else ChatOpenAI(model=model, temperature=0.0)
    nodes = load_nodes()
    app = build_graph(llm, nodes)

    total = len(df)
    out_rows: list[dict[str, Any]] = []

    for i, row in df.iterrows():
        if progress_callback:
            progress_callback(i + 1, total)

        jp = "" if pd.isna(row.get(jp_col, "")) else str(row.get(jp_col, ""))
        page = row.get(page_col, 1)
        try:
            page_i = int(page) if not pd.isna(page) else 1
        except Exception:
            page_i = 1

        state: JPCheckState = {"row_index": int(i), "page": page_i, "jp": jp}
        final = app.invoke(state)
        results = final.get("results") or {}

        out: dict[str, Any] = {jp_col: jp, page_col: page_i}

        for n in nodes:
            r = results.get(n.name) or {}
            if isinstance(r, dict) and r.get("_parse_error"):
                out[f"{n.name}_DECISION"] = "REVIEW"
                out[f"{n.name}_REASON"] = r.get("_raw", "")
            else:
                dec = (r.get("decision", "") if isinstance(r, dict) else "") or ""
                rea = (r.get("reason", "") if isinstance(r, dict) else "") or ""
                out[f"{n.name}_DECISION"] = str(dec)
                out[f"{n.name}_REASON"] = str(rea)

        out_rows.append(out)

    return pd.DataFrame(out_rows)

