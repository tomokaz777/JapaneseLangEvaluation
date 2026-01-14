"""
LangGraph-based translation QA pipeline (with translation node).

前提:
- Excel 'data' シートに以下の列があること
    A: Japanese (Japan)
    B: English (United States)       -> authoritative source
    C: 任意のターゲット言語列（例: German (Germany), French (France)）※空でも可
    G: A_DECISION
    H: A_REASON
    I: B_DECISION
    J: B_REASON
    K: FINAL
    L: ACTION
    M: FIXED_TRANSLATION
    N: COMMENT_JP

やること:
1) C列（または target_language と同名の列）が空なら EN→ターゲット言語 翻訳を生成
2) Aノード: 形式・安全チェック
3) Bノード: 意味整合チェック（バック翻訳）
4) Decideノード: A/Bから FINAL / ACTION を決定
5) FAIL の場合は FixFailノードで再翻訳
6) 結果を ターゲット列＋G〜N 列に書き戻した Excel を出力
"""

from __future__ import annotations
from typing import TypedDict, Optional, Literal, Dict, Any, List, Callable
from functools import partial

import json
import pandas as pd

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage


# ========= 1. State 定義 =========

class QAState(TypedDict, total=False):
    row_index: int
    jp: str
    en: str
    de: str                     # ターゲット言語テキスト（歴史的に de 名のまま）
    target_language: str        # "German", "French" など（LLMプロンプト用）
    target_col_name: str        # Excel上のターゲット列名

    translated_here: bool       # このグラフ内で翻訳したかどうか

    a_result: Dict[str, Any]
    b_result: Dict[str, Any]

    final: Literal["PASS", "FAIL", "REVIEW"]
    action: Literal["USE", "RETRANSLATE", "OUTSOURCE"]
    fixed_translation: Optional[str]
    
    back_translation_en: Optional[str]  # D列: ターゲット言語→英語へのバック翻訳
    back_translation_jp: Optional[str]  # E列: ターゲット言語→日本語へのバック翻訳


# ========= 2. LLM プロンプト =========

PROMPT_TRANSLATE = """You are a professional technical translator.

Translate the following English technical manual sentence
into {TARGET_LANGUAGE} (standard technical style).

Constraints:
- Preserve all numbers, units, symbols, and list markers exactly.
- Do not add or remove any technical meaning.
- Keep the tone consistent with an engineering manual.

English source:
{EN_SOURCE}

Output only the translation, no explanations.
"""

PROMPT_A = """You are a technical translation compliance auditor.

Source language: English
Target language: {TARGET_LANGUAGE}

Source (authoritative):
{EN_SOURCE}

Translation (to audit):
{TL_TRANSLATION}

Check ONLY these items (do not judge style/fluency):
1) Numbers, units, symbols, tolerances, ranges (must be preserved exactly)
2) Polarity and modality: negation/prohibition/obligation/permission
   (must/shall/may/must not/shall not/only/except/unless)
3) Safety intent (warning/caution/danger/prohibited)
4) Proper nouns, standards, model/part numbers

Decision rules:
- FAIL if any objective mismatch or omission is found.
- PASS if all checked items are consistent.
- REVIEW only if no objective mismatch is detected but ambiguity remains.

IMPORTANT: Output all text in Japanese (日本語).

Output strictly in JSON:
{{
  "decision": "PASS|FAIL|REVIEW",
  "risk": "High|Medium|Low",
  "reasons": ["日本語で短い理由を1つ"],
  "fail_tags": ["NUM_UNIT", "TOLERANCE", "NEGATION", "OBLIGATION", "SAFETY", "PROPER_NOUN"]
}}
"""

PROMPT_B = """You are a semantic consistency auditor for technical documentation.

Source language: English
Target language: {TARGET_LANGUAGE}

Source (authoritative):
{EN_SOURCE}

Translation:
{TL_TRANSLATION}

Steps:
1) Back-translate the translation into English.
2) Compare the back-translation with the source.
3) Focus on technical intent, conditions, exclusions, and constraints.

Decision rules:
- PASS if meaning is equivalent.
- FAIL if meaning is clearly different or reversed.
- REVIEW if uncertain or ambiguous.

IMPORTANT: Output all text in Japanese (日本語). The "reasons" field must be in Japanese.

Output strictly in JSON:
{{
  "back_translation_en": "your back-translation here",
  "decision": "PASS|FAIL|REVIEW",
  "risk": "High|Medium|Low",
  "reasons": ["日本語で短い理由を1つ"]
}}
"""

PROMPT_FIX = """You are a professional technical translator.

Source language: English
Target language: {TARGET_LANGUAGE}

Authoritative English source:
{EN_SOURCE}

The previous translation failed because:
{A_FAIL_REASON}

Task:
Produce a corrected translation that strictly preserves:
- all numbers, units, symbols, tolerances, ranges
- all negation, prohibition, and obligation intent
- all proper nouns, standards, and model numbers

Output only the corrected translation.
"""

PROMPT_BACK_TRANSLATE_EN = """You are a professional translator.

Translate the following {TARGET_LANGUAGE} text into English.

Source ({TARGET_LANGUAGE}):
{SOURCE_TEXT}

Output only the English translation, no explanations.
"""

PROMPT_BACK_TRANSLATE_JP = """You are a professional translator.

Translate the following {TARGET_LANGUAGE} text into Japanese (日本語).

Source ({TARGET_LANGUAGE}):
{SOURCE_TEXT}

Output only the Japanese translation, no explanations.
"""


# ========= 3. 各ノード =========

def node_translate(state: QAState, llm_instance: ChatOpenAI) -> QAState:
    """ターゲット列が空なら EN→ターゲット言語に翻訳を生成するノード"""
    en = state.get("en", "") or ""
    de = state.get("de", "") or ""
    tl_lang = state.get("target_language", "German")

    if not en.strip():
        state["translated_here"] = False
        return state

    # すでに翻訳がある場合はそのまま
    if de.strip():
        state["translated_here"] = False
        return state

    prompt = PROMPT_TRANSLATE.format(
        TARGET_LANGUAGE=tl_lang,
        EN_SOURCE=en,
    )
    resp = llm_instance.invoke([HumanMessage(content=prompt)])
    translated = resp.content.strip()

    if translated:
        state["de"] = translated
        state["translated_here"] = True
    else:
        state["translated_here"] = False

    return state


def node_a_check(state: QAState, llm_instance: ChatOpenAI) -> QAState:
    en = state["en"]
    de = state["de"]
    tl_lang = state.get("target_language", "German")

    prompt = PROMPT_A.format(
        TARGET_LANGUAGE=tl_lang,
        EN_SOURCE=en,
        TL_TRANSLATION=de,
    )
    resp = llm_instance.invoke([HumanMessage(content=prompt)])
    try:
        data = json.loads(resp.content)
    except json.JSONDecodeError:
        data = {
            "decision": "REVIEW",
            "risk": "High",
            "reasons": ["JSON parsing failed in A-check"],
            "fail_tags": [],
        }
    state["a_result"] = data
    return state


def node_b_check(state: QAState, llm_instance: ChatOpenAI) -> QAState:
    en = state["en"]
    de = state["de"]
    tl_lang = state.get("target_language", "German")

    prompt = PROMPT_B.format(
        TARGET_LANGUAGE=tl_lang,
        EN_SOURCE=en,
        TL_TRANSLATION=de,
    )
    resp = llm_instance.invoke([HumanMessage(content=prompt)])
    try:
        data = json.loads(resp.content)
    except json.JSONDecodeError:
        data = {
            "back_translation_en": "",
            "decision": "REVIEW",
            "risk": "High",
            "reasons": ["JSON parsing failed in B-check"],
        }
    state["b_result"] = data
    return state


def node_decide(state: QAState) -> QAState:
    a_dec = (state.get("a_result") or {}).get("decision", "REVIEW")
    b_dec = (state.get("b_result") or {}).get("decision", "REVIEW")

    if a_dec == "FAIL":
        state["final"] = "FAIL"
        state["action"] = "RETRANSLATE"
    elif a_dec == "PASS" and b_dec == "PASS":
        state["final"] = "PASS"
        state["action"] = "USE"
    else:
        state["final"] = "REVIEW"
        state["action"] = "OUTSOURCE"

    return state


def route_after_decide(state: QAState) -> str:
    if state["final"] == "FAIL":
        return "fix_fail"
    return END


def node_fix_fail(state: QAState, llm_instance: ChatOpenAI) -> QAState:
    en = state["en"]
    tl_lang = state.get("target_language", "German")
    a_res = state.get("a_result") or {}
    reasons: List[str] = a_res.get("reasons") or []
    fail_reason = "; ".join(reasons) if reasons else "Objective mismatch found in A-check."

    prompt = PROMPT_FIX.format(
        TARGET_LANGUAGE=tl_lang,
        EN_SOURCE=en,
        A_FAIL_REASON=fail_reason,
    )
    resp = llm_instance.invoke([HumanMessage(content=prompt)])
    fixed = resp.content.strip()

    state["fixed_translation"] = fixed
    return state


# ========= 3.5. バック翻訳関数 =========

def back_translate_to_english(
    source_text: str,
    target_language: str,
    llm_instance: ChatOpenAI
) -> str:
    """ターゲット言語のテキストを英語にバック翻訳"""
    if not source_text or not source_text.strip():
        return ""
    
    try:
        prompt = PROMPT_BACK_TRANSLATE_EN.format(
            TARGET_LANGUAGE=target_language,
            SOURCE_TEXT=source_text,
        )
        resp = llm_instance.invoke([HumanMessage(content=prompt)])
        return resp.content.strip()
    except Exception as e:
        print(f"[WARNING] Back translation to English failed: {e}")
        return ""


def back_translate_to_japanese(
    source_text: str,
    target_language: str,
    llm_instance: ChatOpenAI
) -> str:
    """ターゲット言語のテキストを日本語にバック翻訳"""
    if not source_text or not source_text.strip():
        return ""
    
    try:
        prompt = PROMPT_BACK_TRANSLATE_JP.format(
            TARGET_LANGUAGE=target_language,
            SOURCE_TEXT=source_text,
        )
        resp = llm_instance.invoke([HumanMessage(content=prompt)])
        return resp.content.strip()
    except Exception as e:
        print(f"[WARNING] Back translation to Japanese failed: {e}")
        return ""


# ========= 4. グラフ構築 =========

def build_graph(llm_instance: ChatOpenAI) -> StateGraph:
    g = StateGraph(QAState)

    g.add_node("translate", partial(node_translate, llm_instance=llm_instance))
    g.add_node("a_check", partial(node_a_check, llm_instance=llm_instance))
    g.add_node("b_check", partial(node_b_check, llm_instance=llm_instance))
    g.add_node("decide", node_decide)
    g.add_node("fix_fail", partial(node_fix_fail, llm_instance=llm_instance))

    g.set_entry_point("translate")
    g.add_edge("translate", "a_check")
    g.add_edge("a_check", "b_check")
    g.add_edge("b_check", "decide")
    g.add_conditional_edges("decide", route_after_decide,
                            {"fix_fail": "fix_fail", END: END})
    g.add_edge("fix_fail", END)

    app = g.compile()
    return app


# ========= 5. ターゲット列を決めるユーティリティ =========

def _detect_target_column(df: pd.DataFrame, target_language: str) -> str:
    """
    ターゲット列名を決定するロジック:
    1) target_language と同名の列があればそれを使う
    2) なければ、3列目(インデックス2)があればそれを使う
    3) それもなければ、新しい列として target_language を作る
    """
    cols = list(df.columns)

    if target_language in cols:
        return target_language

    if len(cols) >= 3:
        return cols[2]

    df[target_language] = ""
    return target_language


# ========= 6. Excel を入出力するメイン関数 =========

def run_on_excel(
    input_path: str,
    output_path: str,
    target_language: str = "German",
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    progress_callback: Optional[Callable[[int, int], None]] = None,
):
    """
    Excelファイルに対して翻訳QAパイプラインを実行

    - B列に英語があり
    - C列（または target_language と同名の列）が存在しない/空の場合、
      指定言語に翻訳して書き込む
    """
    # LLMインスタンス
    if api_key:
        llm_instance = ChatOpenAI(model=model, temperature=0.0, api_key=api_key)
    else:
        llm_instance = ChatOpenAI(model=model, temperature=0.0)

    app = build_graph(llm_instance)

    df = pd.read_excel(input_path, sheet_name="data")

    jp_col = "Japanese (Japan)"
    en_col = "English (United States)"

    if jp_col not in df.columns or en_col not in df.columns:
        raise ValueError(f"Required columns '{jp_col}', '{en_col}' are missing in sheet 'data'.")

    # ターゲット列を決める
    target_col = _detect_target_column(df, target_language)
    total_rows = len(df)

    results: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        if progress_callback:
            progress_callback(idx + 1, total_rows)

        raw_jp = row.get(jp_col, "")
        raw_en = row.get(en_col, "")
        raw_de = row.get(target_col, "")

        jp = "" if pd.isna(raw_jp) else str(raw_jp)
        en = "" if pd.isna(raw_en) else str(raw_en)
        de = "" if pd.isna(raw_de) else str(raw_de)

        if not en.strip():
            # 英語がない行でも、C列に値があればバック翻訳を実行
            back_trans_en = ""
            back_trans_jp = ""
            if de and de.strip():
                back_trans_en = back_translate_to_english(de, target_language, llm_instance)
                back_trans_jp = back_translate_to_japanese(de, target_language, llm_instance)
            
            results.append({
                target_col: de,
                "BACK_TRANSLATION_EN": back_trans_en,  # D列
                "BACK_TRANSLATION_JP": back_trans_jp,  # E列
                "A_DECISION": "",
                "A_REASON": "",
                "B_DECISION": "",
                "B_REASON": "",
                "FINAL": "",
                "ACTION": "",
                "FIXED_TRANSLATION": "",
                "COMMENT_JP": "",
            })
            continue

        init_state: QAState = {
            "row_index": idx,
            "jp": jp,
            "en": en,
            "de": de,
            "target_language": target_language,
            "target_col_name": target_col,
        }

        final_state = app.invoke(init_state)

        a_res = final_state.get("a_result") or {}
        b_res = final_state.get("b_result") or {}

        final_de = final_state.get("de") or ""
        final_de = str(final_de)

        # D列: ターゲット言語→英語へのバック翻訳
        # E列: ターゲット言語→日本語へのバック翻訳
        # C列（final_de）に値がある場合のみバック翻訳を実行
        back_trans_en = ""
        back_trans_jp = ""
        
        if final_de and final_de.strip():
            back_trans_en = back_translate_to_english(final_de, target_language, llm_instance)
            back_trans_jp = back_translate_to_japanese(final_de, target_language, llm_instance)

        out_row = {
            target_col: final_de,
            "BACK_TRANSLATION_EN": back_trans_en,  # D列
            "BACK_TRANSLATION_JP": back_trans_jp,  # E列
            "A_DECISION": a_res.get("decision", ""),
            "A_REASON": "; ".join(a_res.get("reasons", []) or []),
            "B_DECISION": b_res.get("decision", ""),
            "B_REASON": "; ".join(b_res.get("reasons", []) or []),
            "FINAL": final_state.get("final", ""),
            "ACTION": final_state.get("action", ""),
            "FIXED_TRANSLATION": final_state.get("fixed_translation", ""),
            "COMMENT_JP": "",
        }
        results.append(out_row)

    result_df = pd.DataFrame(results)

    # 既存の列を保持しつつ、新しい列を追加
    df[target_col] = result_df[target_col]
    for col_name in [
        "BACK_TRANSLATION_EN",  # D列
        "BACK_TRANSLATION_JP",  # E列
        "A_DECISION",
        "A_REASON",
        "B_DECISION",
        "B_REASON",
        "FINAL",
        "ACTION",
        "FIXED_TRANSLATION",
        "COMMENT_JP",
    ]:
        df[col_name] = result_df[col_name]

    # 列の順序を明示的に制御: A, B, C, D, E, F以降...
    # 既存の列の順序を保持し、target_colの直後にD列とE列を挿入
    existing_cols = list(df.columns)
    
    # target_colの位置を確認
    if target_col in existing_cols:
        target_col_idx = existing_cols.index(target_col)
    else:
        target_col_idx = len(existing_cols)
    
    # 新しい列順序を作成
    new_column_order = []
    
    # target_colまでの列を追加
    for i, col in enumerate(existing_cols):
        if col == target_col:
            new_column_order.append(col)
            # target_colの直後にD列とE列を挿入
            if "BACK_TRANSLATION_EN" in df.columns:
                new_column_order.append("BACK_TRANSLATION_EN")
            if "BACK_TRANSLATION_JP" in df.columns:
                new_column_order.append("BACK_TRANSLATION_JP")
        elif col not in ["BACK_TRANSLATION_EN", "BACK_TRANSLATION_JP"]:
            new_column_order.append(col)
    
    # BACK_TRANSLATION_ENとBACK_TRANSLATION_JPがまだ追加されていない場合は追加
    if "BACK_TRANSLATION_EN" in df.columns and "BACK_TRANSLATION_EN" not in new_column_order:
        new_column_order.append("BACK_TRANSLATION_EN")
    if "BACK_TRANSLATION_JP" in df.columns and "BACK_TRANSLATION_JP" not in new_column_order:
        new_column_order.append("BACK_TRANSLATION_JP")
    
    # 列の順序を適用
    df = df[new_column_order]

    df.to_excel(output_path, sheet_name="data", index=False)


if __name__ == "__main__":
    # 事前に OPENAI_API_KEY を環境変数に設定しておくこと
    run_on_excel(
        input_path="Translation_QA_Sample.xlsx",
        output_path="Translation_QA_Result.xlsx",
        target_language="German",
        model="gpt-4o-mini",
    )
