"""
Streamlitアプリケーション: 日本語チェック（LangGraph）

PDF/Word/Excelから抽出した日本語（行）をLLMで検査し、結果を表とExcelで出力する。
"""

import streamlit as st
import pandas as pd
import io
import os
import re
import tempfile
import hashlib
from typing import Optional

# jpcheckモジュールのインポート（Streamlit初期化前にインポート）
try:
    import jpcheck
except ImportError as e:
    import sys
    error_msg = str(e)
    if "langgraph" in error_msg or "langchain" in error_msg:
        print("\n" + "="*60, file=sys.stderr)
        print("❌ 必要なパッケージがインストールされていません", file=sys.stderr)
        print("="*60, file=sys.stderr)
        print("\n以下のコマンドで必要なパッケージをインストールしてください：\n", file=sys.stderr)
        print("pip install -r requirements.txt", file=sys.stderr)
        print("\nまたは個別にインストール：", file=sys.stderr)
        print("pip install langgraph langchain-openai langchain-core streamlit pandas openpyxl", file=sys.stderr)
        print("\n" + "="*60 + "\n", file=sys.stderr)
    raise

# ページ設定
st.set_page_config(
    page_title="日本語チェック（LangGraph）",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# セッション状態の初期化
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "model" not in st.session_state:
    st.session_state.model = "gpt-4o-mini"
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
if "output_excel" not in st.session_state:
    st.session_state.output_excel = None


def main():
    st.title("📝 日本語チェック（LangGraph）")
    st.markdown("---")
    
    # サイドバー: 設定
    with st.sidebar:
        st.header("⚙️ 設定")
        
        # APIキー入力
        st.subheader("API設定")
        api_key = st.text_input(
            "OpenAI API Key",
            value=st.session_state.api_key,
            type="password",
            help="OpenAI APIキーを入力してください"
        )
        st.session_state.api_key = api_key
        
        # モデル選択
        model_options = [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4-turbo",
            "gpt-4",
            "gpt-3.5-turbo"
        ]
        selected_model = st.selectbox(
            "使用モデル",
            options=model_options,
            index=model_options.index(st.session_state.model) if st.session_state.model in model_options else 0,
            help="使用するOpenAIモデルを選択してください"
        )
        st.session_state.model = selected_model
        
        st.markdown("---")
        
        # 説明
        st.subheader("📖 使い方")
        st.markdown("""
        1. **APIキーを入力** - OpenAI APIキーを設定
        2. **ファイルをアップロード** - Excel/PDF/Word から日本語行を作成
        3. **実行ボタンをクリック** - 日本語チェックを開始
        4. **結果をダウンロード** - 処理完了後、結果Excelをダウンロード
        """)
        
        st.markdown("---")
        st.subheader("📋 必要なExcel列")
        st.markdown("""
        - **A列**: Japanese (Japan)
        - **B列**: PAGE（任意）
        """)
    
    # メインコンテンツ
    st.header("📁 ファイルアップロード")
    
    # ドラッグアンドドロップ対応の説明
    st.info("""
    💡 **ファイルのアップロード方法:**
    - 📎 **クリックしてファイルを選択** または
    - 🖱️ **ドラッグアンドドロップ** でファイルをこのエリアにドロップしてください
    
    対応形式: `.xlsx`, `.xls` (Excel) / `.pdf` (PDF) / `.docx`, `.doc` (Word)
    """)
    
    uploaded_file = st.file_uploader(
        "📎 ファイルをアップロード（ドラッグアンドドロップ対応）",
        type=["xlsx", "xls", "pdf", "docx", "doc"],
        help="Excelの場合は 'data' シートを含むファイルをアップロードしてください。PDF/Wordの場合は日本語本文から行を抽出してA列（Japanese）を生成します。"
    )
    
    if uploaded_file is not None:
        try:
            # まず「アップロードされた」ことが目視できるように情報を出す
            up_name = getattr(uploaded_file, "name", "") or ""
            up_type = getattr(uploaded_file, "type", "") or ""
            up_size = getattr(uploaded_file, "size", None)
            if up_size is not None:
                st.caption(f"選択ファイル: {up_name} / {up_type} / {up_size/1024:.1f} KB")
            else:
                st.caption(f"選択ファイル: {up_name} / {up_type}")

            def _ext_lower(name: str) -> str:
                name = name or ""
                if "." not in name:
                    return ""
                return name.rsplit(".", 1)[-1].lower().strip()

            def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
                try:
                    import pdfplumber  # type: ignore
                except Exception as e:
                    raise RuntimeError(
                        "PDFの読み取りには 'pdfplumber' が必要です。"
                        " `pip install pdfplumber` を実行してください。"
                    ) from e

                text_parts = []
                with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text() or ""
                        if page_text.strip():
                            text_parts.append(page_text)
                return "\n".join(text_parts)

            def _extract_pages_from_pdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
                """
                PDFをページごとに抽出して返す（ページ番号は 1始まり）。
                """
                try:
                    import pdfplumber  # type: ignore
                except Exception as e:
                    raise RuntimeError(
                        "PDFの読み取りには 'pdfplumber' が必要です。"
                        " `pip install pdfplumber` を実行してください。"
                    ) from e

                pages: list[tuple[int, str]] = []
                with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                    for i, page in enumerate(pdf.pages, start=1):
                        page_text = (page.extract_text() or "").strip()
                        pages.append((i, page_text))
                return pages

            def _extract_text_from_docx(docx_bytes: bytes) -> str:
                try:
                    from docx import Document  # type: ignore
                except Exception as e:
                    raise RuntimeError(
                        "Word(.docx)の読み取りには 'python-docx' が必要です。"
                        " `pip install python-docx` を実行してください。"
                    ) from e

                doc = Document(io.BytesIO(docx_bytes))
                parts: list[str] = []
                for p in doc.paragraphs:
                    t = (p.text or "").strip()
                    if t:
                        parts.append(t)

                # 表（テーブル）内のテキストも拾う（仕様書系で重要）
                for table in getattr(doc, "tables", []) or []:
                    for row in table.rows:
                        cells = []
                        for cell in row.cells:
                            ct = (cell.text or "").strip()
                            if ct:
                                cells.append(ct)
                        if cells:
                            parts.append("\t".join(cells))

                return "\n".join(parts)

            def _extract_text_from_doc(doc_bytes: bytes) -> str:
                """
                .doc (application/msword) は python-docx では読めないため、Windows + Word(インストール済み) のCOM経由で抽出する。
                """
                try:
                    import pythoncom  # type: ignore
                    import win32com.client  # type: ignore
                except Exception as e:
                    raise RuntimeError(
                        "Word(.doc)の読み取りには Windows環境で 'pywin32' が必要です。"
                        " `pip install pywin32` を実行してください。"
                        " もしくはファイルを .docx に保存し直してアップロードしてください。"
                    ) from e

                tmp_path = None
                word = None
                doc = None
                try:
                    # Streamlit実行環境（スレッド）でCOM初期化が必要になるケースがある
                    try:
                        pythoncom.CoInitialize()
                    except Exception:
                        pass

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".doc") as tmp:
                        tmp.write(doc_bytes)
                        tmp_path = tmp.name

                    # 既存のWordプロセスを使わず専用インスタンスを作る（衝突/ダイアログ回避のため）
                    word = win32com.client.DispatchEx("Word.Application")
                    word.Visible = False
                    try:
                        word.DisplayAlerts = 0
                    except Exception:
                        pass

                    # 変換確認やエンコーディングダイアログを抑制
                    doc = word.Documents.Open(
                        tmp_path,
                        ConfirmConversions=False,
                        ReadOnly=True,
                        AddToRecentFiles=False,
                        Visible=False,
                        NoEncodingDialog=True,
                    )
                    text = (doc.Content.Text or "").strip()
                    return text
                except Exception as e:
                    raise RuntimeError(
                        "Word(.doc)の読み取りに失敗しました。"
                        " Wordがインストールされているか、ファイルが破損していないか確認してください。"
                        " もしくは .docx に保存し直してアップロードしてください。"
                    ) from e
                finally:
                    try:
                        if doc is not None:
                            doc.Close(False)
                    except Exception:
                        pass
                    try:
                        if word is not None:
                            word.Quit()
                    except Exception:
                        pass
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass

            def _reflow_lines(text: str) -> str:
                """
                PDF由来の不自然な改行をある程度ならす（句点/記号で切れない行は連結）。
                """
                lines = [ln.strip() for ln in (text or "").splitlines()]
                lines = [ln for ln in lines if ln]
                if not lines:
                    return ""

                buf = []
                for ln in lines:
                    if not buf:
                        buf.append(ln)
                        continue

                    prev = buf[-1]
                    if re.search(r"[。！？!?]$", prev):
                        buf.append(ln)
                    else:
                        # ハイフンで分断されてる場合などを軽く吸収
                        if prev.endswith("-"):
                            buf[-1] = prev[:-1] + ln
                        else:
                            buf[-1] = prev + ln
                return "\n".join(buf)

            def _split_with_parentheses_units(text: str) -> list[str]:
                """
                括弧内（(...) / （...））を独立した文節として切り出す。
                例: "AAA（BBB）CCC" -> ["AAA", "（BBB）", "CCC"]
                """
                s = (text or "").strip()
                if not s:
                    return []

                # 文字列全体が括弧で包まれている場合は、括弧ブロックを1文節として扱う
                if (s.startswith("(") and s.endswith(")")) or (s.startswith("（") and s.endswith("）")):
                    return [s]

                pattern = re.compile(r"\([^)]*\)|（[^）]*）")
                out: list[str] = []
                last_end = 0
                for m in pattern.finditer(s):
                    before = s[last_end:m.start()].strip()
                    if before:
                        out.append(before)
                    inner = (m.group(0) or "").strip()
                    if inner:
                        out.append(inner)
                    last_end = m.end()

                tail = s[last_end:].strip()
                if tail:
                    out.append(tail)

                return out

            def _merge_multiline_parentheses(segments: list[str]) -> list[str]:
                """
                改行等で分断された括弧ブロックを結合して、人が読める1文節にする。

                例:
                ["（条件は、『標準仕様書』を参照してください。", "）"]
                 -> ["（条件は、『標準仕様書』を参照してください。）"]
                """
                def _normalize_join(parts: list[str]) -> str:
                    joined = "".join([p.strip() for p in parts if p and p.strip()])
                    # 余分な空白を軽く整理（括弧内は詰める）
                    joined = re.sub(r"[ \t]+", " ", joined)
                    joined = joined.replace(" )", ")").replace("( ", "(")
                    joined = joined.replace(" ）", "）").replace("（ ", "（")
                    return joined.strip()

                out: list[str] = []
                buf: list[str] = []
                depth_round = 0  # ()
                depth_kakko = 0  # （）

                for seg in segments:
                    s = (seg or "").strip()
                    if not s:
                        continue

                    if not buf:
                        # バッファ開始判定: 開き括弧があり、閉じ括弧より多い（=まだ閉じていない）
                        d_r = s.count("(") - s.count(")")
                        d_k = s.count("（") - s.count("）")
                        if d_r > 0 or d_k > 0:
                            buf.append(s)
                            depth_round = d_r
                            depth_kakko = d_k
                            continue
                        out.append(s)
                        continue

                    # バッファ中
                    buf.append(s)
                    depth_round += s.count("(") - s.count(")")
                    depth_kakko += s.count("（") - s.count("）")

                    if depth_round <= 0 and depth_kakko <= 0:
                        out.append(_normalize_join(buf))
                        buf = []
                        depth_round = 0
                        depth_kakko = 0

                # 末尾が閉じ括弧で終わらなかった場合も、ある程度まとめて出す
                if buf:
                    out.append(_normalize_join(buf))

                return out

            def _split_japanese_segments(text: str) -> list[str]:
                """
                厳密な文節解析ではなく、実務上扱いやすい粒度で分割する:
                - まず改行/句点/感嘆符/疑問符で区切る（文相当）
                - 次に読点「、」やセミコロン等で軽く細分化（文節相当の粒度）
                """
                normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
                normalized = re.sub(r"[ \t]+", " ", normalized)
                normalized = _reflow_lines(normalized)
                normalized = normalized.strip()
                if not normalized:
                    return []

                # 文っぽい単位へ
                sentences = re.split(r"(?<=[。！？!?])\s*|\n+", normalized)
                pieces: list[str] = []
                for s in sentences:
                    s = (s or "").strip()
                    if not s:
                        continue
                    # 括弧内は独立させた上で、読点などで細分化
                    for unit in _split_with_parentheses_units(s):
                        subs = re.split(r"[、,;；:：]\s*", unit)
                        for sub in subs:
                            sub = (sub or "").strip()
                            if sub:
                                pieces.append(sub)

                # 改行等で分断された括弧ブロックを結合
                pieces = _merge_multiline_parentheses(pieces)

                # 連続重複を除去
                out: list[str] = []
                last = None
                for p in pieces:
                    if p == last:
                        continue
                    out.append(p)
                    last = p
                return out

            def _split_by_newline_or_period(text: str) -> list[str]:
                """
                改行 または 「。」を1文の区切りとして扱う。
                注意: PDF由来の不自然な改行もそのまま区切りになるため、短い断片が増えることがある。
                """
                normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
                normalized = re.sub(r"[ \t]+", " ", normalized).strip()
                if not normalized:
                    return []

                # 「。」の直後、または改行で分割（「。」は保持される）
                base_parts = [p.strip() for p in re.split(r"(?<=。)\s*|\n+", normalized) if p and p.strip()]
                base_parts = _merge_multiline_parentheses(base_parts)

                out: list[str] = []
                last = None
                for p in base_parts:
                    # 括弧内を独立した文節として扱う（ただし全体括弧はそのまま1文節）
                    for unit in _split_with_parentheses_units(p):
                        if unit == last:
                            continue
                        out.append(unit)
                        last = unit
                return out

            def _df_to_excel_bytes(df_to_save: pd.DataFrame) -> io.BytesIO:
                bio = io.BytesIO()
                with pd.ExcelWriter(bio, engine="openpyxl") as writer:
                    df_to_save.to_excel(writer, sheet_name="data", index=False)
                bio.seek(0)
                return bio

            file_ext = _ext_lower(getattr(uploaded_file, "name", ""))

            # Excelファイルを読み込んでプレビュー
            if file_ext in {"xlsx", "xls"}:
                df = pd.read_excel(uploaded_file, sheet_name="data")
            elif file_ext in {"pdf", "docx", "doc"}:
                # Streamlitは操作のたびにスクリプトが再実行されるので、抽出結果をキャッシュして「何も動かない」体感を減らす
                file_bytes = uploaded_file.getvalue()
                file_hash = hashlib.md5(file_bytes).hexdigest()
                cache = st.session_state.setdefault("_extracted_text_cache", {})

                if file_hash in cache:
                    cached = cache[file_hash]
                    # 旧形式（raw_text を str で保存）との互換性を維持
                    if isinstance(cached, str):
                        raw_text = cached
                        pages = [(1, raw_text)]
                        cache[file_hash] = {"raw_text": raw_text, "pages": pages}
                    else:
                        raw_text = (cached or {}).get("raw_text", "")
                        pages = (cached or {}).get("pages", [(1, raw_text)])
                else:
                    with st.spinner("📄 ファイルからテキストを抽出中...（サイズが大きいと少し時間がかかります）"):
                        if file_ext == "pdf":
                            pages = _extract_pages_from_pdf(file_bytes)
                            raw_text = "\n".join([t for _, t in pages if t])
                        elif file_ext == "docx":
                            raw_text = _extract_text_from_docx(file_bytes)
                            pages = [(1, raw_text)]
                        else:
                            raw_text = _extract_text_from_doc(file_bytes)
                            pages = [(1, raw_text)]
                    cache[file_hash] = {"raw_text": raw_text, "pages": pages}

                split_rule = st.radio(
                    "✂️ 分割ルール（PDF/Word）",
                    options=[
                        "現在（文末記号+読点で細分）",
                        "改行 または 「。」で分割",
                    ],
                    index=1,
                    horizontal=True,
                    help="分割ルールを変えると、A列（Japanese）の行数と粒度が変わります。",
                )

                with st.spinner("✂️ テキストを分割中..."):
                    segments: list[str] = []
                    segment_pages: list[int] = []
                    for page_no, page_text in pages:
                        if split_rule == "改行 または 「。」で分割":
                            segs = _split_by_newline_or_period(page_text)
                        else:
                            segs = _split_japanese_segments(page_text)
                        for seg in segs:
                            segments.append(seg)
                            segment_pages.append(page_no)

                st.caption(f"抽出文字数: {len(raw_text)} / 生成行数: {len(segments)}")
                if not segments:
                    raise ValueError("本文テキストを抽出できませんでした（空のPDF/Word、または抽出不可の形式の可能性があります）。")

                # ExcelのA列相当: Japanese (Japan)
                jp_col = "Japanese (Japan)"
                page_col = "PAGE"

                if file_ext == "pdf":
                    page_values: list[object] = segment_pages
                else:
                    # Wordにはページ概念がないため 1 を入れる
                    page_values = [1 for _ in segments]

                df = pd.DataFrame(
                    {
                        jp_col: segments,
                        page_col: page_values,
                    }
                )
                # 表示上「B列」にページを置く（後続は列名で参照するため影響なし）
                df = df[[jp_col, page_col]]

                st.success(f"✅ 文節を抽出しました: {len(df)}行")
                st.info("下の表で **日本語（A列）を編集** したり、必要なら **英語（B列）** を入力してから実行できます。")

                with st.expander("📝 抽出テキスト（プレビュー）", expanded=False):
                    st.caption("※ここはプレビューです。全文はダウンロードできます。")
                    preview_chars = 4000
                    st.text((raw_text or "")[:preview_chars])
                    st.download_button(
                        label="📥 抽出テキスト（全文）をダウンロード",
                        data=(raw_text or "").encode("utf-8"),
                        file_name=f"extracted_{file_hash[:8]}.txt",
                        mime="text/plain",
                    )

                df = st.data_editor(df, num_rows="dynamic", width="stretch")

                # 後続処理はExcel入力前提なので、一時Excelを作って差し込む
                uploaded_file = _df_to_excel_bytes(df)
                input_mode = "document"
            else:
                raise ValueError("未対応のファイル形式です（.xlsx/.xls/.pdf/.docx のみ対応）。")
            
            if file_ext in {"xlsx", "xls"}:
                st.success(f"✅ ファイル読み込み成功: {len(df)}行のデータ")
                input_mode = "excel"
            
            # データプレビュー
            # PDF/Wordでは上で data_editor が全行表示相当なので、ここはExcel入力時だけ出す（混乱防止）
            if input_mode == "excel":
                with st.expander("📊 データプレビュー（先頭10行）", expanded=True):
                    st.dataframe(df.head(10), width='stretch')
            
            # 必要な列の確認
            required_cols = ["Japanese (Japan)"]
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ 必要な列が見つかりません: {', '.join(missing_cols)}")
            else:
                st.info(f"✅ 必要な列が確認されました")
                
                # 実行ボタン
                st.markdown("---")
                st.header("🚀 実行")
                
                if not st.session_state.api_key:
                    st.warning("⚠️ サイドバーでAPIキーを入力してください")
                else:
                    if st.button("▶️ 日本語チェックを開始", type="primary", width="stretch"):
                        process_japanese_check(uploaded_file, df)
        
        except Exception as e:
            st.error(f"❌ エラー: {str(e)}")
            st.exception(e)
    
    # 結果表示セクション
    if st.session_state.processed_data is not None:
        st.markdown("---")
        st.header("📊 処理結果")
        
        result_df = st.session_state.processed_data
        
        # 統計情報（日本語チェック：可変ノード）
        total = len(result_df)
        decision_cols = [c for c in result_df.columns if c.endswith("_DECISION")]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("総行数", total)
        with col2:
            # いずれかのノードが FAIL の行
            any_fail = False
            if decision_cols:
                any_fail = (result_df[decision_cols] == "FAIL").any(axis=1)
                fail_rows = int(any_fail.sum()) if total > 0 else 0
            else:
                fail_rows = 0
            st.metric("FAIL（いずれか）", fail_rows, delta=f"{fail_rows/total*100:.1f}%" if total > 0 else "0%")
        with col3:
            # 全ノードが PASS の行（ノードが無い場合は0扱い）
            if decision_cols:
                all_pass = (result_df[decision_cols] == "PASS").all(axis=1)
                pass_rows = int(all_pass.sum()) if total > 0 else 0
            else:
                pass_rows = 0
            st.metric("PASS（全て）", pass_rows, delta=f"{pass_rows/total*100:.1f}%" if total > 0 else "0%")
        
        # 結果テーブル
        with st.expander("📋 結果詳細", expanded=True):
            st.dataframe(result_df, width='stretch')
        
        # ダウンロードボタン
        if st.session_state.output_excel is not None:
            st.download_button(
                label="📥 結果Excelをダウンロード",
                data=st.session_state.output_excel,
                file_name="Japanese_Check_Result.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )


def process_japanese_check(uploaded_file, df: pd.DataFrame):
    """日本語チェック（5プロンプト）を実行"""
    
    # 一時ファイルに保存
    temp_input_path = "temp_input.xlsx"
    temp_output_path = "temp_output.xlsx"
    
    try:
        # アップロードされたファイルを一時保存
        with open(temp_input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # 進捗バー
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        current_row = [0]  # リストでラップして参照渡し
        
        def progress_callback(row_index: int, total_rows: int):
            """進捗コールバック"""
            progress = row_index / total_rows
            progress_bar.progress(progress)
            status_text.text(f"処理中: {row_index}/{total_rows}行 ({progress*100:.1f}%)")
            current_row[0] = row_index
        
        # 処理実行
        with st.spinner("日本語チェックを実行中..."):
            # 入力Excelは既存の取り回しを踏襲しつつ、処理本体はDataFrameで実行
            in_df = pd.read_excel(temp_input_path, sheet_name="data")
            result_df = jpcheck.run_on_dataframe(
                in_df,
                api_key=st.session_state.api_key,
                model=st.session_state.model,
                progress_callback=progress_callback,
            )
            with pd.ExcelWriter(temp_output_path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="data", index=False)
        
        # 結果を読み込む
        result_df = pd.read_excel(temp_output_path, sheet_name="data")
        st.session_state.processed_data = result_df
        
        # Excelファイルをバイト列として保存
        with open(temp_output_path, "rb") as f:
            st.session_state.output_excel = f.read()
        
        progress_bar.progress(1.0)
        status_text.text("✅ 処理完了！")
        st.success("🎉 日本語チェックが完了しました！")
        
        # 一時ファイルを削除
        if os.path.exists(temp_input_path):
            os.remove(temp_input_path)
        if os.path.exists(temp_output_path):
            os.remove(temp_output_path)
    
    except Exception as e:
        st.error(f"❌ 処理中にエラーが発生しました: {str(e)}")
        st.exception(e)
        
        # 一時ファイルをクリーンアップ
        for path in [temp_input_path, temp_output_path]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass


if __name__ == "__main__":
    main()

