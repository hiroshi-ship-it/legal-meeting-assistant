"""法律相談リアルタイム論点抽出アプリ — Streamlit UI（設計仕様書 第4節）。

単一画面の構成（上から）:
  1. 契約書入力エリア（タブ：ファイルアップロード／テキスト貼り付け）
  2. 相談内容入力エリア（複数行テキスト）
  3. 実行ボタン「論点を抽出」
  4. 結果表示エリア（第5節フォーマット）
  5. マスキング確認トグル（送信前テキストのプレビュー）

起動:
    streamlit run app.py

セキュリティ（第8節）:
- 入力はセッション内（メモリ）でのみ保持し、ディスクへ恒久保存しない。
- 本文をログに出力しない。
"""

from __future__ import annotations

import streamlit as st

from core.analyze import AnalysisError, analyze, prepare_request
from core.extract import ExtractionError, extract_text


st.set_page_config(page_title="法律相談 論点抽出", page_icon="⚖️", layout="centered")


def _get_contract_text() -> str:
    """契約書入力エリア（タブ切替）を描画し、抽出済みテキストを返す。"""
    st.subheader("1. 契約書")
    st.caption("契約書なしでも進められます。")

    tab_upload, tab_paste = st.tabs(["ファイルをアップロード", "テキストを貼り付け"])

    contract_text = ""

    with tab_upload:
        uploaded = st.file_uploader(
            "PDF または Word(.docx) を選択",
            type=["pdf", "docx"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            try:
                # バイト列で受け取り、ディスクに保存せず抽出する。
                contract_text = extract_text(uploaded.getvalue(), uploaded.name)
                st.success(f"抽出完了：{uploaded.name}（{len(contract_text):,} 文字）")
                with st.expander("抽出テキストを確認"):
                    st.text(contract_text)
            except ExtractionError as exc:
                st.error(str(exc))

    with tab_paste:
        pasted = st.text_area(
            "契約書テキストを貼り付け",
            height=200,
            placeholder="契約書の本文をここに貼り付け…",
            key="contract_paste",
        )
        # アップロードが無ければ貼り付けテキストを採用。
        if not contract_text and pasted.strip():
            contract_text = pasted

    return contract_text


def _get_consultation_text() -> str:
    """相談内容入力エリアを描画し、入力テキストを返す。"""
    st.subheader("2. 相談内容")
    return st.text_area(
        "会議メモ／文字起こしを貼り付け",
        height=200,
        placeholder="相談の発言・メモをここに貼り付け…",
        key="consultation",
    )


def _render_masking_preview(contract_text: str, consultation_text: str, round_money: bool) -> None:
    """マスキング確認トグル（第4節5・第7節）。送信前テキストを表示する。"""
    st.subheader("マスキング確認（送信前プレビュー）")
    st.caption(
        "API へは下記の「マスキング済みテキスト」だけが送信されます。"
        "固有名詞はプレースホルダに置換され、結果表示時に実名へ復元されます。"
    )
    if not (contract_text.strip() or consultation_text.strip()):
        st.info("契約書または相談内容を入力すると、送信前テキストを確認できます。")
        return

    prepared = prepare_request(contract_text, consultation_text, round_money=round_money)
    st.text_area(
        "実際に送信されるマスキング済みテキスト",
        value=prepared.masked_user_message,
        height=240,
        disabled=True,
    )
    if prepared.masking.table:
        with st.expander(f"置換テーブル（{len(prepared.masking.table)} 件）"):
            st.table(
                {
                    "プレースホルダ": list(prepared.masking.table.keys()),
                    "元の名称": list(prepared.masking.table.values()),
                }
            )
    else:
        st.caption("（マスキング対象の固有名詞は検出されませんでした）")


def main() -> None:
    st.title("⚖️ 法律相談 リアルタイム論点抽出")
    st.caption(
        "会議メモと契約書から、その場で法的論点・結論・根拠を内部メモとして出力します。"
        "（本人の口頭回答用メモ。対外文書ではありません）"
    )

    contract_text = _get_contract_text()
    consultation_text = _get_consultation_text()

    round_money = st.checkbox(
        "金額を桁丸めして送信する（任意）",
        value=False,
        help="金額・日付は既定では残します。丸めたい場合のみオンにしてください。",
    )

    st.divider()
    run = st.button("論点を抽出", type="primary", use_container_width=True)

    if run:
        if not consultation_text.strip():
            st.warning("相談内容を入力してください。")
        else:
            with st.spinner("論点を抽出しています…"):
                try:
                    result = analyze(
                        contract_text, consultation_text, round_money=round_money
                    )
                except AnalysisError as exc:
                    st.error(str(exc))
                else:
                    st.subheader("3. 抽出結果")
                    st.markdown(result.output)
                    # 結果をセッションに保持（再描画で消えないように）。
                    st.session_state["last_result"] = result.output
    elif "last_result" in st.session_state:
        # 直近の結果を再表示（トグル操作などの再描画時）。
        st.subheader("3. 抽出結果")
        st.markdown(st.session_state["last_result"])

    st.divider()
    with st.expander("🔍 マスキング確認（送信前テキストを見る）"):
        _render_masking_preview(contract_text, consultation_text, round_money)


if __name__ == "__main__":
    main()
