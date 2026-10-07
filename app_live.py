"""フェーズ2 ステップ2b — ライブ文字起こし＋論点抽出（手動確定・非ブロッキング）。

面談中の会話をローカルで文字起こしし（2a）、誤認識を編集欄で修正・追記したうえで、
要所で［論点を確定］を押すと、その時点の会話＋契約書から論点メモを出す（2b）。
論点確定はバックグラウンド実行なので録音は止まらず、会話の途中で何度でも押せる。

起動:
    streamlit run app_live.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="法律相談 ライブ論点抽出", page_icon="⚖️", layout="centered")


# ---------------------------------------------------------------------------
# ヘルパ
# ---------------------------------------------------------------------------

def _list_devices() -> tuple[list[tuple[int, str]], str | None]:
    try:
        from realtime.audio import list_input_devices

        return list_input_devices(), None
    except Exception as exc:  # noqa: BLE001
        return [], (
            f"音声デバイスを取得できません: {exc}"
            "（sounddevice 未導入か、マイク権限の問題の可能性があります）"
        )


def _fmt_time(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _get_masker():
    if "masker" not in st.session_state:
        from core.masking import SessionMasker

        st.session_state["masker"] = SessionMasker()
    return st.session_state["masker"]


def _get_runner():
    if "runner" not in st.session_state:
        from realtime.analysis import AnalysisRunner

        st.session_state["runner"] = AnalysisRunner()
    return st.session_state["runner"]


def _import_new_segments() -> int:
    """未取込の確定セグメントを編集欄（edit_transcript）の末尾へ追記する。

    既存の編集内容（ユーザーの修正）は壊さず、新しい発言だけを末尾に足す。
    ウィジェット生成より前（main 冒頭）で呼ぶこと。
    """
    session = st.session_state.get("live_session")
    if session is None:
        return 0
    segments = session.store.segments()
    last = st.session_state.get("imported_upto", -1)
    new = [s for s in segments if s.id > last]
    if not new:
        return 0
    text = "\n".join(s.text for s in new)
    current = st.session_state.get("edit_transcript", "")
    sep = "\n" if current.strip() else ""
    st.session_state["edit_transcript"] = current + sep + text
    st.session_state["imported_upto"] = max(s.id for s in new)
    return len(new)


def _contract_input() -> str:
    st.subheader("契約書（任意）")
    tab_upload, tab_paste = st.tabs(["ファイルをアップロード", "テキストを貼り付け"])
    text = ""
    with tab_upload:
        uploaded = st.file_uploader(
            "PDF / Word(.docx)", type=["pdf", "docx"], key="live_contract_file"
        )
        if uploaded is not None:
            from core.extract import ExtractionError, extract_text

            try:
                text = extract_text(uploaded.getvalue(), uploaded.name)
                st.success(f"抽出完了：{uploaded.name}（{len(text):,} 文字）")
            except ExtractionError as exc:
                st.error(str(exc))
    with tab_paste:
        pasted = st.text_area(
            "契約書テキスト", height=120, key="live_contract_paste",
            placeholder="契約書の本文をここに貼り付け…",
        )
        if not text and pasted.strip():
            text = pasted
    return text


@st.fragment(run_every="1s")
def _render_live(session) -> None:
    """ライブ文字起こし（読み取り専用・1秒ごと自動更新）。"""
    if session is None:
        st.info("「録音開始」を押すと、ここに会話が流れます。")
        return

    for message in session.errors.messages():
        st.error(message)

    segments = session.store.segments()
    pending = session.pending

    with st.container(height=220, border=True):
        if segments:
            st.text("\n".join(f"[{_fmt_time(s.t_start)}] {s.text}" for s in segments))
        elif session.running:
            st.caption("（待機中… 短めに区切って話してみてください）")
        else:
            st.caption("（文字起こしはまだありません）")

    status = "🔴 録音中" if session.running else "⏸ 停止中"
    status += f"　・　確定 {len(segments)} 件"
    if pending:
        status += f"　・　認識中… {pending} 件待ち"
    st.caption(status)


def _transcript_editor() -> str:
    """ライブ表示＋編集可能な文字起こし欄。編集欄の内容を分析に使う。"""
    st.subheader("文字起こし（リアルタイム）")
    _render_live(st.session_state.get("live_session"))

    st.caption(
        "↓ **分析に使う文字起こし**。録音が進むと自動で追記されます。"
        "誤認識の修正や、抜けた発言の追記を自由に行えます。"
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 最新の発言を取り込む", use_container_width=True):
            st.toast("最新の発言を取り込みました", icon="🔄")
    with col2:
        if st.button("🗑 編集欄をクリア", use_container_width=True):
            st.session_state["edit_transcript"] = ""

    return st.text_area(
        "編集用トランスクリプト", key="edit_transcript", height=220,
        placeholder="録音した会話がここに入ります（自由に修正・追記できます）",
    )


def _controls(device_id: int | None) -> None:
    session = st.session_state.get("live_session")
    running = bool(session and session.running)

    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("● 録音開始", type="primary", disabled=running, use_container_width=True):
            from core.masking import SessionMasker
            from realtime.analysis import AnalysisRunner
            from realtime.session import LiveSession

            old_runner = st.session_state.get("runner")
            if old_runner is not None:
                old_runner.stop()

            new_session = LiveSession(device=device_id)
            new_session.start()
            st.session_state["live_session"] = new_session
            st.session_state["masker"] = SessionMasker()
            st.session_state["runner"] = AnalysisRunner()
            # 新しい面談：編集欄もリセット。
            st.session_state["edit_transcript"] = ""
            st.session_state["imported_upto"] = -1
            st.rerun()
    with col_stop:
        if st.button("■ 停止", disabled=not running, use_container_width=True):
            session.stop()
            st.rerun()


def _confirm_button(contract_text: str, round_money: bool) -> None:
    """［論点を確定］。編集欄の内容をバックグラウンド分析へ投入（即座に戻る）。"""
    st.subheader("論点抽出")

    if st.button("⚖️ 論点を確定（録音中でもOK・何度でも）", type="primary", use_container_width=True):
        transcript = st.session_state.get("edit_transcript", "")
        if not transcript.strip():
            st.warning("分析する文字起こしがありません。少し話す／編集欄に入力してから押してください。")
        else:
            runner = _get_runner()
            masker = _get_masker()
            runner.submit(masker, contract_text, transcript, round_money=round_money)
            st.toast("論点を分析中…（録音は止まりません）", icon="⚖️")


@st.fragment(run_every="1s")
def _render_results() -> None:
    """確定論点を自動更新で表示（バックグラウンド分析の完了を反映）。"""
    runner = st.session_state.get("runner")
    if runner is None:
        st.caption("（録音を開始し「論点を確定」を押すと、ここに論点が出ます）")
        return

    confirmed, errors, in_progress = runner.store.snapshot()

    if in_progress:
        st.info(f"🔄 分析中… {in_progress} 件（できた順に下へ追記されます）")
    for message in errors:
        st.error(message)

    if confirmed:
        st.caption(f"確定論点（新しい順・{len(confirmed)} 件）")
        active = st.session_state.get("active_chat")
        for item in confirmed:
            st.markdown(f"**🕒 {item['time']}**")
            st.markdown(item["text"])
            n_followups = max(0, len(item["history"]) - 1)
            label = "💬 追加質問を開く" if active != item["id"] else "💬 追加質問（表示中）"
            if n_followups:
                label += f"（{n_followups // 2} 往復）"
            if st.button(label, key=f"open_chat_{item['id']}", use_container_width=True):
                st.session_state["active_chat"] = item["id"]
                st.rerun()
            st.divider()
    elif not in_progress:
        st.caption("（まだ確定論点はありません）")


def _chat_panel() -> None:
    """選択中の確定論点に対する追加質問チャット（自動更新しない領域）。

    入力欄が 1 秒更新で乱れないよう、_render_results（自動更新）とは分離する。
    """
    item_id = st.session_state.get("active_chat")
    if item_id is None:
        return
    runner = st.session_state.get("runner")
    if runner is None:
        return
    item = runner.store.get(item_id)
    if item is None:
        st.session_state.pop("active_chat", None)
        return

    st.divider()
    head_col, close_col = st.columns([4, 1])
    with head_col:
        st.subheader("💬 この論点に追加質問")
    with close_col:
        if st.button("閉じる", use_container_width=True):
            st.session_state.pop("active_chat", None)
            st.rerun()

    st.caption(f"対象論点（{item['time']}）への内部的な壁打ち。質問もマスキングして送信されます。")

    # これまでの会話（先頭の確定論点は上に表示済みなので 1 件目以降）。
    for turn in item["history"][1:]:
        with st.chat_message("user" if turn["role"] == "user" else "assistant"):
            st.markdown(turn["display"])

    with st.form(key=f"chat_form_{item_id}", clear_on_submit=True):
        question = st.text_input(
            "追加質問", label_visibility="collapsed",
            placeholder="例：違約金の相場は？ 修正案の文言を提案して。",
        )
        sent = st.form_submit_button("送信", use_container_width=True)

    if sent and question.strip():
        from core.analyze import AnalysisError, chat_followup

        masker = _get_masker()
        try:
            with st.spinner("回答を生成中…"):
                masked_user, masked_reply, reply = chat_followup(
                    masker, item["contract_block"], item["transcript_block"],
                    item["history"], question,
                )
        except AnalysisError as exc:
            st.error(str(exc))
        else:
            runner.store.append_chat(
                item_id,
                {"role": "user", "masked": masked_user, "display": question},
                {"role": "assistant", "masked": masked_reply, "display": reply},
            )
            st.rerun()


def _masking_preview(contract_text: str, round_money: bool) -> None:
    with st.expander("🔍 マスキング確認（API に送信される内容）"):
        st.caption(
            "Claude へは下記のマスキング済みテキストだけが送られます。"
            "固有名詞はプレースホルダに置換され、結果表示時に実名へ復元されます。"
        )
        transcript = st.session_state.get("edit_transcript", "")
        if not (contract_text.strip() or transcript.strip()):
            st.info("契約書または文字起こしがあると、送信前テキストを確認できます。")
            return

        from core.analyze import build_masked_blocks

        masker = _get_masker()
        contract_block, transcript_block = build_masked_blocks(
            masker, contract_text, transcript, round_money=round_money
        )
        with st.container(height=220, border=True):
            st.text(f"{contract_block}\n\n{transcript_block}")
        if masker.table:
            st.caption(f"置換テーブル（{len(masker.table)} 件）")
            st.table(
                {
                    "プレースホルダ": list(masker.table.keys()),
                    "元の名称": list(masker.table.values()),
                }
            )


# ---------------------------------------------------------------------------
# 画面
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("⚖️ 法律相談 ライブ論点抽出（フェーズ2 / 2b）")
    st.caption(
        "面談の会話をローカルで文字起こしし、要所で論点を確定して口頭回答メモを得ます。"
        "（音声は外部送信されません。Claude へはマスキング済みテキストのみ）"
    )

    contract_text = _contract_input()

    st.divider()
    st.subheader("録音")
    devices, device_error = _list_devices()
    if device_error:
        st.error(device_error)
    options = {f"[{idx}] {name}": idx for idx, name in devices}
    selected = st.selectbox("入力デバイス", list(options.keys())) if options else None
    device_id = options.get(selected) if selected else None
    _controls(device_id)

    # 編集欄に最新の発言を取り込む（ウィジェット生成前に実行）。
    _import_new_segments()

    st.divider()
    _transcript_editor()

    round_money = st.checkbox(
        "金額を桁丸めして送信する（任意）", value=False, key="live_round_money",
        help="金額・日付は既定では残します。丸めたい場合のみオン。",
    )

    st.divider()
    _confirm_button(contract_text, round_money)
    _render_results()

    # チャットパネルは自動更新領域の外で描画（入力欄が乱れないように）。
    _chat_panel()

    st.divider()
    _masking_preview(contract_text, round_money)


if __name__ == "__main__":
    main()
