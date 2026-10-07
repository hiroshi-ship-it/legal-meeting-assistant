"""Claude API 呼び出し＋プロンプト組立（設計仕様書 第9節 analyze.py）。

処理の流れ（第1節アーキテクチャ）:
    契約書 / 相談内容
        → user メッセージへ整形（prompts.build_user_message）
        → 固有名詞マスキング（masking.mask_text）  ← ここまでで「送信テキスト」確定
        → Claude API へ送信（マスキング済みのみ）
        → 応答を受信し、プレースホルダを実名へ復元（表示用）

セキュリティ（第8節）:
- API キーは環境変数 ANTHROPIC_API_KEY（.env）から読み、コードに直書きしない。
- 契約書・相談内容はメモリ上でのみ扱い、ディスクに保存しない。
- 本文（契約書・相談内容・応答）をログに出力しない。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from . import prompts
from .masking import MaskingResult, SessionMasker, mask_text

# 既定モデル。設計方針に従い Claude Opus 4.8 を使用（環境変数で上書き可）。
DEFAULT_MODEL = "claude-opus-4-8"

# 出力上限。内部メモは簡潔だが、思考トークンも含むため余裕をもたせる。
# 大きめの max_tokens では SDK のタイムアウト回避のためストリーミングが必須。
MAX_TOKENS = 16000


class AnalysisError(Exception):
    """論点抽出処理に失敗したことを表す例外（UI 側で表示する）。"""


@dataclass
class PreparedRequest:
    """API 送信直前の状態。マスキング確認トグルでの表示に使う。

    Attributes:
        masked_user_message: 実際に API へ送られるマスキング済みテキスト全体。
        masking:             復元テーブルを含むマスキング結果。
    """

    masked_user_message: str
    masking: MaskingResult


@dataclass
class AnalysisResult:
    """論点抽出の最終結果。

    Attributes:
        output:           復元済み（プレースホルダ→実名）の表示用テキスト。
        masked_request:   実際に送信したマスキング済みテキスト。
        masked_response:  復元前のモデル出力（追い質問チャットの継続に使う）。
        contract_block:   マスキング済み契約書ブロック（チャット継続の文脈に使う）。
        transcript_block: マスキング済み相談内容ブロック（同上）。
    """

    output: str
    masked_request: str
    masked_response: str
    contract_block: str = ""
    transcript_block: str = ""


def prepare_request(
    contract_text: str,
    consultation_text: str,
    round_money: bool = False,
) -> PreparedRequest:
    """契約書・相談内容から、API に送るマスキング済みテキストを組み立てる。

    UI はこの結果を「マスキング確認トグル」で送信前に表示できる。
    """
    user_message = prompts.build_user_message(contract_text, consultation_text)
    masking = mask_text(user_message, round_money=round_money)
    return PreparedRequest(masked_user_message=masking.masked_text, masking=masking)


def analyze(
    contract_text: str,
    consultation_text: str,
    round_money: bool = False,
) -> AnalysisResult:
    """論点抽出を実行し、復元済みの結果を返す。

    Raises:
        AnalysisError: API キー未設定・通信失敗・SDK 未導入など。
    """
    prepared = prepare_request(contract_text, consultation_text, round_money)
    masked_response = _call_claude(prepared.masked_user_message)
    output = prepared.masking.restore(masked_response)
    return AnalysisResult(
        output=output,
        masked_request=prepared.masked_user_message,
        masked_response=masked_response,
    )


# ---------------------------------------------------------------------------
# フェーズ2：セッション持続マスキング＋プロンプトキャッシュ対応の確定分析
# ---------------------------------------------------------------------------

def build_masked_blocks(
    masker: SessionMasker,
    contract_text: str,
    transcript_text: str,
    round_money: bool = False,
) -> tuple[str, str]:
    """契約書・相談内容を、同一セッションマスカーでマスキングして2ブロックに整形する。

    送信前プレビュー（マスキング確認トグル）と analyze_final で共用する。
    契約書を先にマスキングするため、契約書側のプレースホルダ割当が安定し、
    送信プレフィクス（system＋契約書）が変わらずプロンプトキャッシュが効く。

    Returns:
        (契約書ブロック, 相談内容ブロック) のテキスト。
    """
    masked_contract = (
        masker.mask(contract_text, round_money=round_money).masked_text
        if contract_text.strip()
        else ""
    )
    masked_transcript = masker.mask(transcript_text, round_money=round_money).masked_text

    contract_block = "【契約書】\n" + (masked_contract.strip() or "（契約書なし）")
    transcript_block = "【相談内容】\n" + (masked_transcript.strip() or "（相談内容の記載なし）")
    return contract_block, transcript_block


def analyze_final(
    masker: SessionMasker,
    contract_text: str,
    transcript_text: str,
    round_money: bool = False,
) -> AnalysisResult:
    """面談中に確定分析を行う（高精度モデル・第5節フルフォーマット）。

    プロンプトキャッシュ：契約書ブロックに cache_control を付け、system＋契約書を
    安定プレフィクスとしてキャッシュする。揮発する相談内容は境界より後ろに置く。

    Raises:
        AnalysisError: API キー未設定・通信失敗など。
    """
    contract_block, transcript_block = build_masked_blocks(
        masker, contract_text, transcript_text, round_money
    )
    user_content = [
        # 安定プレフィクス（契約書）。ここまで（system＋契約書）をキャッシュ。
        {"type": "text", "text": contract_block, "cache_control": {"type": "ephemeral"}},
        # 揮発部（相談内容）はキャッシュ境界より後ろ。
        {"type": "text", "text": transcript_block},
    ]

    masked_response = _stream_complete(prompts.SYSTEM_PROMPT, user_content, _model_name())
    output = masker.restore(masked_response)
    return AnalysisResult(
        output=output,
        masked_request=f"{contract_block}\n\n{transcript_block}",
        masked_response=masked_response,
        contract_block=contract_block,
        transcript_block=transcript_block,
    )


def chat_followup(
    masker: SessionMasker,
    contract_block: str,
    transcript_block: str,
    history: list[dict],
    user_message: str,
    round_money: bool = False,
) -> tuple[str, str, str]:
    """確定論点に紐づく追加質問に答える（会話継続）。

    Args:
        masker:           面談共通のセッションマスカー。
        contract_block:   マスキング済み契約書ブロック（確定時のもの）。
        transcript_block: マスキング済み相談内容ブロック（確定時のもの）。
        history:          これまでの会話（各 {"role", "masked"}）。先頭は確定論点（assistant）。
        user_message:     新しい追加質問（生テキスト）。

    Returns:
        (masked_user, masked_reply, reply_display)
        masked_user は履歴保存用、reply_display は画面表示用（復元済み）。

    Raises:
        AnalysisError: API キー未設定・通信失敗など。
    """
    masked_user = masker.mask(user_message, round_money=round_money).masked_text

    # 最初のユーザーターン（契約書＋相談内容）を再構成し、以降の会話を続ける。
    messages: list[dict] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": contract_block, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": transcript_block},
            ],
        }
    ]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["masked"]})
    messages.append({"role": "user", "content": masked_user})

    masked_reply = _stream_messages(
        prompts.CHAT_SYSTEM_PROMPT, messages, _model_name(), effort="medium"
    )
    reply_display = masker.restore(masked_reply)
    return masked_user, masked_reply, reply_display


def _stream_complete(system_text: str, user_content: list, model: str) -> str:
    """system＋単一 user ターン（content blocks）を送る薄いラッパ。"""
    return _stream_messages(system_text, [{"role": "user", "content": user_content}], model)


def _stream_messages(
    system_text: str, messages: list, model: str, effort: str = "high"
) -> str:
    """system＋任意の messages 列を送り、本文テキストを返す（ストリーミング）。"""
    client = _get_client()
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise AnalysisError("anthropic SDK が未インストールです。") from exc

    try:
        with client.messages.stream(
            model=model,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            system=system_text,
            messages=messages,
        ) as stream:
            message = stream.get_final_message()
    except anthropic.APIError as exc:
        raise AnalysisError(f"Claude API エラー: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise AnalysisError(f"想定外のエラーが発生しました: {exc}") from exc

    if message.stop_reason == "refusal":
        raise AnalysisError(
            "モデルが安全性の理由で応答を拒否しました。入力内容をご確認ください。"
        )
    text_parts = [block.text for block in message.content if block.type == "text"]
    output = "".join(text_parts).strip()
    if not output:
        raise AnalysisError("モデルから空の応答が返りました。再度お試しください。")
    return output


def _get_client():
    """環境変数から API キーを読み、Anthropic クライアントを生成する。"""
    try:
        from dotenv import load_dotenv

        load_dotenv()  # .env を読み込む（既に環境にあれば上書きしない）
    except ImportError:
        pass  # python-dotenv 任意。環境変数が直接設定されていれば不要。

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise AnalysisError(
            "ANTHROPIC_API_KEY が設定されていません。"
            ".env を作成し API キーを記入してください（.env.example 参照）。"
        )

    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise AnalysisError(
            "anthropic SDK が未インストールです。"
            "`pip install -r requirements.txt` を実行してください。"
        ) from exc

    return anthropic.Anthropic(api_key=api_key)


def _model_name() -> str:
    return os.environ.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL


def _call_claude(masked_user_message: str) -> str:
    """マスキング済みテキストを Claude へ送り、本文テキストを返す。

    ストリーミングで受信して長文・タイムアウトに備え、最終メッセージを取得する。
    """
    client = _get_client()

    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise AnalysisError("anthropic SDK が未インストールです。") from exc

    try:
        with client.messages.stream(
            model=_model_name(),
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},  # 法的推論のため適応的思考を有効化
            output_config={"effort": "high"},
            system=prompts.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": masked_user_message}],
        ) as stream:
            message = stream.get_final_message()
    except anthropic.APIError as exc:
        # 例外メッセージに本文は含めない（第8節：本文をログ/画面に流さない）。
        raise AnalysisError(f"Claude API エラー: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise AnalysisError(f"想定外のエラーが発生しました: {exc}") from exc

    if message.stop_reason == "refusal":
        raise AnalysisError(
            "モデルが安全性の理由で応答を拒否しました。入力内容をご確認ください。"
        )

    text_parts = [block.text for block in message.content if block.type == "text"]
    output = "".join(text_parts).strip()
    if not output:
        raise AnalysisError("モデルから空の応答が返りました。再度お試しください。")
    return output
