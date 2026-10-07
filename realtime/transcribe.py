"""ローカル文字起こし（フェーズ2 ステップ2a）。

mlx-whisper（Apple Silicon 最適化）でローカル認識する。音声は外部送信しない
（第10節セキュリティ要件）。実装は差し替え可能なインターフェースとし、
将来 whisper.cpp 等へ切り替えられるようにしている（第4.1節）。

Whisper は無音・雑音区間で「幻覚（ハルシネーション）」を起こしやすい:
  - 同じ語の繰り返しループ（例：好き都有好き都有…）
  - 無音への作話（例：ご視聴ありがとうございました。＝学習データ由来の定型句）
これらを (a) Whisper の抑制パラメータ、(b) 後処理フィルタ で抑える。
"""

from __future__ import annotations

import os
import zlib

import numpy as np

# 既定モデル。速度重視で large-v3 turbo を起点に検証する想定。
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"

# これ未満のピーク振幅は near-silence とみなし、認識に回さない（作話の元）。
SILENCE_PEAK = 0.005


def _min_rms() -> float:
    """実発話とみなす最小 RMS（実効音量）。これ未満は沈黙・雑音として除外。

    無音区間の作話（「おやすみなさい」等）を、認識前にまとめて防ぐためのゲート。
    声が小さく取りこぼす場合は REALTIME_MIN_RMS を下げる（例 0.004）。
    """
    try:
        return float(os.environ.get("REALTIME_MIN_RMS", "0.008"))
    except ValueError:
        return 0.008

# 無音への作話で頻出する定型句。完全一致（句読点除去後）で破棄する。
# 「ありがとうございました」単体は正当な発話なので対象にしない。
_DEFAULT_DROP_PHRASES = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "最後までご視聴いただきありがとうございました",
    "チャンネル登録お願いします",
    "次回もお楽しみに",
    "次回予告",
    "おやすみなさい",
    "おわり",
    "へへ",
    "ふふ",
    "はは",
}

# 部分一致でも破棄する作話パターン（YouTube 字幕由来や initial_prompt の echo）。
# 実際の法律相談では出ない句なので、含まれていればセグメントごと破棄する。
_DROP_SUBSTRINGS = (
    "ご視聴ありがとう",
    "ご視聴いただき",
    "動画でお会いしましょう",   # 「次の/次回の動画でお会いしましょう」両対応
    "チャンネル登録",
    "おやすみなさい",
    "次回予告",
    "法律相談ミーティングの会話",  # initial_prompt の echo
)


class TranscribeError(Exception):
    """文字起こしに関する例外。"""


class MlxWhisperTranscriber:
    """mlx-whisper による文字起こし。"""

    def __init__(
        self,
        model: str | None = None,
        language: str = "ja",
        hotwords: list[str] | None = None,
    ) -> None:
        # import を __init__ で行い、未導入を早期に検知する。
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise TranscribeError(
                "mlx-whisper が未インストールです。"
                "`pip install -r requirements.txt` を実行してください"
                "（Apple Silicon 専用）。"
            ) from exc

        self._model = model or os.environ.get("REALTIME_WHISPER_MODEL", "").strip() or DEFAULT_MODEL
        self._language = language
        self._initial_prompt = _build_initial_prompt(hotwords)

    def transcribe(self, audio: np.ndarray, samplerate: int = 16000) -> str:
        """float32/16kHz の音声を受け取り、認識テキストを返す（幻覚は除去）。"""
        import mlx_whisper

        audio = np.asarray(audio, dtype=np.float32)
        # near-silence・低音量（実発話でない）は幻覚の元なので認識に回さない。
        if audio.size == 0:
            return ""
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
        if peak < SILENCE_PEAK or rms < _min_rms():
            return ""

        try:
            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self._model,
                language=self._language,
                initial_prompt=self._initial_prompt or None,
                # --- 幻覚抑制パラメータ ---
                condition_on_previous_text=False,   # 直前テキストへの引きずられ＝繰り返しを防ぐ
                no_speech_threshold=0.6,             # 無音判定を効かせる
                logprob_threshold=-1.0,              # 低信頼セグメントを捨てる
                compression_ratio_threshold=2.4,     # 繰り返し（高圧縮率）を検出して再試行
            )
        except Exception as exc:  # noqa: BLE001 - モデル読込・推論の各種例外
            raise TranscribeError(f"文字起こしに失敗しました: {exc}") from exc

        return _clean_text(str(result.get("text", "")))


def _build_initial_prompt(hotwords: list[str] | None) -> str:
    """initial_prompt を組み立てる。

    既定では空（None 相当）にする。汎用的な前置き文（「以下は…会話です」等）は
    Whisper が出力へ echo してハルシネーション化したり、認識を歪めるため使わない。
    ホットワード（固有の専門用語）が与えられたときのみ、語の列挙を最小限渡す。
    """
    if not hotwords:
        return ""
    terms = "、".join(h for h in hotwords if h.strip())
    return f"用語：{terms}。" if terms else ""


# --- 後処理フィルタ（幻覚除去）---

def _drop_phrases() -> set[str]:
    extra = os.environ.get("REALTIME_DROP_PHRASES", "")
    phrases = set(_DEFAULT_DROP_PHRASES)
    for p in extra.split(","):
        p = p.strip()
        if p:
            phrases.add(p)
    return phrases


def _normalize(text: str) -> str:
    """比較用に句読点・空白を除いた文字列を返す。"""
    return text.strip().strip("。、．，.!?！？ 　").replace(" ", "").replace("　", "")


def _is_degenerate(text: str) -> bool:
    """繰り返しループ等の病的出力なら True。"""
    s = "".join(text.split())
    if not s:
        return True
    # 1 種類の文字の繰り返し（例：ままままま）。
    if len(s) >= 4 and len(set(s)) == 1:
        return True
    # 短くても 2 種類以下の文字の繰り返しは病的（例：好き好き好き…）。
    if len(s) >= 6 and len(set(s)) <= 2:
        return True
    if len(s) >= 12:
        # 文字の多様性が極端に低い（例：好き都有好き都有…）。
        if len(set(s)) / len(s) < 0.35:
            return True
        # 圧縮率が高い＝繰り返しが多い。
        try:
            raw = s.encode("utf-8")
            ratio = len(raw) / max(1, len(zlib.compress(raw)))
            if ratio > 4.0:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _clean_text(text: str) -> str:
    """認識テキストから幻覚を除去する。問題があれば空文字を返す。"""
    t = text.strip()
    if not t:
        return ""
    if _is_degenerate(t):
        return ""
    if _normalize(t) in _drop_phrases():
        return ""
    for sub in _DROP_SUBSTRINGS:
        if sub in t:
            return ""
    return t


def create_transcriber(hotwords: list[str] | None = None) -> MlxWhisperTranscriber:
    """文字起こし実装を生成する（既定は mlx-whisper）。

    Raises:
        TranscribeError: mlx-whisper 未導入など。
    """
    return MlxWhisperTranscriber(hotwords=hotwords)
