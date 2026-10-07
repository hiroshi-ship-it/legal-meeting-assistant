"""無音検出と発話セグメントの区切り（フェーズ2 ステップ2a）。

Whisper は本来「録り終えた音声」を一括認識する非ストリーミング型。
VAD（音声区間検出）で発話のかたまりに区切り、かたまり単位で認識することで
リアルタイム感を作る（設計仕様書 第4.2節）。

VAD バックエンドは差し替え可能:
  - WebrtcVad : 軽量・torch 不要（既定）
  - EnergyVad : 依存ゼロのフォールバック（RMS しきい値）
  - （任意）silero-vad を使う場合は backend を追加実装する
"""

from __future__ import annotations

import os

import numpy as np


class EnergyVad:
    """RMS（音量）しきい値による最小限の VAD。依存ライブラリ不要。"""

    def __init__(self, samplerate: int = 16000, frame_ms: int = 30, threshold: float = 0.01) -> None:
        self.frame_samples = int(samplerate * frame_ms / 1000)
        self._threshold = threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        if frame.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(frame.astype(np.float64)))))
        return rms >= self._threshold


class WebrtcVad:
    """webrtcvad による VAD。フレームは 10/20/30ms の 16bit PCM が必要。"""

    def __init__(self, samplerate: int = 16000, frame_ms: int = 30, aggressiveness: int = 2) -> None:
        import webrtcvad  # 遅延 import（未導入環境でもモジュールは読める）

        if frame_ms not in (10, 20, 30):
            frame_ms = 30
        self._vad = webrtcvad.Vad(aggressiveness)
        self._samplerate = samplerate
        self.frame_samples = int(samplerate * frame_ms / 1000)

    def is_speech(self, frame: np.ndarray) -> bool:
        if frame.size != self.frame_samples:
            return False
        pcm16 = (np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        return self._vad.is_speech(pcm16, self._samplerate)


def create_vad_backend(samplerate: int = 16000):
    """利用可能な VAD バックエンドを返す。

    既定は webrtcvad（aggressiveness=3＝最も厳しく、無音・雑音を話声と誤判定しにくい）。
    REALTIME_VAD_AGGRESSIVENESS（0〜3）で調整可能。
    未導入、または REALTIME_VAD=energy のときは EnergyVad。
    """
    prefer = os.environ.get("REALTIME_VAD", "").strip().lower()
    if prefer == "energy":
        return EnergyVad(samplerate=samplerate)
    # aggressiveness は 0〜3。高いほど無音判定が厳しく＝発話の小さな間で分断しやすい。
    # 既定 2（やや寛容）で早すぎる分断を抑える。雑音が多い環境では 3 に上げる。
    try:
        aggressiveness = int(os.environ.get("REALTIME_VAD_AGGRESSIVENESS", "2"))
    except ValueError:
        aggressiveness = 2
    try:
        return WebrtcVad(samplerate=samplerate, aggressiveness=aggressiveness)
    except Exception:  # noqa: BLE001 - webrtcvad 未導入など
        return EnergyVad(samplerate=samplerate)


class SpeechSegmenter:
    """フレーム列を受け取り、発話のかたまり（np.ndarray）を切り出す。

    状態機械:
      - 発話開始（voiced）→ フレームを蓄積
      - 末尾に一定長の無音（silence_ms）→ セグメント確定
      - セグメントが長すぎる（max_segment_ms）→ 強制確定（応答性維持）
      - 発話量が min_speech_ms 未満のかたまりはノイズとして破棄
    """

    def __init__(
        self,
        backend,
        samplerate: int = 16000,
        silence_ms: int = 700,
        min_speech_ms: int = 300,
        max_segment_ms: int = 15000,
    ) -> None:
        self._backend = backend
        self._samplerate = samplerate
        self._frame_samples = int(backend.frame_samples)
        frame_ms = 1000.0 * self._frame_samples / samplerate
        self._silence_frames = max(1, int(silence_ms / frame_ms))
        self._min_speech_frames = max(1, int(min_speech_ms / frame_ms))
        self._max_frames = max(1, int(max_segment_ms / frame_ms))

        self._buf = np.empty(0, dtype=np.float32)
        self._current: list[np.ndarray] = []
        self._speech_count = 0
        self._trailing_silence = 0
        self._in_speech = False

    def process_chunk(self, chunk: np.ndarray) -> list[np.ndarray]:
        """任意長のチャンクを取り込み、確定したセグメントの一覧を返す。"""
        segments: list[np.ndarray] = []
        self._buf = (
            np.concatenate([self._buf, chunk]) if self._buf.size else np.asarray(chunk, dtype=np.float32)
        )
        while self._buf.size >= self._frame_samples:
            frame = self._buf[: self._frame_samples]
            self._buf = self._buf[self._frame_samples :]
            seg = self._feed_frame(frame)
            if seg is not None:
                segments.append(seg)
        return segments

    def _feed_frame(self, frame: np.ndarray) -> np.ndarray | None:
        voiced = self._backend.is_speech(frame)
        if voiced:
            self._in_speech = True
            self._current.append(frame)
            self._speech_count += 1
            self._trailing_silence = 0
        elif self._in_speech:
            # 発話中の無音：末尾に少し含めつつ無音カウント。
            self._current.append(frame)
            self._trailing_silence += 1
            if self._trailing_silence >= self._silence_frames:
                return self._finalize()
        # 発話前の無音は無視（リードを切り捨てる）。

        if self._in_speech and len(self._current) >= self._max_frames:
            return self._finalize()
        return None

    def _finalize(self) -> np.ndarray | None:
        seg: np.ndarray | None = None
        if self._speech_count >= self._min_speech_frames and self._current:
            seg = np.concatenate(self._current)
        self._reset()
        return seg

    def flush(self) -> np.ndarray | None:
        """停止時に、蓄積中の発話を確定して返す。"""
        return self._finalize()

    def _reset(self) -> None:
        self._current = []
        self._speech_count = 0
        self._trailing_silence = 0
        self._in_speech = False
