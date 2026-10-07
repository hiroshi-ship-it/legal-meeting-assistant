"""スレッドセーフな共有ストア（フェーズ2 ステップ2a）。

背景スレッド（集音・認識）から書き込み、UI スレッドから読み出すための器。
Streamlit の st.session_state はスレッド安全でないため、ここで明示的に
ロック付きの器を用意する（設計仕様書 第8節）。

本文（文字起こし）はメモリ上のみで保持し、ディスク・ログには出さない。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    """文字起こしの1セグメント。"""

    id: int
    text: str
    t_start: float       # セッション起点からの開始秒
    t_end: float         # 終了秒
    finalized: bool = True


class TranscriptStore:
    """文字起こしセグメントのスレッドセーフな格納庫。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._segments: list[TranscriptSegment] = []
        self._next_id = 0

    def add(self, text: str, t_start: float, t_end: float, finalized: bool = True) -> TranscriptSegment:
        with self._lock:
            segment = TranscriptSegment(self._next_id, text, t_start, t_end, finalized)
            self._next_id += 1
            self._segments.append(segment)
            return segment

    def segments(self) -> list[TranscriptSegment]:
        with self._lock:
            return list(self._segments)

    def full_text(self) -> str:
        """確定セグメントを連結した全文（フェーズ2b で分析に渡す）。"""
        with self._lock:
            return "\n".join(s.text for s in self._segments if s.text.strip())

    def clear(self) -> None:
        with self._lock:
            self._segments = []
            self._next_id = 0


class ErrorLog:
    """UI に表示するための軽量なエラー記録（本文は含めない）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._messages: list[str] = []

    def add(self, message: str) -> None:
        with self._lock:
            self._messages.append(message)

    def messages(self) -> list[str]:
        with self._lock:
            return list(self._messages)

    def clear(self) -> None:
        with self._lock:
            self._messages = []
