"""集音・認識スレッドの統括（フェーズ2 ステップ2a）。

スレッド構成（設計仕様書 第8節）:
  - AudioCapture        : PortAudio コールバックスレッドがフレームをキューへ供給
  - segment スレッド     : 音声を読み、VAD で発話セグメントに区切る
  - transcribe スレッド  : セグメントを mlx-whisper で認識し TranscriptStore へ追記

UI（Streamlit）はこの LiveSession の store / errors を定期ポーリングして表示する。
本クラスは UI に依存しない。
"""

from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np

from .audio import SAMPLE_RATE, AudioCapture, AudioError
from .stores import ErrorLog, TranscriptStore
from .transcribe import TranscribeError, create_transcriber
from .vad import SpeechSegmenter, create_vad_backend


class LiveSession:
    """ライブ文字起こしセッション。start()/stop() で制御する。"""

    def __init__(self, device: int | None = None, hotwords: list[str] | None = None) -> None:
        self._device = device
        self._hotwords = hotwords

        self.store = TranscriptStore()
        self.errors = ErrorLog()

        self._capture: AudioCapture | None = None
        self._transcriber = None
        self._segment_queue: "queue.Queue[tuple[np.ndarray, float, float]]" = queue.Queue()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._t0: float | None = None

    @property
    def running(self) -> bool:
        return bool(self._threads) and not self._stop.is_set()

    @property
    def pending(self) -> int:
        """認識待ちのセグメント数（UI の「動いている感」表示用）。"""
        return self._segment_queue.qsize()

    def start(self) -> None:
        """集音・認識を開始する。失敗時は errors に記録し、起動しない。"""
        if self.running:
            return
        self._stop.clear()

        # 文字起こし実装を先に生成し、依存未導入を早期検知する。
        try:
            self._transcriber = create_transcriber(self._hotwords)
        except TranscribeError as exc:
            self.errors.add(str(exc))
            return

        try:
            self._capture = AudioCapture(device=self._device)
            self._capture.start()
        except AudioError as exc:
            self.errors.add(str(exc))
            self._capture = None
            return

        self._t0 = time.monotonic()
        seg_thread = threading.Thread(target=self._segment_loop, name="segmenter", daemon=True)
        tr_thread = threading.Thread(target=self._transcribe_loop, name="transcriber", daemon=True)
        seg_thread.start()
        tr_thread.start()
        self._threads = [seg_thread, tr_thread]

    def stop(self) -> None:
        """停止し、スレッドを join する。"""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        self._threads = []
        if self._capture is not None:
            self._capture.stop()
            self._capture = None

    # --- 背景スレッド ---

    def _segment_loop(self) -> None:
        backend = create_vad_backend(samplerate=SAMPLE_RATE)
        # 区切りの感度は環境変数で調整可能（会議室環境に合わせる）。
        segmenter = SpeechSegmenter(
            backend,
            samplerate=SAMPLE_RATE,
            silence_ms=int(os.environ.get("REALTIME_SILENCE_MS", "900")),
            min_speech_ms=int(os.environ.get("REALTIME_MIN_SPEECH_MS", "300")),
            max_segment_ms=int(os.environ.get("REALTIME_MAX_SEGMENT_MS", "12000")),
        )
        while not self._stop.is_set():
            assert self._capture is not None
            chunk = self._capture.read(timeout=0.3)
            if chunk is None:
                continue
            for segment in segmenter.process_chunk(chunk):
                self._enqueue_segment(segment)
        # 停止時、蓄積中の発話を確定して流す。
        tail = segmenter.flush()
        if tail is not None:
            self._enqueue_segment(tail)

    def _enqueue_segment(self, audio: np.ndarray) -> None:
        now = (time.monotonic() - self._t0) if self._t0 is not None else 0.0
        duration = len(audio) / SAMPLE_RATE
        self._segment_queue.put((audio, max(0.0, now - duration), now))

    def _transcribe_loop(self) -> None:
        # 停止フラグが立ち、かつキューが空になるまで処理を続ける（取りこぼし防止）。
        while not (self._stop.is_set() and self._segment_queue.empty()):
            try:
                audio, t_start, t_end = self._segment_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                text = self._transcriber.transcribe(audio, samplerate=SAMPLE_RATE)
            except TranscribeError as exc:
                self.errors.add(str(exc))
                continue
            except Exception as exc:  # noqa: BLE001
                self.errors.add(f"文字起こしエラー: {exc}")
                continue
            if text:
                self.store.add(text, t_start, t_end, finalized=True)
