"""マイク集音（フェーズ2 ステップ2a）。

sounddevice でマイク入力を取得し、メモリ上のキューに float32/16kHz/モノラルの
フレームを積む。ディスクには保存しない（第10節セキュリティ要件）。

sounddevice は import に PortAudio を要するため、関数内で遅延 import し、
未導入環境でもモジュール自体は読み込めるようにしている。
"""

from __future__ import annotations

import queue

import numpy as np

SAMPLE_RATE = 16000      # Whisper 系の標準入力
CHANNELS = 1             # モノラル
BLOCK_SAMPLES = 1600     # PortAudio コールバックの粒度（約100ms）


class AudioError(Exception):
    """音声入力に関する例外。"""


def list_input_devices() -> list[tuple[int, str]]:
    """入力可能なオーディオデバイスの (index, name) 一覧を返す。"""
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover
        raise AudioError(
            "sounddevice が未インストールです。"
            "`pip install -r requirements.txt` を実行してください。"
        ) from exc

    devices = sd.query_devices()
    result: list[tuple[int, str]] = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) > 0:
            result.append((index, str(device.get("name", f"device {index}"))))
    return result


class AudioCapture:
    """マイクから float32 フレームを取得し、内部キューへ供給する。"""

    def __init__(
        self,
        device: int | None = None,
        samplerate: int = SAMPLE_RATE,
        block_samples: int = BLOCK_SAMPLES,
    ) -> None:
        self._device = device
        self._samplerate = samplerate
        self._block = block_samples
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        # indata: shape (frames, channels) の float32。モノラル列をコピーして渡す。
        # status（オーバーラン等）は本文を伴わないため握りつぶす（ログに本文を出さない方針）。
        self._queue.put(indata[:, 0].copy())

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:  # pragma: no cover
            raise AudioError("sounddevice が未インストールです。") from exc

        try:
            self._stream = sd.InputStream(
                samplerate=self._samplerate,
                channels=CHANNELS,
                dtype="float32",
                blocksize=self._block,
                device=self._device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - PortAudio 由来の各種例外
            raise AudioError(
                f"マイクを開始できませんでした: {exc}"
                "（macOS のマイク権限を許可しているか確認してください）"
            ) from exc

    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        """次の音声フレームを取得する。タイムアウト時は None。"""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
