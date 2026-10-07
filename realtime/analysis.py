"""バックグラウンド論点分析（フェーズ2 ステップ2b＋）。

［論点を確定］を押したとき、Claude 呼び出しを**別スレッド**で行う。
これにより UI も録音・文字起こしも止まらず、会話の途中でも何度でも確定できる。
結果は出来次第 AnalysisStore に追記され、UI が定期ポーリングして表示する。

core.analyze の import は遅延（ワーカー内）にして、anthropic 未導入でも
このモジュール自体は読み込めるようにしている。
"""

from __future__ import annotations

import queue
import threading
import time


class AnalysisStore:
    """確定論点・分析中件数・エラーをスレッドセーフに保持する。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # 各確定論点は {id, time, text, contract_block, transcript_block, history}。
        # history は会話（各 {role, masked, display}）。先頭は確定論点（assistant）。
        self._confirmed: list[dict] = []  # 新しい順
        self._errors: list[str] = []
        self._in_progress = 0
        self._next_id = 0

    def start_job(self) -> None:
        with self._lock:
            self._in_progress += 1

    def finish_ok(self, result) -> None:  # noqa: ANN001 - core.analyze.AnalysisResult
        with self._lock:
            self._in_progress = max(0, self._in_progress - 1)
            item = {
                "id": self._next_id,
                "time": time.strftime("%H:%M:%S"),
                "text": result.output,
                "contract_block": result.contract_block,
                "transcript_block": result.transcript_block,
                "history": [
                    {"role": "assistant", "masked": result.masked_response, "display": result.output}
                ],
            }
            self._next_id += 1
            self._confirmed.insert(0, item)

    def finish_error(self, message: str) -> None:
        with self._lock:
            self._in_progress = max(0, self._in_progress - 1)
            self._errors.append(message)

    def append_chat(self, item_id: int, user_turn: dict, assistant_turn: dict) -> bool:
        """確定論点 item_id の会話に、ユーザー質問と応答を追記する。"""
        with self._lock:
            for item in self._confirmed:
                if item["id"] == item_id:
                    item["history"].append(user_turn)
                    item["history"].append(assistant_turn)
                    return True
        return False

    def get(self, item_id: int) -> dict | None:
        with self._lock:
            for item in self._confirmed:
                if item["id"] == item_id:
                    return item
        return None

    def snapshot(self) -> tuple[list[dict], list[str], int]:
        with self._lock:
            return list(self._confirmed), list(self._errors), self._in_progress


class AnalysisRunner:
    """確定要求を順に処理するバックグラウンドワーカー。"""

    def __init__(self) -> None:
        self.store = AnalysisStore()
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="analysis", daemon=True)
        self._thread.start()

    def submit(
        self,
        masker,
        contract_text: str,
        transcript_text: str,
        round_money: bool = False,
    ) -> None:
        """確定要求を投入する（即座に戻る）。"""
        self.store.start_job()
        self._queue.put((masker, contract_text, transcript_text, round_money))

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        # core.analyze の import はワーカー内で（anthropic 未導入でもモジュールは読める）。
        from core.analyze import AnalysisError, analyze_final

        while not self._stop.is_set():
            try:
                masker, contract, transcript, round_money = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                result = analyze_final(masker, contract, transcript, round_money=round_money)
                self.store.finish_ok(result)
            except AnalysisError as exc:
                self.store.finish_error(str(exc))
            except Exception as exc:  # noqa: BLE001
                self.store.finish_error(f"分析エラー: {exc}")
