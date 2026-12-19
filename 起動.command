#!/bin/bash
# 法律相談 ライブ論点抽出アプリ — 起動ショートカット
# 使い方：このファイルをダブルクリック → 数秒でブラウザが開きます。
# 停止：開いたターミナルのウィンドウを閉じる（または Control+C）。

cd "$(dirname "$0")" || exit 1

echo "============================================"
echo " 法律相談 ライブ論点抽出アプリ を起動します"
echo "============================================"
echo "数秒待つとブラウザ（http://localhost:8501）が開きます。"
echo "停止するには、このウィンドウを閉じてください。"
echo ""

# 既に起動済みなら二重起動しない（ポート確認）
if curl -s http://localhost:8501/_stcore/health >/dev/null 2>&1; then
  echo "すでに起動しています。ブラウザを開きます。"
  open "http://localhost:8501"
  exit 0
fi

# サーバー起動（ヘッドレス）→ 少し待ってブラウザを開く
./.venv/bin/streamlit run app_live.py --server.headless true --server.port 8501 --server.address 127.0.0.1 &
SERVER_PID=$!

# 起動待ち（最大 ~30 秒）
for i in $(seq 1 15); do
  sleep 2
  if curl -s http://localhost:8501/_stcore/health >/dev/null 2>&1; then
    break
  fi
done

open "http://localhost:8501"
wait $SERVER_PID
