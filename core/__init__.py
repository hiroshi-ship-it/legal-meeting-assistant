"""法律相談リアルタイム論点抽出アプリ — コアロジック（フェーズ1）。

サブモジュール:
    extract : PDF/Word からのテキスト抽出
    masking : 固有名詞マスキング＋復元テーブル
    prompts : 論点抽出 system prompt（第6節）
    analyze : Claude API 呼び出し（マスキング→送信→復元）
"""
