"""契約書ファイルからのテキスト抽出（設計仕様書 第9節 extract.py）。

PDF は pypdf、Word(.docx) は python-docx を使う。
入力はメモリ上のバイト列を受け取り、ディスクに保存しない
（第8節セキュリティ要件：契約書をディスクに恒久保存しない）。
"""

from __future__ import annotations

import io


class ExtractionError(Exception):
    """テキスト抽出に失敗したことを表す例外。"""


def extract_text(file_bytes: bytes, filename: str) -> str:
    """ファイル名の拡張子から形式を判定し、テキストを抽出して返す。

    Args:
        file_bytes: アップロードされたファイルの中身（バイト列）。
        filename:   元のファイル名（拡張子で形式を判定する）。

    Returns:
        抽出したテキスト。

    Raises:
        ExtractionError: 未対応形式、または抽出に失敗した場合。
    """
    name = filename.lower()
    if name.endswith(".pdf"):
        return _extract_pdf(file_bytes)
    if name.endswith(".docx"):
        return _extract_docx(file_bytes)
    if name.endswith(".doc"):
        raise ExtractionError(
            "旧形式の .doc には未対応です。.docx か PDF に変換してください。"
        )
    raise ExtractionError(
        f"未対応のファイル形式です: {filename}（対応形式: PDF, .docx）"
    )


def _extract_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "pypdf が未インストールです。`pip install -r requirements.txt` を実行してください。"
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # noqa: BLE001 - ライブラリ由来の各種例外をまとめて扱う
        raise ExtractionError(f"PDF の読み込みに失敗しました: {exc}") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise ExtractionError(
            "PDF からテキストを抽出できませんでした。"
            "スキャン画像のみの PDF の可能性があります（OCR 未対応）。"
        )
    return text


def _extract_docx(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "python-docx が未インストールです。`pip install -r requirements.txt` を実行してください。"
        ) from exc

    try:
        document = Document(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"Word ファイルの読み込みに失敗しました: {exc}") from exc

    parts: list[str] = [p.text for p in document.paragraphs if p.text.strip()]

    # 表（テーブル）内のセルも本文として拾う。契約書では条件が表形式の場合がある。
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append("\t".join(cells))

    text = "\n".join(parts).strip()
    if not text:
        raise ExtractionError("Word ファイルからテキストを抽出できませんでした。")
    return text
