"""固有名詞マスキング＋復元テーブル（設計仕様書 第7節）。

API 送信前に、ローカルで固有名詞をプレースホルダへ置換する「実務的な層」。
完璧な匿名化エンジンではなく、明らかな機微情報（人名・会社名・住所等）を伏せる。

方針（第7節）:
- 人名・会社名・屋号 → [当事者A] [当事者B] …
- 住所・物件名       → [物件X] [物件Y] …
- 金額・日付         → 論点判断に必要なため残す（round_money=True で桁丸めも可）
- まず GiNZA(spaCy) の固有表現抽出、未導入なら正規表現でフォールバック
- 置換テーブルを保持し、結果表示時にプレースホルダを実名へ復元
  （送信は匿名、表示は実名）

GiNZA は重く環境によっては未導入なので、import を遅延させ、
無くても正規表現だけで動くようにしている（実務での起動容易性を優先）。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache


# プレースホルダのカテゴリ。値は接頭辞。
PARTY = "当事者"      # 人名・会社名・屋号
PROPERTY = "物件"     # 住所・物件名

# GiNZA(spaCy) のラベルをカテゴリへ対応づける。
# ja-ginza は拡張固有表現ラベル（Person / Company / Province など）を返す。
_PARTY_LABELS = {
    "Person", "PERSON",
    "Company", "Corporation_Other", "Organization", "ORG",
    "Political_Organization_Other", "Company_Group", "Show_Organization",
}
_PROPERTY_LABELS = {
    "Province", "City", "County", "GPE", "GOE_Other", "Address",
    "Location_Other", "LOC", "Facility", "Facility_Other", "FAC",
    "Geological_Region_Other", "Spa",
}


@dataclass
class MaskingResult:
    """マスキング結果。

    Attributes:
        masked_text: API へ送る匿名化済みテキスト。
        table:       プレースホルダ → 元の名称 の復元テーブル。
    """

    masked_text: str
    table: dict[str, str] = field(default_factory=dict)

    def restore(self, text: str) -> str:
        """text 中のプレースホルダを元の名称へ復元する。

        モデル出力（マスキング済み前提）を画面表示する直前に使う。
        長いプレースホルダから順に置換し、部分一致による取りこぼしを防ぐ。
        """
        restored = text
        for placeholder in sorted(self.table, key=len, reverse=True):
            restored = restored.replace(placeholder, self.table[placeholder])
        return restored


class _PlaceholderAllocator:
    """カテゴリごとに [当事者A] [当事者B] … の連番を払い出す。

    同一の原文には同じプレースホルダを割り当てる（original -> placeholder を保持）。
    """

    def __init__(self) -> None:
        self._by_original: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def allocate(self, original: str, category: str) -> str:
        if original in self._by_original:
            return self._by_original[original]
        index = self._counts.get(category, 0)
        self._counts[category] = index + 1
        placeholder = f"[{category}{_suffix(index)}]"
        self._by_original[original] = placeholder
        return placeholder

    @property
    def table(self) -> dict[str, str]:
        # placeholder -> original へ反転して返す。
        return {ph: orig for orig, ph in self._by_original.items()}


def _suffix(index: int) -> str:
    """0->A, 1->B, … 25->Z, 26->AA … のラベルを返す。"""
    label = ""
    n = index
    while True:
        label = chr(ord("A") + n % 26) + label
        n = n // 26 - 1
        if n < 0:
            break
    return label


def _mask_with_allocator(
    text: str, allocator: _PlaceholderAllocator, round_money: bool
) -> str:
    """与えられた allocator を使って text をマスキングし、結果文字列を返す。

    allocator を引数で受け取ることで、1回限り（mask_text）でも
    セッション持続（SessionMasker）でも同じロジックを共有できる。
    """
    if not text.strip():
        return text

    spans = _extract_spans_ginza(text)
    if spans is None:
        # GiNZA 未導入：正規表現フォールバック
        masked = _mask_with_regex(text, allocator)
    else:
        masked = _apply_spans(text, spans, allocator)

    if round_money:
        masked = _round_money(masked)
    return masked


def mask_text(text: str, round_money: bool = False) -> MaskingResult:
    """text 内の固有名詞をマスキングし、MaskingResult を返す（1回限り）。

    Args:
        text:        マスキング対象（契約書＋相談内容を連結したもの等）。
        round_money: True なら金額を 2 桁有効数字へ丸める（既定 False＝残す）。

    Returns:
        MaskingResult（匿名化済みテキストと復元テーブル）。
    """
    allocator = _PlaceholderAllocator()
    masked = _mask_with_allocator(text, allocator, round_money)
    return MaskingResult(masked_text=masked, table=allocator.table)


class SessionMasker:
    """セッション中ずっと同じ割当表を保持するマスカー（フェーズ2 第6.1節）。

    会話が伸びても「同一人物＝同一プレースホルダ」を保証する。これにより
      1. 画面表示の一貫性（[当事者A] が毎回別人にならない）
      2. プロンプトキャッシュの維持（送信プレフィクスが変わらない）
    を両立する。契約書・各発話を同一インスタンスでマスキングして使う。
    """

    def __init__(self) -> None:
        self._allocator = _PlaceholderAllocator()
        # UI スレッドと分析ワーカースレッドから同時に使われるためロックする。
        self._lock = threading.Lock()

    def mask(self, text: str, round_money: bool = False) -> MaskingResult:
        """既存の割当を引き継いで text をマスキングする。

        返り値の table はセッション全体の累積テーブル（復元に使える）。
        """
        with self._lock:
            masked = _mask_with_allocator(text, self._allocator, round_money)
            return MaskingResult(masked_text=masked, table=self._allocator.table)

    def restore(self, text: str) -> str:
        """セッション全体の割当表で、プレースホルダを実名へ復元する。"""
        with self._lock:
            table = self._allocator.table
        restored = text
        for placeholder in sorted(table, key=len, reverse=True):
            restored = restored.replace(placeholder, table[placeholder])
        return restored

    @property
    def table(self) -> dict[str, str]:
        with self._lock:
            return self._allocator.table


# ---------------------------------------------------------------------------
# GiNZA(spaCy) 経路
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_ginza():
    """GiNZA モデルを一度だけロードする。未導入なら None。"""
    try:
        import spacy
    except ImportError:
        return None
    for model_name in ("ja_ginza_electra", "ja_ginza"):
        try:
            return spacy.load(model_name)
        except (OSError, IOError):
            continue
    return None


def _extract_spans_ginza(text: str) -> list[tuple[int, int, str]] | None:
    """GiNZA で固有表現を抽出し (start, end, category) のリストを返す。

    GiNZA 未導入時は None（呼び出し側が正規表現へフォールバック）。
    """
    nlp = _load_ginza()
    if nlp is None:
        return None

    doc = nlp(text)
    spans: list[tuple[int, int, str]] = []
    for ent in doc.ents:
        category = _category_for_label(ent.label_)
        if category is not None:
            spans.append((ent.start_char, ent.end_char, category))
    return spans


def _category_for_label(label: str) -> str | None:
    if label in _PARTY_LABELS:
        return PARTY
    if label in _PROPERTY_LABELS:
        return PROPERTY
    return None


def _apply_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    allocator: _PlaceholderAllocator,
) -> str:
    """文字オフセット指定の span をプレースホルダへ置換する。

    後ろの span から置換し、前方のオフセットを保つ。重複は除外。
    """
    # 開始位置でソートし、重なりを除去（先に来た長い span を優先）。
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    chosen: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, category in spans:
        if start >= last_end:
            chosen.append((start, end, category))
            last_end = end

    result = text
    for start, end, category in sorted(chosen, key=lambda s: s[0], reverse=True):
        original = text[start:end]
        placeholder = allocator.allocate(original, category)
        result = result[:start] + placeholder + result[end:]
    return result


# ---------------------------------------------------------------------------
# 正規表現フォールバック経路
# ---------------------------------------------------------------------------

# 会社・法人名。前株・後株・各種法人格を拾う。
# 前株のコアはひらがなを除外（漢字・カタカナ・英数字のみ）。これにより
# 「株式会社テスト商事の田中様」を「株式会社テスト商事」で止め、助詞「の」以降を飲み込まない。
_LEGAL_FORMS = (
    r"株式会社|有限会社|合同会社|合名会社|合資会社|"
    r"一般社団法人|一般財団法人|公益社団法人|公益財団法人|"
    r"特定非営利活動法人|医療法人|学校法人|宗教法人"
)
# コア文字種：漢字・カタカナ(U+30A1–U+30FF)・英数字・中黒。ひらがなは含めない。
# 前株・後株とも、コアからひらがなを除外して直前の助詞（「本契約は」「と」等）を
# 巻き込まないようにする。ひらがなを含む社名（例：やまと運輸）は一部取りこぼすが、
# 「本契約は株式会社…」を誤って社名として飲み込む弊害の方が大きいため除外を優先。
_NAME_CORE = r"一-鿿ァ-ヿA-Za-z0-9ー・"
_COMPANY_RE = re.compile(
    rf"(?:{_LEGAL_FORMS})[{_NAME_CORE}]+"
    rf"|[{_NAME_CORE}]+(?:株式会社|有限会社|合同会社|合名会社|合資会社)"
)

# 敬称・役職の直前にある人名（漢字・カタカナ 2〜5 文字）。
# ひらがなを除外し、直前の助詞（「の」等）を巻き込まないようにする。
_PERSON_RE = re.compile(
    r"([一-鿿ァ-ヿ]{2,5})"
    r"(?=(?:さん|様|氏|殿|君|社長|部長|課長|代表|専務|常務|取締役))"
)

# 住所（都道府県＋市区町村〜番地程度）。
# 末尾の地番部分はひらがなを除外し、助詞（「で」「に」等）で止める。
# 「丸の内」のような地名内ひらがなは一部取りこぼすが、市区町村までは確実に伏せる。
_ADDRESS_RE = re.compile(
    r"(?:北海道|東京都|(?:京都|大阪)府|[一-鿿]{2,3}県)"
    r"[一-鿿ァ-ヿ0-9０-９\-－ー]+?"
    r"(?:市|区|町|村|郡)"
    r"[一-鿿ァ-ヿ0-9０-９\-－ー丁目番地号]*"
)


def _mask_with_regex(text: str, allocator: _PlaceholderAllocator) -> str:
    """正規表現で会社名・住所・人名を順に置換する。

    取りこぼしの少ない順（会社→住所→人名）に適用し、
    既に置換済みのプレースホルダ内部を再置換しないようにする。
    """
    # 会社名・住所は PROPERTY/PARTY、人名は PARTY。
    text = _sub_category(text, _COMPANY_RE, PARTY, allocator)
    text = _sub_category(text, _ADDRESS_RE, PROPERTY, allocator)
    text = _sub_category(text, _PERSON_RE, PARTY, allocator)
    return text


def _sub_category(
    text: str,
    pattern: re.Pattern[str],
    category: str,
    allocator: _PlaceholderAllocator,
) -> str:
    def _repl(match: re.Match[str]) -> str:
        original = match.group(0)
        return allocator.allocate(original, category)

    return pattern.sub(_repl, text)


# ---------------------------------------------------------------------------
# 金額の桁丸め（任意オプション）
# ---------------------------------------------------------------------------

_MONEY_RE = re.compile(r"([0-9０-９][0-9０-９,，]*)\s*円")


def _round_money(text: str) -> str:
    """「○○円」の金額を 2 桁有効数字へ丸める（round_money=True 時のみ）。"""

    def _repl(match: re.Match[str]) -> str:
        digits = match.group(1).translate(_ZEN2HAN).replace(",", "").replace("，", "")
        try:
            value = int(digits)
        except ValueError:
            return match.group(0)
        rounded = _round_2_sig(value)
        return f"約{rounded:,}円"

    return _MONEY_RE.sub(_repl, text)


_ZEN2HAN = str.maketrans("０１２３４５６７８９", "0123456789")


def _round_2_sig(value: int) -> int:
    if value < 100:
        return value
    digits = len(str(value))
    scale = 10 ** (digits - 2)
    return (value // scale) * scale
