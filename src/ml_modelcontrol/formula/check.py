# 式でつないだモデルの定義 (バージョン 4) の確認. ノードで書いた定義から組み立
# てるモデルを, 1 行の式でつなぐ. 決まった値の中身は, 定義でなく重みのファイル
# に入れる
#   formula: 計算する式 (例: G(E(image)))
#   inputs: 式に渡す値. shape と dtype のほかに, データセットの中の名前
#     (source) か, 学習した座標の範囲 (low, high) を書ける. 途中の名前に測った
#     値を渡すときは, 学習で見た値の範囲 (seen) を書く. source もあれば, その
#     データと同じ読み方のファイルで渡す (件の形は shape のほう). グラフの頂
#     点と辺のように行の数が違う値を渡すときは, 何の表の 1 行ごとの値か (table)
#     を全ての入力と出力に書き, 行の番号を入れた入力には, 番号が指す表の名前
#     (points_to) も書く. 番号は, 渡した行の中の 0 からの位置
#   models: モデルの名前ごとの定義 (spec) と, 括弧なしで書いたときに渡す名前
#     (inputs), 出力に付けた名前 (outputs)
#   fixed: 決まっている値と, 学習で求めた値の形 (shape) と型 (dtype). 1 つの数
#     は, 個数や番号にも使えるように, そのまま書く (value)
#   values: 途中の量の式
#   loops: 繰り返しの回数 (steps) と, 状態ごとの始めの値と次の値の式 (state)
#   needs: 呼ぶときに渡すもの. generator (乱数) と count (件数)
#   outputs: 式の値の形と型と, 行と列の名前. 入力に table があれば, 値の行が何
#     の表の 1 行ごとか (table)
import math
from typing import Any, Iterable, Mapping, Optional

from ml_modelcontrol.formula.book import PROGRESS, STEP, Book
from ml_modelcontrol.formula.seen import SEEN_KEYS
from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, formula_names, normal_name, parse_formula
)
from ml_modelcontrol.spec import FORMULA_KEYS, is_formula, load_spec
from ml_modelcontrol.validate import (
    DTYPES, RESERVED_NAMES, Analysis, Issue, analyze
)

# 式の中で, 並べる件の数を表す名前
COUNT = "件数"

# 値を渡さなくても使える名前 (繰り返しの中の歩の番号も含む)
KNOWN_NAMES = {"pi", PROGRESS, STEP, COUNT}

# 項目ごとの, 1 行に書ける項目と, 必ず書く項目
ITEM_KEYS = {
    "inputs": ({"shape", "dtype", "source", "low", "high", "seen", "table",
                "points_to", "description", "ui"}, ("shape",)),
    "models": ({"spec", "inputs", "outputs"}, ("spec",)),
    "fixed": ({"shape", "dtype", "value"}, ()),
    "loops": ({"steps", "state"}, ("steps", "state")),
    "outputs": ({"shape", "dtype", "rows", "columns", "table"}, ("shape",)),
}
ITEM_NAMES = {"inputs": "入力", "models": "モデル", "fixed": "決まった値",
              "loops": "繰り返し", "outputs": "出力"}

# 呼ぶときに渡すものの名前 (この順に書く)
NEEDS = ("generator", "count")


def analyze_formula(spec: dict) -> Analysis:
    """
    式でつないだモデルの定義を確かめる関数

    Parameters
    ----------
    spec: dict
        モデルの定義 (formula があるもの)

    Returns
    ----------
    analysis: Analysis
        エラーと注意 (計算の順などは空)
    """
    analysis = Analysis()
    issues = analysis.issues
    for key in spec:
        if key not in FORMULA_KEYS:
            issues.append(Issue(
                "error", "unknown_key", f"不明な項目 {key} があります。式で"
                "つないだモデルの定義に書けるもの: "
                f"{'、'.join(sorted(FORMULA_KEYS))}。", location=key
            ))

    # 項目ごとの書き方と, 名前の重なり
    for part in ITEM_KEYS:
        check_items(part, spec.get(part), issues)
    check_values(spec.get("values"), issues)
    if not analysis.ok:
        return analysis
    check_tables(spec, issues)
    check_names(spec, issues)

    # モデルごとの定義の確認
    for name, item in (spec.get("models") or {}).items():
        check_model(str(name), item["spec"], issues)
    if not analysis.ok:
        return analysis

    # 式を読み, 使う名前と, 呼ぶときに渡すものを確認
    try:
        book, tree = read_formula(spec)
        check_reach(spec, book, tree, issues)
        if analysis.ok:
            needs = needs_of(spec, book, tree)
            check_needs(spec, needs, issues)
            for name in {*needs} & {*(spec.get("inputs") or {})}:
                issues.append(Issue(
                    "error", "reserved_name", f"入力の名前 {name} は、呼ぶとき"
                    f"に渡す {name} と重なります。別の名前にしてください。",
                    location=f"inputs.{name}"
                ))
    except FormulaError as error:
        issues.append(Issue("error", "invalid_formula", str(error),
                            location="formula"))

    return analysis


def check_items(part: str, items: Any, issues: list[Issue]) -> None:
    """
    名前ごとの行の書き方を確かめる関数

    Parameters
    ----------
    part: str
        項目の名前 (ITEM_KEYS のどれか)
    items: Any
        定義に書いた値
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    if items is None:
        return
    if not isinstance(items, dict):
        issues.append(Issue(
            "error", "invalid_items",
            f"{part} は、名前と中身の辞書にしてください。", location=part
        ))
        return
    usable, needed = ITEM_KEYS[part]
    for name, item in items.items():
        title, place = f"{ITEM_NAMES[part]} {name}", f"{part}.{name}"
        if not isinstance(item, dict):
            keys = "、".join(needed or sorted(usable))
            issues.append(Issue(
                "error", "invalid_item",
                f"{title} は、{keys} などがある辞書にしてください。",
                location=place
            ))
            continue
        for key in [*(key for key in item if key not in usable),
                    *(key for key in needed if item.get(key) is None)]:
            wrong = key not in usable
            issues.append(Issue(
                "error", "unknown_key" if wrong else "missing_key",
                f"{title} に不明な項目 {key} があります。" if wrong
                else f"{title} に {key} を書いてください。",
                location=f"{place}.{key}"
            ))
        for message, key in item_errors(part, item):
            issues.append(Issue("error", f"invalid_{key}",
                                f"{title} の {key} は、{message}",
                                location=f"{place}.{key}"))


def item_errors(part: str, item: dict) -> list[tuple[str, str]]:
    """
    1 行の中の値の書き方の間違いを返す関数

    Parameters
    ----------
    part: str
        項目の名前
    item: dict
        行の中身

    Returns
    ----------
    errors: list[tuple[str, str]]
        直し方の文と, 項目の名前
    """
    errors = []
    shape = item.get("shape")
    if shape is not None and not (isinstance(shape, list) and all(
        type(size) is int and size >= 0 for size in shape
    )):
        errors.append((f"0 以上の整数のリストにしてください: {shape!r}。",
                       "shape"))
    dtype = item.get("dtype", "float32")
    if not isinstance(dtype, str) or dtype not in DTYPES:
        errors.append((f"{'、'.join(sorted(DTYPES))} のどれかにしてください: "
                       f"{dtype!r}。", "dtype"))
    ends = [item.get(key) for key in ("low", "high")]
    if part == "inputs" and ends != [None, None] and not (
        all(type(end) in (int, float) for end in ends) and ends[0] < ends[1]
    ):
        errors.append((f"high より小さい数にしてください ({ends[0]} と "
                       f"{ends[1]})。", "low"))
    for key in ("table", "points_to"):
        name = item.get(key, "表")
        if not isinstance(name, str) or not name:
            errors.append((f"表の名前にしてください: {name!r}。", key))
    if "points_to" in item and ("table" not in item or not is_whole(dtype)):
        errors.append(("行の番号を入れた入力にだけ書けます。dtype を int64 か "
                       "int32 にし、table も書いてください。", "points_to"))
    if part == "inputs" and item.get("seen") is not None:
        errors += [(message, "seen") for message in seen_errors(item)]
    if part == "fixed" and (shape is None) == (item.get("value") is None):
        errors.append(("value (1 つの数) と shape (中身を重みのファイルに"
                       "入れる値の形) の、どちらか 1 つだけ書いてください。",
                       "value"))
    elif part == "fixed" and shape is None and (
        type(item["value"]) not in (int, float)
    ):
        errors.append((f"1 つの数にしてください: {item['value']!r}。",
                       "value"))
    if part == "models":
        for key in ("inputs", "outputs"):
            names = item.get(key)
            if isinstance(names, dict) and key == "inputs":
                names = [*names, *names.values()]
            if names is not None and not (isinstance(names, list) and all(
                isinstance(name, str) for name in names
            )):
                errors.append(("名前のリストにしてください。", key))
    steps, state = item.get("steps"), item.get("state")
    if part == "loops" and not (type(steps) is int and steps > 0):
        errors.append((f"1 以上の整数にしてください: {steps!r}。", "steps"))
    if part == "loops" and not (isinstance(state, dict) and state and all(
        isinstance(row, dict) and set(row) == {"start", "next"}
        for row in state.values()
    )):
        errors.append(("名前ごとに start と next の式がある辞書にしてください"
                       "。", "state"))

    return errors


def is_whole(dtype: Any) -> bool:
    """
    行の番号を入れられる, 整数の型かを返す関数

    Parameters
    ----------
    dtype: Any
        定義に書いた型

    Returns
    ----------
    whole: bool
        整数の型か
    """
    whole = isinstance(dtype, str) and dtype in ("int64", "int32")

    return whole


def seen_errors(item: dict) -> list[str]:
    """
    測った値を渡す入力の, 学習で見た範囲の書き方の間違いを返す関数

    Parameters
    ----------
    item: dict
        seen のある入力の行

    Returns
    ----------
    errors: list[str]
        直し方の文
    """
    seen = item["seen"]
    if not (isinstance(seen, dict) and set(seen) == {*SEEN_KEYS} and all(
        type(value) in (int, float) and math.isfinite(value)
        for value in seen.values()
    )):
        return [f"{'、'.join(SEEN_KEYS)} の数を全て書いた辞書にしてください: "
                f"{seen!r}。"]
    errors = []
    if not (seen["low"] <= seen["high"] and
            0 <= seen["size_low"] <= seen["size_mid"] <= seen["size_high"]):
        errors.append("low を high 以下に、size_low、size_mid、size_high を "
                      f"0 以上で小さい順にしてください: {seen!r}。")
    if type(seen["count"]) is not int or seen["count"] < 1:
        errors.append("count を 1 以上の整数にしてください: "
                      f"{seen['count']!r}。")
    if item.get("low") is not None or item.get("high") is not None:
        errors.append("座標の範囲 (low と high) と一緒に書けません。測った値を"
                      "渡す入力には、seen だけを書いてください。")

    return errors


def check_values(values: Any, issues: list[Issue]) -> None:
    """
    途中の量の書き方を確かめる関数

    Parameters
    ----------
    values: Any
        定義に書いた values
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    if values is not None and not (isinstance(values, dict) and all(
        isinstance(text, (str, int, float)) for text in values.values()
    )):
        issues.append(Issue(
            "error", "invalid_items", "values は、名前と式の辞書にしてくださ"
            "い。", location="values"
        ))


def check_tables(spec: Mapping, issues: list[Issue]) -> None:
    """
    何の表の 1 行ごとの値かが, 全ての入力と出力に書いてあるかを確かめる関数

    1 つでも書いていなければ, その値の行が何にあたるかが分からないため

    Parameters
    ----------
    spec: Mapping
        モデルの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    rows = {f"{part}.{name}": (f"{ITEM_NAMES[part]} {name}", item)
            for part in ("inputs", "outputs")
            for name, item in (spec.get(part) or {}).items()}
    known = [title for title, item in rows.values() if "table" in item]
    if not known:
        return
    for place, (title, item) in rows.items():
        if "table" not in item:
            issues.append(Issue(
                "error", "missing_key", f"{title} に table を書いてください。"
                f"{known[0]} が何の表の 1 行ごとの値かを書いているので、ほかの"
                "入力と出力にも要ります。", location=f"{place}.table"
            ))


def named_items(spec: Mapping) -> list[tuple[str, str]]:
    """
    式で使える名前と, 書いた場所を, 書いた順に返す関数

    Parameters
    ----------
    spec: Mapping
        モデルの定義

    Returns
    ----------
    items: list[tuple[str, str]]
        名前と場所
    """
    items = [(name, f"{part}.{name}")
             for part in ("inputs", "models", "fixed", "values")
             for name in spec.get(part) or {}]
    items += [(output, f"models.{name}.outputs")
              for name, item in (spec.get("models") or {}).items()
              for output in item.get("outputs") or []]
    items += [(state, f"loops.{name}.state.{state}")
              for name, item in (spec.get("loops") or {}).items()
              for state in item["state"]]

    return items


def check_names(spec: Mapping, issues: list[Issue]) -> None:
    """
    式で使う名前が, 書き方の決まりに合い, 重ならないことを確かめる関数

    Parameters
    ----------
    spec: Mapping
        モデルの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    seen: set = set()
    for name, place in named_items(spec):
        if not isinstance(name, str) or not name.isidentifier() or (
            name != normal_name(name)
        ):
            issues.append(Issue(
                "error", "invalid_name", f"名前 {name!r} は、式で使えません。"
                "字と数字と _ だけの、数字で始まらない名前にしてください。",
                location=place
            ))
        elif name in seen:
            issues.append(Issue(
                "error", "duplicate_name", f"名前 {name} が 2 か所にあります。"
                "別の名前にしてください。", location=place
            ))
        elif place == f"models.{name}" and name in RESERVED_NAMES:
            issues.append(Issue(
                "error", "reserved_name", f"モデルの名前 {name} は、組み立てた"
                "モデルの属性と重なるので使えません。", location=place
            ))
        seen.add(name)


def check_model(name: str, spec: Any, issues: list[Issue]) -> None:
    """
    式が使うモデル 1 つの定義を確かめる関数

    Parameters
    ----------
    name: str
        モデルの名前
    spec: Any
        モデルの定義
    issues: list[Issue]
        エラーと注意を加えるリスト

    Returns
    ----------
    None
    """
    place = f"models.{name}.spec"
    if not isinstance(spec, dict) or is_formula(spec):
        issues.append(Issue(
            "error", "invalid_spec", f"モデル {name} の spec には、ノードで書"
            "いた定義を書いてください。", location=place
        ))
        return
    try:
        inner = analyze(load_spec(spec)).issues
    except ValueError as error:
        inner = [Issue("error", "invalid_spec", str(error))]
    for issue in inner:
        where = issue.location or ""
        if issue.node is not None:
            where = f"nodes.{issue.node}.{where}".rstrip(".")
        issues.append(Issue(
            issue.severity, issue.code, f"モデル {name}: {issue.message}",
            location=f"{place}.{where}".rstrip(".")
        ))


def read_formula(spec: Mapping) -> tuple[Book, Any]:
    """
    定義の式と, 途中の量と繰り返しの式を読む関数

    Parameters
    ----------
    spec: Mapping
        モデルの定義

    Returns
    ----------
    book: Book
        モデル, 途中の量, 繰り返しの定義
    tree: Any
        計算する式の構文木

    Raises
    ----------
    FormulaError
        式を読めない場合
    """
    models = spec.get("models") or {}
    tree = parse_formula(str(spec["formula"]), models, mixed=True)
    book = Book(models, spec.get("values"), spec.get("loops"), [tree])

    return book, tree


def reached_names(book: Book, tree: Any) -> frozenset:
    """
    式を計算するのに要る全ての名前を返す関数

    Parameters
    ----------
    book: Book
        モデル, 途中の量, 繰り返しの定義
    tree: Any
        式の構文木

    Returns
    ----------
    names: frozenset
        名前
    """
    names = frozenset().union(*map(book.reach, formula_names(tree)))

    return names


def check_reach(
    spec: Mapping, book: Book, tree: Any, issues: list[Issue]
) -> None:
    """
    式に要る名前が, 定義に全てあることを確かめる関数

    Parameters
    ----------
    spec: Mapping
        モデルの定義
    book: Book
        モデル, 途中の量, 繰り返しの定義
    tree: Any
        式の構文木
    issues: list[Issue]
        エラーと注意を加えるリスト

    Returns
    ----------
    None
    """
    given = {name for name, _ in named_items(spec)}
    names = reached_names(book, tree)
    for name in sorted(names - given - KNOWN_NAMES - {*DRAWS}):
        issues.append(Issue(
            "error", "unknown_name", f"式で使う名前 {name} が、inputs、"
            "models、fixed、values、loops のどれにもありません。",
            location="formula"
        ))
    for name in spec.get("inputs") or {}:
        if name not in names:
            issues.append(Issue(
                "warning", "unused_input", f"入力 {name} は、式で使っていませ"
                "ん。", location=f"inputs.{name}"
            ))


def needs_of(spec: Mapping, book: Book, tree: Any) -> list[str]:
    """
    呼ぶときに渡すものを, 式から決める関数

    Parameters
    ----------
    spec: Mapping
        モデルの定義
    book: Book
        モデル, 途中の量, 繰り返しの定義
    tree: Any
        式の構文木

    Returns
    ----------
    needs: list[str]
        generator (乱数を使う) と count (件数を使う) のうち, 要るもの
    """
    given = {name for name, _ in named_items(spec)}
    used = {
        "generator": book.random,
        "count": COUNT in reached_names(book, tree) - given,
    }
    needs = [name for name in NEEDS if used[name]]

    return needs


def check_needs(
    spec: Mapping, needs: Iterable[str], issues: list[Issue]
) -> None:
    """
    呼ぶときに渡すものを, 正しく書いてあることを確かめる関数

    書いていなければ注意しない (読む側が式から決められるため)

    Parameters
    ----------
    spec: Mapping
        モデルの定義
    needs: Iterable[str]
        式から決めた, 呼ぶときに渡すもの
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    written: Optional[Any] = spec.get("needs")
    needs = list(needs)
    if written is not None and written != needs:
        issues.append(Issue(
            "error", "invalid_needs", "needs は、式で使うものに合わせて "
            f"[{', '.join(needs)}] にしてください: {written!r}。",
            location="needs"
        ))
