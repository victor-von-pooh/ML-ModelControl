# 1 行の式で書いた, 小さくするもの, 満たす式, 測る値の計算. 書き方の決まりは
# syntax.py. 構文木をたどって計算し, eval と exec は使わない
import ast
import math
import operator
import re
from functools import partial, reduce
from itertools import combinations, product
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, MutableMapping, Optional
)

import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, option_value, parse_formula, relation_of,
    weighted_condition
)

if TYPE_CHECKING:
    from ml_modelcontrol.formula.scope import Scope

# 単位行列の行の数の上限 (書き間違いでメモリを使い切らないように)
MAX_EYE = 4096

# 大きさを書いて作る値と, 引く乱数の数の上限
MAX_SIZE = 10 ** 8

# ぼかす軸の大きさの上限 (重みの表の大きさが, 軸の大きさの 2 乗になるため. 4,096
# なら, 単精度で約 64 MB)
MAX_BLUR = 4096

# これ以下の広がりは 0 とみなす. この狭さでは, 倍精度でも隣の値の重みが 0 になっ
# ているので, 0 とみなしても値は跳ばない. 0 で割らないので, 勾配も NaN にならない
NARROW = 0.025

# 件ごとの点の集まりで一番近い点を探すとき, 1 回に表にする点の組の数の目安 (約
# 64 MB. 点 4,096 個なら 1 件ずつ)
NEAR_PAIRS = 2 ** 24

# 対称とみなす, 行列の一番大きい値に対するずれの割合 (float32 の丸めの分)
SYMMETRY = 1e-4

# 添字が整数でないときの文
NOT_INDEX = ("[ ] の中には整数か、番号の並びを書いてください。小数は int( ) で"
             "囲んで整数にします。")

# 番号ごとのまとめで確認した番号の並びと, そのときの番号の数. 繰り返しの中で
# 同じ並びを何度も確かめると, GPU の計算を毎回待つことになる
CHECKED: MutableMapping = WeakTensorKeyDictionary()

# max と min に値を並べて, まとめる軸も書いたときの文
SEVERAL = ("max と min に値を 2 つ以上並べるときは、dim と keepdim を書けませ"
           "ん。")

# 連立方程式を解けるとみなす, 条件数と行列の丸めの誤差の積の上限. これを超える
# と, 丸めの誤差だけで答えが 1 割ほどずれることがある. 列がほかの列の和になって
# いる X から単精度で作った transpose(X) @ X は, 解けないのに, 丸めの誤差が積も
# って積がこれより小さくなることがある (20 行の X で多くて 12%, 5000 行で多くて
# 69%). 1 まで下げても無くならず, 条件数が 1e6 の正しく解ける大きな行列まで断る
# ので, 下げずに, 行列を倍精度で作る lstsq を案内する
SOLVABLE = 3

# 最小 2 乗法を解けるとみなす, transpose(X) @ X の条件数の上限. X の条件数の
# 2 乗なので, 単精度の X の丸めの誤差で答えが変わり始める大きさに当たる
FITTABLE = 1e14

# 方程式を解く関数 (解けないときの扱いを, Scope が決める)
SOLVERS = ("solve", "lstsq")

# 数えない位置の番号 (cross entropy と同じ)
IGNORED = -100

OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod
}
COMPARISONS = {
    ast.Eq: operator.eq, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge
}

# 式の計算で起きるエラー (モデルの中で起きたものも, 式の文に直して伝える)
FAILURES = (RuntimeError, LookupError, TypeError, ValueError, ArithmeticError,
            AttributeError)

# 並びの長さを超えた番号で選んだときの, PyTorch のエラーの文
OUTSIDE = re.compile(
    r"index (-?\d+) is out of bounds for dimension \d+ with size (\d+)"
)

# PyTorch と Python のエラーの文に出てくる語と, 画面に出す文. 上から順に探す
REASONS = (
    ("tuple|only one element tensors",
     "2 つ以上の値の組です。svd(A)[0] のように、番号で 1 つを選んでください。"),
    ("same device|two devices", "CPU と GPU の値が混ざっています。"),
    ("out of memory|can't allocate", "メモリが足りません。"),
    ("same dtype|expected .* dtype|non-complex|to be real|must be real|"
     "not supported for complex|floating point or complex",
     "値の種類 (実数、複素数、整数) が、この計算に合いません。"),
    ("Dimension out of range|Dimension specified as",
     "dim= に書いた番号の軸がありません。"),
    ("cannot convert float", "値に無限大か NaN があります。"),
    ("[Rr]esult too large|result out of range|exponentiation|unpacking|"
     "[Oo]verflow|too large|too big", "数が大きすぎます。"),
    ("^Target .* out of bounds",
     "ce に渡した番号が、クラスの数の範囲にありません。"),
    ("0-dim|tensor of dimension 0",
     "1 つの数には番号が無いので、[ ] を消してください。"),
    ("out of bounds|out of range|too many indices",
     "[ ] の中の番号に当たる値がありません。番号は 0 から、並びの長さより 1 "
     "小さい数までです。"),
    ("slice step", "[ ] の中の範囲の書き方が合いません。"),
    ("failed to converge", "NaN か無限大があるか、分解できない行列です。"),
    ("singular", "逆行列の無い行列です。"),
    ("must match|mismatch|cannot be multiplied|same shape|broadcast|"
     "expanded size|same size|to have size|to match|square matri|dimension",
     "値の形が合いません。"),
    ("division|modulo|negative power", "0 で割っています。"),
    ("more than 1 value per channel",
     "BatchNorm のあるモデルは、1 件だけでは計算できません。1 か所での値は、"
     "at(u, x=0) のように書いてください。"),
    ("'(int|float|complex)' object|not (int|float|complex)$|"
     "unsupported operand",
     "1 つの数では計算できません。変数かデータの名前を書いてください。"),
)


class ShapeError(ValueError):
    # 渡した値の形か中身が, 計算に合わないエラー (文は, そのまま画面に出す)
    pass


def compute(tree: ast.AST, scope: "Scope") -> Any:
    """
    構文木をたどって, 式の値を計算する関数

    Parameters
    ----------
    tree: ast.AST
        parse_formula の結果か, その一部
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        値 (tensor か数)

    Raises
    ----------
    FormulaError
        形が合わないなど, 計算できない場合 (どの部分かを文に含む)
    """
    try:
        value = apply_node(tree, scope)
    except FormulaError:
        raise
    except FAILURES as error:
        raise failure(ast.unparse(tree), tree, scope, error) from error

    return value


def failure(
    text: str, tree: ast.AST, scope: "Scope", error: Exception
) -> FormulaError:
    """
    計算のエラーを, 式のどこで起きたかが分かるエラーにする関数

    Parameters
    ----------
    text: str
        計算できなかった部分の式
    tree: ast.AST
        その構文木
    scope: Scope
        名前から値を引くもの
    error: Exception
        起きたエラー

    Returns
    ----------
    failed: FormulaError
        画面に出す文のエラー
    """
    failed = FormulaError(
        f"「{text}」を計算できません{shapes_text(tree, scope)}。"
        f"{reason_text(error)}{scope.note}"
    )

    return failed


def reason_text(error: Exception) -> str:
    """
    計算のエラーの理由を, 画面に出す文にする関数

    Parameters
    ----------
    error: Exception
        PyTorch か Python のエラー

    Returns
    ----------
    text: str
        理由の文 (知らないエラーなら, 元の文を添える)
    """
    if isinstance(error, ShapeError):
        return str(error)
    detail = str(error).splitlines()[0] if str(error) else ""
    outside = OUTSIDE.search(detail)
    if outside:
        length = int(outside[2])
        advice = (f"番号は 0 から {length - 1} までにしてください。" if length
                  else "選ぶ並びに値が 1 つもありません。")
        text = (f"[ ] の中の番号に当たる値がありません (番号 {outside[1]}、"
                f"選ぶ並びの長さ {length})。{advice}")
        return text
    for words, text in REASONS:
        if re.search(words, detail):
            return text
    text = f"エラーの文: {type(error).__name__} {detail}".rstrip()

    return text


def apply_node(tree: ast.AST, scope: "Scope") -> Any:
    """
    数, 名前, 演算, 比べる式, 関数, 添字の 1 つを計算する関数

    Parameters
    ----------
    tree: ast.AST
        計算する節
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        値
    """
    if isinstance(tree, ast.Constant):
        value = tree.value
    elif isinstance(tree, ast.Name):
        value = scope[tree.id]
    elif isinstance(tree, ast.BinOp):
        left, right = compute(tree.left, scope), compute(tree.right, scope)
        function = (
            power if isinstance(tree.op, ast.Pow)
            else matrix_product if isinstance(tree.op, ast.MatMult)
            else OPERATIONS[type(tree.op)]
        )
        value = aligned(function, left, right)
    elif isinstance(tree, ast.UnaryOp):
        inner = compute(tree.operand, scope)
        value = -inner if isinstance(tree.op, ast.USub) else inner
    elif isinstance(tree, ast.Compare):
        left = compute(tree.left, scope)
        right = compute(tree.comparators[0], scope)
        if not isinstance(tree.ops[0], ast.Eq):
            check_order(left, right)
        found = aligned(COMPARISONS[type(tree.ops[0])], left, right)
        # 掛け算や平均にそのまま使えるように 0 と 1 にする
        value = (
            found.to(torch.get_default_dtype())
            if isinstance(found, torch.Tensor) else float(found)
        )
    elif isinstance(tree, ast.Subscript):
        value = compute(tree.value, scope)[index_value(tree.slice, scope)]
    elif tree.func.id == "at":
        # 座標の値を替えて, 中の式の全体を計算し直す
        places = {item.arg: compute(item.value, scope)
                  for item in tree.keywords}
        value = compute(tree.args[0], scope.moved(places, tree.args[0]))
    else:
        name = tree.func.id
        inputs = [compute(item, scope) for item in tree.args]
        options = {item.arg: option_value(item.value)
                   for item in tree.keywords}
        keepdim = options.pop("keepdim", False)
        if name in SOLVERS:
            options["skips"] = scope.skips
        value = (
            scope.called(name, inputs) if name in scope.book.models
            else scope.draw(name, inputs) if name in DRAWS
            else MAKERS[name](*inputs, **options, device=scope.device)
            if name in MAKERS else COMPUTERS[name](*inputs, **options)
        )
        if keepdim:
            value = with_axis(value, inputs, options.get("dim"))

    return value


def aligned(function: Callable, left: Any, right: Any) -> Any:
    """
    2 つの値を計算し, 形の書き間違いで件どうしが混ざる場合を断る関数

    Parameters
    ----------
    function: Callable
        二項演算
    left: Any
        左の値
    right: Any
        右の値

    Returns
    ----------
    value: Any
        計算した値
    """
    if function is not matrix_product:
        check_spread(left, right)
    value = function(left, right)

    return value


def check_spread(*values: Any) -> None:
    """
    位置ごとに計算する値の形が, 広げても件どうしを混ぜないことを確かめる関数

    Parameters
    ----------
    values: Any
        一緒に計算する値

    Returns
    ----------
    None

    Raises
    ----------
    ShapeError
        (件数, 1) と (件数,) のように, 軸の数の違う値が掛け合わさって
        広がる場合 (エラーにならずに, 別の件どうしを計算してしまうため)
    """
    tensors = [value for value in values
               if isinstance(value, torch.Tensor) and value.ndim]
    for left, right in combinations(tensors, 2):
        if left.ndim == right.ndim:
            continue
        spread = torch.broadcast_shapes(left.shape, right.shape)
        if math.prod(spread) > max(left.numel(), right.numel()):
            raise ShapeError(
                "計算する 2 つの値の形が合いません "
                f"({shape_text(left)} と {shape_text(right)})。"
                f"{axis_advice(left, right)}"
            )


def axis_advice(first: torch.Tensor, second: torch.Tensor) -> str:
    """
    軸の数の違う 2 つの値の, そろえ方を伝える文を返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        もう 1 つの値

    Returns
    ----------
    text: str
        直し方と例 (軸の数が同じなら空)
    """
    small, large = sorted((first, second), key=torch.Tensor.dim)
    if small.ndim == large.ndim:
        return ""
    text = "軸の数をそろえてください。"
    if large.shape == (*small.shape, 1):
        text += (f"例: 形が {shape_text(large)} の値の後ろに "
                 f"[{':, ' * small.ndim}0] を付けると、形が "
                 f"{shape_text(small)} になります。")
    elif small.ndim == 1 and large.ndim == 2 and large.shape[1] == 1:
        text += (f"例: 形が {len(small)} の値を "
                 f"reshape(値, 1, {len(small)}) と書くと、形が "
                 f"1 × {len(small)} になります。")

    return text


def check_order(*values: Any) -> None:
    """
    大小を比べる値に, 複素数が無いことを確かめる関数

    Parameters
    ----------
    values: Any
        比べる値

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        複素数がある場合
    """
    if any(tensor_of(value).is_complex() for value in values):
        raise FormulaError(
            "複素数の大小は比べられません。abs( ) などで実数にしてください。"
        )


def matrix_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """
    実数, 整数, 複素数が混ざってもよい行列の積を計算する関数

    Parameters
    ----------
    left: torch.Tensor
        左の値
    right: torch.Tensor
        右の値

    Returns
    ----------
    result: torch.Tensor
        積 (片方が複素数なら複素数, 片方が実数なら実数)
    """
    dtype = torch.promote_types(left.dtype, right.dtype)
    result = left.to(dtype) @ right.to(dtype)

    return result


def together(*values: Any) -> list[torch.Tensor]:
    """
    位置ごとに計算する値を, 同じデバイスと型の tensor にそろえる関数

    Parameters
    ----------
    values: Any
        数か tensor

    Returns
    ----------
    tensors: list[torch.Tensor]
        そろえた値. 数は, 並べた tensor のデバイスと型に合わせる
    """
    check_spread(*values)
    given = [tensor_of(value) for value in values
             if isinstance(value, (torch.Tensor, complex))]
    dtypes = [item.dtype for item in given] or [torch.get_default_dtype()]
    dtype = reduce(torch.promote_types, dtypes)
    device = next((item.device for item in given
                   if item.device.type != "cpu"), None)
    tensors = [torch.as_tensor(value, dtype=dtype, device=device)
               for value in values]

    return tensors


def shape_text(value: torch.Tensor) -> str:
    """
    形を画面に出す文にする関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    text: str
        例: 3 × 2
    """
    text = " × ".join(map(str, value.shape)) or "1 つの数"

    return text


def shapes_text(tree: ast.AST, scope: "Scope") -> str:
    """
    計算できなかった部分が使う値の形を, エラーに添える文にする関数

    Parameters
    ----------
    tree: ast.AST
        計算できなかった節
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    text: str
        例: (x の形は 3 × 2). まだ計算していない途中の量は含まない
    """
    names = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]
    # 括弧なしで書いたモデルは, 渡す値の形を添える
    book = scope.book
    for name in list(names):
        names.extend(book.models.get(book.outputs.get(name, name), ()))
    values = {**scope.kept, **scope.values}
    text = "、".join(
        f"{name} の形は {shape_text(values[name])}"
        for name in dict.fromkeys(names)
        if isinstance(values.get(name), torch.Tensor)
    )

    return f" ({text})" if text else ""


def index_value(index: ast.AST, scope: "Scope") -> Any:
    """
    添字の値を計算する関数

    Parameters
    ----------
    index: ast.AST
        添字
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        整数, 範囲, 番号の tensor と, その組
    """
    if isinstance(index, ast.Tuple):
        value = tuple(index_value(item, scope) for item in index.elts)
    elif isinstance(index, ast.Slice):
        ends = (index.lower, index.upper, index.step)
        value = slice(*(None if end is None else whole(compute(end, scope))
                        for end in ends))
    elif isinstance(index, ast.Compare):
        # 条件は 0 か 1 の値なので, 番号として使うと 0 番と 1 番を選んでしまう
        raise FormulaError(
            f"[ ] の中の条件「{ast.unparse(index)}」では、成り立つ所を選べ"
            "ません。where(条件, a, b) か、条件を掛けた合計を使ってください。"
        )
    else:
        value = whole(compute(index, scope))

    return value


def whole(value: Any) -> Any:
    """
    添字に使える整数か, 番号の tensor にする関数

    Parameters
    ----------
    value: Any
        計算した添字

    Returns
    ----------
    index: Any
        整数か, 整数の tensor

    Raises
    ----------
    FormulaError
        整数でない場合
    """
    if isinstance(value, torch.Tensor):
        # clip や where を通した番号と, データの列は小数の型になるので, 値が
        # 整数なら使う
        index = value if is_whole(value) else numbers_of(value)
        if index is None:
            raise FormulaError(NOT_INDEX)
    elif isinstance(value, (int, float)) and float(value).is_integer():
        index = int(value)
    else:
        raise FormulaError(NOT_INDEX)

    return index


def all_hold(flags: torch.Tensor) -> bool:
    """
    条件が全ての所で成り立つかを返す関数

    Parameters
    ----------
    flags: torch.Tensor
        成り立つ所が True の tensor

    Returns
    ----------
    found: bool
        全て成り立てば True (torch.vmap の中では, まとめた全ての組を見る)
    """
    try:
        found = bool(flags.all())
    except RuntimeError:
        # torch.vmap の中では値を見て分けられない. 値が 1 つの表から, 成り立た
        # ない所だけ 1 番を引き, 番号が無いエラーになるかで見分ける. GPU では
        # エラーが後から届くので, CPU で引く. PyTorch 2.2 は, 並びでない番号を
        # まとめて引けないので, 並びに直す
        table = torch.zeros(1)
        try:
            table[(~flags).long().reshape(-1).cpu()]
            found = True
        except IndexError:
            found = False

    return found


def has_whole(value: torch.Tensor) -> bool:
    """
    小数の型の値が, 全て整数かを返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    whole: bool
        全て整数なら True (NaN か無限大があれば False)
    """
    whole = all_hold(value.isfinite() & (value == value.round()))

    return whole


def numbers_of(value: torch.Tensor) -> Optional[torch.Tensor]:
    """
    小数の型の整数を, 番号に使う整数の型にする関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    numbers: Optional[torch.Tensor]
        番号. 整数でない値か, 複素数があれば None
    """
    whole = not value.is_complex() and (
        not value.is_floating_point() or has_whole(value)
    )
    numbers = value.long() if whole else None

    return numbers


def label_numbers(name: str, value: Any) -> torch.Tensor:
    """
    正しい番号を, 整数の tensor にする関数

    データの列は小数の型で届くことがあるので, 値が整数なら受け付ける

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    value: Any
        番号

    Returns
    ----------
    numbers: torch.Tensor
        整数の番号

    Raises
    ----------
    FormulaError
        整数でない値か, 欠損がある場合 (切り捨てると別の番号になるため)
    """
    numbers = numbers_of(value)
    if numbers is None:
        raise FormulaError(
            f"{name} の番号に、整数でない値か欠損 (NaN) があります。0 から"
            "始まる整数の番号を渡してください。"
        )

    return numbers


def power(left: Any, right: Any) -> Any:
    """
    べき乗を計算する関数

    Parameters
    ----------
    left: Any
        元の値
    right: Any
        指数

    Returns
    ----------
    value: Any
        べき乗
    """
    # 数どうしは小数で計算 (9**9**9 のような整数は, 計算が終わらないため)
    if isinstance(left, int) and isinstance(right, int):
        value = float(left) ** right
    elif is_whole(left) and is_whole(right) and not all_hold(
        plain_tensor(right) >= 0
    ):
        # 整数のままだと, 2 ** -1 が 0 になるか, PyTorch に断られる
        value = tensor_of(left) ** right
    elif isinstance(left, torch.Tensor) and isinstance(right, float) and (
        0 < right < 1
    ):
        value = root(tensor_of(left), right)
    else:
        value = left ** right

    return value


def tensor_of(value: Any) -> torch.Tensor:
    """
    数も tensor として扱えるようにする関数

    Parameters
    ----------
    value: Any
        数か tensor

    Returns
    ----------
    tensor: torch.Tensor
        小数か複素数の tensor

    Raises
    ----------
    TypeError
        値の組の場合 (1 つの値の組は, tensor に変えられてしまうため)
    """
    if isinstance(value, tuple):
        raise TypeError("tuple cannot be used as one value")
    tensor = torch.as_tensor(value)
    if not (tensor.is_floating_point() or tensor.is_complex()):
        tensor = tensor.to(torch.get_default_dtype())

    return tensor


def derivative(value: Any, *places: torch.Tensor) -> torch.Tensor:
    """
    式を座標で微分する関数

    1 件ごとの値は, その件の座標だけで決まるとみなす (点を並べて計算する
    モデルの出力がこれに当たる)

    Parameters
    ----------
    value: Any
        微分する値. 1 つの数か, 1 件に 1 つの値
    places: torch.Tensor
        微分する座標. 2 つ以上なら, 前から順に微分

    Returns
    ----------
    slope: torch.Tensor
        座標と同じ形の微分した値

    Raises
    ----------
    FormulaError
        微分できない値で微分する場合と, 1 件に 2 つ以上の値を微分する場合
        (列ごとの微分が足されて, 別の値になるため), 勾配を計算しない状態の
        場合 (微分が全て 0 になるため)
    """
    if not torch.is_grad_enabled():
        raise FormulaError(
            "勾配を計算しない状態 (torch.no_grad など) では d を計算できません。"
        )
    slope = tensor_of(value)
    for index, place in enumerate(places):
        if not isinstance(place, torch.Tensor) or not place.requires_grad:
            raise FormulaError(
                "d の 2 つ目からは、微分できる座標か変数の名前を書いてください。"
            )
        if place.is_complex():
            raise FormulaError(
                "複素数の変数では微分できません。実部と虚部に分けてください。"
            )
        count = len(place) if place.ndim else 1
        if slope.numel() != 1 and (
            slope.numel() != count or len(slope) != count
        ):
            raise FormulaError(
                "d で微分できるのは、1 つの数か、1 件に 1 つの値だけです "
                f"(微分する値の形は {shape_text(slope)}、座標の形は "
                f"{shape_text(place)})。"
                + ("d(d(u, p)[:, 0:1], p)" if index else "d(u[:, 0:1], x)")
                + " のように、列を 1 つ選んでから微分してください。"
            )
        # 複素数の値は, 実部と虚部を別々に微分
        slope = (
            torch.complex(slope_of(slope.real, place),
                          slope_of(slope.imag, place))
            if slope.is_complex() else slope_of(slope, place)
        )

    return slope


def slope_of(value: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
    """
    実数の値を 1 つの座標で微分する関数

    Parameters
    ----------
    value: torch.Tensor
        微分する値
    place: torch.Tensor
        座標

    Returns
    ----------
    slope: torch.Tensor
        微分した値 (座標に依らない値なら 0)
    """
    slope = None
    if value.requires_grad:
        slope = torch.autograd.grad(
            value, place, torch.ones_like(value), create_graph=True,
            allow_unused=True
        )[0]
    if slope is None:
        slope = torch.zeros_like(place)

    return slope


def reduced(function: Callable, value: Any, dim: Any = None) -> torch.Tensor:
    """
    平均や合計のように, 全体か 1 つの軸をまとめる関数

    Parameters
    ----------
    function: Callable
        PyTorch の関数 (値と, 任意で dim を渡せるもの)
    value: Any
        まとめる値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    result: torch.Tensor
        まとめた値
    """
    tensor = tensor_of(value)
    result = (
        function(tensor) if dim is None else function(tensor, dim=int(dim))
    )

    return result


def with_axis(result: torch.Tensor, values: list, dim: Any) -> torch.Tensor:
    """
    まとめた軸を, 長さ 1 の軸として戻す関数

    Parameters
    ----------
    result: torch.Tensor
        軸をまとめた値
    values: list
        まとめる前の値 (max と min には, 2 つ以上並べられる)
    dim: Any
        まとめた軸 (None なら全体)

    Returns
    ----------
    kept: torch.Tensor
        まとめる前と軸の数が同じ値

    Raises
    ----------
    FormulaError
        値を 2 つ以上並べた場合 (まとめる軸が無いため)
    """
    if len(values) > 1:
        raise FormulaError(SEVERAL)
    axes = tensor_of(values[0]).ndim
    kept = (
        result.reshape((1,) * axes) if dim is None or not axes
        else result.unsqueeze(int(dim))
    )

    return kept


def norm(value: Any, dim: Any = None) -> torch.Tensor:
    """
    長さ (2 乗の合計の平方根) を計算する関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    length: torch.Tensor
        長さ
    """
    length = root(reduced(torch.sum, squared(value), dim))

    return length


def root(value: torch.Tensor, power: float = 0.5) -> torch.Tensor:
    """
    0 の所の勾配を 0 にした平方根か, 1 より小さい数のべき乗を計算する関数

    0 の所の本当の勾配は無限大で, そのまま使うと, 求める値が 1 回の更新で nan
    になる. 小さい値を足して勾配を有限にすると, nm を m で書いたような小さい距
    離が足した値に埋もれるので, 0 の所だけを分ける

    Parameters
    ----------
    value: torch.Tensor
        元の値. 負の数は PyTorch と同じ nan になる
    power: float = 0.5
        指数 (0 より大きく 1 より小さい数)

    Returns
    ----------
    result: torch.Tensor
        平方根かべき乗
    """
    empty = value == 0
    inside = torch.where(empty, torch.ones_like(value), value)
    raised = inside.sqrt() if power == 0.5 else inside ** power
    result = torch.where(empty, torch.zeros_like(value), raised)

    return result


def squared(value: Any) -> torch.Tensor:
    """
    大きさの 2 乗を計算する関数 (複素数なら実部と虚部の 2 乗の和)

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    square: torch.Tensor
        実数の 2 乗
    """
    tensor = tensor_of(value)
    square = (
        tensor.real ** 2 + tensor.imag ** 2 if tensor.is_complex()
        else tensor ** 2
    )

    return square


def extreme(
    whole_function: Callable, pair_function: Callable, *values: Any,
    dim: Any = None
) -> torch.Tensor:
    """
    1 つの値の中の最大か最小か, 並べた値の位置ごとの最大か最小を返す関数

    Parameters
    ----------
    whole_function: Callable
        torch.amax か torch.amin
    pair_function: Callable
        torch.maximum か torch.minimum
    values: Any
        値
    dim: Any = None
        まとめる軸 (値が 1 つのときだけ)

    Returns
    ----------
    result: torch.Tensor
        最大か最小
    """
    check_order(*values)
    if len(values) == 1:
        result = reduced(whole_function, values[0], dim)
        return result
    if dim is not None:
        raise FormulaError(SEVERAL)
    result = reduce(pair_function, together(*values))

    return result


def log_sum_exp(value: Any, dim: Any = None) -> torch.Tensor:
    """
    exp の合計の log を, 桁あふれしないように計算する関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    result: torch.Tensor
        exp の合計の log
    """
    tensor = tensor_of(value)
    result = (
        torch.logsumexp(tensor.flatten(), 0) if dim is None
        else torch.logsumexp(tensor, int(dim))
    )

    return result


def on_tensor(function: Callable, value: Any) -> torch.Tensor:
    """
    PyTorch の関数を, 数にも掛けられるようにして呼ぶ関数

    Parameters
    ----------
    function: Callable
        要素ごとの関数
    value: Any
        数か tensor

    Returns
    ----------
    result: torch.Tensor
        関数の値
    """
    result = function(tensor_of(value))

    return result


def along(
    function: Callable, default: Any, value: Any, dim: Any = None
) -> torch.Tensor:
    """
    1 つの軸に沿って計算する関数 (軸を書かなければ最後の軸)

    Parameters
    ----------
    function: Callable
        値と軸を受け取る関数
    default: Any
        書かないときの軸
    value: Any
        値
    dim: Any = None
        軸

    Returns
    ----------
    result: torch.Tensor
        計算した値
    """
    result = function(tensor_of(value), int(default if dim is None else dim))

    return result


def is_whole(value: Any) -> bool:
    """
    値が整数か (0 か 1 の真偽も含む) を返す関数

    Parameters
    ----------
    value: Any
        数か tensor

    Returns
    ----------
    result: bool
        整数か
    """
    result = isinstance(value, int) or isinstance(value, torch.Tensor) and (
        not (value.is_floating_point() or value.is_complex())
    )

    return result


def running_total(value: Any, dim: Any = None) -> torch.Tensor:
    """
    先頭からの累計を計算する関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        足していく軸 (None なら最後の軸)

    Returns
    ----------
    result: torch.Tensor
        累計. 整数なら, 番号に使えるように整数のまま
    """
    tensor = plain_tensor(value) if is_whole(value) else tensor_of(value)
    result = torch.cumsum(tensor, -1 if dim is None else int(dim))

    return result


def sorted_values(value: torch.Tensor, dim: int) -> torch.Tensor:
    """
    小さい順に並べた値を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値
    dim: int
        並べる軸

    Returns
    ----------
    result: torch.Tensor
        並べた値
    """
    result = torch.sort(value, dim=dim).values

    return result


def transform(
    function: Callable, value: torch.Tensor, dim: int
) -> torch.Tensor:
    """
    大きさを保つフーリエ変換を計算する関数

    Parameters
    ----------
    function: Callable
        torch.fft.fft か torch.fft.ifft
    value: torch.Tensor
        値
    dim: int
        変換する軸

    Returns
    ----------
    result: torch.Tensor
        変換した値
    """
    result = function(value, dim=dim, norm="ortho")

    return result


def roll(value: Any, count: Any, dim: Any = None) -> torch.Tensor:
    """
    端をつないでずらす関数

    Parameters
    ----------
    value: Any
        値 (番号の並びも可)
    count: Any
        ずらす数
    dim: Any = None
        ずらす軸 (None なら最後の軸)

    Returns
    ----------
    result: torch.Tensor
        ずらした値

    Raises
    ----------
    FormulaError
        ずらす数が 1 つの整数でない場合
    """
    places = plain_tensor(count)
    if places.numel() != 1 or places.is_complex() or not has_whole(places):
        raise FormulaError(
            "roll のずらす数には、1 つの整数を書いてください。例: roll(x, 1)。"
        )
    result = torch.roll(value, int(places), int(-1 if dim is None else dim))

    return result


def clip(value: Any, low: Any, high: Any) -> torch.Tensor:
    """
    範囲に収める関数

    Parameters
    ----------
    value: Any
        値
    low: Any
        下限
    high: Any
        上限

    Returns
    ----------
    result: torch.Tensor
        収めた値
    """
    result = extreme(torch.amin, torch.minimum,
                     extreme(torch.amax, torch.maximum, value, low), high)

    return result


def choose(condition: Any, yes: Any, no: Any) -> torch.Tensor:
    """
    条件が成り立つ所と, 成り立たない所の値を選ぶ関数

    Parameters
    ----------
    condition: Any
        条件 (0 は成り立たない)
    yes: Any
        成り立つ所の値
    no: Any
        成り立たない所の値

    Returns
    ----------
    result: torch.Tensor
        選んだ値. 選ぶ値がどちらも整数なら, 番号に使えるように整数のまま
    """
    flags, chosen, other = together(condition, yes, no)
    if is_whole(yes) and is_whole(no):
        # together の小数を戻すと大きな整数が丸まるので, 元の値から作る
        chosen, other = (torch.as_tensor(value, device=flags.device).long()
                         for value in (yes, no))
    result = torch.where(flags != 0, chosen, other)

    return result


def check_clouds(name: str, first: Any, second: Any) -> None:
    """
    点の集まりの形で, 件と座標の数がそろっていることを確かめる関数

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    first: Any
        点の集まり
    second: Any
        もう 1 つの点の集まり

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        点の集まりの形でないか, 件か座標の数が違う場合
    """
    for points in (first, second):
        if not isinstance(points, torch.Tensor) or points.ndim < 2:
            raise FormulaError(
                f"{name} には、行が点、列が座標の表 (点の数 × 次元) を渡して"
                "ください。件ごとに点の集まりがあるなら、件 × 点の数 × 次元 の"
                "形にします。"
            )
    try:
        torch.broadcast_shapes(first.shape[:-2], second.shape[:-2])
    except RuntimeError as error:
        shapes = [" × ".join(map(str, points.shape))
                  for points in (first, second)]
        raise FormulaError(
            f"{name} に渡した 2 つの点の集まりで、件の数がそろいません "
            f"({shapes[0]} と {shapes[1]})。形は、件 × 点の数 × 次元 の順にし"
            "てください。"
        ) from error
    if max(first.ndim, second.ndim) > 2 and (
        first.shape[-1] != second.shape[-1]
    ):
        raise FormulaError(
            f"{name} に渡した 2 つの点の集まりで、座標の数がそろいません "
            f"({first.shape[-1]} と {second.shape[-1]})。最後の軸を、点の座標に"
            "してください。"
        )


def distances(
    first: Any, second: Any = None, name: str = "dist"
) -> torch.Tensor:
    """
    点どうしの距離を計算する関数

    最後の 2 つの軸だけを点の数と次元とみなし, その前の軸 (件) ごとに計算する.
    軸が 2 つの点の集まりは, 点の数が件の数と同じでも, 全ての件で同じ 1 つの
    集まりとみなす

    Parameters
    ----------
    first: Any
        点の集まり (点の数, 次元) か, 件ごとの点の集まり (件, 点の数, 次元)
    second: Any = None
        もう 1 つの点の集まり (None なら first の中の 2 点の組)
    name: str = "dist"
        関数の名前 (エラーの文に使う)

    Returns
    ----------
    result: torch.Tensor
        first の全ての 2 点の組の距離の並びか, (first の数, second の数) の
        距離の表. 件ごとなら, 前に件の軸が付く

    Raises
    ----------
    FormulaError
        点の集まりの形でないか, 件か座標の数が違うか, 点の組が多すぎる場合
    """
    check_clouds(name, first, first if second is None else second)
    count = first.shape[-2]
    if second is None:
        check_count(name, count * (count - 1) // 2)
        left, right = torch.triu_indices(
            count, count, 1, device=first.device
        )
        gap = first[..., left, :] - first[..., right, :]
    else:
        check_count(name, count, second.shape[-2])
        gap = first[..., :, None, :] - second[..., None, :, :]
    result = root(squared(gap).sum(-1))

    return result


def nearest_gaps(
    first: torch.Tensor, second: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    件ごとに, 相手の一番近い点までの距離の 2 乗を, 両側から計算する関数

    全ての組の表を勾配と一緒に持つと, 点 4,096 個の 32 件で 10 GB を超える. 一番
    近い点は何件かずつ探して番号だけを残し, 勾配はその点との差だけから計算する

    Parameters
    ----------
    first: torch.Tensor
        点の集まり (件, 点の数, 次元)
    second: torch.Tensor
        もう 1 つの点の集まり (件, 点の数, 次元)

    Returns
    ----------
    gaps: tuple[torch.Tensor, torch.Tensor]
        first の点からと, second の点からの, 距離の 2 乗 (件, 点の数)
    """
    # 探すのは勾配の無い実数で行う. 複素数は, 実部と虚部を並べると距離が同じ
    kind = torch.promote_types(torch.promote_types(first.dtype, second.dtype),
                               torch.float32)
    plain = [points.detach().to(kind) for points in (first, second)]
    if kind.is_complex:
        plain = [torch.view_as_real(points).flatten(-2) for points in plain]
    size = max(1, NEAR_PAIRS // max(1, first.shape[1] * second.shape[1]))
    rows: tuple[list, list] = ([], [])
    for one, other, left, right in zip(
        *(points.split(size) for points in (first, second, *plain))
    ):
        # 近い点を取り違えないように, 行列の積で近似しない計算を選ぶ
        table = torch.cdist(
            left, right, compute_mode="donot_use_mm_for_euclid_dist"
        )
        for row, start, end, axis in zip(rows, (one, other), (other, one),
                                         (2, 1)):
            near = table.argmin(axis)[..., None]
            chosen = end.gather(1, near.expand(-1, -1, end.shape[2]))
            row.append(squared(start - chosen).sum(-1))
    gaps = (torch.cat(rows[0]), torch.cat(rows[1]))

    return gaps


def chamfer(first: Any, second: Any) -> torch.Tensor:
    """
    点の集まりどうしの近さ (Chamfer distance) を計算する関数

    Parameters
    ----------
    first: Any
        点の集まり (点の数, 次元) か, 件ごとの点の集まり (件, 点の数, 次元)
    second: Any
        もう 1 つの点の集まり. 片方の軸が 2 つなら, その 1 つの集まりを全ての件
        と比べる

    Returns
    ----------
    result: torch.Tensor
        両側から見た, 一番近い点までの距離の 2 乗の平均の和 (件ごとなら, その
        件での平均)

    Raises
    ----------
    FormulaError
        点の集まりの形でないか, 件か座標の数が違うか, 点の組が多すぎる場合
    """
    check_clouds("chamfer", first, second)
    if first.ndim == second.ndim == 2:
        table = distances(first, second, "chamfer") ** 2
        return table.amin(1).mean() + table.amin(0).mean()

    # 件ごとの集まりは, 件の軸を 1 つにまとめ, 1 件ずつ一番近い点を探す
    check_count("chamfer", first.shape[-2], second.shape[-2])
    items = torch.broadcast_shapes(first.shape[:-2], second.shape[:-2])
    clouds = [points.expand(*items, *points.shape[-2:]).flatten(0, -3)
              for points in (first, second)]
    forward, backward = nearest_gaps(*clouds)
    result = forward.mean() + backward.mean()

    return result


def same_shape(first: Any, second: Any) -> tuple:
    """
    比べる 2 つの値の形がそろっていることを確かめる関数

    Parameters
    ----------
    first: Any
        値
    second: Any
        比べる値 (数なら, どの形にも合う)

    Returns
    ----------
    pair: tuple
        tensor にした 2 つの値

    Raises
    ----------
    ShapeError
        形が違う場合 (広げて計算すると, 別の件どうしを比べてしまうため)
    """
    pair = tensor_of(first), tensor_of(second)
    if pair[1].ndim and pair[0].ndim and pair[0].shape != pair[1].shape:
        raise ShapeError(
            "比べる 2 つの値の形が違います "
            f"({shape_text(pair[0])} と {shape_text(pair[1])})。"
            f"{axis_advice(*pair)}"
        )

    return pair


def gap_loss(function: Callable, first: Any, second: Any) -> torch.Tensor:
    """
    差から loss を計算する関数

    Parameters
    ----------
    function: Callable
        差から, 要素ごとの実数の loss を返す関数
    first: Any
        値
    second: Any
        比べる値

    Returns
    ----------
    loss: torch.Tensor
        平均の loss
    """
    left, right = same_shape(first, second)
    loss = function(left - right).mean()

    return loss


def huber(gap: torch.Tensor) -> torch.Tensor:
    """
    Huber loss を要素ごとに計算する関数

    Parameters
    ----------
    gap: torch.Tensor
        差

    Returns
    ----------
    loss: torch.Tensor
        1 までは 2 乗の半分, 1 からは直線の loss
    """
    size = gap.abs()
    loss = torch.where(size < 1, 0.5 * size ** 2, size - 0.5)

    return loss


def cross_entropy(logits: Any, target: Any) -> torch.Tensor:
    """
    cross entropy を計算する関数

    Parameters
    ----------
    logits: Any
        最後の軸がクラスか語彙の値
    target: Any
        正しい番号. -100 の所は数えない

    Returns
    ----------
    loss: torch.Tensor
        数える所の loss の平均 (数える所が 1 つも無ければ, 勾配も 0 の 0)

    Raises
    ----------
    FormulaError
        番号に整数でない値がある場合
    """
    index = label_numbers("ce", target)
    if index.ndim == logits.ndim and index.shape[-1] == 1:
        index = index[..., 0]
    if index.numel() * logits.shape[-1] == logits.numel() and (
        all_hold(index == IGNORED)
    ):
        # 0 個の平均は NaN になり, 学習が止まる. 何も選ばない和にして, logits と
        # のつながりを残す (0 を掛けると, 無限大の logits で NaN になるため)
        loss = logits.reshape(-1)[:0].sum()
        return loss
    loss = nn.CrossEntropyLoss()(
        logits.reshape(-1, logits.shape[-1]), index.reshape(-1)
    )

    return loss


def binary_cross_entropy(logits: Any, target: Any) -> torch.Tensor:
    """
    binary cross entropy を計算する関数

    Parameters
    ----------
    logits: Any
        シグモイドに通す前の値
    target: Any
        0 か 1

    Returns
    ----------
    loss: torch.Tensor
        平均の loss
    """
    left, right = together(*same_shape(logits, target))
    loss = nn.BCEWithLogitsLoss()(left, right.expand_as(left))

    return loss


def divergence(
    teacher: Any, logits: Any, counted: Any = None
) -> torch.Tensor:
    """
    手本の分布から見た KL divergence を計算する関数

    Parameters
    ----------
    teacher: Any
        手本の logits
    logits: Any
        モデルの logits
    counted: Any = None
        数える位置 (0 の位置は数えない). 形は, logits の最後の軸を除いたもの.
        None なら全て数える

    Returns
    ----------
    loss: torch.Tensor
        最後の軸で合計し, 数える位置で平均した KL divergence (数える位置が
        1 つも無ければ 0)

    Raises
    ----------
    FormulaError
        数える位置の形が合わない場合
    """
    left, right = same_shape(teacher, logits)
    wanted, given = left.log_softmax(-1), right.log_softmax(-1)
    gaps = (wanted.exp() * (wanted - given)).sum(-1)
    if counted is None:
        loss = gaps.mean()
        return loss
    flags = plain_tensor(counted, gaps.device) != 0
    if flags.shape != gaps.shape:
        raise FormulaError(
            f"kl の数える位置の形 ({shape_text(flags)}) が、logits の最後の軸"
            f"を除いた形 ({shape_text(gaps)}) と合いません。"
        )
    chosen = gaps.where(flags, torch.zeros_like(gaps))
    loss = chosen.sum() / flags.sum().clamp(min=1)

    return loss


def gaussian_divergence(mean: Any, log_variance: Any) -> torch.Tensor:
    """
    正規分布と標準正規分布の KL divergence を計算する関数

    Parameters
    ----------
    mean: Any
        平均
    log_variance: Any
        分散の log

    Returns
    ----------
    loss: torch.Tensor
        要素ごとの KL divergence の平均
    """
    left, right = same_shape(mean, log_variance)
    loss = 0.5 * (left ** 2 + right.exp() - 1 - right).mean()

    return loss


def contrast(
    first: Any, second: Any, temperature: Any = None
) -> torch.Tensor:
    """
    InfoNCE を計算する関数

    Parameters
    ----------
    first: Any
        表現 (件数, 次元)
    second: Any
        同じ件の, もう 1 つの表現
    temperature: Any = None
        温度 (None なら 0.1)

    Returns
    ----------
    loss: torch.Tensor
        両側から見た loss の平均
    """
    left, right = same_shape(first, second)
    check_count("nce", *left.shape[:1], *right.shape[:1])
    table = directions(left) @ directions(right).T / (
        0.1 if temperature is None else temperature
    )
    index = torch.arange(len(table), device=table.device)
    loss = (cross_entropy(table, index) + cross_entropy(table.T, index)) / 2

    return loss


def directions(value: torch.Tensor) -> torch.Tensor:
    """
    最後の軸の長さを 1 にした値を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    result: torch.Tensor
        向きだけの値 (長さが 0 の所は 0 のまま)
    """
    length = root(squared(value).sum(-1, keepdim=True))
    result = value / torch.where(length > 0, length, torch.ones_like(length))

    return result


def cosine(first: Any, second: Any) -> torch.Tensor:
    """
    最後の軸のコサイン類似度を計算する関数 (複素数なら複素数の値)

    Parameters
    ----------
    first: Any
        値
    second: Any
        比べる値

    Returns
    ----------
    result: torch.Tensor
        コサイン類似度
    """
    left, right = same_shape(first, second)
    result = (directions(left) * directions(right).conj()).sum(-1)

    return result


def joined(function: Callable, first: Any, second: Any) -> torch.Tensor:
    """
    2 つの実数の値から複素数を作る関数

    Parameters
    ----------
    function: Callable
        torch.complex か torch.polar
    first: Any
        実部か大きさ
    second: Any
        虚部か位相

    Returns
    ----------
    result: torch.Tensor
        複素数
    """
    left, right = torch.broadcast_tensors(*together(first, second))
    result = function(left, right)

    return result


def stopped(value: Any) -> torch.Tensor:
    """
    勾配を流さない値を返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    result: torch.Tensor
        同じ値
    """
    result = tensor_of(value).detach()

    return result


def size_of(name: str, value: Any) -> int:
    """
    大きさに使う正の整数を読む関数

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    value: Any
        書いた値

    Returns
    ----------
    size: int
        1 以上の整数

    Raises
    ----------
    FormulaError
        1 以上の整数の数でない場合
    """
    plain = isinstance(value, (int, float)) and float(value).is_integer()
    if not plain or value < 1:
        raise FormulaError(f"{name} の大きさには、正の整数を書いてください。")
    size = int(value)

    return size


def check_count(name: str, *sizes: int) -> None:
    """
    作る値の数が, 上限までであることを確かめる関数

    件数のように今ある値で決まる大きさは, 書き間違いでは増えないので渡さない.
    渡すと, 普通の学習が件数を増やしただけで止まる

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    sizes: int
        軸ごとの大きさ

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        書き間違いなどで, メモリに入らない大きさになる場合
    """
    count = math.prod(sizes)
    if count > MAX_SIZE:
        raise FormulaError(
            f"{name} で作る値が多すぎます ({count:,} 個)。{MAX_SIZE:,} 個まで"
            "にしてください。"
        )


def plain_tensor(
    value: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    整数は整数のまま, 数を tensor にする関数

    Parameters
    ----------
    value: Any
        数か tensor
    device: Optional[torch.device] = None
        数を置くデバイス (None なら CPU)

    Returns
    ----------
    tensor: torch.Tensor
        tensor (渡した tensor はそのまま)
    """
    tensor = value if isinstance(value, torch.Tensor) else (
        torch.as_tensor(value, device=device)
    )

    return tensor


def whole_numbers(name: str, value: Any) -> torch.Tensor:
    """
    番号の tensor であることを確かめる関数

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    value: Any
        番号

    Returns
    ----------
    numbers: torch.Tensor
        整数の tensor

    Raises
    ----------
    FormulaError
        整数でない値か, 複素数がある場合
    """
    # データの列は小数の型で届くことがあるので, 値が整数なら受け付ける
    numbers = numbers_of(plain_tensor(value))
    if numbers is None:
        raise FormulaError(
            f"{name} の番号が整数ではありません。int( ) で囲んで整数にして"
            "ください。"
        )

    return numbers


def reshape(
    value: Any, *sizes: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    値の順を変えずに, 形だけを変える関数

    Parameters
    ----------
    value: Any
        値
    sizes: Any
        新しい軸ごとの大きさ. 1 か所だけ -1 と書けて, 残りの数から決まる
    device: Optional[torch.device] = None
        値が数のときに置くデバイス

    Returns
    ----------
    result: torch.Tensor
        形を変えた値

    Raises
    ----------
    FormulaError
        大きさを読めないか, 値の数と合わない場合
    """
    tensor = plain_tensor(value, device)
    open_places = [size for size in sizes
                   if isinstance(size, (int, float)) and size == -1]
    fixed = [size_of("reshape", size) for size in sizes
             if not (isinstance(size, (int, float)) and size == -1)]
    count = math.prod(fixed)
    if len(open_places) > 1:
        raise FormulaError("reshape の -1 は、1 か所だけに書いてください。")
    if tensor.numel() % count or (
        not open_places and count != tensor.numel()
    ):
        raise FormulaError(
            f"reshape の大きさが、値の数と合いません (値の形は "
            f"{shape_text(tensor)}、数は {tensor.numel()})。掛けて "
            f"{tensor.numel()} になる大きさか、1 か所に -1 を書いてください。"
        )
    result = tensor.reshape([int(size) for size in sizes])

    return result


def alike(
    values: tuple, device: Optional[torch.device] = None
) -> list[torch.Tensor]:
    """
    並べる値の種類とデバイスをそろえる関数 (整数だけなら整数のまま)

    Parameters
    ----------
    values: tuple
        数か tensor
    device: Optional[torch.device] = None
        置くデバイス

    Returns
    ----------
    tensors: list[torch.Tensor]
        同じ種類の tensor. 数は, 並べた tensor の種類に合わせる
    """
    kinds = [value.dtype for value in values
             if isinstance(value, torch.Tensor)]
    kind = reduce(torch.promote_types, kinds) if kinds else None
    for value in values:
        if not isinstance(value, torch.Tensor):
            kind = torch.as_tensor(value).dtype if kind is None else (
                torch.result_type(torch.empty(1, dtype=kind), value)
            )
    tensors = [torch.as_tensor(value, dtype=kind, device=device)
               for value in values]

    return tensors


def join(
    *values: Any, dim: Any = None, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    今ある軸に沿ってつなぐ関数

    Parameters
    ----------
    values: Any
        つなぐ値
    dim: Any = None
        つなぐ軸 (None なら先頭)
    device: Optional[torch.device] = None
        置くデバイス

    Returns
    ----------
    result: torch.Tensor
        つないだ値

    Raises
    ----------
    FormulaError
        つなぐ軸のほかの形がそろわない場合
    """
    tensors = alike(values, device)
    axis = int(dim or 0)
    first = tensors[0]
    if any(not item.ndim or item.ndim != first.ndim for item in tensors):
        raise FormulaError(
            "cat でつなぐ値は、軸の数をそろえてください "
            f"({'、'.join(map(shape_text, tensors))})。1 つの数と、新しい軸に"
            "並べる値は、[a, b] と書きます。"
        )
    if -first.ndim <= axis < first.ndim and any(
        without_axis(item, axis) != without_axis(first, axis)
        for item in tensors
    ):
        raise FormulaError(
            "cat でつなぐ値の形が、つなぐ軸のほかでそろいません "
            f"({'、'.join(map(shape_text, tensors))})。"
        )
    result = torch.cat(tensors, dim=axis)

    return result


def without_axis(value: torch.Tensor, axis: int) -> list[int]:
    """
    1 つの軸を除いた形を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値
    axis: int
        除く軸

    Returns
    ----------
    sizes: list[int]
        残りの大きさ
    """
    sizes = list(value.shape)
    sizes.pop(axis)

    return sizes


def pile(
    *values: Any, dim: Any = None, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    新しい軸を作って並べる関数

    Parameters
    ----------
    values: Any
        並べる値 (1 つの数も可)
    dim: Any = None
        新しい軸の場所 (None なら先頭)
    device: Optional[torch.device] = None
        置くデバイス

    Returns
    ----------
    result: torch.Tensor
        並べた値

    Raises
    ----------
    FormulaError
        形がそろわない場合
    """
    tensors = alike(values, device)
    if any(item.shape != tensors[0].shape for item in tensors):
        raise FormulaError(
            "[ ] か stack で並べる値の形がそろいません "
            f"({'、'.join(map(shape_text, tensors))})。"
        )
    result = torch.stack(tensors, dim=int(dim or 0))

    return result


def filled(
    name: str, *sizes: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    全て 0 か, 全て 1 の表を作る関数

    Parameters
    ----------
    name: str
        zeros か ones
    sizes: Any
        軸ごとの大きさ
    device: Optional[torch.device] = None
        作るデバイス

    Returns
    ----------
    result: torch.Tensor
        小数の表
    """
    shape = [size_of(name, size) for size in sizes]
    check_count(name, *shape)
    result = torch.full(shape, float(name == "ones"), device=device)

    return result


def counting(
    size: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    0 から始まる整数の並びを作る関数

    Parameters
    ----------
    size: Any
        並べる数
    device: Optional[torch.device] = None
        作るデバイス

    Returns
    ----------
    result: torch.Tensor
        0 から size - 1 までの整数
    """
    count = size_of("arange", size)
    check_count("arange", count)
    result = torch.arange(count, device=device)

    return result


def evenly(
    start: Any, end: Any, size: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    間隔の等しい並びを作る関数

    Parameters
    ----------
    start: Any
        始めの値 (求める値なら, 勾配も流れる)
    end: Any
        終わりの値
    size: Any
        点の数 (1 なら始めの値だけ)
    device: Optional[torch.device] = None
        作るデバイス

    Returns
    ----------
    result: torch.Tensor
        両端を含む並び

    Raises
    ----------
    FormulaError
        端が 1 つの実数でない場合
    """
    count = size_of("linspace", size)
    check_count("linspace", count)
    ends = [tensor_of(value) for value in (start, end)]
    if any(item.numel() != 1 or item.is_complex() for item in ends):
        raise FormulaError(
            "linspace の始めと終わりには、実数を 1 つずつ書いてください。"
        )
    if isinstance(start, torch.Tensor) or isinstance(end, torch.Tensor):
        # torch.linspace は端に勾配を流さないので, 割合から計算
        low, high = (item.reshape(()).to(device) for item in ends)
        share = torch.linspace(
            0, 1, count, dtype=torch.result_type(low, high), device=device
        )
        result = low * (1 - share) + high * share
    else:
        result = torch.linspace(start, end, count, device=device)

    return result


def one_hot(
    index: Any, size: Any, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    番号の所だけ 1 の並びを作る関数

    Parameters
    ----------
    index: Any
        番号
    size: Any
        種類の数
    device: Optional[torch.device] = None
        番号が数のときに作るデバイス

    Returns
    ----------
    result: torch.Tensor
        最後に種類の軸を足した, 0 か 1 の小数 (モデルにそのまま渡せる)

    Raises
    ----------
    FormulaError
        番号が整数でないか, 種類の数の範囲に無い場合
    """
    count = size_of("one_hot", size)
    numbers = whole_numbers("one_hot", index)
    if not isinstance(index, torch.Tensor):
        numbers = numbers.to(device)
    check_count("one_hot", numbers.numel(), count)
    check_numbers("one_hot", numbers, count)
    places = torch.arange(count, device=numbers.device)
    result = (numbers.unsqueeze(-1) == places).to(torch.get_default_dtype())

    return result


def check_numbers(
    name: str, numbers: torch.Tensor, count: int, note: str = ""
) -> None:
    """
    番号が, 0 から種類の数より小さい範囲にあることを確かめる関数

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    numbers: torch.Tensor
        番号
    count: int
        種類の数
    note: str = ""
        種類の数の決め方など, 文の後ろに添える案内

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        範囲に無い番号がある場合
    """
    outside = (numbers < 0) | (numbers >= count)
    if not numbers.numel() or all_hold(~outside):
        return
    raise FormulaError(
        f"{name} の番号が、0 から {count - 1} の範囲にありません"
        f"{outside_text(numbers, outside)}。{note}"
    )


def outside_text(numbers: torch.Tensor, outside: torch.Tensor) -> str:
    """
    エラーの文に添える, 範囲に無い番号の個数と始めの場所を書く関数

    Parameters
    ----------
    numbers: torch.Tensor
        番号
    outside: torch.Tensor
        範囲に無い番号の所が True の tensor

    Returns
    ----------
    text: str
        かっこに入れた文 (torch.vmap の中では値を読めないので空)
    """
    try:
        first = outside.nonzero()[0].tolist()
        amount, number = int(outside.sum()), int(numbers[tuple(first)])
    except RuntimeError:
        return ""
    place = (f"、番号の並びの位置 {first} (0 から数える) にあります"
             if first else "")
    text = f" (範囲の外は {amount:,} 個で、始めは {number}{place})"

    return text


def shown(text: str, *numbers: torch.Tensor) -> str:
    """
    エラーの文に, 渡された番号を入れる関数

    Parameters
    ----------
    text: str
        番号を入れる所を {} にした文
    numbers: torch.Tensor
        番号

    Returns
    ----------
    filled: str
        番号を入れた文 (torch.vmap の中では値を読めないので空)
    """
    try:
        filled = text.format(*(int(number) for number in numbers))
    except RuntimeError:
        filled = ""

    return filled


def grouped(
    name: str, value: Any, index: Any, count: Any, dim: Any = None
) -> torch.Tensor:
    """
    番号が同じ値を, 合計か最小か最大にまとめる関数

    x[番号] は x の値を番号ごとに取り出す. この関数は逆の向きで, 番号 1 つに
    つき 1 つある値を, 番号 0, 1, 2 の順の並びにまとめる

    Parameters
    ----------
    name: str
        関数の名前 (sum_at, min_at, max_at のどれか)
    value: Any
        まとめる値. 番号の軸の後ろに, 別の軸があってもよい. 1 つの数なら, 全て
        の番号に同じ数を使う
    index: Any
        0 から始まる番号
    count: Any
        番号の数. 並びなら, その長さ
    dim: Any = None
        番号が並ぶ, 値の軸 (None なら先頭)

    Returns
    ----------
    result: torch.Tensor
        まとめた値. 値の無い番号は, 合計が 0, 最小が無限大, 最大がマイナスの
        無限大 (整数では, 最も大きい整数と最も小さい整数)

    Raises
    ----------
    FormulaError
        番号が整数でないか範囲に無い場合と, 値の形が番号に合わない場合
    """
    if not isinstance(index, torch.Tensor) or not index.ndim:
        raise FormulaError(
            f"{name} の 2 つ目には、番号の並びを書いてください。"
        )
    size, note = slot_count(name, count)
    if size < CHECKED.get(index, size + 1):
        check_numbers(name, label_numbers(name, index), size, note)
        CHECKED[index] = size
    numbers = index.long()
    values = plain_tensor(value, numbers.device)
    if not (values.is_floating_point() or values.is_complex()):
        values = values.long()
    if not values.ndim:
        values, dim = values.expand(numbers.shape), None
    axis = 0 if dim is None else int(dim)
    if not -values.ndim <= axis < values.ndim:
        raise FormulaError(
            f"{name} の dim={axis} の軸は値にありません (値の形は "
            f"{shape_text(values)})。"
        )
    axis %= values.ndim
    if values.shape[axis:axis + numbers.ndim] != numbers.shape:
        place = f" {axis} 番目 (0 から数える) の" if axis else "先頭の"
        movable = dim is None and values.ndim > numbers.ndim
        advice = ("番号の軸が先頭でなければ、dim= で指定してください。"
                  if movable else "")
        raise FormulaError(
            f"{name} の値の形 ({shape_text(values)}) が、番号の形 "
            f"({shape_text(numbers)}) と合いません。値の{place}軸に、番号と"
            f"同じ数だけ並べてください。{advice}"
        )

    # 番号の軸が 2 つ以上なら, 1 つの並びに直す
    values = values.flatten(axis, axis + numbers.ndim - 1)
    places = numbers.reshape(-1)
    shape = [*values.shape[:axis], size, *values.shape[axis + 1:]]
    made = {"dtype": values.dtype, "device": values.device}
    if name == "sum_at":
        result = torch.zeros(shape, **made).index_add(axis, places, values)
        return result
    check_order(values)
    if values.is_floating_point():
        low, high = -math.inf, math.inf
    else:
        limits = torch.iinfo(values.dtype)
        low, high = limits.min, limits.max
    empty, way = (high, "amin") if name == "min_at" else (low, "amax")
    column = [1] * values.ndim
    column[axis] = -1
    result = torch.full(shape, empty, **made).scatter_reduce(
        axis, places.reshape(column).expand_as(values), values, way
    )

    return result


def slot_count(name: str, count: Any) -> tuple[int, str]:
    """
    まとめる番号の数を読む関数

    Parameters
    ----------
    name: str
        関数の名前 (エラーの文に使う)
    count: Any
        数か, 長さを合わせる並び

    Returns
    ----------
    found: tuple[int, str]
        番号の数と, 番号が範囲に無いときに添える案内

    Raises
    ----------
    FormulaError
        並びでも, 正の整数でもない場合
    """
    if isinstance(count, torch.Tensor) and count.ndim:
        found = len(count), (
            f"番号の数は、3 つ目に書いた並びの長さ ({len(count)}) です。"
        )
        return found
    plain = count.item() if isinstance(count, torch.Tensor) else count
    try:
        size = size_of(name, plain)
    except FormulaError:
        raise FormulaError(
            f"{name} の 3 つ目 (番号の数) には、正の整数か、長さを合わせる"
            "並び (頂点ごとの値など) を書いてください。"
        ) from None
    check_count(name, size)
    found = size, ""

    return found


def put(value: Any, index: Any, new: Any) -> torch.Tensor:
    """
    先頭の軸の 1 か所を替えた値を返す関数

    Parameters
    ----------
    value: Any
        元の値 (変わらない)
    index: Any
        替える番号 (負の数は後ろから)
    new: Any
        入れる値. 1 つの数か, 替える所と同じ形

    Returns
    ----------
    result: torch.Tensor
        替えた値. 勾配は, 替えない所は元の値へ, 替えた所は入れた値へ流れる

    Raises
    ----------
    FormulaError
        番号が 1 つの整数でないか, 形が合わない場合
    """
    place = whole_numbers("put", index)
    if place.numel() != 1:
        raise FormulaError(
            "put の番号には、1 つの整数を書いてください (渡した番号の形は "
            f"{shape_text(place)})。"
        )
    if not isinstance(value, torch.Tensor) or not value.ndim:
        raise FormulaError("put の 1 つ目には、軸のある値を書いてください。")
    place, count = place.reshape(()).to(value.device), len(value)
    if not all_hold((place >= -count) & (place < count)):
        raise FormulaError(
            f"put の番号{shown(' {} ', place)}に当たる所がありません。0 から "
            f"{count - 1} までにしてください。"
        )
    base, filled = alike((value, new), value.device)
    if filled.ndim and filled.shape != value.shape[1:]:
        raise FormulaError(
            f"put で入れる値の形 ({shape_text(filled)}) が、替える所の形 "
            f"({shape_text(value[0])}) と合いません。"
        )
    spots = torch.arange(count, device=value.device)
    chosen = (spots == place % count).reshape(
        -1, *[1] * (value.ndim - 1)
    )
    result = torch.where(chosen, filled, base)

    return result


def truncated(value: Any) -> Any:
    """
    小数点の下を切り捨てた整数を返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    result: Any
        0 に近い方の整数 (数なら数のまま)

    Raises
    ----------
    FormulaError
        複素数か, 無限大か NaN がある場合
    """
    if not isinstance(value, torch.Tensor):
        return int(value)
    if value.is_complex():
        raise FormulaError(
            "int に複素数は書けません。real( ) などで実数にしてください。"
        )
    if value.is_floating_point() and not all_hold(value.isfinite()):
        raise FormulaError("int に渡した値に、無限大か NaN があります。")
    result = value.long()

    return result


def place_of_extreme(
    function: Callable, value: Any, dim: Any = None
) -> torch.Tensor:
    """
    最大か最小の値の番号を返す関数

    Parameters
    ----------
    function: Callable
        torch.argmax か torch.argmin
    value: Any
        値
    dim: Any = None
        比べる軸 (軸が 1 つの値なら省ける)

    Returns
    ----------
    result: torch.Tensor
        番号

    Raises
    ----------
    FormulaError
        軸が 2 つ以上の値で, 比べる軸を書いていない場合 (全体を 1 列に並べた
        番号になり, 1 件ごとの番号と比べても, エラーにならずに外れるため)
    """
    check_order(value)
    tensor = plain_tensor(value)
    if dim is None and tensor.ndim > 1:
        name = function.__name__
        side, sample = (
            ("大きい", "logits") if name == "argmax" else ("小さい", "x")
        )
        raise FormulaError(
            f"{name} に渡した値には軸が {tensor.ndim} つあります (形は "
            f"{shape_text(tensor)})。どの軸で最も{side}番号を取るかを dim で"
            f"書いてください。例: {name}({sample}, dim=-1)。"
        )
    result = function(tensor, dim=None if dim is None else int(dim))

    return result


def order_of(value: Any, dim: Any = None) -> torch.Tensor:
    """
    小さい順に並べたときの番号を返す関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        並べる軸 (None なら最後の軸)

    Returns
    ----------
    result: torch.Tensor
        番号 (同じ値は, 前にある方が先)
    """
    check_order(value)
    result = torch.argsort(
        plain_tensor(value), dim=-1 if dim is None else int(dim), stable=True
    )

    return result


def log_probability(logits: Any, labels: Any) -> torch.Tensor:
    """
    番号の列の log 確率を, 1 件ごとに合計する関数

    logits と番号の位置はずらさない. 次の単語を当てるモデルなら, 渡す前に
    logits の終わりと番号の始めを 1 つずつ除く

    Parameters
    ----------
    logits: Any
        最後の軸がクラスか語彙の値. 例: (件数, 長さ, 語彙の数)
    labels: Any
        番号. -100 の位置は数えない

    Returns
    ----------
    result: torch.Tensor
        先頭の軸 (件) ごとの合計

    Raises
    ----------
    FormulaError
        番号の形か範囲が合わないか, 整数でない値がある場合
    """
    index = label_numbers("logp", labels)
    if index.ndim == logits.ndim and index.shape[-1] == 1:
        index = index[..., 0]
    if not index.ndim or index.shape != logits.shape[:-1]:
        raise FormulaError(
            f"logp の番号の形 ({shape_text(index)}) が、logits の最後の軸を"
            f"除いた形 ({shape_text(logits[..., 0])}) と合いません。"
        )
    counted = index != IGNORED
    index = index.where(counted, torch.zeros_like(index))
    check_numbers("logp", index, logits.shape[-1])
    found = tensor_of(logits).log_softmax(-1).gather(
        -1, index.unsqueeze(-1)
    )[..., 0]
    found = found.where(counted, torch.zeros_like(found))
    result = found.reshape(len(found), -1).sum(1)

    return result


def outer_product(first: Any, second: Any) -> torch.Tensor:
    """
    3 次元の外積を計算する関数

    Parameters
    ----------
    first: Any
        最後の軸が 3 つの成分の値
    second: Any
        もう 1 つの値

    Returns
    ----------
    result: torch.Tensor
        外積

    Raises
    ----------
    FormulaError
        最後の軸の大きさが 3 でない場合
    """
    pair = together(first, second)
    if any(not item.ndim or item.shape[-1] != 3 for item in pair):
        raise FormulaError(
            "cross には、最後の軸が 3 つの成分の値を渡してください (渡した"
            f"形は {'、'.join(map(shape_text, pair))})。"
        )
    result = torch.linalg.cross(*torch.broadcast_tensors(*pair), dim=-1)

    return result


def singular_parts(matrix: Any) -> tuple:
    """
    特異値分解を計算する関数

    Parameters
    ----------
    matrix: Any
        行列 (前に軸があれば, 行列ごと)

    Returns
    ----------
    parts: tuple
        左の特異ベクトル U, 特異値 s (大きい順), 右の特異ベクトル V. 元の
        行列は U @ diag(s) @ (V の共役転置)
    """
    left, sizes, right = torch.linalg.svd(
        tensor_of(matrix), full_matrices=False
    )
    parts = left, sizes, right.mH

    return parts


def eigen_parts(matrix: Any) -> tuple:
    """
    対称な行列 (複素数ならエルミート行列) の固有値を計算する関数

    Parameters
    ----------
    matrix: Any
        行列 (前に軸があれば, 行列ごと)

    Returns
    ----------
    parts: tuple
        固有値 (小さい順の実数) と, 列が固有ベクトルの行列

    Raises
    ----------
    FormulaError
        対称でない場合 (下の三角だけを使った, 別の行列の答えになるため)
    """
    tensor = tensor_of(matrix)
    if tensor.ndim > 1 and tensor.shape[-1] == tensor.shape[-2] and (
        tensor.numel()
    ):
        with torch.no_grad():
            # 重ねて渡したほかの行列の大きさに左右されないように, 行列ごと
            gap = (tensor - tensor.mH).abs().amax((-2, -1))
            size = tensor.abs().amax((-2, -1))
            uneven = not all_hold(~(gap > SYMMETRY * size))
        if uneven:
            raise FormulaError(
                "eigh には対称な行列 (複素数なら、共役転置と同じ行列) を渡して"
                "ください。例: eigh((A + transpose(A)) / 2)。"
            )
    values, vectors = torch.linalg.eigh(tensor)
    parts = values, vectors

    return parts


def solution(
    matrix: Any, target: Any, skips: bool = False
) -> torch.Tensor:
    """
    連立方程式を解く関数

    Parameters
    ----------
    matrix: Any
        左の行列 A (前に軸があれば, 行列ごと)
    target: Any
        右の値 b (並びか, 解く組を列に並べた表)
    skips: bool = False
        解けない行列の答えを, エラーにせず NaN にするか

    Returns
    ----------
    result: torch.Tensor
        A @ x = b になる x (b と同じ形)

    Raises
    ----------
    ShapeError
        形が合わないか, 丸めの誤差だけで答えが変わる行列の場合
    """
    left, right = tensor_of(matrix), tensor_of(target)
    if left.ndim < 2 or left.shape[-1] != left.shape[-2]:
        raise ShapeError(
            "solve(A, b) の A には、行と列の数が同じ表を渡してください。違うと"
            "きは、lstsq(A, b) で A @ x と b の差の 2 乗の合計が最小の x を求"
            "められます。"
        )
    columns, single = columns_of(("solve", "A", "b"), left, right)
    # 右の値の丸めの誤差は, 条件数が大きくても答えにほとんど響かないので見ない
    limit = SOLVABLE / torch.finfo(left.dtype).eps
    result = solved(
        *widened(left, columns), limit,
        "この行列では、答えが正しく決まりません{}。ある行をほかの行の組み合わ"
        "せで作れるか、それに近いと、こうなります。"
        f"A + 0.01 * eye({left.shape[-1]}) のように、対角に小さい数を足してく"
        "ださい。A が transpose(X) @ X の形なら、lstsq(X, y, 0.01) と書けま"
        "す。", skips
    )
    result = narrowed(result, left, right)
    result = result.squeeze(-1) if single else result

    return result


def least_squares(
    table: Any, target: Any, strength: Any = 0, skips: bool = False
) -> torch.Tensor:
    """
    最小 2 乗法の解を計算する関数

    transpose(X) @ X を単精度で作ると, 強さが小さいときに答えも勾配も合わなく
    なるので, 行列を作る所から倍精度で計算する

    Parameters
    ----------
    table: Any
        行がデータ, 列が係数の表 X (前に軸があれば, 表ごと)
    target: Any
        合わせる値 y (並びか, 合わせる組を列に並べた表)
    strength: Any = 0
        w の 2 乗の合計に掛ける 0 以上の数 (列ごとに書いてもよい)
    skips: bool = False
        w が 1 つに決まらないときの答えを, エラーにせず NaN にするか

    Returns
    ----------
    result: torch.Tensor
        X @ w と y の差の 2 乗の合計が最小の w

    Raises
    ----------
    ShapeError
        形が合わないか, w が 1 つに決まらない場合
    """
    left, right = tensor_of(table), tensor_of(target)
    if left.ndim < 2:
        raise ShapeError(
            "lstsq(X, y) の X には、行がデータ、列が係数の表を渡してください。"
        )
    columns, single = columns_of(("lstsq", "X", "y"), left, right)
    count = left.shape[-1]
    weights = torch.as_tensor(
        strength, dtype=None if isinstance(strength, torch.Tensor)
        else torch.float64
    )
    weights = weights.reshape(1) if weights.numel() == 1 else weights
    if weights.is_complex() or weights.shape[-1] not in (1, count) or (
        not all_hold(weights >= 0)
    ):
        raise ShapeError(
            "lstsq の 3 つ目には、0 以上の数を 1 つか、X の列の数 "
            f"({count} 個) だけ書いてください。"
        )
    left, columns, weights = widened(left, columns, weights)
    result = solved(
        left.mH @ left + torch.diag_embed(
            weights.expand(*weights.shape[:-1], count)
        ), left.mH @ columns, FITTABLE,
        "w が 1 つに決まりません{}。X のある列がほかの列の組み合わせで作れると"
        "きや、行の数が列の数より少ないときに、こうなります。lstsq(X, y, 0.01)"
        " のように 3 つ目に正の数を書くと、w が大きくなりすぎずに 1 つに決まり"
        "ます。すでに書いているときは、その数を大きくしてください。", skips
    )
    result = narrowed(result, tensor_of(table), right)
    result = result.squeeze(-1) if single else result

    return result


def columns_of(
    names: tuple[str, str, str], table: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    """
    方程式の右の値を, 解く組を列に並べた表にそろえる関数

    Parameters
    ----------
    names: tuple[str, str, str]
        エラーの文での, 関数と 2 つの値の名前
    table: torch.Tensor
        左の行列
    target: torch.Tensor
        右の値 (並びなら, 1 列の表にする)

    Returns
    ----------
    pair: tuple[torch.Tensor, bool]
        右の値の表と, 並びを渡したか

    Raises
    ----------
    ShapeError
        2 つの値の行の数が違うか, 右の値を並びとも表とも読める場合
    """
    name, left, right = names
    rows, shape = table.shape[-2], tuple(target.shape)
    single = target.ndim < 2 or target.shape == table.shape[:-1]
    # 件数が行の数と同じときだけ別の意味になるのを防ぐため, 決めずに断る. 1 行
    # なら, どちらに読んでも同じ値
    fits = all(size == count or 1 in (size, count) for size, count in zip(
        reversed(shape[:-2]), reversed(table.shape[:-2])
    ))
    if single and target.ndim > 1 and shape[-2] == rows > 1 and fits:
        listed = ", ".join(map(str, shape[1:]))
        axes = ", ".join([":"] * target.ndim)
        raise ShapeError(
            f"{right} の形 {shape_text(target)} は、{left} の表ごとに 1 つず"
            f"つの並びとも、どの {left} にも使う {rows} 行の表とも読めます。1 "
            f"つずつの並びなら {name}({left}, reshape({right}, -1, {listed}, "
            f"1))[{axes}, 0]、どの {left} にも使う表なら {name}({left}, "
            f"reshape({right}, 1, {shape[0]}, {listed})) と書いてください。"
        )
    columns = target.reshape(*target.shape, 1) if target.ndim else (
        target.reshape(1, 1)
    )
    columns = columns if single else target
    if columns.shape[-2] != rows:
        advice = (
            f"{right} の行ごとに解くときは、transpose({name}({left}, transpose"
            f"({right}))) と書いてください。"
        ) if columns.shape[-1] == rows else ""
        raise ShapeError(
            f"{name}({left}, {right}) の {left} と {right} の行の数をそろえて"
            f"ください ({rows} 行と {columns.shape[-2]} 行)。{advice}"
        )
    pair = columns, single

    return pair


def widened(*values: torch.Tensor) -> list[torch.Tensor]:
    """
    丸めの誤差を減らすため, 値を倍精度にそろえる関数

    Parameters
    ----------
    values: torch.Tensor
        値

    Returns
    ----------
    wide: list[torch.Tensor]
        倍精度の値 (複素数があれば, 倍精度の複素数)
    """
    kind = reduce(torch.promote_types, (value.dtype for value in values),
                  torch.float64)
    device = device_with(*values)
    # Mac の GPU は倍精度を計算できないので, CPU で計算
    if device.type == "mps":
        device = torch.device("cpu")
    wide = [value.to(device).to(kind) for value in values]

    return wide


def narrowed(result: torch.Tensor, *values: torch.Tensor) -> torch.Tensor:
    """
    倍精度で計算した値を, 渡した値の種類とデバイスに戻す関数

    Parameters
    ----------
    result: torch.Tensor
        倍精度の値
    values: torch.Tensor
        渡した値

    Returns
    ----------
    narrow: torch.Tensor
        渡した値と同じ種類の値
    """
    kind = reduce(torch.promote_types, (value.dtype for value in values))
    narrow = result.to(kind).to(device_with(*values))

    return narrow


def device_with(*values: torch.Tensor) -> torch.device:
    """
    値を計算するデバイスを返す関数

    Parameters
    ----------
    values: torch.Tensor
        値 (数だけから作った値は, GPU で学習していても CPU にある)

    Returns
    ----------
    device: torch.device
        GPU の値があればそのデバイス, 無ければ CPU
    """
    device = next((value.device for value in values
                   if value.device.type != "cpu"), torch.device("cpu"))

    return device


def solved(
    matrix: torch.Tensor, columns: torch.Tensor, limit: float, advice: str,
    skips: bool
) -> torch.Tensor:
    """
    解けることを確かめてから, 連立方程式を解く関数

    Parameters
    ----------
    matrix: torch.Tensor
        倍精度の行列
    columns: torch.Tensor
        右の値の表
    limit: float
        解けるとみなす条件数の上限
    advice: str
        解けないときの文 ({} に条件数を入れる)
    skips: bool
        解けない行列の答えを, エラーにせず NaN にするか

    Returns
    ----------
    result: torch.Tensor
        解 (行列に NaN か無限大があれば NaN)

    Raises
    ----------
    ShapeError
        条件数が上限を超える場合 (skips が True なら起きない)
    """
    sizes = condition_numbers(matrix)
    broken = (sizes > limit) & matrix.isfinite().all(-1).all(-1)

    # 前の軸の数が違うままだと, torch.vmap の中で組の軸と取り違えられる
    lead = torch.broadcast_shapes(matrix.shape[:-2], columns.shape[:-2])
    result = torch.linalg.solve_ex(
        matrix.expand(*lead, *matrix.shape[-2:]),
        columns.expand(*lead, *columns.shape[-2:])
    ).result
    if skips:
        result = torch.where(broken[..., None, None], math.nan, result)
    elif not all_hold(~broken):
        worst = torch.where(broken, sizes, 0.0).max()
        raise ShapeError(advice.format(size_text(worst)))

    return result


def size_text(size: torch.Tensor) -> str:
    """
    条件数を, エラーの文に入れる形にする関数

    Parameters
    ----------
    size: torch.Tensor
        条件数

    Returns
    ----------
    text: str
        「 (条件数は 3e+09)」のような文 (torch.vmap の中では値を読めないので
        空)
    """
    try:
        number = float(size)
    except RuntimeError:
        return ""
    text = f" (条件数は{'無限大' if math.isinf(number) else f' {number:.0e}'})"

    return text


@torch.no_grad()
def condition_numbers(matrix: torch.Tensor) -> torch.Tensor:
    """
    行列の要素の丸めの誤差が, 解の誤差に何倍になって現れるかの目安を返す関数

    普通の条件数は, 単位の違う行や列があるだけで大きくなる. こうした違いは解け
    るかに関わらないので, 行と列の大きさに依らない形 (|A の逆行列| @ |A|) で計
    算する

    Parameters
    ----------
    matrix: torch.Tensor
        行列 (前に軸があれば, 行列ごと)

    Returns
    ----------
    numbers: torch.Tensor
        行列ごとの条件数 (逆行列が無ければ無限大)
    """
    parts = matrix.abs()
    widths = parts.amax(-2)
    inverse, failed = torch.linalg.inv_ex(matrix)
    # 使うのは掛けた後の行の合計だけなので, 掛ける前に合計する (行列どうしを掛け
    # ると, 解く時間より長くかかる)
    totals = (parts / widths[..., None, :]).sum(-1, keepdim=True)
    spread = (inverse.abs() * widths[..., None]) @ totals
    numbers = torch.where(failed > 0, math.inf, spread[..., 0].amax(-1))

    return numbers


def contracted(subscripts: str, *values: Any) -> torch.Tensor:
    """
    軸に名前を付けて掛け, 残さない軸を合計する関数

    Parameters
    ----------
    subscripts: str
        値ごとの軸の名前と, 残す軸の名前. 例: ij,jk->ik
    values: Any
        値

    Returns
    ----------
    result: torch.Tensor
        計算した値

    Raises
    ----------
    FormulaError
        軸の数か, 同じ名前の軸の大きさが合わない場合
    """
    text = subscripts.replace(" ", "")
    terms, kept = text.split("->")
    tensors = alike(values, next(
        (value.device for value in values if isinstance(value, torch.Tensor)),
        None
    ))
    sizes: dict = {}
    for term, item in zip(terms.split(","), tensors, strict=True):
        if len(term) != item.ndim:
            raise FormulaError(
                f"einsum の {term} は軸が {len(term)} つの書き方ですが、渡した"
                f"値の形は {shape_text(item)} です。"
            )
        for name, size in zip(term, item.shape, strict=True):
            if sizes.setdefault(name, size) != size:
                raise FormulaError(
                    f"einsum の軸 {name} の大きさが合いません ({sizes[name]} "
                    f"と {size})。"
                )

    # 左から 2 つずつ掛けていくので, 途中に残る軸の大きさも数える. 件数のよう
    # に全ての値にある軸は, 掛けても増えないので数えない
    waiting = terms.split(",")
    shared = set(waiting[0]).intersection(*waiting)
    names = set(waiting.pop(0))
    while waiting:
        names |= set(waiting.pop(0))
        names &= set(kept).union(*waiting)
        check_count("einsum", *(sizes[name] for name in names - shared))
    result = torch.einsum(text, *tensors)

    return result


def convolution(
    value: Any, weight: Any, stride: Any = None, pad: Any = None
) -> torch.Tensor:
    """
    1 次元から 3 次元の畳み込みを計算する関数 (PyTorch と同じく, 重みは裏返
    さない)

    Parameters
    ----------
    value: Any
        値. フィルタを掛けるときは最後の 1 つから 3 つの軸が場所で, 前の軸は
        いくつでもよい. チャンネルを混ぜるときは (件数, チャンネル, 場所…)
    weight: Any
        (長さ), (縦, 横), (奥行き, 縦, 横) のどれかのフィルタか, (出すチャン
        ネル, 入れるチャンネル, 場所…) の重み. 3 つの軸の重みは, 値の軸が 3
        つなら (出すチャンネル, 入れるチャンネル, 長さ), 4 つ以上なら立体の
        フィルタとみなす
    stride: Any = None
        動かす幅 (None なら 1)
    pad: Any = None
        両端に足す 0 の数 (None なら足さない)

    Returns
    ----------
    result: torch.Tensor
        畳み込んだ値

    Raises
    ----------
    FormulaError
        形が合わないか, 重みのほうが値より大きい場合
    """
    if not isinstance(value, torch.Tensor) or not (
        isinstance(weight, torch.Tensor)
    ):
        raise FormulaError("conv の x と w には、軸のある値を渡してください。")
    # 整数は小数にしてから, 種類をそろえる
    signal, kernel = alike((tensor_of(value), tensor_of(weight)), value.device)
    # 軸が 3 つの重みは, 長さの並びを混ぜる重みと立体のフィルタの 2 通りに読め
    # る. 長さの並びの x は必ず 3 つの軸なので, x の軸の数で見分ける (大きさで
    # 見分けると, チャンネルの数の書き間違いが, 別の計算になって黙って進む)
    mixes = kernel.ndim > 3 or kernel.ndim == 3 and signal.ndim <= 3
    axes = kernel.ndim - 2 * mixes
    shapes = f"(x の形は {shape_text(value)}、w の形は {shape_text(weight)})"
    fits = kernel.ndim in range(1, 6) and (
        signal.ndim == kernel.ndim and signal.shape[1] == kernel.shape[1]
        if mixes else signal.ndim >= axes
    )
    if not fits:
        raise FormulaError(
            f"conv の x と w の形が合いません {shapes}。w が 長さ なら x の"
            "最後の軸に、縦 × 横 なら最後の 2 つの軸に、奥行き × 縦 × 横 なら"
            "最後の 3 つの軸に掛けます。w が 出す数 × 入れる数 × 長さ (か 縦 "
            "× 横、奥行き × 縦 × 横) なら、x は 件数 × 入れる数 × 長さ (か 縦 "
            "× 横、奥行き × 縦 × 横) にしてください。" + (
                "x が立体 1 つなら、stack(x) のように先頭に軸を 1 つ足してくだ"
                "さい。" if kernel.ndim == signal.ndim == 3 else ""
            )
        )
    step, margin = int(stride or 1), int(pad or 0)
    places = [size + 2 * margin for size in signal.shape[-axes:]]
    if any(size > room for size, room in zip(
        kernel.shape[-axes:], places, strict=True
    )):
        raise FormulaError(
            f"conv の w が x より大きいので、置ける場所がありません {shapes}。"
            "pad= で端に 0 を足すか、w を小さくしてください。"
        )

    # 端に足した後の値と, 出す値の数を確認. 件数は今ある値で決まり, 書き間違い
    # では増えないので, 1 件あたりで数える
    lead = signal.shape[:-axes]
    spots = [(room - size) // step + 1 for size, room in zip(
        kernel.shape[-axes:], places, strict=True
    )]
    check_count("conv", *lead[1:], *places)
    check_count("conv", *(kernel.shape[:1] if mixes else lead[1:]), *spots)

    # フィルタは, 前の軸を件にまとめて掛け, 終わりに戻す
    if not mixes:
        signal = signal.reshape(math.prod(lead), 1, *signal.shape[-axes:])
        kernel = kernel[None, None]
    function = (torch.conv1d, torch.conv2d, torch.conv3d)[axes - 1]
    result = function(signal, kernel, stride=step, padding=margin)
    if not mixes:
        result = result.reshape(*lead, *result.shape[2:])

    return result


def short_transform(value: Any, size: Any, step: Any) -> torch.Tensor:
    """
    短い区間ごとのフーリエ変換 (STFT) を計算する関数

    両端は折り返して足し, 時刻 k の区間の真ん中が k * step になる

    Parameters
    ----------
    value: Any
        最後の軸が時刻の値
    size: Any
        1 つの区間の長さ (Hann window を掛ける)
    step: Any
        ずらす数

    Returns
    ----------
    result: torch.Tensor
        (前の軸, 周波数, 時刻) の複素数. 周波数の数は size // 2 + 1 (複素数の
        値なら, 負の周波数もあるので size)

    Raises
    ----------
    FormulaError
        区間の長さが, 並びの長さの 2 倍以上の場合
    """
    window, hop = size_of("stft", size), size_of("stft", step)
    tensor = tensor_of(value)
    if not tensor.ndim or window // 2 >= tensor.shape[-1]:
        raise FormulaError(
            f"stft の区間の長さ {window} が、並びに対して長すぎます (値の形は "
            f"{shape_text(tensor)})。最後の軸の大きさの 2 倍より短くしてくだ"
            "さい。"
        )
    lead = tensor.shape[:-1]
    count = tensor.shape[-1] // hop + 1
    check_count("stft", *lead[1:], window, count)
    shape = torch.hann_window(window, device=tensor.device,
                              dtype=tensor.real.dtype)
    result = torch.stft(
        tensor.reshape(math.prod(lead), -1), window, hop, window=shape,
        onesided=not tensor.is_complex(), return_complex=True
    )
    result = result.reshape(*lead, *result.shape[1:])

    return result


def inverse_transform(
    value: Any, size: Any, step: Any, length: Any = None
) -> torch.Tensor:
    """
    周波数と時刻の表を, 波形に戻す関数 (short_transform の逆)

    区間ごとの波形に窓をもう一度掛けて足し, 窓の 2 乗の合計で割る. torch の
    istft と同じ値になる. torch の istft は, 形だけを調べる計算 (meta) で使え
    ない

    Parameters
    ----------
    value: Any
        (前の軸, 周波数, 時刻) の複素数. 周波数の数が size と同じなら, 複素数の
        波の表とみなす
    size: Any
        1 つの区間の長さ (Hann window を掛ける)
    step: Any
        ずらす数
    length: Any = None
        波形の長さか, 長さを合わせる波形 (最後の軸が時刻). None なら, (時刻の
        数 - 1) * step

    Returns
    ----------
    result: torch.Tensor
        (前の軸, 長さ) の波形

    Raises
    ----------
    FormulaError
        複素数の表でない場合, 周波数の数が区間の長さに合わない場合, ずらす数が
        区間の長さの半分より大きい場合と, 長さが表から戻せる範囲に無い場合
    """
    window, hop = size_of("istft", size), size_of("istft", step)
    tensor = tensor_of(value)
    if not tensor.is_complex():
        raise FormulaError(
            "istft に渡す表は複素数にしてください。強さだけでは、波の山と谷の"
            "位置 (位相) が決まりません。強さと位相があれば、polar(強さ, 位相) "
            "を渡します。"
        )
    single = tensor.ndim > 1 and tensor.shape[-2] == window // 2 + 1
    if not single and (tensor.ndim < 2 or tensor.shape[-2] != window):
        raise FormulaError(
            f"istft に渡す表の形が、区間の長さ {window} に合いません (表の形は "
            f"{shape_text(tensor)})。最後の 2 つの軸を、周波数、時刻の順にし、"
            f"周波数の数を {window // 2 + 1} にしてください。"
        )
    if 2 * hop > window:
        raise FormulaError(
            f"istft のずらす数 {hop} は、区間の長さ {window} の半分以下にして"
            "ください。区間の重なりが少ないと、間の値を正しく戻せません。"
        )

    # 区間の長さが奇数なら, 時刻の数が同じ波形に, 1 つ長いものがある
    count = tensor.shape[-1]
    span = wave_length(length, count, hop, count * hop - 1 + window % 2)
    check_count("istft", *tensor.shape[1:-2], window, count)

    # 区間ごとの波形
    turned = tensor.transpose(-1, -2)
    pieces = torch.fft.irfft(turned, window) if single else (
        torch.fft.ifft(turned)
    )
    shape = torch.hann_window(window, device=tensor.device,
                              dtype=tensor.real.dtype)

    # それぞれの区間を, 時刻の位置に足す. 始めの区間は半分が波形の外
    places = (hop * torch.arange(count, device=tensor.device)[:, None]
              + torch.arange(window, device=tensor.device)).flatten()
    whole, start = hop * (count - 1) + window, window // 2
    result = torch.zeros(
        *tensor.shape[:-2], whole, dtype=pieces.dtype, device=tensor.device
    ).index_add(-1, places, (pieces * shape).flatten(-2))
    weight = torch.zeros(
        whole, dtype=shape.dtype, device=tensor.device
    ).index_add(0, places, (shape ** 2).repeat(count))
    kept = slice(start, start + span)
    result = result[..., kept] / weight[kept]

    return result


def wave_length(length: Any, count: int, step: int, most: int) -> int:
    """
    表から戻す波形の長さを決める関数

    Parameters
    ----------
    length: Any
        長さか, 長さを合わせる波形 (最後の軸が時刻). None なら書いていない
    count: int
        表の時刻の数
    step: int
        ずらす数
    most: int
        表から戻せる最も長い波形の長さ

    Returns
    ----------
    size: int
        波形の長さ

    Raises
    ----------
    FormulaError
        正の整数でも波形でもない場合, 表から戻せる長さを超える場合と, 時刻が 1
        つだけの表で長さを書いていない場合
    """
    if length is None:
        if count < 2:
            raise FormulaError(
                "istft に渡す表の時刻が 1 つだけなので、波形の長さが決まりませ"
                "ん。4 つ目に、波形の長さを書いてください。"
            )
        size = (count - 1) * step
        return size
    if isinstance(length, torch.Tensor) and length.ndim:
        size = length.shape[-1]
    else:
        plain = length.item() if isinstance(length, torch.Tensor) else length
        try:
            size = size_of("istft", plain)
        except FormulaError:
            raise FormulaError(
                "istft の 4 つ目 (波形の長さ) には、正の整数か、長さを合わせる"
                "波形を書いてください。"
            ) from None

    if size > most:
        raise FormulaError(
            f"istft の 4 つ目 (波形の長さ {size:,}) が長すぎます。時刻が "
            f"{count:,} 個で、ずらす数が {step:,} の表から戻せるのは、"
            f"{most:,} までです。"
        )

    return size


def camera_rays(image: Any, pose: Any, lens: Any, spots: Any = None) -> tuple:
    """
    写真の画素の真ん中を通る光線の, 始点と向きと, その画素の値を返す関数

    カメラの位置の決まりは, ML-EDA が書き出す camera_pose (カメラから世界への変
    換. 右が +X, 上が +Y, 見ている向きが -Z) と camera_intrinsics (焦点距離と主
    点を, 画像の幅と高さで割った値) と同じ

    Parameters
    ----------
    image: Any
        (前の軸, 色, 縦, 横) の画像. (色, 縦, 横) なら, 全てのカメラで同じ画像
    pose: Any
        (前の軸, 3, 4) のカメラの位置
    lens: Any
        (前の軸, 4) の焦点距離の横と縦, 主点の横と縦
    spots: Any = None
        使う画素の番号 (左上から右へ順に 0 から). (本数,) なら全ての画像で同じ
        画素, (前の軸, 本数) なら画像ごとに選ぶ. None なら全ての画素

    Returns
    ----------
    rays: tuple
        始点と向き (前の軸, 本数, 3) と, 画素の値 (前の軸, 本数, 色). 向きは, カ
        メラの前の向きの成分が 1 で, 長さは 1 とは限らない

    Raises
    ----------
    FormulaError
        形が違う場合と, 番号が整数でないか, 画素の数の範囲に無い場合
    """
    image, pose, lens = (tensor_of(value) for value in (image, pose, lens))
    if image.ndim < 3:
        raise FormulaError(
            "rays の 1 つ目には、色 × 縦 × 横 の画像を渡してください (今の形は "
            f"{shape_text(image)})。写真の無い向きを描くなら、zeros(3, 縦, 横) "
            "のような、形だけの画像を渡します。"
        )
    if image.ndim == 3:
        image = image.expand(*pose.shape[:-2], *image.shape)
    heads, (high, wide) = image.shape[:-3], image.shape[-2:]
    for value, tail, order, name in (
        (pose, (3, 4), "2 つ目", "カメラの位置 (camera_pose)"),
        (lens, (4,), "3 つ目", "焦点距離と主点 (camera_intrinsics)")
    ):
        if value.shape != (*heads, *tail):
            wanted = " × ".join(map(str, (*heads, *tail)))
            raise FormulaError(
                f"rays の {order}には、{name}を渡してください。画像の形が "
                f"{shape_text(image)} なら、{wanted} の形です (今の形は "
                f"{shape_text(value)})。"
            )

    # 使う画素の番号. 数を 1 つだけ書いたら, 本数を書いたつもりとみなす
    total = high * wide
    if spots is None:
        numbers = torch.arange(total, device=image.device)
    else:
        numbers = whole_numbers("rays", spots).to(image.device)
        if numbers.ndim == 0:
            raise FormulaError(
                "rays の 4 つ目には、使う画素の番号を並べて渡してください。"
                f"{high} × {wide} の画像から 64 本を選ぶなら、randint({total}, "
                "64) と書きます。"
            )
        check_numbers("rays", numbers, total,
                      f"{high} × {wide} の画像の画素は {total:,} 個です。")
        if numbers.shape[:-1] not in ((), heads):
            raise FormulaError(
                "rays の 4 つ目の画素の番号は、並べた数だけの形か、画像ごとに並"
                f"べた形にしてください (今の形は {shape_text(numbers)})。"
            )
    numbers = numbers.expand(*heads, numbers.shape[-1])
    colors = image.flatten(-2).gather(
        -1, numbers[..., None, :].expand(*image.shape[:-2], -1)
    ).transpose(-1, -2)

    # 画素の真ん中を通る, カメラから見た向き (上が正) を, 世界の向きに回す
    lens = lens[..., None, :]
    side = ((numbers % wide + 0.5) / wide - lens[..., 2]) / lens[..., 0]
    down = ((numbers // wide + 0.5) / high - lens[..., 3]) / lens[..., 1]
    seen = torch.stack([side, -down, -torch.ones_like(side)], dim=-1)
    ways = seen @ pose[..., :3].transpose(-1, -2)
    starts = pose[..., None, :, 3].expand_as(ways)
    rays = starts, ways, colors

    return rays


def resample(value: Any, places: Any) -> torch.Tensor:
    """
    決めた場所の値を, 隣の値の間を直線でつないで取り出す関数

    格子の上の値と場所のどちらにも, 何回でも勾配が流れる (torch の
    grid_sampler は 2 回微分できない)

    Parameters
    ----------
    value: Any
        格子の上の値. 前の軸 (件やチャンネル) はいくつでもよい
    places: Any
        取り出す場所. 最後の軸の大きさ (1 から 3) が格子の軸の数で, 値は
        x[縦, 横] と同じ順の番号 (小数も可). 端の外は端の値になる. 値に前の
        軸があるときは, 場所にも同じ軸を付ける (大きさ 1 なら全てに同じ場所)

    Returns
    ----------
    result: torch.Tensor
        前の軸と, 場所の残りの軸を並べた値

    Raises
    ----------
    FormulaError
        場所の形が合わないか, 複素数の場合
    """
    if not isinstance(value, torch.Tensor) or not (
        isinstance(places, torch.Tensor)
    ) or not places.ndim:
        raise FormulaError(
            "resample の x と p には、軸のある値を渡してください。"
        )
    grid, spots = tensor_of(value), tensor_of(places)
    check_order(spots)
    axes = spots.shape[-1]
    lead = grid.shape[:-axes]
    fits = axes <= min(3, grid.ndim) and spots.ndim > len(lead) and all(
        given in (1, wanted) for given, wanted in zip(spots.shape, lead)
    )
    if not fits:
        raise FormulaError(
            f"resample の x と p の形が合いません (x の形は "
            f"{shape_text(value)}、p の形は {shape_text(places)})。p の最後の"
            "軸には、x の最後の軸の番号を軸の数だけ並べ (1 つから 3 つ)、x の"
            "前の軸は p にも付けてください (全てに同じ場所なら大きさを 1)。"
        )
    rest = spots.shape[len(lead):-1]
    spots = spots.expand(*lead, *spots.shape[len(lead):])
    count, inner = math.prod(lead), grid.shape[-axes:]
    check_count("resample", *lead[1:], *rest)
    flat = grid.reshape(count, -1)
    spots = spots.reshape(count, -1, axes)

    # 軸ごとの, 手前の格子の番号と, そこから進んだ割合 (NaN の場所は NaN)
    lows, shares = [], []
    for axis, size in enumerate(inner):
        place = spots[..., axis].clamp(0, size - 1)
        low = place.detach().nan_to_num().floor().clamp(max=max(size - 2, 0))
        lows.append(low.long())
        shares.append(place - low)

    # 囲む格子の全ての角の値に, 近さを掛けた和
    result = 0
    for corner in product((0, 1), repeat=axes):
        number, weight = 0, 1
        for axis, size in enumerate(inner):
            step = (lows[axis] + corner[axis]).clamp(max=size - 1)
            number = number * size + step
            weight = weight * (
                shares[axis] if corner[axis] else 1 - shares[axis]
            )
        result = result + flat.gather(1, number) * weight
    # 前の軸の無い値から 1 点だけを取り出すと, 軸の無い 1 つの数になる
    result = result.reshape((*lead, *rest))

    return result


def spread_weights(size: int, width: torch.Tensor) -> torch.Tensor:
    """
    1 つの軸をぼかすときの, 場所ごとの重みの表を作る関数

    Parameters
    ----------
    size: int
        軸の大きさ
    width: torch.Tensor
        ガウス関数の標準偏差 (1 つの数)

    Returns
    ----------
    weights: torch.Tensor
        (出す場所, 元の場所) の表. 行の合計は 1 で, 広がりが 0 以下なら単位行列
    """
    spots = torch.arange(size, dtype=width.dtype, device=width.device)
    gaps = spots[:, None] - spots

    # torch.vmap の中と, 形だけを調べる計算では, 広がりの値を見て分けられない.
    # NaN の広がりは, 0 とみなさずに NaN のまま出す
    wide = ~(width <= NARROW)
    near = torch.exp(-(gaps / torch.where(wide, width, 1)) ** 2 / 2)
    near = torch.where(wide, near, (gaps == 0).to(near.dtype))
    weights = near / near.sum(dim=1, keepdim=True)

    return weights


def blurred(value: Any, spread: Any, dim: Any = None) -> torch.Tensor:
    """
    格子の上の値を, ガウス関数の重みで平均してぼかす関数

    端では, 格子の中にある値だけを平均する (外を 0 とみなすと, 端が暗くなる). 重
    みは軸の端までの表で, 広がりがどれだけ大きくても, 計算の量とメモリは変わらない

    Parameters
    ----------
    value: Any
        格子の上の値. 前の軸 (件やチャンネル) はいくつでもよい. 複素数なら, 実部
        と虚部に同じ重みを掛ける
    spread: Any
        ガウス関数の標準偏差 (隣の値までを 1 と数える). 1 つの数なら最後の 2 つの
        軸 (軸が 1 つの値ならその軸), 並べた 2 つか 3 つの数なら, 最後からその数
        の軸を 1 つずつの広がりでぼかす. 0 以下の軸はぼかさない (だんだん 0 にす
        る式が負になっても, またぼけ始めないように)
    dim: Any = None
        1 つの軸だけをぼかすときの, 軸の番号

    Returns
    ----------
    result: torch.Tensor
        渡した値と同じ大きさの値

    Raises
    ----------
    FormulaError
        値に軸が無いか, 広がりが実数でないか, 広がりの数がぼかす軸の数と合わないか,
        ぼかす軸が長すぎる場合
    """
    if not isinstance(value, torch.Tensor) or not value.ndim:
        raise FormulaError(
            "blur の 1 つ目には、縦 × 横 のように軸のある値を渡してください。"
        )
    result, widths = tensor_of(value), tensor_of(spread)
    if widths.is_complex():
        raise FormulaError(
            "blur の 2 つ目 (広がり) が複素数です。実数を渡してください。"
        )
    # 求める 1 個の値は (1,) の形なので, 1 つの数と同じに読む (最後の軸だけの広がり
    # と読むと, 絵の横だけが黙ってぼける)
    single = widths.numel() == 1
    count = min(2, result.ndim) if single else widths.shape[0]
    fits = single or dim is None and widths.ndim == 1 and (
        2 <= count <= min(3, result.ndim)
    )
    if not fits:
        raise FormulaError(
            "blur の 2 つ目 (広がり) には、1 つの数か、最後の 2 つか 3 つの軸の広"
            f"がりを並べて書いてください (x の形は {shape_text(value)}、広がりの"
            f"形は {shape_text(spread)})。例: 縦と横なら blur(x, 4)、最後の 3 つ"
            "の軸なら blur(x, [2, 2, 2])、1 つの軸だけなら blur(x, 5, dim=1)。"
        )
    places = range(-count, 0) if dim is None else [int(dim)]
    widths = widths.to(result.device, result.real.dtype).reshape(-1)
    for width, axis in zip(widths.expand(len(places)), places):
        lines = result.movedim(axis, -1)
        if lines.shape[-1] > MAX_BLUR:
            raise FormulaError(
                f"blur でぼかせるのは、1 つの軸に並ぶ値が {MAX_BLUR:,} 個までで"
                f"す (x の形は {shape_text(value)})。長い波形は、近くの値に掛ける"
                "重み w を作って、conv(x, w) でぼかしてください。"
            )
        weights = spread_weights(lines.shape[-1], width)
        result = matrix_product(lines, weights.mT).movedim(-1, axis)

    return result


def between(value: Any, count: Any) -> torch.Tensor:
    """
    隣り合う行の間を直線で等分した点も足して, 行を並べる関数

    1 行が 1 つの時刻の動きでは, 行だけを見ると, 時刻と時刻の間に障害物を通り抜
    けた動きも, 離れているように見える

    Parameters
    ----------
    value: Any
        1 つ目の軸に行が並ぶ値 (2 行以上)
    count: Any
        隣り合う行の間を, いくつに分けるか

    Returns
    ----------
    result: torch.Tensor
        (行の数 - 1) × count + 1 行の値. count 行おきに元の行と同じ

    Raises
    ----------
    FormulaError
        行が 2 つより少ないか, 分ける数が正の整数でない場合
    """
    if not isinstance(value, torch.Tensor) or not value.ndim or (
        len(value) < 2
    ):
        raise FormulaError(
            "between の 1 つ目には、2 行以上が並んだ値を渡してください (渡した値"
            f"の形は {shape_text(tensor_of(value))})。"
        )
    plain = isinstance(count, (int, float)) and float(count).is_integer()
    if not plain or count < 1:
        raise FormulaError(
            "between の 2 つ目には、隣り合う行の間をいくつに分けるかを、正の整数"
            "で書いてください。例: between(x, 10)。"
        )
    rows, number = tensor_of(value), int(count)
    rest = rows.shape[1:]
    check_count("between", (len(rows) - 1) * number + 1, *rest)

    # 初めの行からの割合 (0, 1 / count, …) ごとの, 隣り合う行の間の値
    share = torch.arange(number, dtype=rows.real.dtype, device=rows.device)
    share = (share / number).reshape(1, number, *[1] * len(rest))
    inner = rows[:-1, None] * (1 - share) + rows[1:, None] * share
    result = torch.cat([inner.reshape(-1, *rest), rows[-1:]])

    return result


def identity(size: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    単位行列を返す関数

    Parameters
    ----------
    size: Any
        行と列の数
    device: Optional[torch.device] = None
        作るデバイス (None なら CPU)

    Returns
    ----------
    result: torch.Tensor
        単位行列

    Raises
    ----------
    FormulaError
        行の数が 1 から MAX_EYE までの整数でない場合
    """
    if isinstance(size, torch.Tensor) or not (
        1 <= size <= MAX_EYE and int(size) == size
    ):
        raise FormulaError(
            f"eye の括弧の中には、1 から {MAX_EYE} までの整数を書いてください。"
        )
    result = torch.eye(int(size), device=device)

    return result


# 数だけからも新しい値を作るので, 置くデバイスを受け取る関数
MAKERS = {
    "eye": identity, "zeros": partial(filled, "zeros"),
    "ones": partial(filled, "ones"), "arange": counting, "linspace": evenly,
    "one_hot": one_hot, "reshape": reshape, "cat": join, "stack": pile
}

# 関数の名前から, 計算する関数 (名前は formula_syntax.py の FUNCTIONS と同じ.
# Scope を使う at は apply_node の中で, 乱数は Scope で扱う)
COMPUTERS = {
    "d": derivative,
    "mean": partial(reduced, torch.mean), "sum": partial(reduced, torch.sum),
    "prod": partial(reduced, torch.prod), "var": partial(reduced, torch.var),
    "std": partial(reduced, torch.std),
    "max": partial(extreme, torch.amax, torch.maximum),
    "min": partial(extreme, torch.amin, torch.minimum),
    "norm": norm, "logsumexp": log_sum_exp,
    "count": partial(reduced, torch.sum),
    "abs": partial(on_tensor, torch.abs),
    "sqrt": partial(on_tensor, root),
    "exp": partial(on_tensor, torch.exp),
    "log": partial(on_tensor, torch.log),
    "sin": partial(on_tensor, torch.sin),
    "cos": partial(on_tensor, torch.cos),
    "tan": partial(on_tensor, torch.tan),
    "atan2": lambda up, side: torch.atan2(*together(up, side)),
    "sinh": partial(on_tensor, torch.sinh),
    "cosh": partial(on_tensor, torch.cosh),
    "tanh": partial(on_tensor, torch.tanh),
    "sigmoid": partial(on_tensor, torch.sigmoid),
    "relu": partial(on_tensor, torch.relu),
    "softplus": partial(on_tensor, nn.Softplus()),
    "softmax": partial(along, torch.softmax, -1),
    "log_softmax": partial(along, torch.log_softmax, -1),
    "cdf": partial(on_tensor, torch.special.ndtr),
    "sign": partial(on_tensor, torch.sign),
    "round": partial(on_tensor, torch.round),
    "floor": partial(on_tensor, torch.floor),
    "ceil": partial(on_tensor, torch.ceil), "int": truncated,
    "clip": clip, "where": choose,
    "real": partial(on_tensor, torch.real),
    "imag": partial(on_tensor, torch.imag),
    "conj": partial(on_tensor, torch.conj),
    "angle": partial(on_tensor, torch.angle),
    "complex": partial(joined, torch.complex),
    "polar": partial(joined, torch.polar),
    "put": put, "argsort": order_of,
    "argmax": partial(place_of_extreme, torch.argmax),
    "argmin": partial(place_of_extreme, torch.argmin),
    "sum_at": partial(grouped, "sum_at"),
    "min_at": partial(grouped, "min_at"),
    "max_at": partial(grouped, "max_at"),
    "roll": roll,
    "diff": partial(along, lambda value, dim: torch.diff(value, dim=dim), -1),
    "cumsum": running_total,
    "cumprod": partial(
        along, lambda value, dim: torch.cumprod(value, dim=dim), -1
    ),
    "sort": partial(along, sorted_values, -1),
    "fft": partial(along, partial(transform, torch.fft.fft), -1),
    "ifft": partial(along, partial(transform, torch.fft.ifft), -1),
    "fft2": partial(on_tensor, partial(torch.fft.fft2, norm="ortho")),
    "ifft2": partial(on_tensor, partial(torch.fft.ifft2, norm="ortho")),
    "stft": short_transform, "istft": inverse_transform,
    "conv": convolution, "blur": blurred, "resample": resample,
    "between": between,
    "rays": camera_rays,
    "transpose": lambda value: value.transpose(-1, -2),
    "trace": lambda value: value.diagonal(dim1=-2, dim2=-1).sum(-1),
    "det": partial(on_tensor, torch.linalg.det),
    "logdet": partial(on_tensor, torch.logdet),
    "inv": partial(on_tensor, torch.linalg.inv),
    "solve": solution, "lstsq": least_squares,
    "expm": partial(on_tensor, torch.linalg.matrix_exp),
    "svd": singular_parts, "eigh": eigen_parts, "cross": outer_product,
    "einsum": contracted,
    "dist": distances, "chamfer": chamfer,
    "mse": partial(gap_loss, squared), "mae": partial(gap_loss, torch.abs),
    "huber": partial(gap_loss, huber),
    "ce": cross_entropy, "bce": binary_cross_entropy, "kl": divergence,
    "logp": log_probability,
    "gauss_kl": gaussian_divergence, "nce": contrast, "cosine": cosine,
    "stop": stopped
}


class Formula:
    def __init__(
        self, text: str, models: Iterable[str] = (), mixed: bool = False
    ):
        # 書いた式と, 読んだ構文木を保存
        self.text = text
        self.tree = parse_formula(text, models, mixed)

        # 重みを掛けた条件なら, 重みを分けて保存
        self.weight = weighted_condition(self.tree)
        if self.weight is not None:
            self.tree = self.tree.right

        # 満たす式なら, 比べる記号を保存 (小さくする式なら None)
        self.relation = relation_of(self.tree)

    def value(self, scope: "Scope") -> torch.Tensor:
        """
        式の値を 1 つの実数にして返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        value: torch.Tensor
            小さくする式と測る式の値. 満たす式なら, 破った量の 2 乗の平均
            (式に書いた重みを掛ける)

        Raises
        ----------
        FormulaError
            計算できないか, 1 つの実数にならない場合
        """
        if self.relation is not None:
            value = squared(self.broken(scope)).mean()
            return value if self.weight is None else self.weight * value
        try:
            value = tensor_of(compute(self.tree, scope))
        except FormulaError:
            raise
        except FAILURES as error:
            raise failure(self.text, self.tree, scope, error) from error
        if value.numel() != 1:
            raise FormulaError(
                f"「{self.text}」の値が 1 つの数になりません (形は "
                f"{shape_text(value)})。mean( ) か sum( ) で囲んでください。"
            )
        if value.is_complex():
            raise FormulaError(
                f"「{self.text}」の値が複素数です。abs( ) か real( ) で実数に"
                "してください。"
            )
        value = value.reshape(())

        return value

    def gap(self, scope: "Scope") -> torch.Tensor:
        """
        満たす式の左と右の差を, 0 以下なら満たす向きにして返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        gap: torch.Tensor
            差 (== では, 0 のときだけ満たす)

        Raises
        ----------
        FormulaError
            左と右の形が合わないか, 複素数の大小を比べている場合
        """
        left = compute(self.tree.left, scope)
        right = compute(self.tree.comparators[0], scope)
        try:
            gap = tensor_of(aligned(operator.sub, left, right))
        except FormulaError:
            raise
        except FAILURES as error:
            raise failure(self.text, self.tree, scope, error) from error
        if gap.is_complex() and self.relation != "==":
            raise FormulaError(
                f"「{self.text}」は複素数の大小を比べています。abs( ) などで"
                "実数にしてください。"
            )
        gap = -gap if self.relation == ">=" else gap

        return gap

    def sizes(self, scope: "Scope") -> tuple[torch.Tensor, torch.Tensor]:
        """
        満たす式の左と右の値の大きさを, 要素ごとに返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        sizes: tuple[torch.Tensor, torch.Tensor]
            左と右の絶対値 (gap と同じ形に広げる)
        """
        left, right = (
            tensor_of(compute(side, scope)).detach().abs()
            for side in (self.tree.left, self.tree.comparators[0])
        )
        sizes = left + torch.zeros_like(right), torch.zeros_like(left) + right

        return sizes

    def broken(self, scope: "Scope") -> torch.Tensor:
        """
        満たす式を破った量を, 要素ごとに返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        amount: torch.Tensor
            破った量 (満たす所は 0)
        """
        gap = self.gap(scope)
        amount = gap if self.relation == "==" else torch.relu(gap)

        return amount

    def strain(self, scope: "Scope") -> torch.Tensor:
        """
        満たす式を破った量を, 左と右の大きさの合計で割って返す関数

        値の単位を変えても同じ数になるので, 違う条件の破れを比べられる

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        strain: torch.Tensor
            要素ごとの割合 (満たす所は 0, 最大は 1)
        """
        broken = self.broken(scope).abs()
        whole = tensor_of(aligned(
            operator.add, abs(tensor_of(compute(self.tree.left, scope))),
            abs(tensor_of(compute(self.tree.comparators[0], scope)))
        ))
        strain = torch.where(broken > 0, broken / whole, 0.0)

        return strain
