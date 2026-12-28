import ast
import copy
import math
import re
import subprocess
import sys
from functools import partial
from typing import Any, Callable, Optional

import pytest
import torch
from torch import nn, optim

from ml_modelcontrol import GraphModel, build_model
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.compute import COMPUTERS, MAKERS, Formula, compute
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import (
    DRAWS, FUNCTIONS, FormulaError, clean_text, formula_error, formula_names,
    parse_formula, relation_of, split_weight
)

# Mac の GPU が無い環境では飛ばすテスト
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(),
                               reason="Mac の GPU (mps) が無い")


class Field(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Field, self).__init__()

        # 座標 2 つから値 1 つを返す層の定義
        self.layers = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, values: dict) -> dict:
        """
        座標から u を計算する関数

        Parameters
        ----------
        values: dict
            x と t を持つ値

        Returns
        ----------
        outputs: dict
            u の値
        """
        outputs = {"u": self.layers(torch.cat([values["x"], values["t"]], 1))}

        return outputs


def scope_with(values: dict, model: Callable, outputs: tuple) -> Scope:
    """
    全ての値を受け取るモデルの出力を, 名前で使える Scope を作る関数

    Parameters
    ----------
    values: dict
        名前ごとの値
    model: Callable
        名前ごとの値の辞書から, 出力の名前ごとの値を計算する関数
    outputs: tuple
        出力の名前

    Returns
    ----------
    scope: Scope
        式に渡す Scope
    """
    book = Book({"model": {"inputs": list(values), "outputs": outputs}})
    scope = Scope(values, book, {
        "model": lambda *items: model(dict(zip(values, items)))
    })

    return scope


def value_of(text: str, **values: object) -> torch.Tensor:
    """
    式を渡した値で計算する関数

    Parameters
    ----------
    text: str
        式
    values: object
        名前ごとの値

    Returns
    ----------
    value: torch.Tensor
        式の値
    """
    value = Formula(text).value(Scope(values))

    return value


def solve(
    texts: list[str], parameters: list, scope_of: Callable, steps: int,
    rate: float
) -> Scope:
    """
    式の合計を小さくする関数

    Parameters
    ----------
    texts: list[str]
        重みを付けた式
    parameters: list
        動かす値
    scope_of: Callable
        1 歩ごとの Scope を返す関数
    steps: int
        歩数
    rate: float
        学習率

    Returns
    ----------
    scope: Scope
        最後の Scope
    """
    terms = [split_weight(text) for text in texts]
    terms = [(weight, Formula(text)) for weight, text in terms]
    optimizer = optim.Adam(parameters, rate)
    for _ in range(steps):
        scope = scope_of()
        loss = sum(weight * term.value(scope) for weight, term in terms)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return scope


def test_heat_equation_from_formulas() -> None:
    """
    熱の方程式を, 方程式と端の条件の式だけで解けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    model = Field()

    def scope_of() -> Scope:
        # 範囲の中の点を毎回引く
        points = {name: torch.rand(128, 1, requires_grad=True)
                  for name in ("x", "t")}
        return scope_with({**points, "D": 0.1}, model, ("u",))

    scope = solve([
        "d(u, t) = D * d(u, x, x)",
        "10 * (at(u, t=0) == sin(π * x))",
        "10 * mean(at(u, x=0)^2)", "10 * mean(at(u, x=1)^2)"
    ], list(model.parameters()), scope_of, 900, 5e-3)

    # 厳密解との相対誤差
    exact = "exp(-D * pi^2 * t) * sin(pi * x)"
    error = Formula(f"norm(u - {exact}) / norm({exact})").value(scope)
    assert error.item() < 0.08


def test_spaced_layout_from_formulas() -> None:
    """
    8 つの点を, 間隔を 1 以上あけて近くに置く配置を, 費用と条件の式だけで
    求められることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    place = nn.Parameter(2 * torch.randn(8, 2))
    before = value_of("mean(dist(p))", p=place).item()
    solve(["mean(dist(p))", "1000 * (dist(p) >= 1)"], [place],
          lambda: Scope({"p": place}), 800, 2e-2)
    assert value_of("min(dist(p))", p=place).item() > 0.98
    assert value_of("mean(dist(p))", p=place).item() < before


def test_complex_matrix_from_formulas() -> None:
    """
    位相を回す複素数の行列を, 差の式だけで求められることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    answer, x = torch.randn(4, 4, dtype=torch.cfloat), torch.randn(
        64, 4, dtype=torch.cfloat
    )
    weight = nn.Parameter(torch.zeros(4, 4, dtype=torch.cfloat))
    solve(["mse(x @ w, y)"], [weight],
          lambda: Scope({"x": x, "w": weight, "y": x @ answer}), 600, 3e-2)
    assert value_of("max(abs(w - a))", w=weight, a=answer).item() < 1e-2


@pytest.mark.parametrize("text", [
    "x.data", "x.__class__", "__import__('os')", "(lambda: 1)()", "(1, 2)",
    "[i for i in x]", "x if x else y", "'a'", "True", "None", "a and b",
    "not a", "foo(x)", "mean(x", "sum(x, axis=0)", "0 < x < 1", "2x",
    "sqrt(x, 2)", "at(u)", "x[y.z]", "x := 3", "f'{x}'", "mean(*x)",
    "mean(**x)", "d(u)", "mean(x, dim=y)", "a in b", "a is b", "a != b", "",
    "1; 2", "x\ny", "(" * 60 + "x" + ")" * 60 + "+" + "-" * 60 + "x",
    "+".join("x" * 900), "9" * 400, "mean(x, dim=0.5)", "mean(x, dim=1e999)",
    "nce(x, y, scale=10)", "nce(x, y, temperature=0)", "(a == b) * 10",
    "2 * 5 * (a == b)", "D * (a == b)", "-1 * (a == b)", "(a > 0) + (b > 0)",
    "-(a == b)", "mean((a = b))", "[]", "x[[1, 2, 0]]", "x[0, [1, 2]]",
    "[*x]", "[1, 'a']", "mean(x, dim=[0, 1])"
])
def test_unusable_formulas_are_refused(text: str) -> None:
    """
    式として使えない書き方を, 計算の前に理由を付けて断ることを確かめる関数

    Parameters
    ----------
    text: str
        断る式

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="。$"):
        parse_formula(text)


@pytest.mark.parametrize(("text", "part"), [
    ("mean(v)", "v という名前がありません"),
    ("mean(tempreature)", "近い名前: temperature"),
    ("at(u, u=0)", "at で使えるのは、座標と求める変数の名前だけ"),
    ("d(u, x + t)", "使える名前: x、t。"),
    ("d(u, temperature)", "(temperature は使えません)。使える名前: x、t。"),
    ("menn(u)", "近い名前の関数: mean"),
    ("lambda * mean(u)", "lambda_ のように、別の名前"),
    ("d(u, x, x, x, x, x, x, x)", "合わせて 6 回まで"),
    ("at(d(d(u, x, x, x), t, t, t), x=0)", "合わせて 6 回まで"),
])
def test_names_are_checked_before_training(text: str, part: str) -> None:
    """
    無い名前と使えない座標を, 計算の前に伝えることを確かめる関数

    Parameters
    ----------
    text: str
        直す所のある式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    names = ["x", "t", "u", "temperature"]
    assert part in formula_error(text, names, ["x", "t"])
    assert formula_error("d(u, x, x) = at(u, t=0) + pi", names,
                         ["x", "t"]) is None
    assert formula_error("at(d(u, x, x, x, x), x=0) = 0", names,
                         ["x", "t"]) is None

    # キーボードの「µ」と全角の字は, 式を読むと見た目の同じ別の字に変わる
    assert formula_error("µ * mean(ｘ)", ["µ", "ｘ"]) is None

    # 途中の量では, 条件を 0 か 1 の値として計算に混ぜてよい
    assert "混ぜています" in formula_error("a * (x < 2)", ["a", "x"])
    assert formula_error("a * (x < 2)", ["a", "x"], mixed=True) is None
    assert value_of("µ * mean(ｘ)", **{"µ": 3.0, "ｘ": torch.ones(2)}) == 3


def test_signs_and_weights_are_read() -> None:
    """
    数式の記号の読み替え, 重み, 比べる記号, 使う名前を読めることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert clean_text("d(u, t) = at(u, x=0)²") == "d(u, t) == at(u, x=0)**2"
    assert clean_text("a ≤ b") == "a <= b"
    assert clean_text("a >= b") == "a >= b"
    assert clean_text("10 * (at(u, t=0) = b)") == "10 * (at(u, t=0) == b)"
    assert split_weight("10 * mean(u)") == (10.0, "mean(u)")
    assert split_weight("2 * a * b") == (2.0, "a * b")
    assert split_weight("5 * (a == b)") == (5.0, "a == b")
    assert split_weight("a * 10") == (1.0, "a * 10")
    assert relation_of(parse_formula("a > b")) == ">="
    assert relation_of(parse_formula("mean(a > b)")) is None
    assert formula_names(parse_formula("at(d(u, x), t=0) * pi")) == [
        "t", "u", "x"
    ]


@pytest.mark.parametrize(("text", "same"), [
    ("p[1] = [2, 0]", "p[1] == stack(2, 0)"),
    ("[0, 0, s * cos(s), s * sin(s)]", "stack(0, 0, s * cos(s), s * sin(s))"),
    ("[[1, 0], [0, 1]] @ p[2]", "stack(stack(1, 0), stack(0, 1)) @ p[2]"),
    ("[[s, 1], p[0]]", "stack(stack(s, 1), p[0])"),
    ("[p, 2 * p]", "stack(p, 2 * p)"), ("［1，-2］", "stack(1, -2)"),
    ("complex([1.0, 0], [0.0, s])", "complex(stack(1.0, 0), stack(0.0, s))"),
    ("cat([0, 0], p[0])", "cat(stack(0, 0), p[0])"),
    ("p[[0, 2][i], 1:]", "p[stack(0, 2)[i], 1:]"), ("[4, 7][i]", "7"),
    ("max([1, s], [s, 2])", "max(stack(1, s), stack(s, 2))"),
])
def test_listed_values_are_stacked(text: str, same: str) -> None:
    """
    式の中の [a, b] を, stack(a, b) と同じ値として計算し, 値を選ぶ [ ] の意味は
    変えないことを確かめる関数

    Parameters
    ----------
    text: str
        [ ] で並べた式
    same: str
        stack で書いた式

    Returns
    ----------
    None
    """
    values = {"p": torch.arange(6.0).reshape(3, 2), "s": torch.tensor(0.5),
              "i": torch.tensor(1)}
    found, wanted = (torch.as_tensor(compute(
        parse_formula(item), Scope(values)
    )) for item in (text, same))
    assert found.shape == wanted.shape and found.dtype == wanted.dtype
    assert torch.equal(found, wanted)

    # 構文木から戻した文字は, 書いた形のまま. 複製しても変わらない
    tree = parse_formula(text)
    again = ast.unparse(copy.deepcopy(tree))
    assert "stack" not in again and "[" in again
    assert ast.unparse(parse_formula(again)) == again


def test_gradient_flows_through_listed_values() -> None:
    """
    [ ] で並べた求める値にも勾配が流れ, 並べた値を目標にして解けることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    angle = nn.Parameter(torch.tensor(0.2))
    solve(["mean(([2 * cos(a), 2 * sin(a)] - [0, 2])^2)"], [angle],
          lambda: Scope({"a": angle}), 300, 3e-2)
    assert angle.item() == pytest.approx(math.pi / 2, abs=1e-2)
    assert split_weight("3 * mean(([1, 0] - a)^2)") == (
        3.0, "mean(([1, 0] - a) ** 2)"
    )


@pytest.mark.parametrize(("text", "part"), [
    ("[[1, 0], [1]]", "(1 行目は 2 つ、2 行目は 1 つ)"),
    ("[[1, 0], [a, 1], 3]", "(1 行目は 2 つ、3 行目は 1 つの数)"),
    ("[a, [1, 2], [1, 2, 3]]", "(2 行目は 2 つ、3 行目は 3 つ)"),
    ("[[[1], [2]], [[1, 2], [3, 4]]]", "(1 行目は 2 x 1、2 行目は 2 x 2)"),
    ("[]", "[ ] の中が空です"),
    ("a[[1, 2, 0]]", "選ぶ番号の並びには名前を付けて"),
    ("a[1] = (2, 0)", "並べた値は [2, 0] のように"),
    ("cat([a, b], dim=1)", "囲まずに cat(a, b, dim=1) と"),
    ("stack((a, b))", "囲まずに stack(a, b) と"),
    ("stack([a, b], -1)", "囲まずに stack(a, b, dim=-1) と"),
    ("reshape(a, [2, 3])", "囲まずに reshape(a, 2, 3) と"),
    ("randint(3, (2, 2))", "囲まずに randint(3, 2, 2) と")
])
def test_wrong_lists_are_told(text: str, part: str) -> None:
    """
    数のそろわない表と, [ ] で囲むと別の計算になる書き方を, 計算の前に直し方を付
    けて断ることを確かめる関数

    Parameters
    ----------
    text: str
        断る式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    assert part in formula_error(text, ["a", "b"])


ROW, FLAT = torch.arange(4.0)[:, None], torch.arange(4.0)


@pytest.mark.parametrize(("text", "values", "part"), [
    *((text, {"a": ROW, "b": FLAT}, r"4 × 1 と 4\)") for text in (
        "mean(a - b)", "mean(a ** b)", "mean(max(a, b))", "mean(min(a, b))",
        "mean(clip(a, 0, b))", "mean(where(a > 0, a, b))", "count(a >= b)",
        "a >= b", "mean(atan2(a, b))", "mean(abs(complex(a, b)))",
        "mean(abs(polar(a, b)))", "mse(a, b)"
    )),
    ("mean(a @ b)", {"a": torch.ones(4, 3), "b": FLAT}, "4 × 3.*形が合い"),
    ("a = b", {"a": torch.ones(3), "b": FLAT}, "「a = b」.*形が合い"),
    ("a", {"a": FLAT}, "1 つの数になりません"),
    ("sum(a)", {"a": torch.ones(2, dtype=torch.cfloat)}, "複素数です"),
    ("sum(max(a, 0))", {"a": torch.ones(2, dtype=torch.cfloat)}, "大小"),
    ("count(a > 0)", {"a": torch.ones(2, dtype=torch.cfloat)}, "大小"),
    ("sum(a[b])", {"a": torch.ones(2), "b": torch.ones(2) / 2}, "整数か"),
    ("sum(a[9])", {"a": FLAT},
     r"番号に当たる値がありません \(番号 9、選ぶ並びの長さ 4\)"),
    ("sum(a, dim=3)", {"a": FLAT}, "dim= に書いた番号の軸"),
    ("mean(d(a, b))", {"a": FLAT, "b": FLAT}, "微分できる座標か変数"),
    ("ce(a, 1)", {"a": torch.ones(4, 3)}, "1 つの数では計算できません"),
    ("ce(a, b)", {"a": torch.ones(4, 3), "b": FLAT}, "クラスの数の範囲"),
    ("sum(transpose(2))", {}, "1 つの数では計算できません"),
    ("trace(pi)", {}, "1 つの数では計算できません"),
    ("1 / 0", {}, "0 で割っています"),
    ("eye(1000000)[0, 0]", {}, "1 から 4096 まで"),
    ("sum(eye(0.5))", {}, "1 から 4096 まで"),
])
def test_wrong_shapes_are_told(text: str, values: dict, part: str) -> None:
    """
    形の合わない計算を, 別の件どうしを混ぜて続けずに断ることを確かめる関数

    Parameters
    ----------
    text: str
        式
    values: dict
        名前ごとの値
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part):
        value_of(text, **values)


def test_every_function_is_listed_and_computed() -> None:
    """
    画面に出す関数の表と, 計算できる関数がそろうことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 乱数の関数は, 学習の乱数を持つ Scope が計算する
    groups = [*COMPUTERS, *MAKERS, *DRAWS, "at"]
    assert sorted(groups) == sorted(FUNCTIONS)
    a, b = torch.rand(3, 3) + 0.1, torch.rand(3, 3) + 0.1
    c = torch.complex(a, b)
    samples = {
        "mean": (a.mean(), "mean(a)"),
        "sum": (a.sum(1)[0], "sum(a, dim=1)[0]"),
        "prod": (a.prod(), "prod(a)"), "var": (a.var(), "var(a)"),
        "max": (torch.maximum(a, b).sum(), "sum(max(a, b))"),
        "min": (a.min(), "min(a)"), "norm": (a.norm(), "norm(a)"),
        "abs": (c.abs().sum(), "sum(abs(c))"),
        "angle": (c.angle().sum(), "sum(angle(c))"),
        "polar": (c.real.sum(), "sum(real(polar(abs(c), angle(c))))"),
        "fft": (torch.tensor(0.0), "max(abs(ifft(fft(c)) - c))"),
        "fft2": (c.abs().square().sum(), "sum(abs(fft2(c))^2)"),
        "ce": (nn.CrossEntropyLoss()(a, torch.tensor([0, 2, 1])), "ce(a, k)"),
        "det": (torch.linalg.det(a), "det(a)"),
        "inv": (torch.tensor(3.0), "trace(a @ inv(a) @ eye(3))"),
        "kl": (torch.tensor(0.0), "kl(a, a)"),
        "gauss_kl": (torch.tensor(0.0), "gauss_kl(z, z)"),
        "chamfer": (torch.tensor(0.0), "chamfer(a, a)"),
        "cosine": (torch.tensor(1.0), "mean(cosine(a, 2 * a))"),
        "complex cosine": (torch.tensor(1.0), "mean(real(cosine(c, 2 * c)))"),
        "clip": (a.clamp(0.3, 0.5).sum(), "sum(clip(a, 0.3, 0.5))"),
        "where": (a[a > b].sum(), "sum(where(a > b, a, 0))"),
        "count": ((a > b).sum().float(), "count(a > b)"),
        "roll": (a.roll(1, 0)[0].sum(), "sum(roll(a, 1, dim=0)[0])"),
        "route": (b[[2, 0, 1], [0, 1, 2]].sum(), "sum(b[k, roll(k, 1)])"),
    }
    values = {"a": a, "b": b, "c": c, "z": torch.zeros(3, 3)}
    for name, (wanted, text) in samples.items():
        order = torch.tensor([2, 0, 1] if name == "route" else [0, 2, 1])
        if name == "route":
            wanted = b[order, order.roll(1)].sum()
        found = value_of(text, **values, k=order)
        assert found.item() == pytest.approx(wanted.item(), abs=1e-4), name


def test_matrix_product_of_mixed_kinds() -> None:
    """
    実数, 整数の表, 複素数が混ざった行列の積を計算でき, 1 つの数との積は
    断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    real, table = torch.rand(4, 2), torch.tensor([[1, 0], [2, 1]])
    wave = torch.complex(torch.rand(2, 2), torch.rand(2, 2))
    values = {"x": real, "W": table, "h": wave}
    pairs = {
        "x @ W": real @ table.float(), "x @ h": real.to(wave.dtype) @ wave,
        "h @ W": wave @ table.to(wave.dtype), "W @ W": table @ table,
        "x @ W[0]": real @ table[0].float()
    }
    for text, wanted in pairs.items():
        assert torch.equal(compute(parse_formula(text), Scope(values)),
                           wanted), text
    with pytest.raises(FormulaError, match="x @ 2"):
        compute(parse_formula("x @ 2"), Scope(values))


def test_random_functions() -> None:
    """
    乱数の関数の形と範囲, 種をそろえると同じ値になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    texts = {"normal(500, 2)": (500, 2), "uniform(500, 2)": (500, 2),
             "randint(4, 500)": (500,), "noise(a)": (3, 4), "pick(a)": (3,),
             "uniform_noise(b)": (500, 2)}
    assert {text.split("(")[0] for text in texts} == set(DRAWS)
    for text, shape in texts.items():
        found = [
            compute(parse_formula(text), Scope(
                {"a": torch.zeros(3, 4), "b": torch.zeros(500, 2)},
                generator=torch.Generator().manual_seed(1)
            )) for _ in range(2)
        ]
        assert tuple(found[0].shape) == shape
        assert torch.equal(*found)
        if text.startswith("uniform"):
            assert 0 <= found[0].min() and found[0].max() < 1
            assert found[0].mean() == pytest.approx(0.5, abs=0.05)
        elif text.startswith("randint"):
            assert set(found[0].tolist()) == {0, 1, 2, 3}

    # 並べる数は正の整数だけ
    for text in ("normal(0, 2)", "uniform(1.5)", "randint(-1, 3)"):
        with pytest.raises(FormulaError, match="正の整数"):
            compute(parse_formula(text), Scope({}))

    # 数の多すぎる乱数は断る. randint の値の上限は, 引く数に数えない
    for text in ("normal(100000, 100000)", "randint(2, 1000000000)"):
        with pytest.raises(FormulaError, match="多すぎます"):
            compute(parse_formula(text), Scope({}))
    found = compute(parse_formula("randint(1000000000, 256)"), Scope({}))
    assert found.shape == (256,) and found.max() > 10 ** 8


def curve(values: dict) -> dict:
    """
    手で微分できる出力を返す, モデルの代わりの関数

    Parameters
    ----------
    values: dict
        x と t (点の数, 1) を持つ値

    Returns
    ----------
    outputs: dict
        u = x^2 t^3 と, 2 列の w
    """
    x, t = values["x"], values["t"]
    outputs = {"u": x ** 2 * t ** 3, "w": torch.cat([x, x ** 2], 1)}

    return outputs


@pytest.mark.parametrize(("text", "wanted"), [
    ("d(u, x, x)", "2 * t^3"), ("d(u, x, t)", "6 * x * t^2"),
    ("at(d(u, x), x=2 * x)", "4 * x * t^3"),
    ("d(at(u, x=2 * x), x)", "8 * x * t^3"),
    ("at(d(u, x), t=x)", "2 * x^4"), ("d(at(u, t=x), x)", "5 * x^4"),
    ("at(at(u, x=x + 1), x=1)", "4 * t^3"), ("d(at(u, x=1), x)", "0"),
    ("at(d(u, x), x=s)", "2 * s * t^3"),
    ("d(1j * u, t)", "3j * x^2 * t^2"), ("d(w[:, 1:2], x)", "2 * x"),
])
def test_derivatives_match_the_exact_ones(text: str, wanted: str) -> None:
    """
    微分と at を重ねた値と, その値から変数へ流れる勾配が, 手で求めた式と同じ
    ことを確かめる関数

    Parameters
    ----------
    text: str
        微分を含む式
    wanted: str
        手で求めた式

    Returns
    ----------
    None
    """
    slopes = []
    for formula in (text, wanted):
        torch.manual_seed(0)
        values = {name: torch.rand(5, 1, dtype=torch.double,
                                   requires_grad=True) for name in ("x", "t")}
        values["s"] = torch.tensor(0.7, dtype=torch.double,
                                   requires_grad=True)
        scope = scope_with(values, curve, ("u", "w"))
        value = Formula(f"sum(abs({formula} + 0 * x * t * s)^2)").value(scope)
        slopes.append([value, *torch.autograd.grad(value, values.values())])
    for found, exact in zip(*slopes):
        assert found.detach().flatten().tolist() == pytest.approx(
            exact.detach().flatten().tolist(), abs=1e-9
        )


def test_named_outputs_are_matched() -> None:
    """
    式の側の出力の名前が, 定義と同じならその出力を, 定義に付けられない日本語なら書
    いた順の出力を選び, 英数字の書き間違いは断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {name: torch.tensor([[1.0], [2.0]]) for name in ("x", "t")}
    exact = curve(values)
    for names, wanted in (
        (("速度", "向き"), ("u", "w")), (("w", "u"), ("w", "u")),
        (("速度", "w"), ("u", "w")), (("u", "向き"), ("u", "w"))
    ):
        scope = scope_with(values, curve, names)
        for name, right in zip(names, wanted):
            assert torch.equal(scope[name], exact[right])
            assert torch.equal(compute(parse_formula(name), scope),
                               exact[right])

    for names, words in (
        (("v", "w"), "v という出力がありません。使える名前: u、w。"),
        (("速度", "向き", "圧力"), "圧力 に当たるものがありません。"),
        (("w", "速度"), "速度 がどの出力か決められません。2 番目の出力は、"
                        "名前の w で選んでいます。使える名前: u、w。")
    ):
        scope = scope_with(values, curve, names)
        with pytest.raises(FormulaError, match=re.escape(words)):
            for name in names:
                scope[name]


def test_values_at_observed_points() -> None:
    """
    観測した場所の並びを at に渡すと, 点の数が座標と違っても, その場所での
    モデルの値を観測と比べられることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    points = {name: torch.rand(7, 1, requires_grad=True)
              for name in ("x", "t")}
    xs, ts = torch.rand(3, 1), torch.rand(3, 1)
    values = {**points, "xs": xs, "ts": ts, "us": xs ** 2 * ts ** 3 + 2}
    scope = scope_with(values, curve, ("u",))
    found = Formula("at(u, x=xs, t=ts) = us").value(scope)
    assert found.item() == pytest.approx(4)
    slope = Formula("mse(at(d(u, x), x=xs, t=ts), 2 * xs * ts^3)")
    assert slope.value(scope).item() < 1e-10

    # 片方の座標だけを替えると点の数が合わない. 形の違う並びと複素数も断る
    for text, part in (("at(u, x=xs) = us", "x の形は 3 × 1、t の形は 7 × 1.*"
                        "他の座標にも同じ数の点"),
                       ("at(u, x=xs[:, 0], t=ts) = us", "点の数 × 1 の形"),
                       ("at(u, x=1j) = 0", "実数を渡して"),
                       ("at(u, model=0) = 0", "モデル model は替えられません")):
        with pytest.raises(FormulaError, match=part):
            Formula(text).value(scope)


def test_derivatives_that_would_be_wrong_are_refused() -> None:
    """
    1 件に 2 つ以上の値の微分と, 勾配を計算しない状態での微分は, 違う値を
    返さずに断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    points = {name: torch.rand(4, 1, requires_grad=True)
              for name in ("x", "t")}
    values = {**points, "s": torch.tensor(1.0, requires_grad=True)}
    scope = scope_with(values, curve, ("u", "w"))
    for text in ("d(w, x)", "d(u, s)"):
        with pytest.raises(FormulaError, match="1 件に 1 つの値だけ"):
            Formula(f"sum({text})").value(scope)

    # 1 つの数と 1 件に 1 つの値は, 複数の列を持つ座標で微分できる
    place = torch.rand(4, 3, requires_grad=True)
    for energy in ("sum(p^2)", "sum(p^2, dim=1)"):
        assert value_of(f"mse(d({energy}, p), 2 * p)", p=place).item() == 0
    with pytest.raises(FormulaError, match=r"d\(d\(u, p\)\[:, 0:1\], p\)"):
        value_of("sum(d(sum(p^2), p, p))", p=place)

    # 前に勾配無しで求めた出力も使い回さない
    formula = Formula("mean(d(u, x)^2)")
    with torch.no_grad():
        Formula("mean(u)").value(scope)
        with pytest.raises(FormulaError, match="勾配を計算しない状態"):
            formula.value(scope)
    assert formula.value(scope).item() > 0


def test_small_lengths_are_kept() -> None:
    """
    nm を m で書いたような小さい距離と長さも, そのまま計算することを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    place = torch.tensor([[0.0, 0.0], [3e-9, 4e-9]])
    for text in ("sum(dist(p))", "norm(p)", "norm(p[1])"):
        assert value_of(text, p=place).item() == pytest.approx(5e-9)
    assert value_of("dist(p) >= 1e-8", p=place).item() > 0
    assert value_of("mean(cosine(p[1:], p[1:]))", p=place) == pytest.approx(1)


def test_numbers_follow_the_type_of_tensors() -> None:
    """
    先に数を書いた max などの値が, 数でなく tensor の型とデバイスになることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 計算をせずに形, 型, デバイスだけを持つ meta を, GPU の代わりに使う
    for device in ("cpu", "meta"):
        value = torch.ones(3, 3, dtype=torch.double, device=device)
        for text in ("sum(max(0, a))", "sum(min(1, a))", "sum(clip(a, 0, 1))",
                     "sum(where(a > 0, 1, 0) * a)", "sum(atan2(1, a))",
                     "sum(abs(complex(0, a)))", "mse(a, eye(3))",
                     "bce(a, 1)"):
            found = value_of(text, a=value)
            assert (found.dtype, found.device.type) == (torch.double, device)


def test_weight_written_in_a_condition_is_used() -> None:
    """
    条件の式に書いた重みを, 破った量に掛けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    formula = Formula("10 * (a = 1)")
    scope = Scope({"a": torch.tensor([3.0, 1.0])})
    assert formula.relation == "=="
    assert formula.value(scope).item() == 20
    assert formula.broken(scope).tolist() == [2, 0]


def test_gradient_stays_finite_at_same_points() -> None:
    """
    同じ場所の点と 0 の長さでも, 勾配が有限になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    place = torch.zeros(3, 2, requires_grad=True)
    (value_of("sum(dist(p))", p=place) + value_of("norm(p)", p=place)
     + value_of("mse(p, 0)", p=place)
     + value_of("sum(cosine(p, p + 1))", p=place)).backward()
    assert torch.isfinite(place.grad).all()


@pytest.mark.parametrize("text, whole", [
    ("sqrt(x)", lambda x: x.sqrt()), ("x^0.5", lambda x: x.sqrt()),
    ("x^(1/3)", lambda x: x ** (1 / 3)), ("x**0.8", lambda x: x ** 0.8),
    ("(x^2)^0.5", lambda x: (x ** 2).sqrt()),
    ("1 - sqrt(x / 2)", lambda x: 1 - (x / 2).sqrt())
])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_root_has_no_slope_at_zero(
    text: str, whole: Callable, dtype: torch.dtype
) -> None:
    """
    平方根と 1 より小さい数のべき乗の, 0 の所の勾配だけが 0 に替わることを確か
    める関数

    Parameters
    ----------
    text: str
        x の式
    whole: Callable
        PyTorch で書いた同じ式
    dtype: torch.dtype
        x の種類

    Returns
    ----------
    None
    """
    x = torch.tensor([0.0, 1e-12, 0.3, 4.0], dtype=dtype, requires_grad=True)
    value = compute(parse_formula(text), Scope({"x": x}))
    expected = whole(x)
    assert torch.equal(value, expected)
    slope, = torch.autograd.grad(value.abs().sum(), x)
    right, = torch.autograd.grad(expected.abs().sum(), x)
    assert slope[0] == 0
    assert torch.allclose(slope[1:], right[1:])


def test_root_of_negative_is_not_hidden() -> None:
    """
    負の数の平方根とべき乗を 0 に替えず, nan のまま返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x = torch.tensor([-1.0, 0.0])
    for text in ("sqrt(x)", "x^0.5", "x^0.3"):
        found = compute(parse_formula(text), Scope({"x": x}))
        assert found.isnan().tolist() == [True, False]
    # 整数の値も, 小数に直して計算する
    scope = Scope({"n": torch.tensor([0, 4])})
    assert compute(parse_formula("n^0.5"), scope).tolist() == [0, 2]


def test_syntax_is_read_without_torch() -> None:
    """
    書き方の確認だけなら, PyTorch を読み込まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from ml_modelcontrol.formula.syntax import formula_error; "
        "assert formula_error('mean(u)', ['u']) is None"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_constant_power_does_not_hang() -> None:
    """
    数だけの大きなべき乗で, 計算が終わらなくならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in ("9**9**9**9", "2.0**(9**9)", "(1 + 1j)**(9**9)"):
        with pytest.raises(FormulaError, match="数が大きすぎます"):
            value_of(text)
    assert value_of("2**3").item() == 8
    assert value_of("cos(pi)").item() == pytest.approx(math.cos(math.pi))


def numbered(text: str, table: torch.Tensor, row: torch.Tensor) -> Any:
    """
    表 t と番号 n を使う式を計算する関数

    Parameters
    ----------
    text: str
        式
    table: torch.Tensor
        表
    row: torch.Tensor
        番号

    Returns
    ----------
    value: Any
        値
    """
    value = value_of(text, t=table, n=row)

    return value


def test_whole_numbers_choose_from_table() -> None:
    """
    小数の型の番号と条件のうち, 値が整数の番号だけを表の添字に使えることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table = torch.tensor([4, 2, 7, 1, 5])
    places = torch.tensor([[0.0, 3.0], [4.0, 1.0]])
    assert value_of("sum(t[clip(n, 0, 3)])", t=table, n=places) == 8
    assert value_of("sum(t[n])", t=table, n=places[1]) == 7
    with pytest.raises(FormulaError, match="成り立つ所を選べません"):
        value_of("sum(t[t > 3])", t=table)


@pytest.mark.parametrize(("text", "good", "wrong", "message"), [
    ("sum(t[n])", [0, 4], [5, 0], "番号に当たる値がありません"),
    ("sum(t[n])", [0.0, 4.0], [1.5, 0.0], "整数か、番号の並び"),
    ("sum(t[n])", [0.0, 4.0], [math.nan, 0.0], "整数か、番号の並び"),
    ("sum(int(n))", [0.5, 4.0], [math.inf, 0.0], "無限大か NaN"),
    ("sum(one_hot(n, 5))", [0, 4], [5, 0], "0 から 4 の範囲にありません"),
    ("sum(one_hot(n, 5))", [0, 4], [-1, 0], "0 から 4 の範囲にありません"),
    ("sum(t * sum_at(n, n, 5))", [0, 4], [5, 0], "0 から 4 の範囲にありません"),
    ("sum(max_at(t[:2], n, t))", [0, 4], [-1, 0], "並びの長さ .5. です"),
    ("sum(put(t, n[0], 1))", [-5, 0], [5, 0], "当たる所がありません"),
    ("sum(2 ** n)", [0, 4], None, ""), ("sum(2 ** n)", [-1, 4], None, "")
])
def test_numbers_are_checked_in_groups(
    text: str, good: list, wrong: Optional[list], message: str
) -> None:
    """
    torch.vmap でまとめて計算しても, 1 つずつの計算と同じ値になり, 同じ間違い
    を断ることを確かめる関数

    Parameters
    ----------
    text: str
        番号を使う式
    good: list
        使える番号
    wrong: Optional[list]
        使えない番号 (無ければ None)
    message: str
        使えないときの文

    Returns
    ----------
    None
    """
    table = torch.tensor([4, 2, 7, 1, 5])
    single = partial(numbered, text, table)
    rows = torch.tensor([good, good[::-1]])
    wanted = torch.stack([single(row) for row in rows])
    assert torch.equal(torch.vmap(single)(rows), wanted)
    if wrong is None:
        return
    for function, given in (
        (single, torch.tensor(wrong)),
        (torch.vmap(single), torch.tensor([good, wrong]))
    ):
        with pytest.raises(FormulaError, match=message):
            function(given)


@needs_mps
@pytest.mark.parametrize(("text", "good", "wrong", "message"), [
    ("sum(one_hot(n, 5))", [0, 4], [5, 0], "0 から 4 の範囲にありません"),
    ("sum(put(t, n[0], 1))", [-5, 0], [5, 0], "当たる所がありません"),
    ("sum(int(n))", [0.5, 4.0], [math.inf, 0.0], "無限大か NaN"),
    ("sum(t[n])", [0.0, 4.0], [1.5, 0.0], "整数か、番号の並び")
])
def test_numbers_are_checked_in_groups_on_gpu(
    text: str, good: list, wrong: list, message: str
) -> None:
    """
    GPU の上で torch.vmap を使っても, 使えない番号を同じ文で断ることを確かめる
    関数 (GPU の番号のエラーは後から届くので, 見落としやすい)

    Parameters
    ----------
    text: str
        番号を使う式
    good: list
        使える番号
    wrong: list
        使えない番号
    message: str
        使えないときの文

    Returns
    ----------
    None
    """
    table = torch.tensor([4, 2, 7, 1, 5], device="mps")
    grouped = torch.vmap(partial(numbered, text, table))
    values = grouped(torch.tensor([good, good], device="mps"))
    assert values.isfinite().all()
    with pytest.raises(FormulaError, match=message):
        grouped(torch.tensor([good, wrong], device="mps"))


def test_uniform_noise_has_finite_log(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    0 を引いても log が無限大にならず, 種類は渡した値に合うことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        0 を引いたことにするのに使う

    Returns
    ----------
    None
    """
    for kind in (torch.float32, torch.float64, torch.complex64):
        found = compute(parse_formula("uniform_noise(a)"),
                        Scope({"a": torch.zeros(3, dtype=kind)}))
        assert found.dtype == kind and not found.requires_grad
    monkeypatch.setattr(torch, "rand", lambda size, generator, dtype: (
        torch.zeros(size, dtype=dtype)
    ))
    found = compute(parse_formula("-log(-log(uniform_noise(a)))"),
                    Scope({"a": torch.zeros(3)}))
    assert found.isfinite().all()

def timed_picture(step: Optional[list] = None) -> GraphModel:
    """
    画像と時刻を受け取り, 時刻を画像の全ての画素に足すモデルを作る関数

    Parameters
    ----------
    step: Optional[list] = None
        時刻の形 (省略すると 1 件に 1 つの値)

    Returns
    ----------
    model: GraphModel
        組み立てたモデル (入力は x と t の順)
    """
    spec = {
        "format_version": 1, "name": "picture",
        "inputs": {"x": {"shape": [2, 3, 8, 8]},
                   "t": {"shape": step or [2, 1]}},
        "nodes": {
            "wide": {"unit": "op.Reshape", "params": {"shape": [1, 1, 1]},
                     "inputs": "t"},
            "out": {"unit": "op.Add", "inputs": {"xs": ["x", "wide"]}}
        },
        "outputs": {"out": "out"}
    }
    model = build_model(spec)

    return model


@pytest.mark.parametrize(("models", "step"), [
    ({"V": {"inputs": ["x", "t"]}}, None),
    ({"V": {"inputs": {"x": "x", "t": "t"}}}, None),
    ({"V": {"inputs": ["x", "t"]}}, [2, 1, 1, 1])
])
def test_number_is_passed_with_pictures(
    models: dict, step: Optional[list]
) -> None:
    """
    画像を受け取るモデルに時刻を 1 つの数で渡すと, 1 件ごとの値を渡したときと
    同じ計算になることを, 繰り返しの中でも確かめる関数

    Parameters
    ----------
    models: dict
        モデルの行
    step: Optional[list]
        時刻の形 (省略すると 1 件に 1 つの値)

    Returns
    ----------
    None
    """
    picture = torch.rand(5, 3, 8, 8)
    times = torch.full((5, 1, 1, 1) if step else (5, 1), 0.25)
    book = Book(models, loops={"r": {"steps": 4, "state": {
        "r": {"start": "x", "next": "r + V(r, step / 4)"}
    }}})
    scope = Scope({"x": picture, "times": times}, book,
                  {"V": timed_picture(step)})
    given, counted, last = (
        compute(parse_formula(text, ["V"], mixed=True), scope)
        for text in ("V(x, 0.25)", "V(x, times)", "r[-1]")
    )
    assert given.shape == (5, 3, 8, 8)
    assert torch.allclose(given, picture + 0.25)
    assert torch.equal(given, counted)

    # 次の値は, 2 倍に時刻を足したもの. 時刻は 0, 0.25, 0.5, 0.75
    assert torch.allclose(last, 16 * picture + 2.75)


def test_number_is_not_repeated_for_wide_inputs() -> None:
    """
    2 つ以上の値を受け取る所に 1 つの数を渡しても, 同じ値で埋めて通さないこと
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 1, "name": "wide",
        "inputs": {"x": {"shape": [2, 3]}, "c": {"shape": [2, 4]}},
        "nodes": {
            "join": {"unit": "op.Concat", "params": {"dim": 1},
                     "inputs": {"xs": ["x", "c"]}},
            "out": {"unit": "nn.Linear",
                    "params": {"in_features": 7, "out_features": 1},
                    "inputs": "join"}
        },
        "outputs": {"out": "out"}
    }
    book = Book({"V": {"inputs": ["x", "c"]}})
    scope = Scope({"x": torch.rand(5, 3)}, book, {"V": build_model(spec)})
    with pytest.raises(FormulaError, match="値の形が合いません"):
        Formula("V(x, 1)", ["V"]).value(scope)
