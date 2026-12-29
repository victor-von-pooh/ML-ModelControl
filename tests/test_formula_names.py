# 式に無い関数の名前を書いたときに伝える書き方を, PyTorch と NumPy で計算した値
# と比べるテスト
import re
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
import pytest
import torch
from torch import nn

from ml_modelcontrol.formula.compute import compute
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import (
    FUNCTIONS, OTHER_NAMES, FormulaError, parse_formula
)


def grouped(values: SimpleNamespace, function: Callable) -> torch.Tensor:
    """
    A の行を番号 i ごとに集めて, 1 つの行にまとめる関数

    Parameters
    ----------
    values: SimpleNamespace
        テストの式で使う値
    function: Callable
        行の集まりと, まとめる軸を受け取る関数

    Returns
    ----------
    result: torch.Tensor
        番号の順に並べた行
    """
    result = torch.stack([function(values.A[values.i == number], 0)
                          for number in range(4)])

    return result


def belled(values: SimpleNamespace) -> torch.Tensor:
    """
    x の画素を, 標準偏差が 2 画素のガウス関数の重みで平均する関数

    Parameters
    ----------
    values: SimpleNamespace
        テストの式で使う値

    Returns
    ----------
    result: torch.Tensor
        ぼかした x
    """
    places = [torch.arange(size, dtype=torch.double)
              for size in values.x.shape]
    rows, columns = (torch.exp(-(place[:, None] - place) ** 2 / 8)
                     for place in places)
    total = rows @ values.x @ columns
    result = total / (rows.sum(1)[:, None] * columns.sum(1))

    return result


# 番号ごとにまとめる 6 行の表と, 行の番号 (4 つの番号を全て使う)
GROUPS = {"A": (6, 4), "i": torch.tensor([2, 0, 3, 1, 2, 0])}

# 名前, 伝える書き方, 同じになるはずの値 (乱数を引くものは値の範囲)
CASES = [
    # 作る
    ("full", "0.5 * ones(3, 2)", lambda v: torch.full((3, 2), 0.5)),
    ("zeros_like", "0 * x", lambda v: torch.zeros_like(v.x)),
    ("ones_like", "1 + 0 * x", lambda v: torch.ones_like(v.x)),
    ("full_like", "0.5 + 0 * x", lambda v: torch.full_like(v.x, 0.5)),
    ("logspace", "10^linspace(0, 2, 5)", lambda v: torch.logspace(0, 2, 5)),
    ("bernoulli", "where(uniform_noise(p) < p, 1, 0)",
     lambda v: v.p.bernoulli()),
    ("multinomial", "pick(log(p))", lambda v: v.p.multinomial(1)[0]),
    # 要素ごと
    ("ln", "log(x)", lambda v: v.x.log()),
    ("log2", "log(x) / log(2)", lambda v: v.x.log2()),
    ("log10", "log(x) / log(10)", lambda v: v.x.log10()),
    ("log1p", "log(1 + x)", lambda v: v.x.log1p()),
    ("expm1", "exp(x) - 1", lambda v: v.x.expm1()),
    ("square", "x^2", lambda v: v.x.square()),
    ("pow power", "x^3", lambda v: v.x.pow(3)),
    ("add", "x + y", lambda v: v.x.add(v.y)),
    ("subtract sub", "x - y", lambda v: v.x.subtract(v.y)),
    ("multiply mul", "x * y", lambda v: v.x.multiply(v.y)),
    ("divide div", "x / y", lambda v: v.x.divide(v.y)),
    ("reciprocal", "1 / x", lambda v: v.x.reciprocal()),
    ("floor_divide", "floor(x / 2)", lambda v: v.x.floor_divide(2)),
    ("mod remainder", "x % 2", lambda v: v.x.remainder(2)),
    ("fmod", "x - 2 * int(x / 2)", lambda v: v.x.fmod(2)),
    ("trunc", "int(x)", lambda v: v.x.trunc()),
    ("clamp", "clip(x, 0, 1)", lambda v: v.x.clamp(0, 1)),
    ("maximum fmax", "max(x, y)", lambda v: v.x.maximum(v.y)),
    ("minimum fmin", "min(x, y)", lambda v: v.x.minimum(v.y)),
    ("asin arcsin", "atan2(x, sqrt(1 - x^2))", lambda v: v.x.asin()),
    ("acos arccos", "atan2(sqrt(1 - x^2), x)", lambda v: v.x.acos()),
    ("atan arctan", "atan2(x, 1)", lambda v: v.x.atan()),
    ("arctan2", "atan2(y, x)", lambda v: v.y.arctan2(v.x)),
    ("hypot", "sqrt(x^2 + y^2)", lambda v: v.x.hypot(v.y)),
    ("deg2rad radians", "x * pi / 180", lambda v: v.x.deg2rad()),
    ("gelu", "x * cdf(x)", lambda v: nn.GELU()(v.x)),
    ("silu swish", "x * sigmoid(x)", lambda v: nn.SiLU()(v.x)),
    ("leaky_relu", "max(x, 0.1 * x)", lambda v: nn.LeakyReLU(0.1)(v.x)),
    ("elu", "where(x > 0, x, exp(x) - 1)", lambda v: nn.ELU()(v.x)),
    ("logsigmoid", "-softplus(-x)", lambda v: nn.LogSigmoid()(v.x)),
    ("erf", "2 * cdf(sqrt(2) * x) - 1", lambda v: v.x.erf()),
    ("erfc", "2 * cdf(-sqrt(2) * x)", lambda v: v.x.erfc()),
    ("heaviside", "where(x > 0, 1, 0)",
     lambda v: v.x.heaviside(torch.zeros(1).double())),
    ("logical_and", "min(x > 0, y > 0)",
     lambda v: (v.x > 0).logical_and(v.y > 0)),
    ("logical_or", "max(x > 0, y > 0)",
     lambda v: (v.x > 0).logical_or(v.y > 0)),
    ("logical_not", "x <= 0", lambda v: (v.x > 0).logical_not()),
    ("masked_fill", "where(x > 0, 0, x)",
     lambda v: v.x.masked_fill(v.x > 0, 0)),
    # まとめる
    ("average", "mean(x)", lambda v: v.x.mean()),
    ("amax", "max(A, dim=1)", lambda v: v.A.amax(1)),
    ("amin", "min(A, dim=1)", lambda v: v.A.amin(1)),
    ("ptp", "max(x) - min(x)", lambda v: v.x.max() - v.x.min()),
    ("count_nonzero", "count(x > 0)", lambda v: (v.x > 0).count_nonzero()),
    ("any", "max(x > 0)", lambda v: (v.x > 0).any()),
    ("all", "min(x > 0)", lambda v: (v.x > 0).all()),
    ("median", "sort(x)[2]", lambda v: v.x.median()),
    ("quantile", "sort(x)[1]", lambda v: v.x.quantile(0.25)),
    ("topk", "-sort(-x)[:2]", lambda v: v.x.topk(2).values),
    ("topk", "argsort(-x)[:2]", lambda v: v.x.topk(2).indices),
    ("bincount", "sum(one_hot(i, 4), dim=0)",
     lambda v: v.i.bincount(minlength=4)),
    ("segment_sum scatter_add", "sum_at(A, i, 4)",
     lambda v: grouped(v, torch.sum), GROUPS),
    ("segment_min", "min_at(A, i, 4)", lambda v: grouped(v, torch.amin),
     GROUPS),
    ("segment_max", "max_at(A, i, 4)", lambda v: grouped(v, torch.amax),
     GROUPS),
    ("segment_mean scatter_mean",
     "sum_at(A, i, 4) / max(1, sum_at(1 + 0 * A, i, 4))",
     lambda v: grouped(v, torch.mean), GROUPS),
    ("segment_mean scatter_mean",
     "sum_at(A, i, 4) / max(1, sum_at(1 + 0 * A, i, 4))",
     lambda v: torch.zeros(4, 4).double().index_reduce(
         0, v.i, v.A, "mean", include_self=False
     ), {"A": (6, 4), "i": torch.tensor([2, 0, 3, 3, 2, 0])}),
    ("corrcoef", "cosine(x - mean(x), y - mean(y))",
     lambda v: torch.stack([v.x, v.y]).corrcoef()[0, 1]),
    # 軸と形
    ("view", "reshape(A, 2, -1)", lambda v: v.A.view(2, -1)),
    ("flatten ravel", "reshape(A, -1)", lambda v: v.A.flatten()),
    ("unsqueeze expand_dims", "stack(x, dim=1)", lambda v: v.x.unsqueeze(1)),
    ("squeeze", "x[:, 0]", lambda v: v.x.squeeze(1), {"x": (5, 1)}),
    ("permute", "einsum('abc->cab', x)", lambda v: v.x.permute(2, 0, 1),
     {"x": (2, 3, 4)}),
    ("swapaxes", "transpose(A)", lambda v: v.A.swapaxes(0, 1)),
    ("concatenate concat", "cat(x, y)",
     lambda v: torch.concatenate((v.x, v.y))),
    ("hstack", "cat(A, B, dim=1)", lambda v: torch.hstack((v.A, v.B))),
    ("hstack", "cat(A, B)", lambda v: torch.hstack((v.A, v.B)),
     {"A": (5,), "B": (5,)}),
    ("vstack", "cat(A, B)", lambda v: torch.vstack((v.A, v.B))),
    ("vstack", "stack(A, B)", lambda v: torch.vstack((v.A, v.B)),
     {"A": (5,), "B": (5,)}),
    ("chunk split", "i[:2]", lambda v: v.i.chunk(2)[0]),
    ("chunk split", "i[2:]", lambda v: v.i.chunk(2)[1]),
    ("tile", "cat(x, x)", lambda v: v.x.tile(2)),
    ("repeat", "cat(x, x)", lambda v: v.x.repeat(2)),
    ("repeat repeat_interleave", "x[int(arange(10) / 2)]",
     lambda v: v.x.repeat_interleave(2)),
    ("expand broadcast_to", "x + zeros(3, 5)", lambda v: v.x.expand(3, 5)),
    ("flip", "x[4 - arange(5)]", lambda v: v.x.flip(0)),
    ("pad", "cat(zeros(1), x, zeros(2))",
     lambda v: nn.ConstantPad1d((1, 2), 0)(v.x)),
    ("take", "x[i]", lambda v: v.x.take(v.i)),
    ("index_select gather", "x[i]", lambda v: v.x.gather(0, v.i)),
    ("diag", "x * eye(5)", lambda v: v.x.diag()),
    ("diag", "einsum('ii->i', x)", lambda v: v.x.diag(), {"x": (4, 4)}),
    ("diagonal", "einsum('ii->i', A)", lambda v: v.A.diagonal()),
    ("tril", "where(reshape(arange(4), 4, 1) >= reshape(arange(4), 1, 4), A, "
             "0)", lambda v: v.A.tril()),
    ("triu", "where(reshape(arange(4), 4, 1) <= reshape(arange(4), 1, 4), A, "
             "0)", lambda v: v.A.triu()),
    # 行列
    ("dot", "x @ y", lambda v: v.x.dot(v.y)),
    ("dot", "x @ y", lambda v: torch.tensor(np.dot(v.x.numpy(),
                                                v.y.numpy())),
     {"x": (3, 5), "y": (5, 4)}),
    ("inner vdot", "sum(x * y)", lambda v: v.x.dot(v.y)),
    ("matmul mm bmm", "A @ B", lambda v: v.A.matmul(v.B)),
    ("outer", "einsum('i,j->ij', x, y)", lambda v: v.x.outer(v.y)),
    ("kron", "reshape(einsum('ij,kl->ikjl', A, B), 16, 16)",
     lambda v: v.A.contiguous().kron(v.B)),
    ("slogdet", "log(abs(det(A)))", lambda v: v.A.slogdet()[1]),
    ("pinv", "lstsq(A, eye(4))", lambda v: v.A.pinverse(), {"A": (4, 3)}),
    ("matrix_exp", "expm(A)", lambda v: v.A.matrix_exp()),
    ("cdist", "dist(A, B)", lambda v: torch.cdist(v.A, v.B)),
    # 信号と画像
    ("rfft", "sqrt(5) * fft(x)[:3]", lambda v: torch.fft.rfft(v.x)),
    ("fftshift", "roll(x, 2)", lambda v: torch.fft.fftshift(v.x)),
    ("conv1d", "conv(x, w)", lambda v: torch.conv1d(v.x, v.w),
     {"x": (2, 3, 9), "w": (4, 3, 5)}),
    ("conv2d", "conv(x, w)", lambda v: torch.conv2d(v.x, v.w),
     {"x": (2, 3, 9, 8), "w": (4, 3, 5, 2)}),
    ("conv3d", "conv(x, w)", lambda v: torch.conv3d(v.x, v.w),
     {"x": (2, 3, 5, 9, 8), "w": (4, 3, 2, 5, 2)}),
    ("correlate", "conv(x, w)",
     lambda v: torch.tensor(np.correlate(v.x.numpy(), v.w.numpy())),
     {"w": (2,)}),
    ("convolve", "conv(x, w[1 - arange(2)], pad=1)",
     lambda v: torch.tensor(np.convolve(v.x.numpy(), v.w.numpy())),
     {"w": (2,)}),
    # 絵の端は外を足さずに, 中にある値だけで平均する
    ("gaussian_blur", "blur(x, 2)", belled, {"x": (5, 6)}),
    ("gaussian_filter", "blur(x, 2)", belled, {"x": (5, 6)}),
    ("interp", "resample(x, stack(p, dim=1))",
     lambda v: torch.tensor(np.interp(v.p, np.arange(5), v.x.numpy())),
     {"p": (7,)}),
    ("interpolate", "resample(x, stack(linspace(0, 4, 9), dim=1))",
     lambda v: nn.Upsample(9, mode="linear", align_corners=True)(
         v.x[None, None]
     )[0, 0]),
    # torch.grid_sampler の場所は, 横, 縦の順で -1 から 1
    ("grid_sample", "resample(A, p)", lambda v: torch.grid_sampler(
        v.A[None, None], v.p.flip(-1)[None, None] / 1.5 - 1, 0, 1, True
    )[0, 0, 0], {"p": (7, 2)}),
    ("trapz trapezoid", "sum((y[1:] + y[:-1]) / 2)",
     lambda v: torch.trapz(v.y)),
    # 確率, loss, 勾配
    ("cross_entropy", "ce(A, i)", lambda v: nn.CrossEntropyLoss()(v.A, v.i)),
    ("nll_loss", "ce(A, i)", lambda v: nn.NLLLoss()(v.A, v.i),
     {"A": "log 確率"}),
    ("mse_loss", "mse(x, y)", lambda v: nn.MSELoss()(v.x, v.y)),
    ("l1_loss", "mae(x, y)", lambda v: nn.L1Loss()(v.x, v.y)),
    ("rmse", "sqrt(mse(x, y))", lambda v: nn.MSELoss()(v.x, v.y).sqrt()),
    ("smooth_l1_loss huber_loss", "huber(x, y)",
     lambda v: nn.HuberLoss()(v.x, v.y)),
    ("binary_cross_entropy_with_logits", "bce(x, p)",
     lambda v: nn.BCEWithLogitsLoss()(v.x, v.p)),
    ("binary_cross_entropy", "-mean(y * log(p) + (1 - y) * log(1 - p))",
     lambda v: nn.BCELoss()(v.p, v.y), {"p": "確率", "y": "確率"}),
    ("kl_div", "kl(log(B), A)",
     lambda v: nn.KLDivLoss(reduction="batchmean")(v.A, v.B),
     {"A": "log 確率", "B": "確率"}),
    ("cosine_similarity", "cosine(A, B)",
     lambda v: torch.cosine_similarity(v.A, v.B)),
    ("normalize", "A / norm(A, dim=1, keepdim=True)",
     lambda v: v.A / v.A.norm(dim=1)[:, None]),
    ("detach stop_gradient", "stop(x)", lambda v: v.x.detach()),
    ("grad", "d(u, x)", lambda v: 3 * v.x ** 2),
    # 乱数. 値は毎回違うので, 形と範囲だけを確認
    ("rand", "uniform(3, 2)", lambda v: torch.full((3, 2), 0.5)),
    ("randn", "normal(3, 2)", lambda v: torch.zeros(3, 2)),
    ("rand_like", "uniform_noise(x)", lambda v: torch.full((5,), 0.5)),
    ("randn_like", "noise(x)", lambda v: torch.zeros(5)),
    ("randperm", "argsort(uniform(5))", lambda v: torch.arange(5)),
    ("dropout", "where(uniform_noise(x) > 0.1, x / 0.9, 0)",
     lambda v: v.x / 0.9)
]
RANDOM = ("rand", "randn", "rand_like", "randn_like", "randperm", "dropout")


def values_of(shapes: Optional[dict] = None) -> dict:
    """
    テストの式で使う値を作る関数

    Parameters
    ----------
    shapes: Optional[dict] = None
        名前から, 始めの形と違う形, 値の決め方, 値そのもののどれか

    Returns
    ----------
    values: dict
        名前から値. x と y は並び, A と B は表, i は番号, p は 0 と 1 の並び
    """
    generator = torch.Generator().manual_seed(4)
    values = {
        name: 2 * torch.rand(shape, generator=generator).double() - 1
        for name, shape in (("x", (5,)), ("y", (5,)), ("A", (4, 4)),
                            ("B", (4, 4)))
    }
    values["i"] = torch.tensor([2, 0, 3, 2])
    values["p"] = torch.tensor([0, 0, 1, 0, 0]).double()
    for name, shape in (shapes or {}).items():
        if isinstance(shape, torch.Tensor):
            values[name] = shape
        elif isinstance(shape, tuple):
            # p は, 番号で書く場所にも使えるように 0 から 3 の値にする
            made = torch.rand(shape, generator=generator).double()
            values[name] = 3 * made if name == "p" else 2 * made - 1
        elif values[name].ndim > 1:
            values[name] = values[name].softmax(1)
        else:
            values[name] = torch.rand(5, generator=generator).double()
        if shape == "log 確率":
            values[name] = values[name].log()

    return values


@pytest.mark.parametrize(
    "case", CASES, ids=[f"{case[0]}: {case[1]}" for case in CASES]
)
def test_told_formulas_have_the_same_value(case: tuple) -> None:
    """
    エラーの文で伝える書き方が, 書いた名前の関数と同じ値になることを確かめる
    関数

    Parameters
    ----------
    case: tuple
        名前, 伝える書き方, 同じになるはずの値を返す関数, 値の形

    Returns
    ----------
    None
    """
    names, text, wanted, *shapes = case
    for name in names.split():
        with pytest.raises(FormulaError, match="^" + name) as caught:
            parse_formula(f"mean({name}(x))")
        assert text in str(caught.value)
    values = values_of(*shapes)
    answer = torch.as_tensor(wanted(SimpleNamespace(**values)))
    if "u, x" in text:
        values["x"].requires_grad_()
        values["u"] = values["x"] ** 3
    found = compute(parse_formula(text, mixed=True), Scope(
        values, generator=torch.Generator().manual_seed(0)
    ))
    found = torch.as_tensor(found).detach()
    assert found.shape == answer.shape
    if names == "randperm":
        found = found.sort().values
    if names == "dropout":
        answer = torch.where(found == 0, 0, answer)
    if names in RANDOM[:4]:
        assert (found - answer).abs().max() < (0.5 if "un" in text else 5)
        return
    assert torch.allclose(found.to(torch.cdouble), answer.to(torch.cdouble),
                          atol=1e-6, equal_nan=True)


def test_every_other_name_is_checked() -> None:
    """
    伝える名前が, 式の関数と重ならず, 全て上のテストで値を比べていることを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    checked = {name for case in CASES for name in case[0].split()}
    assert checked == set(OTHER_NAMES)
    assert not checked & set(FUNCTIONS)
    for name in OTHER_NAMES:
        with pytest.raises(FormulaError) as caught:
            parse_formula(f"mean({name}(x))")
        # 伝える文の中に, 値を比べていない書き方を残さない
        said = str(caught.value)
        told = {case[1] for case in CASES if name in case[0].split()}
        for formula in sorted(told, key=len, reverse=True):
            assert formula in said, said
            said = said.replace(formula, "")
        assert not re.search(r"[a-z]+\(", said.split("は", 2)[-1]), said


@pytest.mark.parametrize(("text", "part"), [
    ("mean(clamp(x, 0, 1))",
     "^clamp という関数は使えません。clamp.x, 0, 1. は clip.x, 0, 1. と書きま"
     "す。$"),
    ("mean(x // 2)", r"a // b は floor\(a / b\) と書きます。"),
    ("mean(menn(x))", "近い名前の関数: mean。変数")
])
def test_messages_are_short(text: str, part: str) -> None:
    """
    エラーの文が, 使えない名前と代わりの書き方だけを伝えることを確かめる関数

    Parameters
    ----------
    text: str
        使えない書き方の入った式
    part: str
        伝える文

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part):
        parse_formula(text)
