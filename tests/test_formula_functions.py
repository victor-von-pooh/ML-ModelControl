# 式で使える関数のうち, 形, 番号, 確率, 行列, 信号の関数の値と勾配を, PyTorch で
# 直接計算した値と比べるテスト
import math
from functools import partial
from typing import Any, Callable

import pytest
import torch
from torch import nn

from ml_modelcontrol.formula.compute import compute, condition_numbers
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import (
    FUNCTIONS, FormulaError, parse_formula
)

# 数えない位置を含む番号の列と, 数える位置
LABELS = torch.tensor([[1, 2, -100, 3, 0], [0, -100, -100, 6, 6]])
KEEP = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 0, 1, 1]])

# 4 つの行の番号
INDEX = torch.tensor([0, 2, 1, 1])


def samples() -> dict:
    """
    テストの式で使う値を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    values: dict
        名前から値. 小数と複素数は, 勾配を計算する倍精度の値
    """
    generator = torch.Generator().manual_seed(0)
    shapes = {
        "a": (4, 3), "b": (4, 3), "m": (3, 3), "v": (3,), "one": (),
        "L": (2, 5, 7), "K": (2, 5, 7), "s": (3, 32), "g": (2, 8, 9),
        "f": (3, 2), "q": (6, 2, 20), "w": (4, 2, 3), "Q": (6, 2, 9, 8),
        "W": (4, 2, 3, 3), "c": (2, 4, 5, 6)
    }
    values = {
        name: torch.randn(shape, generator=generator, dtype=torch.double)
        for name, shape in shapes.items()
    }
    # 複素数の値 (z で始まる名前) と, 対称な行列
    for name in ("a", "b", "m", "v", "s", "g", "q", "w"):
        values[f"z{name}"] = torch.randn(
            shapes[name], generator=generator, dtype=torch.cdouble
        )
    values["sym"] = values["m"] + values["m"].T
    values["her"] = values["zm"] + values["zm"].mH
    # 格子の中の場所 (端の外を含む)
    values["p1"] = 36 * torch.rand(3, 7, 1, generator=generator,
                                   dtype=torch.double) - 2
    values["p2"] = 12 * torch.rand(2, 7, 2, generator=generator,
                                   dtype=torch.double) - 2
    values["p3"] = 8 * torch.rand(2, 7, 3, generator=generator,
                                  dtype=torch.double) - 1
    # c の画像を撮ったカメラの位置と, 焦点距離と主点
    values["pose"] = torch.randn(2, 3, 4, generator=generator,
                                 dtype=torch.double)
    values["lens"] = 0.5 + torch.rand(2, 4, generator=generator,
                                      dtype=torch.double)
    for value in values.values():
        value.requires_grad_()
    values.update(i=INDEX, y=LABELS, keep=KEEP)

    return values


def value_at(text: str, values: dict) -> Any:
    """
    式を計算する関数

    Parameters
    ----------
    text: str
        式
    values: dict
        名前から値

    Returns
    ----------
    value: Any
        式の値
    """
    value = compute(
        parse_formula(text),
        Scope(values, generator=torch.Generator().manual_seed(0))
    )

    return value


def divided(value: torch.Tensor, count: int) -> torch.Tensor:
    """
    隣り合う行の間を等分した点を, 1 つずつ計算して並べる関数

    Parameters
    ----------
    value: torch.Tensor
        1 つ目の軸に行が並ぶ値
    count: int
        隣り合う行の間を, いくつに分けるか

    Returns
    ----------
    result: torch.Tensor
        等分した点も並べた値
    """
    rows = [
        first + (second - first) * step / count
        for first, second in zip(value[:-1], value[1:])
        for step in range(count)
    ]
    result = torch.stack([*rows, value[-1]])

    return result


def belled(value: torch.Tensor, *widths: Any) -> torch.Tensor:
    """
    最後の軸から順に, ガウス関数のフィルタを外が 0 の値に掛け, 中にあった重みの合
    計で割る関数

    Parameters
    ----------
    value: torch.Tensor
        格子の上の値
    widths: Any
        ぼかす軸ごとの, ガウス関数の標準偏差

    Returns
    ----------
    result: torch.Tensor
        ぼかした値
    """
    result = value
    for axis, width in zip(range(-len(widths), 0), widths):
        lines = result.movedim(axis, -1)
        size = lines.shape[-1]
        steps = torch.arange(1 - size, size, dtype=torch.double)
        bell = torch.exp(-steps ** 2 / (2 * width ** 2))
        rows = lines.reshape(-1, 1, size)
        total, inside = (torch.conv1d(
            line, bell[None, None].to(line.dtype), padding=size - 1
        ) for line in (rows, torch.ones(1, 1, size, dtype=torch.double)))
        result = (total / inside).reshape(lines.shape).movedim(-1, axis)

    return result


def grid_sample(value: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """
    番号で書いた場所の値を, torch.grid_sampler で取り出す関数

    Parameters
    ----------
    value: torch.Tensor
        格子の上の値 (件数, 場所の軸…)
    places: torch.Tensor
        場所 (件数, 点の数, 場所の軸の数). 値は番号

    Returns
    ----------
    result: torch.Tensor
        (件数, 点の数) の値
    """
    # 1 次元は, 高さ 1 の画像とみなす
    if places.shape[-1] == 1:
        value = value[:, None]
        places = torch.cat([torch.zeros_like(places), places], -1)
    # grid_sampler の場所は, 後ろの軸から並べた -1 から 1 の値
    sizes = torch.tensor(value.shape[1:], dtype=places.dtype)
    grid = (2 * places / (sizes - 1).clamp(min=1) - 1).flip(-1)
    axes = places.shape[-1]
    grid = grid.reshape(len(value), *[1] * (axes - 1), -1, axes)
    # 0 は線形の補間, 1 は端の外を端の値にする指定
    result = torch.grid_sampler(value[:, None], grid, 0, 1, True)
    result = result.reshape(len(value), -1)

    return result


def both_ways(
    first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """
    件ごとの点の集まりの Chamfer distance を, 1 件ずつ計算して平均する関数

    Parameters
    ----------
    first: torch.Tensor
        (件数, 点の数, 次元) の点の集まり
    second: torch.Tensor
        もう 1 つの点の集まり (件の軸が無ければ, 全ての件で同じ 1 つの集まり)

    Returns
    ----------
    result: torch.Tensor
        件での平均
    """
    if second.ndim == 2:
        second = second.expand(len(first), *second.shape)
    tables = [torch.cdist(one, other) ** 2
              for one, other in zip(first, second)]
    result = sum(table.min(1).values.mean() + table.min(0).values.mean()
                 for table in tables) / len(tables)

    return result


def pixel_ways(pose: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """
    縦 5, 横 6 の写真の画素の真ん中を通る光線の向きを, 1 つずつ計算する関数

    Parameters
    ----------
    pose: torch.Tensor
        (枚数, 3, 4) のカメラの位置
    lens: torch.Tensor
        (枚数, 4) の焦点距離の横と縦, 主点の横と縦

    Returns
    ----------
    ways: torch.Tensor
        (枚数, 30, 3) の向き (左上の画素から右へ順)
    """
    ways = torch.stack([torch.stack([
        ((column + 0.5) / 6 - lens[number, 2]) / lens[number, 0]
        * pose[number, :, 0]
        - ((row + 0.5) / 5 - lens[number, 3]) / lens[number, 1]
        * pose[number, :, 1]
        - pose[number, :, 2]
        for row in range(5) for column in range(6)
    ]) for number in range(len(pose))])

    return ways


def picked_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    番号の log 確率を, 1 つずつ足す関数

    Parameters
    ----------
    logits: torch.Tensor
        (件数, 長さ, 語彙の数) の値
    labels: torch.Tensor
        番号

    Returns
    ----------
    result: torch.Tensor
        件ごとの合計
    """
    table = torch.log(torch.softmax(logits, -1))
    result = torch.stack([
        sum(table[row, place, label] for place, label in enumerate(line)
            if label != -100)
        for row, line in enumerate(labels.tolist())
    ])

    return result


def masked_kl(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """
    KEEP の位置だけの KL divergence の平均を計算する関数

    Parameters
    ----------
    first: torch.Tensor
        手本の logits
    second: torch.Tensor
        モデルの logits

    Returns
    ----------
    result: torch.Tensor
        平均
    """
    left, right = first[KEEP == 1], second[KEEP == 1]
    result = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)(
        right.log_softmax(-1), left.log_softmax(-1)
    )

    return result


def replaced(value: torch.Tensor, new: Any, index: int = 1) -> torch.Tensor:
    """
    1 か所を書き換えた写しを返す関数

    Parameters
    ----------
    value: torch.Tensor
        元の値
    new: Any
        入れる値
    index: int = 1
        書き換える番号

    Returns
    ----------
    result: torch.Tensor
        書き換えた値
    """
    result = value.clone()
    result[index] = new

    return result


def gathered(
    function: Callable, empty: float, value: torch.Tensor, index: torch.Tensor,
    count: int
) -> torch.Tensor:
    """
    番号が同じ行を, 番号ごとに 1 つずつ集めてまとめる関数

    Parameters
    ----------
    function: Callable
        行の集まりと, まとめる軸を受け取る関数
    empty: float
        行の無い番号に入れる値
    value: torch.Tensor
        値
    index: torch.Tensor
        行の番号
    count: int
        番号の数

    Returns
    ----------
    result: torch.Tensor
        番号の順に並べた値
    """
    result = torch.stack([
        function(value[index == number], 0) if (index == number).any()
        else torch.full_like(value[0], empty) for number in range(count)
    ])

    return result


def lower(value: torch.Tensor) -> torch.Tensor:
    """
    その値以下で最も大きい整数を, 1 で割った余りを引いて求める関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    result: torch.Tensor
        整数 (勾配は無い)
    """
    value = value.detach()
    result = value - value.remainder(1)

    return result


def products(value: torch.Tensor) -> torch.Tensor:
    """
    最後の軸の先頭から順に掛けた積を, 1 つずつ計算する関数

    Parameters
    ----------
    value: torch.Tensor
        2 つの軸の値

    Returns
    ----------
    result: torch.Tensor
        同じ形の積
    """
    result = torch.stack([value[:, :stop].prod(1)
                          for stop in range(1, value.shape[1] + 1)], 1)

    return result


def spectrum(value: torch.Tensor, onesided: bool = True) -> torch.Tensor:
    """
    長さ 8 の区間を 4 ずつずらした, 短い区間ごとのフーリエ変換を計算する関数

    Parameters
    ----------
    value: torch.Tensor
        (件数, 長さ) の値
    onesided: bool = True
        負の周波数を除くか

    Returns
    ----------
    result: torch.Tensor
        (件数, 周波数, 時刻) の複素数
    """
    # 端を折り返してから, 区間を切り出して窓を掛ける
    padded = torch.cat([
        value[:, 1:5].flip(1), value, value[:, -5:-1].flip(1)
    ], 1)
    window = torch.hann_window(8, dtype=torch.double)
    pieces = padded.unfold(1, 8, 4) * window
    function = torch.fft.rfft if onesided else torch.fft.fft
    result = function(pieces, dim=-1).transpose(1, 2)

    return result


def waves(value: torch.Tensor, size: int, step: int) -> torch.Tensor:
    """
    周波数と時刻の表を, torch の istft で波形に戻す関数

    Parameters
    ----------
    value: torch.Tensor
        (件数, 周波数, 時刻) の複素数
    size: int
        区間の長さ. 周波数の数と同じなら, 複素数の波に戻す
    step: int
        ずらす数

    Returns
    ----------
    result: torch.Tensor
        (件数, 長さ) の波形
    """
    double = value.shape[1] == size
    result = torch.istft(
        value, size, step, window=torch.hann_window(size, dtype=torch.double),
        onesided=not double, return_complex=double
    )

    return result


# 式, 使う値, PyTorch で直接計算する関数
CASES: list[tuple[str, str, Callable]] = [
    # 形
    ("reshape(a, 2, -1)", "a", lambda a: a.reshape(2, 6)),
    ("reshape(za, 3, 4)", "za", lambda z: z.reshape(3, 4)),
    ("reshape(i, 2, 2)", "i", lambda i: i.reshape(2, 2)),
    ("reshape(one, 1, 1)", "one", lambda one: one[None, None]),
    ("cat(a, b)", "a b", lambda a, b: torch.cat([a, b], 0)),
    ("cat(a, za, dim=1)", "a za",
     lambda a, z: torch.cat([a.to(z.dtype), z], 1)),
    ("cat(i, i)", "i", lambda i: torch.cat([i, i])),
    ("cat(i, v)", "i v", lambda i, v: torch.cat([i.double(), v])),
    ("stack(a, b, dim=1)", "a b", lambda a, b: torch.stack([a, b], 1)),
    ("stack(za, b, dim=-1)", "za b",
     lambda z, b: torch.stack([z, b.to(z.dtype)], -1)),
    ("stack(one, 2, v[0])", "one v", lambda one, v: torch.stack([
        one, torch.tensor(2.0, dtype=torch.double), v[0]
    ])),
    ("stack(1, 2)", "", lambda: torch.tensor([1, 2])),
    ("zeros(3, 2)", "", lambda: torch.zeros(3, 2)),
    ("ones(3, 2)", "", lambda: torch.zeros(3, 2) + 1),
    ("arange(5)", "", lambda: torch.arange(5)),
    ("linspace(-1, 2, 7)", "", lambda: torch.linspace(-1, 2, 7)),
    ("linspace(one, v[1], 5)", "one v", lambda one, v: torch.stack([
        one + (v[1] - one) * k / 4 for k in range(5)
    ])),
    ("put(a, 1, v)", "a v", replaced),
    ("put(a, -1, 7)", "a", lambda a: replaced(a, 7, 3)),
    ("put(za, i[2], v)", "za v i",
     lambda z, v, i: replaced(z, v.to(z.dtype))),
    ("put(i, 1, 9)", "i", lambda i: replaced(i, 9)),
    ("put(a, 1.0 * i[2], 7)", "a i", lambda a, i: replaced(a, 7, int(i[2]))),
    # 番号
    ("int(3 * a)", "a", lambda a: (3 * a.detach()).trunc().long()),
    ("one_hot(i, 4)", "i", lambda i: torch.eye(4)[i]),
    ("one_hot(2, 4)", "", lambda: torch.tensor([0.0, 0.0, 1.0, 0.0])),
    ("one_hot(1.0 * i, 4)", "i", lambda i: torch.eye(4)[i]),
    ("argmax(a, dim=1)", "a", lambda a: a.max(1).indices),
    ("argmax(a, dim=-1)", "a", lambda a: a.max(1).indices),
    ("argmax(v)", "v", lambda v: v.max(0).indices),
    ("argmin(v)", "v", lambda v: v.min(0).indices),
    ("argmax(reshape(a, -1))", "a", lambda a: a.flatten().max(0).indices),
    ("argmin(a, dim=0)", "a", lambda a: a.min(0).indices),
    ("argsort(a)", "a", lambda a: a.sort(-1).indices),
    ("argsort(a, dim=0)", "a", lambda a: a.sort(0).indices),
    ("a[argsort(a[:, 0])]", "a", lambda a: a[a[:, 0].sort().indices]),
    # 番号ごとのまとめ. 値の無い番号, 番号の後ろの軸, 番号の軸が 2 つの場合
    ("sum_at(a, i, 4)", "a i", partial(gathered, torch.sum, 0, count=4)),
    ("sum_at(za, i, v)", "za i", partial(gathered, torch.sum, 0, count=3)),
    # データの番号は小数の型で届くことがある
    ("sum_at(a, 1.0 * i, 4)", "a i", partial(gathered, torch.sum, 0, count=4)),
    ("sum_at(1, i, 4)", "i", lambda i: torch.tensor([1, 2, 1, 0])),
    ("sum_at(i, i, sum(i))", "i", lambda i: torch.tensor([0, 2, 2, 0])),
    ("sum_at(a, i[:3], 5, dim=1)", "a i", lambda a, i: gathered(
        torch.sum, 0, a.T, i[:3], 5
    ).T),
    ("sum_at(L, y % 7, 7)", "L y", lambda a, y: gathered(
        torch.sum, 0, a.reshape(10, 7), y.reshape(10) % 7, 7
    )),
    ("max_at(L, y[0] % 7, 7, dim=-2)", "L y", lambda a, y: gathered(
        torch.amax, -math.inf, a.transpose(0, 1), y[0] % 7, 7
    ).transpose(0, 1)),
    ("min_at(a, i, 4)", "a i",
     partial(gathered, torch.amin, math.inf, count=4)),
    ("max_at(a[:, 0], i, a)", "a i", lambda a, i: gathered(
        torch.amax, -math.inf, a[:, 0], i, 4
    )),
    ("min_at(3 - i, i, 4)", "i", lambda i: torch.tensor(
        [3, 2, 1, torch.iinfo(torch.long).max]
    )),
    ("max_at(i, i, 4)", "i", lambda i: torch.tensor(
        [0, 1, 2, torch.iinfo(torch.long).min]
    )),
    # 整数だけなら整数のまま選び, 足す
    ("where(a > 0, 1, 0)", "a", lambda a: (a > 0).long()),
    ("where(i > 1, i, -1)", "i", lambda i: torch.tensor([-1, 2, -1, -1])),
    ("where(i > 1, i, 0.5)", "i",
     lambda i: torch.tensor([0.5, 2.0, 0.5, 0.5])),
    ("where(i > 1, 123456789, i)", "i",
     lambda i: torch.tensor([0, 123456789, 1, 1])),
    ("where(i > 1, v[0], i)", "v i", lambda v, i: torch.stack([
        i[0].double(), v[0], i[2].double(), i[3].double()
    ])),
    # 切り下げと切り上げには勾配が流れず, 掛けた値にだけ流れる
    ("a * floor(3 * a)", "a", lambda a: a * lower(3 * a)),
    ("a * ceil(3 * a)", "a", lambda a: a * -lower(-3 * a)),
    ("cumsum(i)", "i", lambda i: torch.tensor([0, 2, 3, 4])),
    ("cumsum(y, dim=0)", "y", lambda y: torch.stack([y[0], y[0] + y[1]])),
    ("cumsum(a, dim=0)", "a",
     lambda a: torch.ones(4, 4, dtype=torch.double).tril() @ a),
    ("cumprod(a)", "a", products), ("cumprod(za)", "za", products),
    ("cumprod(a, dim=0)", "a", lambda a: products(a.T).T),
    # 途中に 0 があっても, 0 の所の勾配が残る
    ("cumprod(a - stop(a[1]), dim=0)", "a",
     lambda a: products((a - a[1].detach()).T).T),
    ("2 ** where(i > 0, i, -1)", "i",
     lambda i: torch.tensor([0.5, 4.0, 2.0, 2.0])),
    ("where(i > 0, i, 4) ** -1", "i",
     lambda i: torch.tensor([0.25, 0.5, 1.0, 1.0])),
    ("i ** 2", "i", lambda i: i * i),
    ("inv(2 * int(eye(3)))", "", lambda: torch.eye(3) / 2),
    ("a[where(a[:, 0] > 0, 1, 0)]", "a",
     lambda a: a[(a[:, 0] > 0).long()]),
    # 確率
    ("log_softmax(a)", "a", lambda a: a - a.logsumexp(1, keepdim=True)),
    ("log_softmax(a, dim=0)", "a",
     lambda a: a - a.logsumexp(0, keepdim=True)),
    ("cdf(a)", "a", lambda a: torch.distributions.Normal(0, 1).cdf(a)),
    ("logp(L, y)", "L y", picked_logp),
    ("logp(a, i % 3)", "a i",
     lambda a, i: a.log_softmax(1)[torch.arange(4), i % 3]),
    ("kl(L, K, keep)", "L K", masked_kl),
    ("kl(L, K, y >= 0)", "L K", masked_kl),
    ("kl(L, K)", "L K", lambda first, second: torch.nn.KLDivLoss(
        reduction="batchmean", log_target=True
    )(second.reshape(10, 7).log_softmax(-1),
      first.reshape(10, 7).log_softmax(-1))),
    # 行列と空間
    ("cross(a, b)", "a b", lambda a, b: torch.stack([
        a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
        a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    ], 1)),
    ("cross(za, v)", "za v", lambda z, v: torch.linalg.cross(
        z, v.to(z.dtype).expand(4, 3)
    )),
    ("svd(a)[0]", "a", lambda a: torch.linalg.svd(a, False).U),
    ("svd(a)[1]", "a", torch.linalg.svdvals),
    ("svd(a)[2]", "a", lambda a: torch.linalg.svd(a, False).Vh.T),
    ("svd(za)[1]", "za", torch.linalg.svdvals),
    ("abs(svd(za)[0])", "za", lambda z: torch.linalg.svd(z, False).U.abs()),
    ("abs(svd(za)[2])", "za", lambda z: torch.linalg.svd(z, False).Vh.T.abs()),
    ("eigh(sym)[0]", "sym", torch.linalg.eigvalsh),
    ("eigh(sym)[1]", "sym", lambda s: torch.linalg.eigh(s).eigenvectors),
    ("eigh(her)[0]", "her", torch.linalg.eigvalsh),
    ("abs(eigh(her)[1])", "her",
     lambda h: torch.linalg.eigh(h).eigenvectors.abs()),
    ("solve(m, transpose(a))", "m a", lambda m, a: m.inverse() @ a.T),
    # 件ごとの点の集まり. a は点の数が w の件の数と同じ 4 でも, 1 つの集まり
    ("dist(w)", "w", lambda w: torch.stack([
        (one[0] - one[1]).norm().reshape(1) for one in w
    ])),
    ("dist(w, a)", "w a", lambda w, a: torch.stack([
        torch.cdist(one, a) for one in w
    ])),
    ("dist(a, w)", "w a", lambda w, a: torch.stack([
        torch.cdist(a, one) for one in w
    ])),
    ("chamfer(w, a)", "w a", both_ways), ("chamfer(a, w)", "w a", both_ways),
    ("chamfer(w, w[:, :1] ** 2)", "w",
     lambda w: both_ways(w, w[:, :1] ** 2)),
    ("chamfer(zw, a)", "zw a", lambda z, a: both_ways(
        torch.view_as_real(z).flatten(2),
        torch.view_as_real(a + 0j).flatten(1)
    )),
    ("chamfer(stack(w, 2 * w), w)", "w", lambda w: (
        both_ways(w, w) + both_ways(2 * w, w)
    ) / 2),
    ("solve(m, v)", "m v", lambda m, v: m.inverse() @ v),
    ("transpose(solve(m, transpose(a)))", "m a",
     lambda m, a: torch.stack([m.inverse() @ row for row in a])),
    ("solve(zm, v)", "zm v",
     lambda m, v: m.inverse() @ v.to(torch.cdouble)),
    ("solve(W[:, 0], a)", "W a",
     lambda w, a: (w[:, 0].inverse() @ a[:, :, None])[:, :, 0]),
    ("solve(W[:, 0], sym)", "W sym", lambda w, s: w[:, 0].inverse() @ s),
    ("lstsq(a, b[:, 0])", "a b",
     lambda a, b: (a.T @ a).inverse() @ a.T @ b[:, 0]),
    ("lstsq(a, b, 0.5)", "a b", lambda a, b: (
        a.T @ a + 0.5 * torch.eye(3)
    ).inverse() @ a.T @ b),
    ("lstsq(a, b, exp(v))", "a b v", lambda a, b, v: (
        a.T @ a + v.exp().diag()
    ).inverse() @ a.T @ b),
    ("lstsq(za, zb, one ** 2)", "za zb one", lambda a, b, one: (
        a.mH @ a + one ** 2 * torch.eye(3)
    ).inverse() @ a.mH @ b),
    ("lstsq(q, w[0], 0.1)", "q w", lambda q, w: torch.stack([
        (x.T @ x + 0.1 * torch.eye(20)).inverse() @ x.T @ w[0] for x in q
    ])),
    ("lstsq(a, b, exp(stack(a[:, 0:1], b[:, 0:1])))", "a b", lambda a, b: (
        a.T @ a + torch.stack([a, b])[:, :, :1, None].exp() * torch.eye(3)
    ).inverse() @ a.T @ b),
    ("expm(m)", "m", torch.linalg.matrix_exp),
    ("expm(1j * her)", "her", lambda h: torch.linalg.matrix_exp(1j * h)),
    ("einsum('ij,kj->ik', a, b)", "a b", lambda a, b: a @ b.T),
    ("einsum('ij, j -> i', za, v)", "za v",
     lambda z, v: z @ v.to(z.dtype)),
    ("einsum('bhwc,hw->bc', c, c[0, :, :, 0])", "c",
     lambda c: (c * c[0, :, :, 0][None, :, :, None]).sum((1, 2))),
    ("einsum('ii->', m)", "m", torch.trace),
    # 信号と画像
    ("conv(s, v)", "s v", lambda s, v: s.unfold(1, 3, 1) @ v),
    ("conv(s, v, stride=2, pad=1)", "s v", lambda s, v: torch.conv1d(
        s[:, None], v[None, None], stride=2, padding=1
    )[:, 0]),
    ("conv(zs, zv)", "zs zv", lambda s, v: s.unfold(1, 3, 1) @ v),
    ("conv(g, m, pad=1)", "g m", lambda g, m: torch.conv2d(
        g[:, None], m[None, None], padding=1
    )[:, 0]),
    ("conv(zg, m)", "zg m", lambda g, m: (
        g.unfold(1, 3, 1).unfold(2, 3, 1) * m
    ).sum((-1, -2))),
    ("conv(c, m)", "c m", lambda c, m: (
        c.unfold(2, 3, 1).unfold(3, 3, 1) * m
    ).sum((-1, -2))),
    ("conv(q, w)", "q w", torch.conv1d),
    ("conv(zq, w)", "zq w",
     lambda q, w: torch.conv1d(q, w.to(q.dtype))),
    ("conv(q, zw, stride=3)", "q zw", lambda q, w: torch.einsum(
        "nclk,ock->nol", q.unfold(2, 3, 3).to(w.dtype), w
    )),
    ("conv(Q, W, stride=2, pad=1)", "Q W",
     lambda q, w: torch.conv2d(q, w, stride=2, padding=1)),
    # 軸が 4 つ以上の値に掛ける 3 つの軸の重みは, 立体のフィルタになる
    ("conv(c, w)", "c w", lambda c, w: (
        c.unfold(1, 4, 1).unfold(2, 2, 1).unfold(3, 3, 1) * w
    ).sum((-1, -2, -3))),
    ("conv([c, 2 * c], w, stride=2, pad=1)", "c w", lambda c, w: torch.stack([
        k * torch.conv3d(c[:, None], w[None, None], stride=2, padding=1)[:, 0]
        for k in (1, 2)
    ])),
    ("conv(stack(L), w[:2, :, :])", "L w", lambda x, w: (
        x.unfold(0, 2, 1).unfold(1, 2, 1).unfold(2, 3, 1) * w[:2]
    ).sum((-1, -2, -3))[None]),
    ("conv(reshape(q, 3, 2, 2, 4, 5), reshape(W, 4, 2, 1, 3, 3), pad=1)",
     "q W", lambda q, w: torch.conv3d(
         q.reshape(3, 2, 2, 4, 5), w.reshape(4, 2, 1, 3, 3), padding=1
     )),
    ("conv(reshape(zq, 3, 2, 2, 4, 5), reshape(W, 4, 2, 1, 3, 3))", "zq W",
     lambda q, w: torch.einsum(
         "ncdhwkl,ockl->nodhw",
         q.reshape(3, 2, 2, 4, 5).unfold(3, 3, 1).unfold(4, 3, 1),
         w.to(q.dtype)
     )),
    ("stft(s, 8, 4)", "s", spectrum),
    ("stft(s[0], 8, 4)", "s", lambda s: spectrum(s)[0]),
    ("stft(zs, 8, 4)", "zs", lambda s: spectrum(s, False)),
    # 長さ 32 は 4 で割り切れる. 30 は割り切れないので, 長さか元の波を書く
    ("istft(stft(s, 8, 4), 8, 4)", "s", torch.clone),
    ("istft(stft(s[0], 8, 2), 8, 2)", "s", lambda s: s[0].clone()),
    ("istft(stft(s[:, :30], 8, 4), 8, 4, 30)", "s",
     lambda s: s[:, :30].clone()),
    ("istft(stft(s[:, :30], 9, 3), 9, 3, s[:, :30])", "s",
     lambda s: s[:, :30].clone()),
    ("istft(stft(zs, 8, 4), 8, 4)", "zs", torch.clone),
    ("istft(zg, 14, 5)", "zg", partial(waves, size=14, step=5)),
    ("istft(zg, 8, 3)", "zg", partial(waves, size=8, step=3)),
    ("between(a, 4)", "a", partial(divided, count=4)),
    ("between(za, 3)", "za", partial(divided, count=3)),
    ("between(v, 5)", "v", partial(divided, count=5)),
    ("between(c[:, 0], 2)", "c", lambda c: divided(c[:, 0], 2)),
    ("between(a, 1)", "a", torch.clone),
    # 1 つの数の広がりは, 最後の 2 つの軸 (軸が 1 つなら, その軸) に掛かる. 求め
    # る 1 個の値の形 (1,) も, 1 つの数と同じ
    ("blur(g, 1.5)", "g", lambda g: belled(g, 1.5, 1.5)),
    ("blur(g, 1 + one ^ 2)", "g one",
     lambda g, one: belled(g, 1 + one ** 2, 1 + one ** 2)),
    ("blur(v, 0.7)", "v", lambda v: belled(v, 0.7)),
    ("blur(c, [1, 0.5, 2 + one ^ 2])", "c one",
     lambda c, one: belled(c, 1, 0.5, 2 + one ** 2)),
    ("blur(g, 1 + v[:1] ^ 2)", "g v",
     lambda g, v: belled(g, 1 + v[0] ** 2, 1 + v[0] ** 2)),
    ("blur(s, 3, dim=1)", "s", lambda s: belled(s, 3)),
    ("blur(c, 1 + one ^ 2, dim=-3)", "c one", lambda c, one: belled(
        c.movedim(1, -1), 1 + one ** 2
    ).movedim(-1, 1)),
    ("blur(zg, 1.5)", "zg", lambda g: belled(g, 1.5, 1.5)),
    # 0 以下の広がりの軸は, 元のまま
    ("blur(g, 0)", "g", torch.clone), ("blur(zg, -3)", "zg", torch.clone),
    ("blur(g, [2, 0])", "g", lambda g: belled(g.mT, 2).mT),
    ("resample(s, p1)", "s p1", grid_sample),
    ("resample(g, p2)", "g p2", grid_sample),
    ("resample(g[0], p2)", "g p2",
     lambda g, p: grid_sample(g[:1].expand(2, 8, 9), p)),
    ("resample(c, p3)", "c p3", grid_sample),
    ("resample(g, reshape(p2[0], 1, 7, 2))", "g p2",
     lambda g, p: grid_sample(g, p[:1].expand(2, 7, 2))),
    ("resample(zg, p2)", "zg p2", lambda g, p: torch.complex(
        grid_sample(g.real, p), grid_sample(g.imag, p)
    )),
    # カメラと光線 (c は縦 5, 横 6 の 2 枚の写真)
    ("rays(c, pose, lens)[0]", "pose",
     lambda pose: pose[:, None, :, 3].expand(2, 30, 3)),
    ("rays(c, pose, lens)[1]", "pose lens", pixel_ways),
    ("rays(c, pose, lens)[2]", "c", lambda c: c.flatten(2).mT),
    ("rays(c, pose, lens, stack(0, 7, 29))[1]", "pose lens",
     lambda pose, lens: pixel_ways(pose, lens)[:, [0, 7, 29]]),
    ("rays(c, pose, lens, stack(0, 7, 29))[2]", "c",
     lambda c: c.flatten(2).mT[:, [0, 7, 29]]),
    ("rays(c, pose, lens, reshape(i, 2, 2))[2]", "c", lambda c: torch.stack(
        [c[0].flatten(1).mT[[0, 2]], c[1].flatten(1).mT[[1, 1]]]
    )),
    ("rays(c[0], pose[0], lens[0])[1]", "pose lens",
     lambda pose, lens: pixel_ways(pose, lens)[0]),
    ("rays(zeros(3, 5, 6), pose, lens)[1]", "pose lens", pixel_ways),
]

# 形が違うか使えない書き方と, エラーの文に入る言葉
MISTAKES = [
    ("reshape(a, 5, 2)", "4 × 3、数は 12"), ("reshape(a, 5, -1)", "12 に"),
    ("reshape(a, -1, -1)", "1 か所だけ"), ("reshape(a, 0.5)", "正の整数"),
    ("reshape(a, i)", "正の整数"), ("cat(a, v)", "軸の数をそろえて"),
    ("cat(1, 2)", r"\[a, b\] と書きます"), ("cat(a, m, dim=1)", "4 × 3、3 × 3"),
    ("cat(a, b, dim=2)", "dim= に書いた番号の軸"),
    ("stack(a, m)", "4 × 3、3 × 3"), ("[v, 0]", "3、1 つの数"),
    ("zeros(0)", "正の整数"),
    ("ones(2, 0)", "ones の大きさには、正の整数"),
    ("zeros(2, 1.5)", "正の整数"), ("arange(-3)", "正の整数"),
    ("linspace(0, 1, 0)", "正の整数"), ("linspace(v, 1, 5)", "1 つずつ"),
    ("zeros(100000, 100000)", "10,000,000,000 個"),
    ("arange(1e9)", "1,000,000,000 個"), ("linspace(0, 1, 1e9)", "多すぎ"),
    ("one_hot(i, 1e9)", "多すぎ"), ("conv(a, m, pad=100000)", "多すぎ"),
    ("einsum('abc,def,ghi,jkl,mno->abcdefghijklmno', L, L, L, L, L)",
     "多すぎ"),
    ("put(a, 4, 0)", "0 から 3 まで"), ("put(a, i, 0)", "1 つの整数"),
    ("put(a, 0.5, 0)", "整数ではありません"), ("put(a, 0, i)", "4.*3"),
    ("put(2, 0, 1)", "軸のある値"), ("int(za)", "複素数"),
    ("int(a / 0)", "無限大か NaN"), ("int(1e200 * 1e200)", "無限大か NaN"),
    ("a[a[:, 0]]", r"int\( \)"), ("one_hot(a, 3)", r"int\( \)"),
    ("one_hot(i, 2)", r"0 から 1 の範囲.*1 個で、始めは 2.*位置 \[1\] \("),
    ("sum_at(a, -i, 3)", r"0 から 2 の範囲.*3 個で、始めは -2.*\[1\] \("),
    ("max_at(L, y % 7, 6)", r"始めは 6、番号の並びの位置 \[1, 3\] "),
    ("min_at(a, i, stack(1, 2))", r"3 つ目に書いた並びの長さ \(2\) です"),
    ("sum_at(v, i, 3)", "値の形 .3. が、番号の形 .4. .*並べてください。$"),
    ("sum_at(transpose(a), i, 3)", "3 × 4.*先頭の軸に、.*dim= で指定して"),
    ("sum_at(a, i, 3, dim=1)", "4 × 3.*1 番目 .0 から数える. の軸に"),
    ("sum_at(a, i, 3, dim=2)", "dim=2 の軸は.*形は 4 × 3.。"),
    ("sum_at(a, a[:, 0], 3)", "整数でない値か欠損"),
    ("sum_at(a, 2, 3)", "番号の並び"),
    ("sum_at(a, i, 1.5)", "3 つ目 .番号の数. には、正の整数か、長さを"),
    ("max_at(a, i, a[0, 0])", "正の整数か、長さを"),
    ("sum_at(a, i, 1e9)", "多すぎ"),
    ("min_at(za, i, 3)", "複素数の大小"),
    ("a[i + 3]", "番号 5、選ぶ並びの長さ 4.。番号は 0 から 3 まで"),
    ("a[4:][0]", "選ぶ並びの長さ 0.。選ぶ並びに値が 1 つもありません。"),
    ("argmax(L)", r"3 つあります.*最も大きい.*argmax\(logits, dim=-1\)。"),
    ("argmin(a)", r"4 × 3.*最も小さい.*argmin\(x, dim=-1\)。"),
    ("mean(argmax(L) == y)", "dim で書いて"),
    ("argmax(za)", "複素数の大小"), ("argsort(za)", "複素数の大小"),
    ("pick(za)", "複素数の大小"), ("pick(one)", "最後の軸"),
    ("pick(a / 0)", "NaN か無限大"), ("logp(L, i)", "2 × 5"),
    ("logp(L, y + 101)", "0 から 6 の範囲"), ("kl(L, K, i)", "4.*2 × 5"),
    ("cross(i, i)", "3 つの成分"), ("cross(a, m)", "形が合いません"),
    ("svd(v)", "形が合いません"), ("svd(a) + 1", "番号で 1 つを選んで"),
    ("sum(eigh(sym))", "番号で 1 つを選んで"),
    ("sum(svd(reshape(one, 1, 1)))", "番号で 1 つを選んで"), ("eigh(m)", "対称な行列"),
    ("eigh(a)", "形が合いません"), ("eigh(0 / (0 * sym))", "分解できない"),
    ("expm(a)", "形が合いません"), ("einsum('ij,jk->ik', a, b)", "3 と 4"),
    ("einsum('i->i', a)", "軸が 1 つ"), ("einsum('ij->', 2)", "1 つの数"),
    ("conv(a, 2)", "軸のある値"), ("conv(v, m)", "3、w の形は 3 × 3"),
    ("conv(q, Q)", "合いません"), ("conv(a, s[0])", "置ける場所"),
    ("stft(s, 80, 4)", "長すぎ"), ("stft(s, 8, 0)", "正の整数"),
    ("istft(s, 8, 4)", r"位相.*polar\(強さ, 位相\) を渡します"),
    ("istft(zs, 8, 4)", "3 × 32.*周波数、時刻の順.*周波数の数を 5 に"),
    ("istft(zv, 4, 2)", "周波数、時刻の順"),
    ("istft(zg, 14, 8)", "ずらす数 8 は、区間の長さ 14 の半分以下"),
    ("istft(zg, 14, 0)", "正の整数"),
    ("istft(zg, 14, 5, 45)", "長さ 45. が長すぎ.*44 までです"),
    ("istft(zg, 14, 5, 0.5)", "4 つ目 .波形の長さ. には、正の整数か"),
    ("istft(zg[:, :, :1], 14, 5)", "時刻が 1 つだけ"),
    ("between(a[:1], 4)", "2 行以上.*1 × 3"), ("between(2, 4)", "2 行以上"),
    ("between(a, 0)", "正の整数"), ("between(a, 2.5)", "正の整数"),
    ("between(a, a)", "正の整数"),
    ("blur(2, 4)", "軸のある値"), ("blur(g, za)", "広がり.*複素数"),
    ("blur(g, a)", "x の形は 2 × 8 × 9、広がりの形は 4 × 3"),
    ("blur(v, [1, 1])", r"1 つの軸だけなら blur\(x, 5, dim=1\)"),
    ("blur(c, [1, 1, 1, 1])", r"最後の 3 つの軸なら blur\(x, \[2, 2, 2\]\)"),
    ("blur(c, [1, 2], dim=1)", "広がりの形は 2"),
    ("blur(c, 1, dim=4)", "dim= に書いた番号の軸"),
    ("blur(zeros(2, 4097), 1)", "4,096 個まで.*2 × 4097"),
    ("resample(g, p1)", "2 × 8 × 9.*3 × 7 × 1"),
    ("resample(g, p2[0])", "2 × 8 × 9.*7 × 2"),
    ("resample(g, 1)", "軸のある値"), ("resample(g, zg)", "合いません|複素数"),
    ("eigh(stack(1000000 * sym, m))", "対称な行列"),
    ("logp(L, y + 0.5)", "logp の番号に、整数でない値"),
    ("logp(L, 0 / (0 * y))", "logp の番号に、整数でない値か欠損"),
    ("ce(a, i / 2)", "ce の番号に、整数でない値"),
    ("ce(a, za)", "ce の番号に、整数でない値"),
    ("roll(a, 1.5)", "1 つの整数"), ("roll(a, i)", "1 つの整数"),
    ("conv(v, m)", "縦 × 横 なら最後の 2 つの軸"),
    # 軸が 3 つの値に掛ける 3 つの軸の重みは, チャンネルを混ぜる重みとみなす
    ("conv(L, w)", r"2 × 5 × 7、w の形は 4 × 2 × 3.*立体 1 つなら、stack\(x\)"),
    ("conv(Q, reshape(W, 4, 2, 1, 3, 3))", "奥行き × 縦 × 横 なら最後の 3 つ"),
    ("conv(c, reshape(q, 4, 3, 20))", "置ける場所"),
    ("chamfer(v, a)", "chamfer には.*件 × 点の数 × 次元 の形にします"),
    ("chamfer(w, stack(a, b))", "件の数がそろいません .4 × 2 × 3 と 2 × 4 × 3"),
    ("dist(stack(a, b), w)", "dist に渡した.*件の数がそろいません"),
    ("chamfer(w, f)", "座標の数がそろいません .3 と 2"),
    ("solve(a, b)", r"行と列の数が同じ表.*lstsq\(A, b\)"),
    ("solve(m, a)", r"行の数をそろえてください .3 行と 4 行.*行ごとに解くとき"
                    r"は、transpose\(solve\(A, transpose\(b\)\)\)"),
    ("lstsq(transpose(a), b)", r"transpose\(lstsq\(X, transpose\(y\)\)\)"),
    ("solve(m, one)", "3 行と 1 行.。$"), ("lstsq(v, v)", "列が係数の表"),
    ("lstsq(a, v)", "4 行と 3 行"), ("lstsq(a, b, -1)", "0 以上の数"),
    ("lstsq(a, b, stack(1, 2))", r"\(3 個\)"),
    ("lstsq(a, b, za)", "0 以上の数"),
    ("solve(a @ transpose(a), b)", r"条件数は [0-9]e\+.*0.01 \* eye\(4\)"),
    ("solve(zeros(3, 3), v)", "条件数は無限大"),
    ("lstsq(transpose(a), v)", r"1 つに決まりません.*lstsq\(X, y, 0.01\)"),
    ("max(a, b, dim=1, keepdim=True)", "dim と keepdim を書けません"),
    ("mean(a, dim=2, keepdim=True)", "dim= に書いた番号の軸"),
    ("uniform(a)", r"uniform_noise\(x\)"), ("normal(a)", r"、noise\(x\)"),
    ("rays(m, pose, lens)", r"zeros\(3, 縦, 横\)"),
    ("rays(c, lens, pose)", "2 つ目.*camera_pose.*2 × 3 × 4 の形"),
    ("rays(c, pose, pose)", "3 つ目.*camera_intrinsics.*2 × 4 の形"),
    ("rays(c, pose, lens, 8)", r"randint\(30, 64\) と書きます"),
    ("rays(c, pose, lens, stack(0, 30))", "画素は 30 個"),
    ("rays(c, pose, lens, y)", "画素は 30 個"),
    ("rays(c, pose, lens, zeros(3, 4))", "画像ごとに並べた形"),
    ("rays(c, pose, lens, v)", "整数"),
]

# 1,000 個を超える値を作る式と, 超えない式 (作る値の数え方のテストに使う)
SIZES = [
    ("between", "between(zeros(3, 2), {})", 250, 249),
    ("conv", "conv(zeros(1, 1, 3), zeros({}, 1, 1), pad=12)", 40, 30),
    ("conv", "conv(zeros(1, 1, 3, 1), zeros({}, 1, 1, 1), pad=3)", 20, 15),
    ("conv", "conv(zeros(1, {}, 1, 1), ones(1, 1, 1), pad=4)", 5, 4),
    ("istft", "istft(complex(ones(5, {0}), ones(5, {0})), 8, 4)", 126, 125),
    ("dist", "dist(zeros({}, 1))", 46, 45),
    ("dist", "dist(zeros({}, 1), zeros(20, 1))", 51, 50),
    ("chamfer", "chamfer(zeros({}, 1), zeros(20, 1))", 51, 50),
    # 件の数 (9) は, 作る値の数に数えない
    ("dist", "dist(zeros(9, {}, 1), zeros(20, 1))", 51, 50),
    ("chamfer", "chamfer(zeros(9, {}, 1), zeros(9, 20, 1))", 51, 50),
    ("nce", "nce(zeros({0}, 2), zeros({0}, 2))", 32, 31),
    ("einsum", "einsum('ab,cd,ac,bd->', zeros({0}, {0}), zeros({0}, {0}), "
               "zeros({0}, {0}), zeros({0}, {0}))", 6, 5),
]


@pytest.mark.parametrize(
    ("text", "names", "wanted"), CASES, ids=[case[0] for case in CASES]
)
def test_value_and_slope(text: str, names: str, wanted: Callable) -> None:
    """
    関数の値, 種類, 勾配が, PyTorch で直接計算したものと同じことを確かめる
    関数

    Parameters
    ----------
    text: str
        式
    names: str
        式が使う値の名前
    wanted: Callable
        同じ値を PyTorch で直接計算する関数

    Returns
    ----------
    None
    """
    found, slopes = [], []
    for compute_value in (
        lambda values: value_at(text, values),
        lambda values: wanted(*(values[name] for name in names.split()))
    ):
        values = samples()
        value = compute_value(values)
        found.append(value.detach())
        leaves = [values[name] for name in names.split()
                  if values[name].requires_grad]
        if value.requires_grad:
            # 要素ごとに違う重みを掛け, 場所の取り違えも見つける
            weight = torch.linspace(1, 2, value.numel(), dtype=torch.double)
            total = (value.reshape(-1) * weight).sum()
            total = total.real + 2 * total.imag if value.is_complex() else (
                total
            )
            slopes.append(torch.autograd.grad(total, leaves))

    assert found[0].dtype == found[1].dtype
    assert found[0].shape == found[1].shape
    assert torch.allclose(*found, atol=1e-9)
    # 整数の値と, 数だけから作った値には勾配が無い
    whole = not (found[0].is_floating_point() or found[0].is_complex())
    assert len(slopes) == (0 if whole or not leaves else 2)
    for given, exact in zip(*slopes):
        assert torch.allclose(given, exact, atol=1e-8)
        assert exact.abs().sum() > 0


def test_near_points_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    一番近い点を何件ずつ探しても, 値と勾配が同じことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        1 回に表にする組の数を替える道具

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    clouds = {name: torch.randn(7, count, 3, generator=generator)
              for name, count in (("p", 5), ("q", 6))}
    found = []
    for pairs in (1, 60, 2 ** 24):
        monkeypatch.setattr(
            "ml_modelcontrol.formula.compute.NEAR_PAIRS", pairs
        )
        points = clouds["p"].clone().requires_grad_()
        value = value_at("chamfer(p, q)", {**clouds, "p": points})
        slope, = torch.autograd.grad(value, points)
        found.append((value.detach(), slope))
    for value, slope in found[1:]:
        assert torch.equal(value, found[0][0])
        assert torch.equal(slope, found[0][1])


@pytest.mark.parametrize("text", [
    *dict.fromkeys(case[0] for case in CASES), "a ** 2", "abs(a) ** b",
    "2 ** where(a > 0, 1, -1)", "max(a, dim=1)", "std(a)", "sort(a)",
    "fft(a)", "roll(a, 1)", "dist(a)", "chamfer(a, b)", "det(m)",
    "chamfer(w, a)",
    "logdet(m @ transpose(m))", "nce(a, b)", "ce(a, i % 3)",
    "ce(a, argmax(b, dim=1))", "one_hot(argmax(a, dim=1), 3)",
    "a[argmax(a, dim=1)]", "a * normal(4, 3)", "a * noise(a)",
    "a[randint(4, 2)]", "at(a, a=b)"
])
def test_groups_are_computed_together(text: str) -> None:
    """
    値の違う 3 組を torch.vmap でまとめて計算しても, 値と勾配が 1 組ずつの
    計算と同じことを確かめる関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    None
    """
    shared = {name: value for name, value in samples().items()
              if not value.requires_grad}
    moving = {
        name: torch.stack([value.detach() * rate for rate in (1, 0.8, 1.3)])
        for name, value in samples().items() if value.requires_grad
    }

    def total_of(values: dict) -> torch.Tensor:
        """
        式の値に, 要素ごとに違う重みを掛けて合計する関数

        Parameters
        ----------
        values: dict
            1 組分の値

        Returns
        ----------
        total: torch.Tensor
            合計
        """
        value = torch.as_tensor(value_at(text, {**shared, **values}))
        weight = torch.linspace(1, 2, value.numel(), dtype=torch.double)
        total = (value.reshape(-1) * weight).sum()
        total = total.real + 2 * total.imag if total.is_complex() else total

        return total

    results = []
    for together in (True, False):
        leaves = {name: value.clone().requires_grad_()
                  for name, value in moving.items()}
        totals = torch.vmap(total_of, randomness="same")(
            leaves
        ) if together else torch.stack([
            total_of({name: value[index] for name, value in leaves.items()})
            for index in range(3)
        ])
        slopes = torch.autograd.grad(
            totals.sum(), list(leaves.values()), allow_unused=True
        ) if totals.requires_grad else ()
        results.append([totals, *(
            torch.zeros_like(leaf) if slope is None else slope
            for leaf, slope in zip(leaves.values(), slopes)
        )])
    for one, other in zip(*results):
        assert torch.allclose(one, other, atol=1e-8)


def test_every_new_function_is_compared() -> None:
    """
    画面に出す表の, 形から信号までの全ての関数を, 上の一覧で比べていることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = [
        "reshape", "cat", "stack", "zeros", "ones", "arange", "linspace",
        "one_hot", "put", "int", "floor", "ceil", "argmin", "argmax",
        "argsort", "cumprod", "log_softmax", "logp", "cdf", "cross", "svd",
        "eigh", "expm", "einsum", "conv", "stft", "istft", "resample", "kl",
        "sum_at", "min_at", "max_at", "solve", "lstsq", "between", "rays",
        "blur"
    ]
    compared = " ".join(case[0] for case in CASES)
    for name in names:
        assert name in FUNCTIONS and f"{name}(" in compared, name


@pytest.mark.parametrize(("text", "part"), MISTAKES)
def test_mistakes_are_told(text: str, part: str) -> None:
    """
    引数の間違いを, 直す所の分かる文で断ることを確かめる関数

    Parameters
    ----------
    text: str
        間違えた式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part) as error:
        value_at(text, samples())
    assert str(error.value).endswith("。")
    assert "エラーの文" not in str(error.value)


@pytest.mark.parametrize(("name", "text", "over", "within"), SIZES)
def test_made_values_are_counted(
    name: str, text: str, over: int, within: int,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    渡した値より大きい値を作る関数が, 作る数を上限と比べることを確かめる関数

    Parameters
    ----------
    name: str
        関数の名前
    text: str
        大きさを入れる式
    over: int
        上限を超える大きさ
    within: int
        上限までに収まる大きさ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくするのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_modelcontrol.formula.compute.MAX_SIZE", 1000)
    with pytest.raises(FormulaError, match=f"^{name} で作る値が多すぎます"):
        value_at(text.format(over), samples())
    assert value_at(text.format(within), samples()) is not None


@pytest.mark.parametrize(("text", "shapes", "wanted"), [
    ("cat(a, b, dim=1)", [(16, 64, 256, 256)] * 2, (16, 128, 256, 256)),
    ("stack(a, b)", [(16, 64, 256, 256)] * 2, (2, 16, 64, 256, 256)),
    ("conv(a, b, pad=1)", [(32, 3, 256, 256), (64, 3, 3, 3)],
     (32, 64, 256, 256)),
    ("conv(a, b, pad=1)", [(32, 64, 256, 256), (3, 3)], (32, 64, 256, 256)),
    ("conv(a, b, pad=1)", [(16, 2, 64, 64, 64), (16, 2, 3, 3, 3)],
     (16, 16, 64, 64, 64)),
    ("resample(a, b)", [(32, 64, 128, 128), (32, 1, 256, 256, 2)],
     (32, 64, 256, 256)),
    ("blur(a, b)", [(32, 64, 256, 256), ()], (32, 64, 256, 256)),
    ("stft(a, 1024, 256)", [(256, 160000)], (256, 513, 626)),
    ("istft(stft(a, 1024, 256), 1024, 256)", [(256, 160000)], (256, 160000)),
    ("einsum('bhid,bhjd->bhij', a, b)", [(32, 8, 1024, 64)] * 2,
     (32, 8, 1024, 1024))
])
def test_usual_sizes_of_layers_are_allowed(
    text: str, shapes: list, wanted: tuple
) -> None:
    """
    画像の層でよく使う大きさを, 件数が多いだけで断らないことを確かめる関数

    Parameters
    ----------
    text: str
        式
    shapes: list
        渡す値の形
    wanted: tuple
        計算した値の形

    Returns
    ----------
    None
    """
    values = {name: torch.empty(shape, device="meta")
              for name, shape in zip("ab", shapes)}
    assert value_at(text, values).shape == wanted


def test_whole_labels_of_data_are_accepted() -> None:
    """
    小数の型で届いた整数の番号を, 整数の番号と同じに扱うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = samples()
    for text in ("logp(L, {})", "ce(L, {})"):
        found = value_at(text.format("1.0 * y"), values)
        assert torch.equal(found, value_at(text.format("y"), values))
    assert torch.equal(value_at("roll(a, 4 / 2)", values),
                       value_at("roll(a, 2)", values))


@pytest.mark.parametrize(("text", "part"), [
    ("einsum(a, b)", "'ij,jk->ik' のように"), ("einsum('ij', a)", "のように"),
    ("einsum('ij->i', a, b)", "渡した値は 2 つ"),
    ("einsum('ij->k', a)", "左にある軸"), ("einsum('ij->ii', a)", "1 回ずつ"),
    ("einsum('ij->i', 'a')", "使えません"), ("sum('ij->i')", "使えません"),
    ("conv(a, m, stride=0)", "1 以上の整数"), ("conv(a, m, pad=-1)", "0 以上"),
    ("conv(a, m, pad=0.5)", "0 以上の整数"), ("cat(a, b, dim=i)", "整数を"),
    ("pick(a, 3)", "1 つにして"), ("reshape(a)", "2 つ以上"),
    ("sum(a, keepdim=1)", "True か False"), ("sum(True)", "使えません"),
    ("sum(a, keepdim=true)", "True か False"), ("sum(a, dim=True)", "整数を"),
    ("softmax(a, keepdim=True)", "keepdim= は書けません"),
    ("at(a, keepdim=True)", "「True」の書き方は使えません"),
    ("mean(a, axis=1)", "使えるもの: dim、keepdim"),
])
def test_mistakes_are_told_before_computing(text: str, part: str) -> None:
    """
    書き方の間違いを, 値を渡す前に断ることを確かめる関数

    Parameters
    ----------
    text: str
        間違えた式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part):
        parse_formula(text)


def test_pick_follows_chances() -> None:
    """
    pick が確率のとおりに番号を引き, 桁の大きい logits と選べない番号も扱い,
    勾配を流さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    chance = torch.tensor([0.1, 0.0, 0.6, 0.3])
    logits = chance.log().expand(3, 20000, 4) + 5000
    found = value_at("pick(x)", {"x": logits.clone().requires_grad_()})
    assert found.shape == (3, 20000)
    assert found.dtype == torch.long and not found.requires_grad
    share = found.flatten().bincount(minlength=4) / found.numel()
    assert torch.allclose(share, chance, atol=0.01) and share[1] == 0

    # 引く番号は種だけで決まり, 種を続けて使うと変わる
    scope = Scope({"x": logits}, generator=torch.Generator().manual_seed(0))
    tree = parse_formula("pick(x)")
    assert torch.equal(compute(tree, scope), found)
    assert not torch.equal(compute(tree, scope), found)


def test_masked_rows_get_no_slope() -> None:
    """
    数えない位置の logits へは勾配が流れず, 数える位置が 1 つも無ければ 0 に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in ("sum(logp(L, y))", "kl(K, L, y >= 0)"):
        values = samples()
        value_at(text, values).backward()
        used = values["L"].grad.abs().sum(-1) > 0
        assert torch.equal(used, LABELS >= 0), text
    values = samples()
    for text in ("logp(L, 0 * y - 100)", "kl(L, K, 0 * y)"):
        assert not value_at(text, values).any(), text

    # 数えない位置の値が無限大でも, 結果は有限
    wild = torch.where(LABELS[..., None] < 0, torch.inf, 1.0) * torch.ones(7)
    for text in ("sum(logp(w, y))", "kl(w, w, y >= 0)"):
        value = value_at(text, {"w": wild, "y": LABELS})
        assert value.isfinite(), text


def test_cross_entropy_without_counted_rows_is_zero() -> None:
    """
    数える位置が 1 つも無い ce は, 値も勾配も 0 になることを確かめる関数

    1 つでもあれば, 値と勾配は PyTorch の CrossEntropyLoss と 1 ビットも違わない.
    形の合わない番号は, 数える位置が無くても断る

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in ("ce(L, 0 * y - 100)", "ce(L, reshape(0 * y - 100, 2, 5, 1))"):
        values = samples()
        value = value_at(text, values)
        value.backward()
        assert torch.equal(value.detach(), torch.zeros_like(value)), text
        assert torch.equal(values["L"].grad, torch.zeros_like(values["L"]))
    wild = torch.full((2, 5, 7), -torch.inf)
    assert float(value_at("ce(w, y)", {"w": wild, "y": 0 * LABELS - 100})) == 0
    with pytest.raises(FormulaError):
        value_at("ce(L, 0 * y[:, 1:] - 100)", samples())

    # 数える位置が 1 つだけの番号から, 全てにある番号まで
    order = torch.randperm(LABELS.numel(), generator=torch.manual_seed(0))
    for count in range(1, LABELS.numel() + 1):
        index = torch.full((LABELS.numel(),), -100)
        index[order[:count]] = order[:count] % 7
        values = {**samples(), "k": index.reshape(LABELS.shape)}
        value = value_at("ce(L, k)", values)
        value.backward()
        logits = values["L"].detach().clone().requires_grad_()
        wanted = nn.CrossEntropyLoss()(logits.reshape(-1, 7), index)
        wanted.backward()
        assert torch.equal(value, wanted), count
        assert torch.equal(values["L"].grad, logits.grad), count


def test_groups_are_counted_one_by_one() -> None:
    """
    torch.vmap で何組かを同時に計算しても, 数える位置の無い組だけが 0 になり, ほかの
    組の値が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    logits = torch.randn(4, 5, 7, generator=torch.manual_seed(0))
    index = torch.tensor([[1, 0, 6, 2, 2], [-100] * 5, [-100, 3, 4, -100, 5],
                          [-100, -100, -100, -100, 1]])
    each = torch.vmap(
        lambda one, kind: value_at("ce(L, k)", {"L": one, "k": kind})
    )(logits, index)
    wanted = torch.stack([
        nn.CrossEntropyLoss()(one, kind) if (kind >= 0).any()
        else torch.tensor(0.0) for one, kind in zip(logits, index)
    ])
    assert torch.allclose(each, wanted, rtol=1e-5, atol=1e-6)
    assert float(each[1]) == 0


class Difference(nn.Module):
    def forward(
        self, logits: torch.Tensor, index: torch.Tensor
    ) -> torch.Tensor:
        """
        番号と比べた cross entropy を, 式で計算する関数

        Parameters
        ----------
        logits: torch.Tensor
            点数
        index: torch.Tensor
            番号

        Returns
        ----------
        loss: torch.Tensor
            cross entropy
        """
        loss = value_at("ce(L, k)", {"L": logits, "k": index})

        return loss


@pytest.mark.parametrize("given", [LABELS, 0 * LABELS - 100],
                         ids=["混ざる", "全て数えない"])
def test_exported_cross_entropy_has_the_same_value(
    given: torch.Tensor
) -> None:
    """
    ce のある式を torch.export で書き出せて, 書き出すときに渡した番号によらず, 数え
    る位置のある番号と無い番号の両方で同じ値になることを確かめる関数

    Parameters
    ----------
    given: torch.Tensor
        書き出すときに渡す番号

    Returns
    ----------
    None
    """
    logits, model = samples()["L"], Difference()
    exported = torch.export.export(model, (logits, given)).module()
    for index in (LABELS, 0 * LABELS - 100):
        assert torch.equal(exported(logits, index), model(logits, index))
        assert exported(logits, index).isfinite()


def test_parts_restore_the_matrix() -> None:
    """
    svd と eigh の分けた値から, 式で元の行列に戻せることと, 戻した値の勾配を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name, split, restore in (
        ("a", "svd(a)", "(p[0] * p[1]) @ transpose(p[2])"),
        ("za", "svd(za)", "(p[0] * p[1]) @ transpose(conj(p[2]))"),
        ("sym", "eigh(sym)", "(p[1] * p[0]) @ transpose(p[1])"),
        ("her", "eigh(her)", "(p[1] * p[0]) @ transpose(conj(p[1]))")
    ):
        values = samples()
        parts = value_at(split, values)
        found = value_at(restore, {"p": parts})
        assert torch.allclose(found, values[name]), name
        # 元の値に戻るので, 勾配は行列そのものの勾配と同じ
        slope, = torch.autograd.grad((found.abs() ** 2).sum(), values[name])
        assert torch.allclose(slope, 2 * values[name]), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blur_fades_to_the_same_values(dtype: torch.dtype) -> None:
    """
    広がりを 0 まで小さくすると, 値が跳ばずに元の値と完全に同じになり, 勾配が NaN
    にならないことを確かめる関数

    Parameters
    ----------
    dtype: torch.dtype
        値の種類

    Returns
    ----------
    None
    """
    picture = torch.rand(3, 9, 8, dtype=dtype,
                         generator=torch.Generator().manual_seed(0))
    for width in (0.05, 0.0251, 0.025, 0.01, 1e-30, 0, -4):
        values = {"x": picture.clone(), "s": torch.tensor(width, dtype=dtype)}
        for value in values.values():
            value.requires_grad_()
        found = value_at("blur(x, s)", values)
        assert found.dtype == dtype and torch.equal(found, picture)
        slopes = torch.autograd.grad((found ** 2).sum(), list(values.values()))
        assert torch.equal(slopes[0], 2 * picture)
        assert slopes[1].abs() < 1e-30

    # 広がりを 0.002 ずつ変えたとき, 値もその分しか変わらない
    steps = torch.stack([
        value_at("blur(x, s)", {"x": picture, "s": width})
        for width in torch.linspace(0, 1, 501, dtype=dtype)
    ])
    assert steps.diff(dim=0).abs().max() < 0.01


def test_wide_blur_is_the_average() -> None:
    """
    絵よりずっと広い広がりでは全体の平均になり, 広がりが NaN なら, 0 とみなさずに
    NaN を出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    picture = torch.rand(3, 9, 8, generator=torch.Generator().manual_seed(0))
    whole = picture.mean((1, 2), keepdim=True).expand(3, 9, 8)
    for width in (1e6, float("inf")):
        found = value_at("blur(x, s)", {"x": picture,
                                        "s": torch.tensor(width)})
        assert torch.allclose(found, whole)
    found = value_at("blur(x, s)", {"x": picture,
                                    "s": torch.tensor(float("nan"))})
    assert found.isnan().all()


def test_resample_is_differentiable_twice() -> None:
    """
    取り出した値を場所で 2 回微分できることと, 番号のとおりの場所では元の値に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = samples()
    places = torch.tensor([[0, 0], [7, 8], [3, 5]])
    found = value_at("resample(g[0], p)", {**values, "p": places})
    assert torch.equal(found, values["g"][0][places[:, 0], places[:, 1]])

    # 場所の中に格子の値を混ぜると, 2 回目の微分が 0 でなくなる
    assert torch.autograd.gradgradcheck(
        lambda grid, spots: value_at(
            "resample(x, p)", {"x": grid, "p": spots}
        ) ** 2, (values["g"], values["p2"])
    )


@pytest.mark.parametrize("axes", [1, 2, 3])
def test_resample_takes_single_place(axes: int) -> None:
    """
    1 点だけを取り出した値と勾配が, 並べて取り出した中の 1 点と同じになること
    を確かめる関数

    Parameters
    ----------
    axes: int
        格子の軸の数

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    grid = torch.randn((4,) * axes, generator=generator, dtype=torch.float64)
    places = 3 * torch.rand(2, axes, generator=generator, dtype=torch.float64)
    slopes = []
    for text in ("resample(x, p[0])", "resample(x, p)[0]"):
        values = {"x": grid.clone().requires_grad_(),
                  "p": places.clone().requires_grad_()}
        found = value_at(text, values)
        assert found.shape == ()
        slopes.append([found, *torch.autograd.grad(found, values.values())])
    for single, listed in zip(*slopes):
        assert torch.allclose(single, listed)


@pytest.mark.parametrize("text, shapes", [
    ("resample(x, y)", [(4, 5), (4, 1)]),
    ("resample(x, y)", [(4, 5, 5), (4, 1, 2)]),
    ("conv(x, y[0])", [(4, 1), (4, 1)]),
    ("conv(x, y[:1])", [(4, 1, 6), (4, 1, 3)]),
    ("conv(x, y[:1])", [(4, 1, 1, 6), (4, 1, 1, 3)]),
    ("conv(x, y[:1])", [(4, 1, 1, 1, 6), (4, 1, 1, 1, 3)]),
    ("stft(x, 4, 4)", [(4, 4)]), ("fft2(x)", [(4, 1, 5)]),
    ("solve(x, y)", [(4, 1, 1), (4, 1)]),
    ("lstsq(x, y)", [(4, 5, 1), (4, 5)]),
    ("svd(x)[1]", [(4, 1, 3)]), ("eigh(x)[0]", [(4, 1, 1)]),
    ("einsum('bij,bj->bi', x, y)", [(4, 1, 3), (4, 3)])
])
def test_axis_of_length_one_is_kept(text: str, shapes: list) -> None:
    """
    1 件, 1 点, 1 チャンネルでも, まとめて計算した中の 1 件と同じ形と値になる
    ことを確かめる関数

    Parameters
    ----------
    text: str
        式
    shapes: list
        x と y の形 (先頭の軸が件数)

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    values = {
        name: torch.randn(shape, generator=generator, dtype=torch.float64)
        for name, shape in zip("xy", shapes)
    }
    whole = value_at(text, values)
    single = value_at(text, {name: value[:1]
                             for name, value in values.items()})
    assert single.shape == whole[:1].shape
    assert torch.allclose(single, whole[:1])


def test_rays_return_to_their_pixels() -> None:
    """
    カメラの向きの決まり (右が +X, 上が +Y, 見ている向きが -Z) と, 光線の上の点
    を写真に写し直すと元の画素の真ん中に戻ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 原点のカメラの, 左上の画素は左上の手前から奥へ, 右下はその反対
    flat = torch.eye(4, dtype=torch.double)[None, :3]
    lens = torch.tensor([[1.0, 1.0, 0.5, 0.5]], dtype=torch.double)
    values = {"image": torch.zeros(1, 3, 2, 2), "pose": flat, "lens": lens}
    ways = value_at("rays(image, pose, lens)[1]", values)
    assert ways[0].tolist() == [
        [-0.25, 0.25, -1], [0.25, 0.25, -1], [-0.25, -0.25, -1],
        [0.25, -0.25, -1]
    ]

    # 回して動かしたカメラの光線の上の, 深さの違う点を写し直す
    generator = torch.Generator().manual_seed(0)
    turn = torch.linalg.qr(torch.randn(3, 3, 3, generator=generator,
                                       dtype=torch.double))[0]
    move = torch.randn(3, 3, 1, generator=generator, dtype=torch.double)
    lens = 0.4 + torch.rand(3, 4, generator=generator, dtype=torch.double)
    starts, ways, _ = value_at("rays(image, pose, lens)", {
        "image": torch.zeros(3, 1, 4, 7), "lens": lens,
        "pose": torch.cat([turn, move], -1)
    })
    depth = 1 + torch.rand(3, 28, 1, generator=generator, dtype=torch.double)
    seen = (starts + depth * ways - move.mT) @ turn
    assert torch.allclose(-seen[..., 2:], depth)
    side = lens[:, :1] * seen[..., 0] / depth[..., 0] + lens[:, 2:3]
    down = lens[:, 3:] - lens[:, 1:2] * seen[..., 1] / depth[..., 0]
    spots = torch.arange(28)
    assert torch.allclose(7 * side, (spots % 7 + 0.5).double())
    assert torch.allclose(4 * down, (spots // 7 + 0.5).double())


def test_unknown_place_is_not_a_number() -> None:
    """
    NaN の場所の値は, 別の場所の値にせず NaN のままにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    places = torch.tensor([[1.0], [torch.nan]])
    found = value_at("resample(x, p)", {"x": torch.arange(4.0), "p": places})
    assert found[0] == 1 and found[1].isnan()


def test_made_values_follow_the_device() -> None:
    """
    数だけから作る値が, ほかの値と同じデバイスになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 計算をせずに形, 種類, デバイスだけを持つ meta を, GPU の代わりに使う
    values = {"a": torch.ones(3, 3, device="meta")}
    for text in ("zeros(3)", "ones(3)", "arange(3)", "linspace(0, 1, 3)",
                 "eye(3)", "stack(0, 1, 2)", "reshape(1, 1, 1)", "stack(a, a)",
                 "cat(a, a)", "conv(a, a)", "stft(a, 2, 1)", "svd(a)[1]"):
        assert value_at(text, values).device.type == "meta", text


@pytest.mark.parametrize("name", [
    "mean", "sum", "prod", "var", "std", "max", "min", "norm", "logsumexp",
    "count", "argmax", "argmin"
])
def test_kept_axis_is_same_as_reshape(name: str) -> None:
    """
    keepdim=True を付けた式が, まとめた軸を reshape で戻した式と同じ値と勾配に
    なることを確かめる関数

    Parameters
    ----------
    name: str
        軸をまとめる関数

    Returns
    ----------
    None
    """
    assert "keepdim" in FUNCTIONS[name]["options"]
    inside = "L > 0" if name == "count" else "L"
    for dim, shape in ((0, "1, 5, 7"), (1, "2, 1, 7"), (-1, "2, 5, 1"),
                       (-2, "2, 1, 7")):
        values = samples()
        kept = value_at(f"{name}({inside}, dim={dim}, keepdim=True)", values)
        bare = value_at(f"{name}({inside}, dim={dim}, keepdim=False)", values)
        wanted = value_at(f"reshape({name}({inside}, dim={dim}), {shape})",
                          values)
        assert torch.equal(kept, wanted) and kept.dtype == wanted.dtype
        assert bare.shape == (kept.shape[:dim] + kept.shape[dim:][1:])
        if kept.requires_grad:
            slopes = [torch.autograd.grad((value ** 2).sum(), values["L"])[0]
                      for value in (kept, wanted)]
            assert torch.equal(*slopes)

    # 軸を書かなければ全体をまとめ, 軸の数だけを保つ
    flat = "reshape(L, -1)" if name.startswith("arg") else "L"
    kept = value_at(f"{name}({flat.replace('L', inside)}, keepdim=True)",
                    samples())
    assert set(kept.shape) == {1}
    assert kept.ndim == (1 if name.startswith("arg") else 3)
    if name == "sum":
        assert value_at("sum(one, dim=0, keepdim=True)", samples()).ndim == 0


def test_rows_are_divided_by_their_length() -> None:
    """
    向きを長さ 1 にする式を, 普通の書き方のまま書けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = samples()
    found = value_at("a / norm(a, dim=1, keepdim=True)", values)
    assert torch.allclose(found.norm(dim=1), torch.ones(4).double())
    share = value_at("a^2 / sum(a^2, dim=-1, keepdim=True)", values)
    assert torch.allclose(share.sum(1), torch.ones(4).double())


def test_units_do_not_stop_equations() -> None:
    """
    単位の違う行や列があるだけの方程式は解き, 1 つに決まらない方程式だけを断る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {name: samples()[name].detach().float() for name in "amv"}
    values["low"] = torch.tensor([1e-6, 1, 1e4])
    for text in ("solve(low * m, v)", "solve(reshape(low, 3, 1) * m, v)",
                 "lstsq(low * a, a[:, 0])"):
        assert value_at(text, values).isfinite().all(), text
    for text in ("solve(reshape(low, 1, 3) * reshape(v, 3, 1), v)",
                 "lstsq(a[:, 0:1] * reshape(low, 1, 3), v[0] * a)"):
        with pytest.raises(FormulaError, match="条件数"):
            value_at(text, values)
    # 前の軸で並べた行列は, 1 つでも解けなければ断る
    with pytest.raises(FormulaError, match="条件数"):
        value_at("solve(stack(m, 0 * m), v)", values)
    # 欠損の値は, 行列の形のせいにしない
    assert value_at("solve(m / (0 * m), v)", values).isnan().all()


@pytest.mark.parametrize("kind", [torch.float64, torch.complex128])
@pytest.mark.parametrize("shape", [(1, 1), (40, 40), (5, 7, 7), (2, 3, 4, 4)])
def test_condition_numbers_follow_the_definition(
    shape: tuple[int, ...], kind: torch.dtype
) -> None:
    """
    条件数が, 列の大きさをそろえた A で, |A の逆行列| と |A| を掛けた表の, 一番
    大きい行の合計と同じになることを確かめる関数

    Parameters
    ----------
    shape: tuple[int, ...]
        行列の形 (前に軸があれば, 行列を並べたもの)
    kind: torch.dtype
        値の種類

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    units = torch.logspace(-3, 3, shape[-1], dtype=torch.float64)
    matrix = torch.randn(shape, dtype=kind, generator=generator) * units
    even = matrix / matrix.abs().amax(-2, keepdim=True)
    whole = even.inverse().abs() @ even.abs()
    found = condition_numbers(matrix)
    assert found.shape == shape[:-2]
    assert torch.allclose(found, whole.sum(-1).amax(-1), rtol=1e-12, atol=0)


def test_condition_numbers_of_broken_tables() -> None:
    """
    逆行列の無い行列の条件数は無限大に, 欠損のある行列では NaN になることを, 並
    べた行列ごとに確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    flat, lost = torch.diag(torch.tensor([1.0, 0.0])), torch.eye(2) * math.nan
    found = condition_numbers(torch.stack([torch.eye(2), flat, lost]).double())
    assert found[:2].tolist() == [1, math.inf] and found[2].isnan()


def test_only_the_rounding_of_tables_stops_equations() -> None:
    """
    解けるかを, 右の値の精度に依らず, 左の表の精度で決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 つの行が, 単精度の最後の 1 桁だけ違う表. どの環境でも同じ値になるよう
    # に, 丸めの誤差が出る計算をせずに作る
    table = torch.tensor([[1, 1], [1, 1 + torch.finfo(torch.float32).eps]])
    for kind in (torch.float32, torch.float64):
        with pytest.raises(FormulaError, match="条件数"):
            value_at("solve(K, y)", {"K": table, "y": torch.ones(2).to(kind)})

    # 式に書いた数は単精度だが, 倍精度の表なら条件数が大きくても正しく解ける
    stiff = torch.tensor([[1, 1], [1, 1 + 1e-9]], dtype=torch.float64)
    found = value_at("solve(K, 0.5 * eye(2))", {"K": stiff})
    assert torch.allclose(stiff @ found, 0.5 * torch.eye(2).double(),
                          atol=1e-6)


@pytest.mark.parametrize(("name", "left", "right"), [
    ("solve", "A", "b"), ("lstsq", "X", "y")
])
def test_lists_and_shared_tables_are_not_mixed_up(
    name: str, left: str, right: str
) -> None:
    """
    件数が行の数と同じときも, 件ごとの並びと共通の表を取り違えないことを確かめ
    る関数

    件数が違うときだけ正しい式を, 気付かずに使い続けないようにするため

    Parameters
    ----------
    name: str
        方程式を解く関数
    left: str
        エラーの文での表の名前
    right: str
        エラーの文での右の値の名前

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    plain, shared = f"{name}({left}, {right})", torch.eye(3).double()
    for count in (3, 2, 4):
        tables = 4 * shared + torch.randn(count, 3, 3, generator=generator,
                                          dtype=torch.double)
        rows = torch.randn(count, 3, generator=generator, dtype=torch.double)
        wanted = [(rows, (tables.inverse() @ rows[..., None])[..., 0]),
                  (shared, tables.inverse())]
        if count == 3:
            with pytest.raises(FormulaError, match="とも読めます") as caught:
                value_at(plain, {left: tables, right: shared})
            message = str(caught.value)
            texts = [message.split(part)[1].split(end)[0] for part, end in (
                ("並びなら ", "、どの"), ("使う表なら ", " と書いて")
            )]
        for text, (target, answer) in zip(texts, wanted):
            values = {left: tables, right: target}
            found = value_at(text, values)
            assert found.shape == answer.shape, text
            assert torch.allclose(found, answer), text
            if count != 3:
                assert torch.allclose(value_at(plain, values), answer)

    # 前の軸が 2 つあり, 件ごとの並びとしか読めない形
    groups = (4 * shared).expand(2, 3, 3, 3)
    found = value_at(plain, {left: groups, right: torch.ones(2, 3, 3)})
    assert torch.allclose(found, torch.full((2, 3, 3), 0.25).double())


@pytest.mark.parametrize(("text", "exact", "right"), [
    ("solve(A, y)", "solve(A, y)", True), ("inv(A) @ y", "solve(A, y)", False),
    ("lstsq(X, y, 0.000001)", "lstsq(X, y, 0.000001)", True),
    ("inv(transpose(X) @ X + 0.000001 * eye(12)) @ transpose(X) @ y",
     "lstsq(X, y, 0.000001)", False)
])
def test_slopes_through_equations_are_right_in_float32(
    text: str, exact: str, right: bool
) -> None:
    """
    解きにくい方程式でも, 単精度の値と勾配が倍精度の値と合うことを確かめる
    関数 (逆行列で書いた式では合わない)

    Parameters
    ----------
    text: str
        単精度の値で計算する式
    exact: str
        倍精度の値で計算する式
    right: bool
        合うか

    Returns
    ----------
    None
    """
    # 列どうしがよく似ていて, 係数を決めにくい表と, 近い点のカーネルの行列
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(12, 12, generator=generator) @ torch.logspace(
        0, -3, 12
    ).diag() @ torch.randn(12, 12, generator=generator)
    points = torch.linspace(0, 1, 12)
    kernel = torch.exp(-2 * (points - points[:, None]) ** 2)
    target = torch.randn(12, 1, generator=generator)
    given = {"X": table, "A": kernel + 1e-4 * torch.eye(12), "y": target}

    found = []
    for formula, kind in ((text, torch.float32), (exact, torch.float64)):
        values = {name: value.to(kind).requires_grad_()
                  for name, value in given.items()}
        answer = value_at(formula, values)
        slopes = torch.autograd.grad(
            answer.sin().sum(), [values["A" if "A" in text else "X"],
                                 values["y"]]
        )
        found.append([answer.detach(), *slopes])
    gaps = [float((single - double).norm() / double.norm())
            for single, double in zip(*found)]
    assert max(gaps) < 5e-3 if right else max(gaps) > 0.05, gaps
