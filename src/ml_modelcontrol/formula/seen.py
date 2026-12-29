# 途中の名前に測った値を渡す式で, 学習で見た値の範囲を測り, 渡した値がその範囲
# の外かを見分ける. 学習の側が測って定義の inputs の seen に書き, 使う側が比べ
# る. 余裕の決め方を, この 1 か所だけに置く
#   low, high: 1 つ 1 つの値の最小と最大 (複素数は絶対値)
#   size_low, size_high, size_mid: 1 件ごとの大きさ (二乗平均の平方根) の最小,
#     最大, 中央値
#   count: 測った件数
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

import torch

# 範囲を測った値に付く名前
SEEN_KEYS = ("low", "high", "size_low", "size_high", "size_mid", "count")

# 1 つ 1 つの値で, 範囲の外まで許す幅. 範囲の幅に掛ける割合と, 端の値の大きさ
# に掛ける割合の, 大きい方を使う (値がどれも同じだと, 範囲の幅が 0 になるため)
SPREAD_MARGIN = 0.25
END_MARGIN = 0.1

# 1 件ごとの大きさで, 範囲の外まで許す倍率
SIZE_MARGIN = 1.5

# 渡した件の全体が何倍ずれていたら伝えるかと, 全体のずれを見るのに要る件数
SHIFT_RATIO = 5
SHIFT_COUNT = 8


@dataclass
class SeenGap:
    # 件ごとの, 学習で見た範囲の外か
    outside: torch.Tensor

    # 件ごとの大きさが, 学習で見た大きさの中央値の何倍か (中央値が 0 なら, 倍率
    # を決められないので 1)
    ratios: torch.Tensor

    # 渡した件の全体の大きさが, 学習で見た値の何倍か (ずれていなければ None)
    shift: Optional[float]


def item_sizes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    件ごとに並べた値の絶対値か実数の値と, 1 件ごとの大きさを返す関数

    Parameters
    ----------
    values: torch.Tensor
        先頭の軸に件を並べた値

    Returns
    ----------
    rows: torch.Tensor
        1 件を 1 行にした値 (複素数は絶対値)
    sizes: torch.Tensor
        1 件ごとの, 二乗平均の平方根
    """
    if not values.ndim or not values.numel():
        raise ValueError("値の先頭の軸に、1 件以上を並べて渡してください: "
                         f"形 {tuple(values.shape)}。")
    values = values.detach()
    rows = (values.abs() if values.is_complex() else values).cpu().double()
    rows = rows.reshape(len(rows), -1)

    return rows, rows.square().mean(dim=1).sqrt()


def measure_seen(batches: Iterable[torch.Tensor]) -> dict:
    """
    学習で見た値の範囲を測る関数

    Parameters
    ----------
    batches: Iterable[torch.Tensor]
        何件かずつの値 (先頭が件の軸)

    Returns
    ----------
    seen: dict
        定義の inputs の seen に書く値 (SEEN_KEYS の名前)
    """
    lows, highs, sizes = [], [], []
    for values in batches:
        rows, size = item_sizes(values)
        lows.append(rows.min())
        highs.append(rows.max())
        sizes.append(size)
    if not sizes:
        raise ValueError("範囲を測る値を、1 件以上渡してください。")
    joined = torch.cat(sizes)
    ends = torch.stack([torch.stack(lows).min(), torch.stack(highs).max(),
                        joined.min(), joined.max(), joined.median()])
    if not ends.isfinite().all():
        raise ValueError("範囲を測る値に、空か無限大の値があります。")

    return {**dict(zip(SEEN_KEYS, ends.tolist())), "count": len(joined)}


def compare_seen(seen: Mapping, values: torch.Tensor) -> SeenGap:
    """
    渡した値が, 学習で見た範囲の外かを見分ける関数

    1 つ 1 つの値か, 1 件ごとの大きさのどちらかが, 余裕を足した範囲を外れた件
    を外とする. 学習での大きさが何桁もばらつく課題では, 1 件ずつでは単位の違い
    を見分けられないので, 渡した件の全体の大きさも比べる

    Parameters
    ----------
    seen: Mapping
        定義の inputs の seen
    values: torch.Tensor
        先頭の軸に件を並べた値. 空と無限大は, 渡す前に除いておく

    Returns
    ----------
    gap: SeenGap
        件ごとの外れたかと, 大きさの倍率と, 全体のずれ
    """
    rows, sizes = item_sizes(values)
    low, high = seen["low"], seen["high"]
    margin = max(SPREAD_MARGIN * (high - low),
                 END_MARGIN * max(abs(low), abs(high)))
    outside = ((rows < low - margin) | (rows > high + margin)).any(dim=1)
    outside |= sizes < seen["size_low"] / SIZE_MARGIN
    outside |= sizes > seen["size_high"] * SIZE_MARGIN

    middle = seen["size_mid"]
    ratios = sizes / middle if middle else torch.ones_like(sizes)
    ratio = float(ratios.median())
    shifted = len(sizes) >= SHIFT_COUNT and not (
        1 / SHIFT_RATIO < ratio < SHIFT_RATIO
    )

    return SeenGap(outside, ratios, ratio if shifted else None)
