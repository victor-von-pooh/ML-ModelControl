# 公開のモデルの計算のうち, 勾配の要らないものを何件かずつに分けて, 使うメモリを
# 減らす関数
from typing import Any

import torch
from torch import nn


def in_groups(
    function: Any, values: torch.Tensor, size: int, learned: bool, most: int
) -> Any:
    """
    勾配の要らない計算なら, 何件かずつに分けて計算し, つないで返す関数

    1 件ごとに計算する層だけに使う (件をまたぐ計算は, 分けると値が変わる). 勾配の
    要る計算では, 途中の値を全て覚えておくので, 分けてもメモリは減らない

    Parameters
    ----------
    function: Any
        値を受け取り, 同じ件数の値か, 名前からその値への辞書を返す計算
    values: torch.Tensor
        渡す値 (件数, …)
    size: int
        1 件の大きさ (画素の数か, 音の標本の数)
    learned: bool
        計算する層の重みを学習するか
    most: int
        1 回に渡す大きさの合計. 1 件だけで超えるときは 1 件ずつ計算する

    Returns
    ----------
    made: Any
        計算した値 (件数, …) か, 名前からその値への辞書
    """
    count = max(most // max(size, 1), 1)
    tracked = torch.is_grad_enabled() and (learned or values.requires_grad)
    if tracked or len(values) <= count:
        made = function(values)
    else:
        parts = [function(part) for part in values.split(count)]
        made = {
            name: torch.cat([part[name] for part in parts])
            for name in parts[0]
        } if isinstance(parts[0], dict) else torch.cat(parts)

    return made


def is_learned(module: nn.Module) -> bool:
    """
    重みを学習する部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    learned: bool
        勾配を求める重みがあれば True
    """
    learned = any(value.requires_grad for value in module.parameters())

    return learned
