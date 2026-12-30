import math
import sys
from typing import Union

import torch
from torch import nn

from ml_modelcontrol import complex_units

# 大きい写真や立体の畳み込みを, Mac の CPU で少しずつ計算する部品. PyTorch は, 窓の中
# の値を全ての位置の分だけ並べてから掛けるので, 48 チャンネルの 64 x 64 x 64 の立体は,
# 1 件の 1 つの層で 1.4 GB を使う. 先頭の位置の軸で分けると, 値は変わらずに, メモリも
# 時間も数分の 1 になる. ほかの PC の CPU では, 並べない計算を使えることが多く, 良くな
# るかを測っていないので分けない
SPLITS = sys.platform == "darwin"

# 1 回に並べる値の大きさの上限 (バイト). 並べる値がこれより多い計算だけを分ける
ROOM = 64 * 1024 ** 2


class Splitting(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        畳み込む関数 (大きければ分けて計算する. 値は変わらない)

        Parameters
        ----------
        input: torch.Tensor
            入力 (バッチ, チャンネル, 位置の軸が 2 つか 3 つ)

        Returns
        ----------
        output: torch.Tensor
            出力 (バッチ, 出力のチャンネル, 位置の軸)
        """
        output = (
            split_conv(self, input) if needs_split(self, input)
            else super(Splitting, self).forward(input)
        )

        return output


class Conv2d(Splitting, nn.Conv2d):
    pass


class Conv3d(Splitting, nn.Conv3d):
    pass


class ComplexConv2d(Splitting, complex_units.ComplexConv2d):
    pass


class ComplexConv3d(Splitting, complex_units.ComplexConv3d):
    pass


# 部品の名前から, 組み立てるときに使うクラス. 引数と重みの名前は, 元のクラスと同じ.
# Python のコードに書き出すときは, 元のクラスの名前を書く
CLASSES = {
    "nn.Conv2d": Conv2d, "nn.Conv3d": Conv3d,
    "complex.Conv2d": ComplexConv2d, "complex.Conv3d": ComplexConv3d
}


def needs_split(
    layer: Union[nn.Conv2d, nn.Conv3d], value: torch.Tensor
) -> bool:
    """
    分けて計算するかを返す関数

    Parameters
    ----------
    layer: Union[nn.Conv2d, nn.Conv3d]
        畳み込み層
    value: torch.Tensor
        入力

    Returns
    ----------
    large: bool
        Mac の CPU で, 並べる値が ROOM より多ければ True. 端に 0 でない値を足すか,
        窓より広く足す層と, 形や型の合わない入力は, PyTorch にそのまま任せる. モデル
        を書き出すとき (torch.export など) も分けない. 分け方は入力の件数で決まる
        ので, 分けると, 書き出したモデルが書き出したときの件数しか受け取れない
    """
    if torch.compiler.is_compiling():
        return False
    if not SPLITS or value.device.type != "cpu" or (
        value.dim() != layer.weight.dim() or value.dtype != layer.weight.dtype
        or value.shape[1] != layer.in_channels
        or layer.padding_mode != "zeros" or isinstance(layer.padding, str)
        or layer.padding[0] > layer.dilation[0] * (layer.kernel_size[0] - 1)
    ):
        return False
    rows, *rest = output_sizes(layer, value)
    large = min(rows, *rest) > 0 and (
        len(value) * rows * row_bytes(layer, rest) > ROOM
    )

    return large


def output_sizes(
    layer: Union[nn.Conv2d, nn.Conv3d], value: torch.Tensor
) -> list[int]:
    """
    出力の位置の軸の長さを返す関数

    Parameters
    ----------
    layer: Union[nn.Conv2d, nn.Conv3d]
        畳み込み層 (padding は数)
    value: torch.Tensor
        入力

    Returns
    ----------
    sizes: list[int]
        軸ごとの長さ (窓が入力より大きければ 0 以下)
    """
    sizes = [
        (size + 2 * margin - gap * (width - 1) - 1) // step + 1
        for size, margin, gap, width, step in zip(
            value.shape[2:], layer.padding, layer.dilation,
            layer.kernel_size, layer.stride
        )
    ]

    return sizes


def row_bytes(layer: Union[nn.Conv2d, nn.Conv3d], rest: list[int]) -> int:
    """
    出力の先頭の位置の軸の 1 行を計算するときに, 並べる値の大きさを返す関数

    Parameters
    ----------
    layer: Union[nn.Conv2d, nn.Conv3d]
        畳み込み層
    rest: list[int]
        出力の, 残りの位置の軸の長さ

    Returns
    ----------
    size: int
        バイト数 (1 件の分)
    """
    weight = layer.weight
    size = weight[0].numel() * weight.element_size() * math.prod(rest)

    return size


def split_conv(
    layer: Union[nn.Conv2d, nn.Conv3d], value: torch.Tensor
) -> torch.Tensor:
    """
    件と, 先頭の位置の軸で分けて畳み込む関数

    Parameters
    ----------
    layer: Union[nn.Conv2d, nn.Conv3d]
        畳み込み層 (needs_split が True のもの)
    value: torch.Tensor
        入力

    Returns
    ----------
    output: torch.Tensor
        出力 (分けないときと同じ値)
    """
    # 1 件が ROOM に収まれば件だけで分け, 収まらなければ 1 件の中も分割
    count, *rest = output_sizes(layer, value)
    row = row_bytes(layer, rest)
    items = max(ROOM // (row * count), 1)
    rows = count if row * count <= ROOM else max(ROOM // row, 1)
    output = torch.cat([
        torch.cat([
            conv_rows(layer, part, start, min(start + rows, count))
            for start in range(0, count, rows)
        ], dim=2) for part in value.split(items)
    ])

    return output


def conv_rows(
    layer: Union[nn.Conv2d, nn.Conv3d], value: torch.Tensor, start: int,
    stop: int
) -> torch.Tensor:
    """
    出力の先頭の位置の軸の, 一部の行だけを計算する関数

    Parameters
    ----------
    layer: Union[nn.Conv2d, nn.Conv3d]
        畳み込み層
    value: torch.Tensor
        入力
    start: int
        初めの行
    stop: int
        終わりの行の次

    Returns
    ----------
    output: torch.Tensor
        その行の出力
    """
    # 要る入力の範囲. 入力の外にはみ出す分だけ 0 を足す
    margin, step, size = layer.padding[0], layer.stride[0], value.shape[2]
    low = start * step - margin
    high = (stop - 1) * step - margin + (
        layer.dilation[0] * (layer.kernel_size[0] - 1) + 1
    )
    part = value[:, :, max(low, 0):min(high, size)]
    ends = (max(-low, 0), max(high - size, 0))
    flat = value.dim() == 4
    if any(ends):
        pad = nn.ConstantPad2d if flat else nn.ConstantPad3d
        part = pad((0, 0) * (value.dim() - 3) + ends, 0)(part)
    output = (torch.conv2d if flat else torch.conv3d)(
        part, layer.weight, layer.bias, layer.stride,
        (0, *layer.padding[1:]), layer.dilation, layer.groups
    )

    return output
