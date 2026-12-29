# モデルに渡す場所を, 小分けにして計算する部分. 写真の全ての画素のように場所が
# 多いと, 途中の層の値がメモリに載らない. 全ての層が 1 か所ごとに計算するモデル
# なら, 分けて計算しても答えが変わらない
from typing import Any, Callable, Sequence

import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.model import GraphModel

# 1 回に計算する層 1 つ分の値の大きさ (バイト). CPU でも mps でも, 分けずに計算
# するより遅くならなかった大きさ. 値がこれより小さければ分けない
LAYER_BYTES = 16 * 2 ** 20

# 要素ごとに計算する部品. Dropout は, 評価の形なら値を変えない. 乱数を引く部品
# (RReLU, op.Reparameterize など) は入れない
ELEMENTWISE = (
    nn.CELU, nn.Dropout, nn.ELU, nn.GELU, nn.Hardshrink, nn.Hardsigmoid,
    nn.Hardswish, nn.Hardtanh, nn.Identity, nn.LeakyReLU, nn.LogSigmoid,
    nn.Mish, nn.ReLU, nn.ReLU6, nn.SELU, nn.SiLU, nn.Sigmoid, nn.Softplus,
    nn.Softshrink, nn.Softsign, nn.Tanh, nn.Tanhshrink, nn.Threshold,
    ops.Add, ops.Detach, ops.Exp, ops.Multiply, ops.Rescale, ops.Scale,
    ops.Sine
)

# 最後の軸だけを使う部品 (op.ToRange の両端は, 1 つの数か最後の軸の並び)
LAST_AXIS = (nn.Linear, ops.ToRange)

# dim に書いた軸だけを使う部品
ALONG_DIM = (nn.GLU, nn.LogSoftmax, nn.Softmax, nn.Softmin, ops.Concat,
             ops.L2Normalize)


def is_placewise(module: nn.Module, ndim: int) -> bool:
    """
    最後の軸のほかは 1 か所ごとに計算する部品かを返す関数

    ここに無い部品と, 引数によって軸が変わるのに最後の軸だと分からない部品は,
    場所どうしで計算するとみなす. 自分で書いた部品は, 名前が同じでも種類が違うの
    で入らない

    Parameters
    ----------
    module: nn.Module
        部品か, 部品をつないだモデル
    ndim: int
        渡す値の軸の数 (どの部品も軸の数を変えないので, 途中の値でも同じ)

    Returns
    ----------
    placewise: bool
        1 か所ごとに計算すると分かれば True
    """
    kind = type(module)
    if kind is GraphModel:
        placewise = not any(module.forward_params.values()) and all(
            is_placewise(node, ndim) for node in module.nodes.values()
        )
    elif kind in ALONG_DIM:
        dim = module.dim
        placewise = dim is not None and dim % ndim == ndim - 1
    elif kind is nn.LayerNorm:
        placewise = len(module.normalized_shape) == 1
    elif kind is nn.PReLU:
        # 傾きを 2 つ以上持つと, 2 番目の軸をチャンネルとして使う
        placewise = module.num_parameters == 1
    elif kind is ops.Standardize:
        # 最後の軸より前のチャンネルをそろえるときは, 軸の番号が後ろから決まる
        placewise = module.trailing == 0
    else:
        placewise = kind in (*ELEMENTWISE, *LAST_AXIS)

    return placewise


def portion_size(network: nn.Module, inputs: Sequence[torch.Tensor]) -> int:
    """
    1 回に計算する場所の数を決める関数

    Parameters
    ----------
    network: nn.Module
        モデル
    inputs: Sequence[torch.Tensor]
        定義の順の入力の値

    Returns
    ----------
    size: int
        場所の数 (分けずに計算するなら 0)
    """
    # 逆伝播をするときは, 分けても全ての層の値が残るので減らない
    if type(network) is not GraphModel or torch.is_grad_enabled() or (
        not inputs or inputs[0].ndim < 2
    ):
        return 0
    lead = inputs[0].shape[:-1]
    if any(item.shape[:-1] != lead for item in inputs):
        return 0

    # 一番広い層の値の大きさから決める
    modules = list(network.modules())
    width = max([item.shape[-1] for item in inputs] + [
        max(module.in_features, module.out_features)
        for module in modules if type(module) is nn.Linear
    ])
    size = max(LAYER_BYTES // (width * inputs[0].element_size()), 1)
    if lead.numel() <= size:
        return 0

    # 学習の形では Dropout が乱数を引く. hook が付いていれば, 途中の値を読む所が
    # あるので, 値を分けない
    if any(
        module.training or module._forward_hooks or module._forward_pre_hooks
        for module in modules
    ) or not is_placewise(network, inputs[0].ndim):
        return 0

    return size


def in_portions(
    network: nn.Module, call: Callable[[Sequence[torch.Tensor]], Any],
    inputs: Sequence[torch.Tensor]
) -> Any:
    """
    モデルを計算し, 場所が多ければ, 答えが変わらないときだけ小分けにする関数

    Parameters
    ----------
    network: nn.Module
        モデル
    call: Callable[[Sequence[torch.Tensor]], Any]
        定義の順の入力の値を渡して, モデルを計算する関数
    inputs: Sequence[torch.Tensor]
        定義の順の入力の値

    Returns
    ----------
    value: Any
        モデルの出力 (分けずに計算したときと同じ形)
    """
    size = portion_size(network, inputs)
    if not size:
        return call(inputs)

    # 部品が見る軸の数が変わらないように, 場所の並びを最後から 2 番目の軸にまと
    # める
    lead = inputs[0].shape[:-1]
    front = [1] * (len(lead) - 1)
    portions = [
        item.reshape(*front, -1, item.shape[-1]).split(size, dim=-2)
        for item in inputs
    ]
    found = [call(portion) for portion in zip(*portions)]
    if isinstance(found[0], dict):
        value = {name: joined([part[name] for part in found], lead)
                 for name in found[0]}
    else:
        value = joined(found, lead)

    return value


def joined(parts: Sequence[torch.Tensor], lead: torch.Size) -> torch.Tensor:
    """
    小分けに計算した出力をつなげ, 渡した値と同じ並びに戻す関数

    Parameters
    ----------
    parts: Sequence[torch.Tensor]
        小分けにした出力
    lead: torch.Size
        渡した値の, 最後の軸を除いた形

    Returns
    ----------
    value: torch.Tensor
        出力
    """
    value = torch.cat(list(parts), dim=-2)
    value = value.reshape(*lead, value.shape[-1])

    return value
