"""
公開のモデルの部品から, 全ての層の, 1 件に 1 つの特徴を取り出す

どの層に知りたい情報が残っているかを比べるときに使う. 層の番号を 1 つずつ選ん
で計算し直すと, 層の数だけ時間が掛かるので, 1 回の計算で全ての層を取り出す
"""
import copy
from typing import Any, Optional
from weakref import WeakKeyDictionary

import torch
from torch import nn

from ml_modelcontrol.external import (
    AudioFeatures, HuggingFaceModel, ImageFeatures, LayerError, TextFeatures
)

# 1 件に 1 つの特徴を自分で作る部品
FEATURE_UNITS = (AudioFeatures, ImageFeatures, TextFeatures)

# 頭の付いた部品から, 頭を除いた部品 (部品が消えれば一緒に消える)
BODIES: "WeakKeyDictionary[HuggingFaceModel, HuggingFaceModel]" = (
    WeakKeyDictionary()
)


def has_layers(module: nn.Module) -> bool:
    """
    層を番号で選べる種類の部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    known: bool
        公開のモデルの部品なら True (途中の層を選べないモデルもある)
    """
    known = isinstance(module, (*FEATURE_UNITS, HuggingFaceModel))

    return known


def body_of(module: HuggingFaceModel) -> HuggingFaceModel:
    """
    分類などの頭を除いた, 本体だけを計算する部品を返す関数

    Parameters
    ----------
    module: HuggingFaceModel
        公開のモデルの部品 (変えない)

    Returns
    ----------
    body: HuggingFaceModel
        同じ重みを使う部品. 頭が無ければ渡した部品のまま. エンコーダーとデコー
        ダーを持つモデルでは, エンコーダー

    Raises
    ----------
    LayerError
        頭と本体を分けられないモデルの場合
    """
    if not module.headed:
        return module
    model = module.model
    base = model.base_model
    if getattr(model.config, "is_encoder_decoder", False):
        base = model.get_encoder()
    if base is model or not hasattr(base, "config"):
        raise LayerError(
            "このモデルは、本体と、分類などの頭を分けられないので、途中の層を"
            "使えません。頭の付いていない部品 (hf.AutoModel など) を選んでくだ"
            "さい。"
        )

    # 重みは写さず, 本体を指す所だけを替える. 番号の対応を何度も確かめないように,
    # 1 度作ったものを使う
    body = BODIES.get(module)
    if body is None or body.model is not base:
        body = copy.copy(module)
        body._modules = {**module._modules, "model": base}
        body.place = None
        BODIES[module] = body

    return body


def averaged(
    hidden: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """
    位置ごとの特徴を平均して, 1 件に 1 つの特徴にする関数

    Parameters
    ----------
    hidden: torch.Tensor
        (件数, 位置, 特徴) か (件数, 特徴, 高さ, 幅) か (件数, 特徴) の値
    mask: Optional[torch.Tensor]
        使う位置が 1 のマスク (件数, 位置). 無ければ全ての位置を使う

    Returns
    ----------
    summary: torch.Tensor
        (件数, 特徴) の値
    """
    if hidden.ndim == 4:
        summary = hidden.mean(dim=(2, 3))
    elif hidden.ndim == 2:
        summary = hidden
    elif mask is not None and mask.shape == hidden.shape[:2]:
        used = mask[..., None].to(hidden.dtype)
        summary = (hidden * used).sum(dim=1) / used.sum(dim=1).clamp(min=1)
    else:
        summary = hidden.mean(dim=1)

    return summary


def layer_features(
    module: nn.Module, *args: Any, **kwargs: Any
) -> dict[int, torch.Tensor]:
    """
    公開のモデルの部品から, 全ての層の, 1 件に 1 つの特徴を返す関数

    番号の数え方は部品の引数 layer と同じ. モデルの計算は 1 回だけで, 重みも学習
    の状態も変えない

    Parameters
    ----------
    module: nn.Module
        公開のモデルの部品 (hf.AudioFeatures, hf.AutoModel など)
    *args: Any
        部品に渡す値
    **kwargs: Any
        名前を付けて部品に渡す値

    Returns
    ----------
    found: dict[int, torch.Tensor]
        選べる番号の全てから, (件数, 特徴) の値への辞書 (番号の順). 特徴の部品
        (hf.AudioFeatures など) では summary と同じ値, ほかの部品では位置の平均
        (文のモデルでは, 注意のマスクが 1 の位置だけの平均)

    Raises
    ----------
    ValueError
        公開のモデルの部品でない場合と, 部品に渡せない値の場合
    LayerError
        途中の層を選べないモデルの場合
    """
    if not has_layers(module):
        raise ValueError(
            "この部品は公開のモデルを使わないので、層を番号で選べません。"
        )
    with torch.no_grad():
        if isinstance(module, FEATURE_UNITS):
            found = module.layer_summaries(*args, **kwargs)
            return found
        given = {key: value for key, value in kwargs.items()
                 if value is not None and not key.startswith("decoder_")}
        outputs = body_of(module).every_layer(**given)
        found = {
            number: averaged(output.last_hidden_state,
                             given.get("attention_mask"))
            for number, output in outputs.items()
        }

    return found
