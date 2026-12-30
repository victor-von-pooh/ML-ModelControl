# 公開のモデルの部品から, 全ての層の, 1 件に 1 つの特徴を取り出す
#
# どの層に知りたい情報が残っているかを比べるときに使う. 層の番号を 1 つずつ選ん
# で計算し直すと, 層の数だけ時間が掛かるので, 1 回の計算で全ての層を取り出す
import copy
import inspect
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from weakref import WeakKeyDictionary

import torch
from torch import nn

from ml_modelcontrol.external import (
    AudioFeatures, HuggingFaceModel, ImageFeatures, LayerError, TextFeatures
)

# 1 件に 1 つの特徴を自分で作る部品
FEATURE_UNITS = (AudioFeatures, ImageFeatures, TextFeatures)

# 本体だけを計算する部品の, 本体と, 番号と層の対応 (部品が消えれば一緒に消える).
# 対応を確かめるにはモデルを余分に計算するので, 1 度決めたものを使う
PLACES: "WeakKeyDictionary[HuggingFaceModel, tuple[nn.Module, dict]]" = (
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


@contextmanager
def evaluating(module: nn.Module) -> Iterator[None]:
    """
    中の計算の間だけ, 評価の状態にする関数

    学習の状態のままだと, 層をでたらめに飛ばしたり, 正規化の平均を書き換えたりす
    る. 学習の状態の部品を複数のスレッドから呼んだときは, 元の状態を取り違えない
    ように 1 つずつ計算する. 別のスレッドで学習を進めている部品には使えない

    Parameters
    ----------
    module: nn.Module
        部品かモデル

    Yields
    ----------
    None
    """
    with HuggingFaceModel.LAYER_LOCK:
        states = [(part, part.training) for part in module.modules()]
        if any(training for _, training in states):
            module.eval()
            try:
                with torch.no_grad():
                    yield
            finally:
                for part, training in states:
                    part.training = training
            return

    # 始めから評価の状態なら, 同時に計算できる
    with torch.no_grad():
        yield


def body_of(module: HuggingFaceModel) -> HuggingFaceModel:
    """
    分類などの頭とデコーダーを除いた, 本体だけを計算する部品を返す関数

    Parameters
    ----------
    module: HuggingFaceModel
        公開のモデルの部品 (変えない)

    Returns
    ----------
    body: HuggingFaceModel
        同じ重みを使う部品. 除くものが無ければ渡した部品のまま

    Raises
    ----------
    LayerError
        頭と本体を分けられないモデルの場合
    """
    model = module.model
    base = model.base_model if module.headed else model
    if getattr(model.config, "is_encoder_decoder", False) and hasattr(
        model, "get_encoder"
    ):
        base = model.get_encoder()
    if base is model and not module.headed:
        return module
    if base is model or not hasattr(base, "config"):
        raise LayerError(
            "このモデルは、本体と、分類などの頭を分けられないので、途中の層を"
            "使えません。頭の付いていない部品 (画像なら hf.AutoVisionModel、音"
            "なら hf.AutoAudioModel、文なら hf.AutoModel) を選んでください。"
        )

    # 重みは写さず, 本体を指す所だけを替えた, この計算だけで使う部品
    body = copy.copy(module)
    body._modules = {**module._modules, "model": base}
    known = PLACES.get(module)
    body.place = known[1] if known is not None and known[0] is base else None

    return body


def used_positions(
    module: HuggingFaceModel, mask: Optional[torch.Tensor],
    hidden: torch.Tensor
) -> Optional[torch.Tensor]:
    """
    入力の注意のマスクを, 層の値の位置ごとのマスクに直す関数

    Parameters
    ----------
    module: HuggingFaceModel
        本体だけを計算する部品
    mask: Optional[torch.Tensor]
        入力の使う位置が 1 のマスク (件数, 入力の位置)
    hidden: torch.Tensor
        層の値

    Returns
    ----------
    used: Optional[torch.Tensor]
        値の位置ごとのマスク (件数, 位置). 余白が無い場合と, 位置の並びが無い値
        なら None

    Raises
    ----------
    LayerError
        マスクを値の位置に直せないモデルの場合
    ValueError
        値の位置が 1 つも無い, 短すぎる件がある場合
    """
    if mask is None or hidden.ndim != 3 or bool(mask.all()):
        return None
    if mask.shape == hidden.shape[:2]:
        return mask

    # 波形のマスクは標本ごと, 値は刻みごと. 途中の層だけ刻みの数が違うモデル
    # (SEW など) では, 直した長さが合わない
    count = hidden.shape[1]
    shortened = getattr(
        module.model, "_get_feat_extract_output_lengths", None
    )
    # 最後の 1 つは, 余白の無い件の長さ. まとめて渡せないモデル (Moonshine など)
    # があるので, 1 件ずつ直す
    lengths = [*mask.long().sum(dim=1).cpu(), torch.tensor(mask.shape[1])]
    steps = [shortened(length) for length in lengths] if shortened else []
    if not steps or isinstance(steps[-1], tuple) or int(steps[-1]) != count:
        raise LayerError(
            "このモデルでは、注意のマスク (attention_mask) を層の値の位置に直せな"
            "いので、余白を除けません。余白の無い件だけを、長さをそろえて渡して"
            "ください。"
        )
    ends = torch.tensor([int(step) for step in steps[:-1]])
    if ends.min() < 1:
        raise ValueError(
            f"{int(ends.argmin()) + 1} 件目が短すぎて、層の値の位置が 1 つもありま"
            "せん。長い件だけを渡してください。"
        )
    used = (torch.arange(count) < ends[:, None]).to(mask.device)

    return used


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
        使う位置が 1 のマスク (件数, 位置). 無いか, 値の位置と合わなければ, 全て
        の位置を使う

    Returns
    ----------
    summary: torch.Tensor
        (件数, 特徴) の値
    """
    # 半分の精度のまま足すと, 長い件で上限を超える
    if hidden.is_floating_point() and hidden.dtype != torch.float64:
        hidden = hidden.float()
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

    番号の数え方は部品の引数 layer と同じ. モデルの計算は 1 回だけで (番号と層の
    対応を確かめる始めの 1 回を除く), 評価の状態で計算し, 重みも学習の状態も変え
    ない. transformers が目印を残すので, 呼んだ後の部品は丸ごとは保存できない
    (state_dict は保存できる)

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
        (hf.AudioFeatures など) では summary と同じ値, ほかの部品では, 注意のマス
        クが 1 の位置だけの平均. エンコーダーとデコーダーを持つモデルでは, エン
        コーダーの層

    Raises
    ----------
    TypeError
        部品の受け取らない名前の値を渡した場合
    ValueError
        公開のモデルの部品でない場合と, 部品に渡せない値の場合
    LayerError
        途中の層を選べないモデルの場合
    """
    if not has_layers(module):
        raise ValueError(
            "この部品からは、層を番号で選べません。公開のモデルの部品 "
            "(hf.AudioFeatures、hf.AutoModel など) を渡してください。"
        )
    with evaluating(module):
        if isinstance(module, FEATURE_UNITS):
            found = module.layer_summaries(*args, **kwargs)
            return found

        # 渡し方の間違いは, 部品を計算するときと同じく止める
        bound = inspect.signature(module.forward).bind(*args, **kwargs)
        given = {
            key: value for key, value in
            module.model_inputs(dict(bound.arguments)).items()
            if not key.startswith("decoder_")
        }
        body = body_of(module)
        outputs = body.every_layer(**given)
        if body is not module:
            PLACES[module] = (body.model, body.place)
        found = {}
        for number, output in outputs.items():
            hidden = output.last_hidden_state
            found[number] = averaged(hidden, used_positions(
                body, given.get("attention_mask"), hidden
            ))

    return found
