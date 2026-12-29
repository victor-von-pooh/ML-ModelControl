# 定義から組み立てたモデルを計算し, 重みを持つ部品ごとの, 1 件に 1 つの特徴を取り
# 出す
#
# 学習したモデルのどこまで情報が残っているかを調べるときに使う. 公開のモデルの部品
# と nn.TransformerEncoder は, 中の層ごとに取り出す
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.complex_units import (
    Cardioid, ComplexBatchNorm, ComplexMagnitudeNorm, CReLU, ModReLU, ZReLU
)
from ml_modelcontrol.external import HuggingFaceModel, LayerError
from ml_modelcontrol.formula.model import FormulaModel
from ml_modelcontrol.latents import LatentDecoder, LatentEncoder
from ml_modelcontrol.layers import (
    FEATURE_UNITS, averaged, evaluating, has_layers, layer_features
)
from ml_modelcontrol.model import GraphModel

# 値の並びと形を変えない部品. 重みを持つ部品の値は, この後で取り出す. 畳み込みの直
# 後の値は入力の足し算なので, 平均すると波や模様の情報が消える. 近道と足し合わせる
# 部品なら, 足した後の値が次へ渡る
FOLLOWING = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.LayerNorm, nn.GroupNorm, nn.RMSNorm, nn.LocalResponseNorm,
    ComplexBatchNorm, ComplexMagnitudeNorm,
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.RReLU, nn.ELU, nn.CELU,
    nn.SELU, nn.GELU, nn.SiLU, nn.Mish, nn.Hardswish, nn.Hardtanh,
    nn.Hardsigmoid, nn.Hardshrink, nn.Softshrink, nn.Tanhshrink, nn.Tanh,
    nn.Sigmoid, nn.LogSigmoid, nn.Softplus, nn.Softsign, nn.Threshold,
    ModReLU, CReLU, ZReLU, Cardioid,
    nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout,
    nn.FeatureAlphaDropout, nn.Identity, ops.Add, ops.Scale, ops.Detach
)

# 特徴が 1 番目の軸に並ぶ部品と, 最後の軸に並ぶ部品
CHANNEL_FIRST = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d,
    nn.ConvTranspose3d, LatentEncoder, LatentDecoder
)
CHANNEL_LAST = (
    nn.Linear, nn.Bilinear, nn.Embedding, nn.EmbeddingBag, nn.RNNCellBase,
    nn.RNNBase, nn.MultiheadAttention, nn.Transformer, nn.TransformerEncoder,
    nn.TransformerDecoder, nn.TransformerEncoderLayer,
    nn.TransformerDecoderLayer
)

# 件の軸を 2 番目に置く設定 (batch_first) を持つ部品
ORDERED = (nn.RNNBase, nn.MultiheadAttention, nn.Transformer)
SEQUENCE = (*ORDERED, nn.TransformerEncoder, nn.TransformerDecoder,
            nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)

# 余白の位置を渡すポートの名前から, 余白が 1 か (偽なら使う位置が 1)
MASK_PORTS = {
    "src_key_padding_mask": True, "key_padding_mask": True,
    "attention_mask": False
}

# 取り出せない理由
NOT_ITEMS = "値が 1 件ごとに並んでいないので、件ごとの特徴を取り出せません。"
NO_AXIS = "値のどの軸に特徴が並ぶかを決められません。"
NO_VALUE = "値が数の並びではありません。"

# 目印を付けて値を集める計算は, 同じモデルを同時に使っても混ざらないように 1 つず
# つ行う. 別のロックにすると, 公開のモデルの部品が取るロックと互いに待ち合って止ま
# ることがあるので, 同じものを使う
LOCK = HuggingFaceModel.LAYER_LOCK


@dataclass
class ModelLayers:
    # 部品の名前と中の層の番号 (部品の出口なら None) から, (件数, 特徴) の値. 計算
    # の順
    found: dict[tuple[str, Optional[int]], torch.Tensor] = field(
        default_factory=dict
    )
    # 重みを持つのに取り出せなかった部品の名前から, 理由
    skipped: dict[str, str] = field(default_factory=dict)


def items_second(module: nn.Module) -> bool:
    """
    3 次元の値で, 件の軸が 2 番目に来る部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    second: bool
        batch_first を False にした系列の部品なら True
    """
    second = isinstance(module, SEQUENCE) and any(
        not inner.batch_first for inner in module.modules()
        if isinstance(inner, ORDERED)
    )

    return second


def last_width(module: nn.Module) -> Optional[int]:
    """
    中の構造が分からない部品の, 最後の重みの層が出す特徴の数を返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    width: Optional[int]
        特徴の数. 分からなければ None
    """
    width = None
    for inner in module.modules():
        for name in ("out_channels", "out_features", "num_features",
                     "num_channels"):
            value = getattr(inner, name, None)
            if isinstance(value, int) and any(
                True for _ in inner.parameters(recurse=False)
            ):
                width = value
                break

    return width


def feature_axis(module: nn.Module, value: torch.Tensor) -> Optional[int]:
    """
    部品の値の, 特徴が並ぶ軸を返す関数

    Parameters
    ----------
    module: nn.Module
        値を出した部品
    value: torch.Tensor
        先頭が件の軸の, 3 次元以上の値

    Returns
    ----------
    axis: Optional[int]
        1 か最後の軸. 決められなければ None
    """
    last = value.ndim - 1
    if isinstance(module, CHANNEL_FIRST):
        return 1
    if isinstance(module, CHANNEL_LAST):
        return last
    if isinstance(module, HuggingFaceModel):
        axis = 1 if value.ndim == 4 else last
        return axis

    # ほかの部品は, 最後の重みの層が出す特徴の数と同じ大きさの軸が 1 つだけなら,
    # その軸
    width = last_width(module)
    fits = [place for place in (1, last) if value.shape[place] == width]
    axis = fits[0] if len(fits) == 1 else None

    return axis


def first_tensor(value: Any) -> Any:
    """
    部品の戻り値から, 最初のテンソルを取り出す関数

    Parameters
    ----------
    value: Any
        テンソルか, テンソルの組

    Returns
    ----------
    tensor: Any
        最初のテンソル. 無ければ None
    """
    while isinstance(value, (tuple, list)) and value:
        value = value[0]
    tensor = value if isinstance(value, torch.Tensor) else None

    return tensor


def summed(
    module: nn.Module, value: Any, count: int, mask: Optional[torch.Tensor],
    second: bool = False
) -> tuple[Optional[torch.Tensor], str]:
    """
    部品の値を, 位置の平均で 1 件に 1 つの特徴にする関数

    Parameters
    ----------
    module: nn.Module
        特徴の並び方を決める部品
    value: Any
        値
    count: int
        件数
    mask: Optional[torch.Tensor]
        使う位置が 1 のマスク (件数, 位置)
    second: bool = False
        件の軸が 2 番目に来うるモデルの値か

    Returns
    ----------
    found: tuple[Optional[torch.Tensor], str]
        (件数, 特徴) の値と空の文字. 取り出せなければ None と理由
    """
    value = first_tensor(value)
    if value is None or value.is_nested or value.dtype == torch.bool or not (
        value.is_floating_point() or value.is_complex()
    ):
        return None, NO_VALUE

    # 件の軸を先頭に. 件の軸が 2 番目に来うるモデルでは, 大きさで決まるときだけ
    if value.ndim == 3 and items_second(module):
        value = value.transpose(0, 1)
    elif value.ndim >= 3 and second:
        fits = [axis for axis in (0, 1) if value.shape[axis] == count]
        if len(fits) != 1:
            return None, NOT_ITEMS
        value = value.transpose(0, fits[0])
    if value.ndim == 0 or value.shape[0] != count:
        return None, NOT_ITEMS

    # 位置の軸を 1 つにまとめて平均
    if value.ndim == 1:
        value = value[:, None]
    elif value.ndim >= 3:
        axis = feature_axis(module, value)
        if axis is None:
            return None, NO_AXIS
        value = value.movedim(axis, -1)
        if value.ndim > 3:
            value = value.flatten(1, -2)
        value = averaged(value, mask)
    if value.is_complex():
        value = torch.cat([value.real, value.imag], dim=1)

    return value, ""


class Walker:
    def __init__(self, graph: GraphModel, count: int, result: ModelLayers,
                 prefix: str = "", second: Optional[bool] = None):
        # 計算するモデル, 件数, 書き足す結果, 名前の前に付く文字を保存
        self.graph = graph
        self.count = count
        self.result = result
        self.prefix = prefix

        # 件の軸が 2 番目に来うるモデルか (部分モデルは外側と同じ)
        self.second = second if second is not None else any(
            items_second(module) for module in graph.modules()
        )

        # 値を使う所の数と, 余白の位置を渡すポートの入力元
        self.uses: dict[str, int] = {}
        self.masks: list[tuple[tuple, bool]] = []
        for ports in graph.connections.values():
            for port, targets in ports.items():
                for target in targets:
                    self.uses[target[0]] = self.uses.get(target[0], 0) + 1
                if port in MASK_PORTS:
                    self.masks += [(one, MASK_PORTS[port]) for one in targets]
        for ref in graph.outputs.values():
            name = str(ref).split(":")[0]
            self.uses[name] = self.uses.get(name, 0) + 1

        # ノードから, その値が続きになる, 重みを持つノードと取り出したときの形
        self.tails: dict[str, tuple[str, torch.Size]] = {}
        self.mask: Optional[torch.Tensor] = None

    def run(self, args: tuple, kwargs: dict) -> Any:
        """
        モデルを計算の順に 1 回計算し, 部品ごとの特徴を結果に書き足す関数

        Parameters
        ----------
        args: tuple
            定義の順の入力の値
        kwargs: dict
            名前を付けた入力の値

        Returns
        ----------
        output: Any
            モデルの出力 (GraphModel の forward と同じ)
        """
        graph = self.graph
        values = graph.bind_inputs(args, kwargs)
        self.find_mask(values)
        for name in graph.order:
            given, named = graph.node_inputs(name, values)
            values[name] = self.run_part(name, given, named)
            self.find_mask(values)
            if name not in self.tails:
                self.follow(name, values)
            for used in graph.finished[name]:
                values.pop(used, None)
        output = graph.pick_outputs(values)

        return output

    def find_mask(self, values: dict[str, Any]) -> None:
        """
        計算の済んだ値から, 使う位置のマスクを見つける関数

        Parameters
        ----------
        values: dict[str, Any]
            入力と, 計算したノードの戻り値

        Returns
        ----------
        None
        """
        for target, padded in self.masks:
            if self.mask is not None or target[0] not in values:
                continue
            mask = self.graph.resolve(values, target)
            if isinstance(mask, torch.Tensor) and mask.ndim == 2:
                # 小数の余白のマスクは, 足す値 (使う位置が 0)
                off = mask != 0
                self.mask = ~off if padded else off

    def run_part(self, name: str, args: list, kwargs: dict) -> Any:
        """
        1 つのノードを計算し, 重みを持つ部品なら特徴を取り出す関数

        Parameters
        ----------
        name: str
            ノードの名前
        args: list
            位置で渡す値
        kwargs: dict
            名前を付けて渡す値

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        module = self.graph.nodes[name]
        if isinstance(module, GraphModel):
            # 部分モデルは, 中の部品ごとに取り出す
            inner = Walker(module, self.count, self.result,
                           f"{self.prefix}{name}.", self.second)
            output = inner.run(tuple(args), kwargs)
            return output
        if has_layers(module):
            output = self.run_public(name, module, args, kwargs)
            return output
        if isinstance(module, (nn.TransformerEncoder, nn.TransformerDecoder)):
            output = self.run_stack(name, module, args, kwargs)
            return output
        output = self.graph.call_node(name, args, kwargs)
        if not isinstance(module, FOLLOWING) and any(
            True for _ in module.parameters()
        ):
            self.keep(name, None, module, self.graph.resolve(
                {name: output}, (name, None)
            ))

        return output

    def run_public(
        self, name: str, module: nn.Module, args: list, kwargs: dict
    ) -> Any:
        """
        公開のモデルの部品を計算し, 使っている層までを番号ごとに取り出す関数

        Parameters
        ----------
        name: str
            ノードの名前
        module: nn.Module
            公開のモデルの部品
        args: list
            位置で渡す値
        kwargs: dict
            名前を付けて渡す値

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        body = module.body if isinstance(module, FEATURE_UNITS) else module
        try:
            layers = layer_features(module, *args, **kwargs)
        except LayerError:
            layers = {}
        for number, value in layers.items():
            # 選んだ層より後ろは, このモデルの計算に入らない
            if body.layer is None or number <= body.layer:
                self.result.found[(self.prefix + name, number)] = value
        output = self.graph.call_node(name, args, kwargs)
        if isinstance(module, FEATURE_UNITS):
            if not layers:
                self.keep(name, None, module, output["summary"])
        elif not layers or body.headed:
            self.keep(name, None, module, self.graph.resolve(
                {name: output}, (name, None)
            ))

        return output

    def run_stack(
        self, name: str, module: nn.Module, args: list, kwargs: dict
    ) -> Any:
        """
        同じ形の層を重ねた部品を計算し, 層ごとに取り出す関数

        Parameters
        ----------
        name: str
            ノードの名前
        module: nn.Module
            nn.TransformerEncoder か nn.TransformerDecoder
        args: list
            位置で渡す値
        kwargs: dict
            名前を付けて渡す値

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        caller = threading.get_ident()
        seen: list[Any] = []

        def note(layer: nn.Module, given: tuple, value: Any) -> None:
            if threading.get_ident() == caller:
                seen.append(value)

        # 速い計算は余白を除いた形で層に渡すので, 値を並べられない. 使わずに計算する
        with LOCK:
            fast = torch.backends.mha.get_fastpath_enabled()
            marks = [layer.register_forward_hook(note)
                     for layer in module.layers]
            torch.backends.mha.set_fastpath_enabled(False)
            try:
                output = self.graph.call_node(name, args, kwargs)
            finally:
                torch.backends.mha.set_fastpath_enabled(fast)
                for mark in marks:
                    mark.remove()
        for number, value in enumerate(seen, 1):
            self.keep(name, number, module, value)

        return output

    def keep(
        self, name: str, number: Optional[int], module: nn.Module, value: Any
    ) -> None:
        """
        部品の特徴か, 取り出せない理由を結果に書く関数

        Parameters
        ----------
        name: str
            ノードの名前
        number: Optional[int]
            中の層の番号
        module: nn.Module
            部品
        value: Any
            部品の値

        Returns
        ----------
        None
        """
        summary, reason = summed(module, value, self.count, self.mask,
                                 self.second)
        if summary is None:
            self.result.skipped[self.prefix + name] = reason
            return
        self.result.found[(self.prefix + name, number)] = summary
        if number is None:
            self.tails[name] = (name, first_tensor(value).shape)

    def follow(self, name: str, values: dict[str, Any]) -> None:
        """
        形を変えない部品なら, 手前の重みを持つ部品の特徴を, この部品の後の値に取り
        替える関数

        Parameters
        ----------
        name: str
            計算したノードの名前
        values: dict[str, Any]
            入力と, 計算したノードの戻り値

        Returns
        ----------
        None
        """
        if not isinstance(self.graph.nodes[name], FOLLOWING):
            return

        # 値がここだけに渡る, いちばん近い部品の続き
        sources = [
            target[0] for targets in self.graph.connections[name].values()
            for target in targets
            if target[0] in self.tails and self.uses[target[0]] == 1
        ]
        if not sources:
            return
        owner, shape = self.tails[max(sources, key=self.graph.order.index)]
        value = first_tensor(self.graph.resolve(values, (name, None)))
        if value is None or value.shape != shape:
            return
        summary, _ = summed(self.graph.nodes[owner], value, self.count,
                            self.mask, self.second)
        if summary is not None:
            self.result.found[(self.prefix + owner, None)] = summary
            self.tails[name] = (owner, shape)


def model_layers(model: nn.Module, *args: Any, **kwargs: Any) -> ModelLayers:
    """
    定義から組み立てたモデルから, 重みを持つ部品ごとの, 1 件に 1 つの特徴を返す関
    数

    値は, 続く正規化, 活性化関数, 近道の足し算の後で取り出し, 位置 (時刻や画素) で
    平均する. 余白のマスクを使うモデルでは余白を除き, マスクと長さの違う値では全て
    の位置を使う. 評価の状態で計算し, 重みも学習の状態も変えない

    Parameters
    ----------
    model: nn.Module
        build_model で組み立てたモデル
    *args: Any
        定義の順の入力の値 (先頭が件の軸)
    **kwargs: Any
        名前を付けた入力の値

    Returns
    ----------
    layers: ModelLayers
        found は, 部品の名前 (部分モデルと式の中のモデルは名前を . でつなぐ) と中の
        層の番号から, (件数, 特徴) の値. 公開のモデルの番号は部品の引数 layer と同
        じで, 選んだ層まで. nn.TransformerEncoder の番号は 1 から. skipped は, 取
        り出せなかった部品の名前から理由

    Raises
    ----------
    ValueError
        build_model で組み立てたモデルでない場合と, 件数の分からない場合
    """
    if not isinstance(model, (GraphModel, FormulaModel)):
        raise ValueError(
            "部品ごとの特徴を取り出せるのは、定義から組み立てたモデルだけです。"
        )
    counts = [len(value) for value in (*args, *kwargs.values())
              if isinstance(value, torch.Tensor) and value.ndim]
    if not counts:
        raise ValueError(
            "入力に件の並びが無いので、部品ごとの特徴を取り出せません。"
        )
    result = ModelLayers()
    with evaluating(model):
        if isinstance(model, GraphModel):
            Walker(model, counts[0], result).run(args, kwargs)
            return result
        for name, calls in formula_calls(model, args, kwargs).items():
            graph = model.models[name]
            if len(calls) != 1 or not isinstance(graph, GraphModel):
                result.skipped[name] = (
                    f"式の中で {len(calls)} 回計算するので、どの回の値かを決めら"
                    "れません。"
                )
                continue
            Walker(graph, counts[0], result, f"{name}.").run(*calls[0])

    return result


def formula_calls(
    model: FormulaModel, args: tuple, kwargs: dict
) -> dict[str, list[tuple[tuple, dict]]]:
    """
    式を 1 回計算し, 式の中のモデルに渡った値を返す関数

    Parameters
    ----------
    model: FormulaModel
        式でつないだモデル
    args: tuple
        定義の順の入力の値
    kwargs: dict
        名前を付けた値

    Returns
    ----------
    calls: dict[str, list[tuple[tuple, dict]]]
        モデルの名前から, 計算するたびの, 位置で渡した値と名前を付けて渡した値
    """
    caller = threading.get_ident()
    calls: dict[str, list[tuple[tuple, dict]]] = {
        name: [] for name in model.models
    }

    def noting(name: str) -> Any:
        def note(graph: nn.Module, given: tuple, named: dict) -> None:
            if threading.get_ident() == caller:
                calls[name].append((given, named))
        return note

    with LOCK:
        marks = [
            graph.register_forward_pre_hook(noting(name), with_kwargs=True)
            for name, graph in model.models.items()
        ]
        try:
            model(*args, **kwargs)
        finally:
            for mark in marks:
                mark.remove()

    return calls
