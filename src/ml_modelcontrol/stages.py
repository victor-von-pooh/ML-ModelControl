# 定義から組み立てたモデルを計算し, 重みを持つ部品ごとの, 1 件に 1 つの特徴を取り
# 出す
#
# 学習したモデルのどこまで情報が残っているかを調べるときに使う. 公開のモデルの部品
# と, 同じ形の層を重ねた部品は, 中の層ごとに取り出す. モデルの計算は 1 回だが, 中
# の層ごとに取り出す部品と式のモデルは, 中の値を集めるためにもう 1 回計算する
import copy
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, NamedTuple, Optional

import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.complex_units import (
    ComplexBatchNorm, ComplexLinear, ComplexMagnitudeNorm, ModReLU
)
from ml_modelcontrol.external import HuggingFaceModel, LayerError
from ml_modelcontrol.formula.model import FormulaModel
from ml_modelcontrol.latents import LatentDecoder, LatentEncoder
from ml_modelcontrol.layers import (
    FEATURE_UNITS, evaluating, has_layers, layer_features, used_positions
)
from ml_modelcontrol.model import GraphModel
from ml_modelcontrol.spec import parse_ref
from ml_modelcontrol.value_axes import (
    CONVOLUTIONS, MASK_PORTS, OTHER_SEQUENCES, SEQUENCES, AxisMap, Line,
    Spread, attach, is_finishing, is_other, padding_of
)

# 特徴が 1 番目の軸に並ぶ部品と, 最後の軸に並ぶ部品
CHANNEL_FIRST = (
    *CONVOLUTIONS, LatentEncoder, LatentDecoder, nn.PReLU,
    nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm,
    nn.GroupNorm, ComplexBatchNorm, ComplexMagnitudeNorm, ModReLU
)
CHANNEL_LAST = (
    nn.Linear, ComplexLinear, nn.Bilinear, nn.Embedding, nn.EmbeddingBag,
    nn.RNNCellBase, *SEQUENCES, nn.LayerNorm, nn.RMSNorm
)

# 画像の特徴を, 1 番目の軸にも最後の軸にも置く, timm と torchvision の部品の名前に
# 入る語
EITHER_NAMES = ("Norm", "Mlp", "PatchEmbed")

# 同じ形の層を重ねた部品
STACKS = (nn.TransformerEncoder, nn.TransformerDecoder)

# 取り出せない理由
NOT_ITEMS = "値が 1 件ごとに並んでいないので、件ごとの特徴を取り出せません。"
NO_AXIS = "値のどの軸に特徴が並ぶかを決められません。"
NO_VALUE = "値が数の並びではありません。"
NO_MASK = (
    "値の位置が、余白のマスクの位置と対応しないので、余白を除けません。余白の無い"
    "件だけを、長さをそろえて渡してください。"
)
NO_COPY = "中の層の写しを作れないので、層ごとの値を取り出せません。"


@dataclass
class ModelLayers:
    # 部品の名前と中の層の番号 (部品の出口なら None) から, (件数, 特徴) の値. 計算
    # の順
    found: dict[tuple[str, Optional[int]], torch.Tensor] = field(
        default_factory=dict
    )
    # 重みを持つのに取り出せなかった, 部品の名前と中の層の番号から, 理由
    skipped: dict[tuple[str, Optional[int]], str] = field(
        default_factory=dict
    )


class Tail(NamedTuple):
    # ある値が続きになる, 重みを持つ部品の名前と番号, 部品, 取り出したときの形と, 何
    # 番目に計算した部品か
    key: tuple[str, Optional[int]]
    module: nn.Module
    shape: torch.Size
    step: int


def layer_widths(module: nn.Module) -> list[tuple[int, bool]]:
    """
    中の構造が分からない部品の, 重みの層が出す特徴の数を, 書いた順に返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    widths: list[tuple[int, bool]]
        層ごとの, 特徴の数と, 特徴が 1 番目に並ぶか (数の分からない層は除く)
    """
    widths: list[tuple[int, bool]] = []
    for inner in module.modules():
        if not any(True for _ in inner.parameters(recurse=False)):
            continue
        values = [getattr(inner, name, None) for name in (
            "out_channels", "out_features", "num_features", "num_channels"
        )]
        width = next((one for one in values if isinstance(one, int)), None)

        # 最後の軸の大きさをそろえる層は, 入力や, 分けた一部の値に使うこともある. 部
        # 品がその層だけか, 前の層が出す数と同じときだけ, 部品の出す数とみなす
        shape = getattr(inner, "normalized_shape", None)
        if width is None and isinstance(shape, tuple) and len(shape) == 1 and (
            inner is module or (widths and widths[-1][0] == shape[0])
        ):
            width = shape[0]
        if width is not None:
            widths.append((width, isinstance(inner, CHANNEL_FIRST)))

    return widths


def feature_axis(module: nn.Module, value: torch.Tensor) -> Optional[int]:
    """
    部品の値の, 特徴が並ぶ軸を返す関数

    Parameters
    ----------
    module: nn.Module
        値を出した部品
    value: torch.Tensor
        3 次元以上の値

    Returns
    ----------
    axis: Optional[int]
        1 か最後の軸. 決められなければ None
    """
    last = value.ndim - 1
    name = type(module).__name__
    if (isinstance(module, nn.PReLU) and module.num_parameters == 1) or (
        isinstance(module, (nn.LayerNorm, nn.RMSNorm))
        and len(module.normalized_shape) > 1
    ):
        # 重みの形から, 特徴の軸が分からない
        return None
    if value.ndim == 4 and getattr(module, "output_fmt", "") == "NHWC":
        # 画像の特徴を最後に置く, timm の Swin Transformer などのモデル
        return last
    if isinstance(module, CHANNEL_FIRST) or "2d" in name or "3d" in name:
        return 1
    if isinstance(module, CHANNEL_LAST):
        return last
    if isinstance(module, HuggingFaceModel):
        return 1 if value.ndim == 4 else last
    either = is_other(module) and (name in OTHER_SEQUENCES or any(
        part in name for part in EITHER_NAMES
    ))
    if is_other(module) and value.ndim > 3 and not either:
        # timm と torchvision の画像の部品
        return 1

    # ほかの部品は, 最後の重みの層が出す特徴の数と同じ大きさの軸. 画像の値は, 高さ
    # や幅が特徴の数とたまたま同じことがあるので, 最後にも置ける部品のほかは, 1 番
    # 目の軸だけを見る. 最後の重みの層で特徴が 1 番目に並ばない部品では, 高さのほう
    # がたまたま同じこともあるので, 最後の軸も合えば決めない
    widths = layer_widths(module)
    width, first = widths[-1] if widths else (None, False)
    places = (1, last) if either or value.ndim == 3 or not first else (1,)
    fits = [place for place in places if value.shape[place] == width]
    axis = fits[0] if len(fits) == 1 else None

    # 最後の軸だけが合っても, 1 番目の軸が畳み込みの特徴の数と同じなら決めない. 最
    # 後に書いた層が, 畳み込みの値にかける数を作るだけの部品では, 最後の軸は幅
    channels = [width for width, first in widths if first]
    if axis == last and channels and value.shape[1] == channels[-1]:
        axis = None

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


def weights_of(spread: Spread, places: list[int]) -> Any:
    """
    平均する位置ごとの, 使うかを返す関数

    Parameters
    ----------
    spread: Spread
        値の軸ごとの並び
    places: list[int]
        平均する軸

    Returns
    ----------
    weights: Any
        使う位置が 1 の (件数, 位置, ...) のテンソル. 全ての位置を使うなら None.
        余白があるのに, どの位置が余白かが分からなければ理由

    Raises
    ----------
    ValueError
        全ての位置が余白の件がある場合
    """
    weights = None
    for number, place in enumerate(places):
        if spread.sizes[place] == 1:
            continue
        used, known = padding_of(spread.lines[place])
        if not known:
            return NO_MASK
        if used is None:
            continue
        shape = [len(used), *([1] * len(places))]
        shape[number + 1] = spread.sizes[place]
        mask = used.reshape(shape)
        weights = mask if weights is None else weights & mask
    if weights is not None:
        empty = ~weights.flatten(1).any(dim=1)
        if bool(empty.any()):
            # 1 件だけなら, 何件目かは書かない
            item = f"{int(empty.long().argmax()) + 1} 件目は、"
            raise ValueError(
                f"{item if len(empty) > 1 else ''}全ての位置が余白なので、特徴を"
                "取り出せません。"
            )

    return weights


def summed(
    module: nn.Module, value: Any, spread: Spread, items: Line
) -> tuple[Optional[torch.Tensor], str]:
    """
    部品の値を, 位置の平均で 1 件に 1 つの特徴にする関数

    Parameters
    ----------
    module: nn.Module
        特徴の並び方を決める部品
    value: Any
        値
    spread: Spread
        値の軸ごとの並び
    items: Line
        件の並び

    Returns
    ----------
    found: tuple[Optional[torch.Tensor], str]
        (件数, 特徴) の値と空の文字. 取り出せなければ None と理由
    """
    if not isinstance(value, torch.Tensor) or value.is_nested or not (
        value.is_floating_point() or value.is_complex()
    ):
        return None, NO_VALUE

    # 件の軸. 部品が違う軸を件として計算した値は, 件が混ざっている
    if items not in spread.lines:
        return None, NOT_ITEMS
    place = spread.lines.index(items)
    if value.ndim == 1:
        value = value[:, None]
    elif value.ndim == 2:
        value = value.movedim(place, 0)
    else:
        axis = feature_axis(module, value)
        if axis is None or axis == place:
            return None, NO_AXIS

        # 余白を除いた, 位置の軸の平均. 半分の精度のまま足すと, 長い件で上限を超え
        # る
        places = [one for one in range(value.ndim) if one not in (place, axis)]
        weights = weights_of(spread, places)
        if isinstance(weights, str):
            return None, weights
        value = value.permute(place, *places, axis)
        if value.is_floating_point() and value.dtype != torch.float64:
            value = value.float()
        around = tuple(range(1, value.ndim - 1))
        if weights is None:
            value = value.mean(dim=around)
        else:
            used = weights[..., None].to(value.dtype).expand(
                *value.shape[:-1], 1
            )
            value = (value * used).sum(dim=around) / used.sum(dim=around)
    if value.is_floating_point() and value.dtype != torch.float64:
        value = value.float()
    if value.is_complex():
        value = torch.cat([value.real, value.imag], dim=1)

    return value, ""


def unmarked(module: nn.Module) -> nn.Module:
    """
    重みと中の部品を共有し, 元に影響せずに目印を付けられる写しを返す関数

    Parameters
    ----------
    module: nn.Module
        部品 (変えない)

    Returns
    ----------
    copied: nn.Module
        浅い写し. 元に付いている目印も受け継ぐ
    """
    copied = copy.copy(module)
    for name, value in vars(module).items():
        if name.endswith(("_hooks", "_hooks_with_kwargs",
                          "_hooks_always_called")) or name == "_modules":
            vars(copied)[name] = copy.copy(value)

    return copied


def stacked_values(
    module: nn.Module, args: list, kwargs: dict
) -> Optional[list[Any]]:
    """
    同じ形の層を重ねた部品の, 層ごとの値を返す関数

    Parameters
    ----------
    module: nn.Module
        nn.TransformerEncoder か nn.TransformerDecoder (変えない)
    args: list
        位置で渡す値
    kwargs: dict
        名前を付けて渡す値

    Returns
    ----------
    seen: Optional[list[Any]]
        層の順の値 (写しを作れない部品なら None)
    """
    seen: list[Any] = []
    try:
        copied = unmarked(module)
        copied.layers = nn.ModuleList(unmarked(one) for one in module.layers)
    # 写し方を自分で決めている部品では, どの例外も起こりうる
    except Exception:
        return None

    # 速い計算は, 余白を除いた形で層に渡すので, 値を並べられない. 目印のある層と,
    # この設定の部品では使われない
    copied.use_nested_tensor = False
    for layer in copied.layers:
        layer.register_forward_hook(
            lambda _, given, value: seen.append(value)
        )
    copied(*args, **kwargs)

    return seen


class Collector:
    def __init__(self, count: int, waits: int):
        # 値の軸を追うものと, 余白のマスクを受け取る, まだ計算していない部品の数を
        # 保存. 残っている間は, 前の値の余白も見つかることがあるので, 平均を待つ
        self.axes = AxisMap(count)
        self.waits = waits
        # 続きをたどる部品の数
        self.steps = 0

        # 部品の名前と番号から, 平均する値か, 平均した値と理由の組. 計算の順
        self.kept: dict[tuple[str, Optional[int]], tuple] = {}

    def put(
        self, key: tuple[str, Optional[int]], module: nn.Module, value: Any,
        spread: Spread
    ) -> None:
        """
        部品の値を加えるか, 後の値に取り替える関数

        Parameters
        ----------
        key: tuple[str, Optional[int]]
            部品の名前と中の層の番号
        module: nn.Module
            特徴の並び方を決める部品
        value: Any
            値
        spread: Spread
            値の軸ごとの並び

        Returns
        ----------
        None
        """
        given = (module, value, spread)
        self.kept[key] = given if self.waits else (
            summed(*given, self.axes.items)
        )

    def mask_used(self) -> None:
        """
        余白のマスクを受け取る部品を 1 つ計算したことを書き, 最後の 1 つなら, 待っ
        ている値を平均する関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        self.waits -= 1
        if not self.waits:
            for key, kept in self.kept.items():
                if len(kept) == 3:
                    self.kept[key] = summed(*kept, self.axes.items)

    def result(self) -> ModelLayers:
        """
        集めた値を, 1 件に 1 つの特徴にして返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        layers: ModelLayers
            部品ごとの特徴と, 取り出せなかった理由
        """
        layers = ModelLayers()
        for key, (value, reason) in self.kept.items():
            if value is None:
                layers.skipped[key] = reason
            else:
                layers.found[key] = value

        return layers


class Walker:
    def __init__(self, graph: GraphModel, collector: Collector,
                 prefix: str = ""):
        # 計算するモデル, 値を集めるもの, 名前の前に付く文字を保存
        self.graph = graph
        self.collector = collector
        self.axes = collector.axes
        self.prefix = prefix

        # 値を使う所の数
        self.uses: dict[tuple[str, Optional[str]], int] = {}
        for target in chain(
            (one for ports in graph.connections.values()
             for targets in ports.values() for one in targets),
            map(parse_ref, graph.outputs.values())
        ):
            place = self.place_of(target)
            self.uses[place] = self.uses.get(place, 0) + 1

        # 入力かノードとポートの名前から, 値の軸ごとの並びと, その値が続きになる部
        # 品
        self.spreads: dict[tuple[str, Optional[str]], Spread] = {}
        self.tails: dict[tuple[str, Optional[str]], Tail] = {}

    def place_of(self, target: tuple) -> tuple[str, Optional[str]]:
        """
        入力元の, ポートの名前を補ったものを返す関数

        Parameters
        ----------
        target: tuple
            入力かノードの名前と, 出力ポートの名前 (最初のポートは None でもよい)

        Returns
        ----------
        place: tuple[str, Optional[str]]
            名前とポートの名前. 入力なら, ポートは None
        """
        name, port = target
        if port is None and name in self.graph.paths:
            port = next(iter(self.graph.paths[name]))
        place = (name, port)

        return place

    def run(self, values: dict[str, Any]) -> Any:
        """
        モデルを計算の順に計算し, 部品ごとの特徴を集める関数

        Parameters
        ----------
        values: dict[str, Any]
            入力の名前から値 (spreads に, 入力の並びを入れておく)

        Returns
        ----------
        output: Any
            モデルの出力 (GraphModel の forward と同じ)
        """
        graph = self.graph
        for name in graph.order:
            given = {
                port.name: [self.spreads[self.place_of(one)]
                            for one in graph.connections[name][port.name]]
                for port in graph.ports[name]
                if graph.connections[name].get(port.name)
            }
            try:
                values[name] = self.run_part(name, values, given)
            except Exception as error:
                graph.note_error(name, error)
                raise
            for used in graph.finished[name]:
                values.pop(used, None)
        output = graph.pick_outputs(values)

        return output

    def run_part(
        self, name: str, values: dict[str, Any], given: dict[str, list[Spread]]
    ) -> Any:
        """
        1 つのノードを計算し, 値の並びを書き, 重みを持つ部品なら値を集める関数

        Parameters
        ----------
        name: str
            ノードの名前
        values: dict[str, Any]
            入力と, 前に計算したノードの戻り値
        given: dict[str, list[Spread]]
            入力のポートの名前から並び

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        graph = self.graph
        module = graph.nodes[name]
        if isinstance(module, GraphModel):
            output = self.run_inner(name, module, values, given)
            return output
        self.axes.note_masks(module, given, {
            port: graph.resolve(values, targets[0])
            for port, targets in graph.connections[name].items() if targets
        })
        args, kwargs = graph.node_inputs(name, values)
        output = module(*args, **kwargs)

        # 使われるポートと, 最初のポートの値の並び
        first = self.place_of((name, None))
        for port in graph.paths[name]:
            if self.uses.get((name, port)) or port == first[1]:
                self.spreads[name, port] = self.axes.output(
                    module, given, self.port_value(name, port, output),
                    port == first[1]
                )
        value = self.port_value(name, first[1], output)
        if isinstance(module, HuggingFaceModel):
            self.note_steps(module, kwargs, value, self.spreads[first])
        if is_finishing(module) or isinstance(module, ops.Add):
            self.follow(name, module, value)
        elif has_layers(module):
            self.open_public(name, module, args, kwargs, output)
        elif isinstance(module, STACKS):
            self.open_stack(name, module, args, kwargs, value)
        elif any(True for _ in module.parameters()):
            self.keep(name, None, module, value)
        if takes_mask(graph.connections[name]):
            self.collector.mask_used()

        return output

    def port_value(self, name: str, port: str, output: Any) -> Any:
        """
        ノードの戻り値から, ポートの値を取り出す関数

        Parameters
        ----------
        name: str
            ノードの名前
        port: str
            ポートの名前
        output: Any
            ノードの戻り値

        Returns
        ----------
        value: Any
            ポートの値. 使わないポートで, 取り出せなければ None
        """
        try:
            value = self.graph.resolve({name: output}, (name, port))
        except ValueError:
            if self.uses.get((name, port)):
                raise
            value = None

        return value

    def run_inner(
        self, name: str, module: GraphModel, values: dict[str, Any],
        given: dict[str, list[Spread]]
    ) -> Any:
        """
        部分モデルを, 中の部品ごとに集めながら計算する関数

        Parameters
        ----------
        name: str
            ノードの名前
        module: GraphModel
            部分モデル
        values: dict[str, Any]
            入力と, 前に計算したノードの戻り値
        given: dict[str, list[Spread]]
            入力のポートの名前から並び

        Returns
        ----------
        output: Any
            部分モデルの出力
        """
        inner = Walker(module, self.collector, f"{self.prefix}{name}.")
        args, kwargs = self.graph.node_inputs(name, values)
        for port, spreads in given.items():
            inner.spreads[port, None] = spreads[0]

            # ここだけに渡る値は, 中の続きでも取り替えられる
            place = self.place_of(self.graph.connections[name][port][0])
            if place in self.tails:
                inner.tails[port, None] = self.tails[place]
                if self.uses[place] > 1:
                    inner.uses[port, None] = 2
        output = inner.run(module.bind_inputs(tuple(args), kwargs))
        for port, ref in module.outputs.items():
            place = inner.place_of(parse_ref(ref))
            self.spreads[name, port] = inner.spreads[place]
            if place in inner.tails:
                self.tails[name, port] = inner.tails[place]
                if inner.uses[place] > 1:
                    self.uses[name, port] = 2

        return output

    def note_steps(
        self, module: HuggingFaceModel, kwargs: dict, value: Any,
        spread: Spread
    ) -> None:
        """
        音のモデルの出力の位置に, 入力の注意のマスクから直したマスクを付ける関数

        Parameters
        ----------
        module: HuggingFaceModel
            公開のモデルの部品
        kwargs: dict
            名前を付けて渡した値
        value: Any
            部品の最初の出力
        spread: Spread
            その並び

        Returns
        ----------
        None
        """
        mask = kwargs.get("attention_mask")
        if not isinstance(value, torch.Tensor) or value.ndim != 3 or (
            mask is None or padding_of(spread.lines[1])[1]
        ):
            return
        try:
            used = used_positions(module, mask, value)
        except (LayerError, ValueError):
            return
        if used is not None:
            attach(spread.lines[1], used != 0)

    def open_public(
        self, name: str, module: nn.Module, args: list, kwargs: dict,
        output: Any
    ) -> None:
        """
        公開のモデルの部品の, 使っている層までの値を番号ごとに集める関数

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
        output: Any
            部品の戻り値

        Returns
        ----------
        None
        """
        body = module.body if isinstance(module, FEATURE_UNITS) else module
        try:
            layers = layer_features(module, *args, **kwargs)
        except LayerError:
            layers = {}
        for number, summary in layers.items():
            # 選んだ層より後ろは, このモデルの計算に入らない
            if body.layer is None or number <= body.layer:
                self.collector.kept[(self.prefix + name, number)] = (
                    summary, ""
                )
        first = self.place_of((name, None))
        if body is module and (not layers or body.headed):
            self.keep(name, None, module,
                      self.port_value(name, first[1], output))
        elif not layers:
            # 特徴の部品が, 1 件に 1 つにまとめた値
            value = output["summary"]
            self.collector.put(
                (self.prefix + name, None), module, value,
                self.axes.lost([self.spreads[first]], tuple(value.shape))
            )

    def open_stack(
        self, name: str, module: nn.Module, args: list, kwargs: dict,
        value: Any
    ) -> None:
        """
        同じ形の層を重ねた部品の, 層ごとの値を集める関数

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
        value: Any
            部品の出力. 最後の番号の値になる (部品が持つ正規化の後)

        Returns
        ----------
        None
        """
        inner = stacked_values(module, args, kwargs)
        for number in range(1, len(module.layers)):
            if inner is None:
                self.collector.kept[(self.prefix + name, number)] = (
                    None, NO_COPY
                )
            else:
                self.keep(name, number, module, inner[number - 1])
        self.keep(name, len(module.layers), module, value)

    def keep(
        self, name: str, number: Optional[int], module: nn.Module, value: Any
    ) -> None:
        """
        部品の値を集め, 続く部品がたどれるように書いておく関数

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
        key = (self.prefix + name, number)
        place = self.place_of((name, None))
        spread = self.spreads[place]
        tensor = first_tensor(value)
        if tensor is not value and tensor is not None:
            # 値の組を返す部品は, 最初のテンソルを使う
            spread = self.axes.lost([spread], tuple(tensor.shape))
        self.collector.put(key, module, tensor, spread)
        if tensor is not None and tensor is value:
            self.collector.steps += 1
            self.tails[place] = Tail(key, module, tensor.shape,
                                     self.collector.steps)

    def follow(self, name: str, module: nn.Module, value: Any) -> None:
        """
        形を変えない部品なら, 手前の重みを持つ部品の特徴を, この部品の後の値に取り
        替える関数

        畳み込みの直後の値は入力の足し算なので, 平均すると波や模様の情報が消える.
        近道と足し合わせる部品なら, 足した後の値が次へ渡る

        Parameters
        ----------
        name: str
            計算したノードの名前
        module: nn.Module
            正規化, 活性化関数, 値をそのまま渡す部品, 足し算のどれか
        value: Any
            計算したノードの値

        Returns
        ----------
        None
        """
        places = [self.place_of(target) for targets in
                  self.graph.connections[name].values() for target in targets]
        sources = [one for one in places if one in self.tails]
        alone = [one for one in sources if self.uses[one] == 1
                 and self.tails[one].shape == getattr(value, "shape", None)]
        place = self.place_of((name, None))
        if alone:
            # 最後に計算した部品の続き
            tail = max((self.tails[one] for one in alone),
                       key=lambda one: one.step)
            self.collector.put(tail.key, tail.module, value,
                               self.spreads[place])
            self.tails[place] = tail
        elif not sources and any(True for _ in module.parameters()):
            # 手前に重みを持つ部品の無い正規化など. 手前の値がほかでも使われるときは,
            # 手前の部品と同じ情報を持つだけなので, 別の部品としては並べない
            self.keep(name, None, module, value)


def model_layers(model: nn.Module, *args: Any, **kwargs: Any) -> ModelLayers:
    """
    定義から組み立てたモデルから, 重みを持つ部品ごとの, 1 件に 1 つの特徴を返す関
    数

    値は, 続く正規化, 活性化関数, 近道の足し算の後で取り出し, 位置 (時刻や画素) で
    平均する. 余白のマスクを受け取る部品のあるモデルでは, マスクと同じ並びの位置の
    余白を除く. 途中で長さが変わって, どの位置が余白かが分からなくなった値は取り出
    さない. 手前の部品の値を整えるだけの正規化は, 別の部品としては並べない. 評価の
    状態で計算し, 重みも学習の状態も変えない. 使う人が付けた目印
    (hook) は, もう 1 回計算する部品では 2 回動く

    Parameters
    ----------
    model: nn.Module
        build_model で組み立てたモデル
    *args: Any
        定義の順の入力の値. 先頭が件の軸で, 件数は定義の順で最初の入力から決める
    **kwargs: Any
        名前を付けた入力の値

    Returns
    ----------
    layers: ModelLayers
        found は, 部品の名前 (部分モデルと式の中のモデルは名前を . でつなぐ) と中の
        層の番号から, (件数, 特徴) の値. 公開のモデルの番号は部品の引数 layer と同
        じで, 選んだ層まで. nn.TransformerEncoder と nn.TransformerDecoder の番号は
        1 から. skipped は, 取り出せなかった部品の, 同じ形の名前と番号から理由

    Raises
    ----------
    ValueError
        build_model で組み立てたモデルでない場合, 件数の分からない場合と, 全ての位
        置が余白の件がある場合
    TypeError
        入力の名前か数が, 定義と違う場合
    """
    if not isinstance(model, (GraphModel, FormulaModel)):
        raise ValueError(
            "部品ごとの特徴を取り出せるのは、定義から組み立てたモデルだけです。"
        )
    given = {**dict(zip(model.input_names, args)), **kwargs}
    counts = [
        len(given[name]) for name in model.input_names
        if isinstance(given.get(name), torch.Tensor) and given[name].ndim
    ]
    if not counts:
        # 入力の名前か数が違うときは, 普段の計算と同じ文で断る
        model.bind_inputs(args, kwargs)
        raise ValueError(
            "入力に件の並びが無いので、部品ごとの特徴を取り出せません。"
        )
    with evaluating(model):
        if isinstance(model, GraphModel):
            layers = graph_layers(model, counts[0], args, kwargs)
            return layers
        layers = ModelLayers()
        for name, calls in formula_calls(model, args, kwargs).items():
            graph = model.models[name]
            if not calls:
                layers.skipped[name, None] = "式の中で使われていません。"
            elif len(calls) > 1:
                layers.skipped[name, None] = (
                    f"式の中で {len(calls)} 回計算するので、どの回の値かを決めら"
                    "れません。"
                )
            else:
                inner = graph_layers(graph, counts[0], *calls[0], f"{name}.")
                layers.found.update(inner.found)
                layers.skipped.update(inner.skipped)

    return layers


def takes_mask(ports: dict[str, list]) -> bool:
    """
    余白のマスクを受け取るノードかを返す関数

    Parameters
    ----------
    ports: dict[str, list]
        ノードの, 入力のポートの名前から入力元

    Returns
    ----------
    takes: bool
        当てはまれば True
    """
    takes = any(ports.get(port) for port in MASK_PORTS)

    return takes


def masked_nodes(graph: GraphModel) -> int:
    """
    余白のマスクを受け取るノードの数を, 部分モデルの中も合わせて返す関数

    Parameters
    ----------
    graph: GraphModel
        モデル

    Returns
    ----------
    count: int
        ノードの数
    """
    count = sum(
        masked_nodes(module) if isinstance(module, GraphModel)
        else takes_mask(graph.connections[name])
        for name, module in graph.nodes.items()
    )

    return count


def graph_layers(
    graph: GraphModel, count: int, args: tuple, kwargs: dict, prefix: str = ""
) -> ModelLayers:
    """
    1 つのモデルを計算し, 重みを持つ部品ごとの特徴を返す関数

    Parameters
    ----------
    graph: GraphModel
        モデル
    count: int
        件数
    args: tuple
        定義の順の入力の値
    kwargs: dict
        名前を付けた入力の値
    prefix: str = ""
        名前の前に付く文字

    Returns
    ----------
    layers: ModelLayers
        部品ごとの特徴
    """
    walker = Walker(graph, Collector(count, masked_nodes(graph)), prefix)
    values = graph.bind_inputs(args, kwargs)
    first = graph.input_counts[graph.input_names[0]]
    for name, value in values.items():
        # 定義の形で先頭の大きさが最初の入力と違うもの (位置の番号など) には, 件は
        # 並ばない (形を書いていない入力には, 並ぶとみなす)
        size = graph.input_counts[name]
        walker.spreads[name, None] = walker.axes.given(
            value, None in (first, size) or first == size
        )
    walker.run(values)
    layers = walker.collector.result()

    return layers


def formula_calls(
    model: FormulaModel, args: tuple, kwargs: dict
) -> dict[str, list[tuple[tuple, dict]]]:
    """
    式を 1 回計算し, 式の中のモデルに渡った値を返す関数

    Parameters
    ----------
    model: FormulaModel
        式でつないだモデル (変えない)
    args: tuple
        定義の順の入力の値
    kwargs: dict
        名前を付けた値

    Returns
    ----------
    calls: dict[str, list[tuple[tuple, dict]]]
        モデルの名前から, 計算するたびの, 位置で渡した値と名前を付けて渡した値
    """
    calls: dict[str, list[tuple[tuple, dict]]] = {
        name: [] for name in model.models
    }

    def noting(name: str) -> Any:
        def note(graph: nn.Module, given: tuple, named: dict) -> None:
            calls[name].append((given, named))
        return note

    copied = unmarked(model)
    copied.models = nn.ModuleDict({
        name: unmarked(graph) for name, graph in model.models.items()
    })
    for name, graph in copied.models.items():
        graph.register_forward_pre_hook(noting(name), with_kwargs=True)
    copied(*args, **kwargs)

    return calls
