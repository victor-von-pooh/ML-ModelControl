# モデルの中の値の軸ごとに, 件が並ぶか, 特徴が並ぶか, 位置 (時刻や画素) が並ぶかと,
# どの値と同じ位置の並びかを追う
#
# 大きさだけで見分けると, 件数と長さや, 長さと特徴の数がたまたま同じときに取り違え
# る. 余白のマスクも, 同じ並びの値にだけ使えるように, ここで結び付ける
import hashlib
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, NamedTuple, Optional

import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.complex_units import (
    Cardioid, ComplexBatchNorm, ComplexLinear, ComplexMagnitudeNorm, CReLU,
    FromChannels, FromPolar, FromRealImag, ModReLU, ToChannels, ToPolar,
    ToRealImag, ZReLU
)
from ml_modelcontrol.external import HuggingFaceModel, TextFeatures

# 正規化と活性化関数. 値の並びと形を変えない
NORMS = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.LayerNorm, nn.GroupNorm, nn.RMSNorm, nn.LocalResponseNorm,
    ComplexBatchNorm, ComplexMagnitudeNorm
)
ACTIVATIONS = (
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.RReLU, nn.ELU, nn.CELU,
    nn.SELU, nn.GELU, nn.SiLU, nn.Mish, nn.Hardswish, nn.Hardtanh,
    nn.Hardsigmoid, nn.Hardshrink, nn.Softshrink, nn.Tanhshrink, nn.Tanh,
    nn.Sigmoid, nn.LogSigmoid, nn.Softplus, nn.Softsign, nn.Threshold,
    ModReLU, CReLU, ZReLU, Cardioid, ops.Sine
)

# 値をそのままか, 一定の倍にして渡す部品 (評価の状態での Dropout など)
PASSING = (
    nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout,
    nn.FeatureAlphaDropout, nn.Identity, ops.Scale, ops.Detach
)

# timm と torchvision の, 上の 3 つと同じ働きの部品のクラスの名前 (入っていない環境
# でも動くように, 名前で見分ける). 正規化は, 名前に Norm があり, 畳み込みや全結合も
# 計算する部品の名前でないもの
OTHER_PACKAGES = ("timm", "torchvision")
OTHER_NAMES = (
    "DropPath", "StochasticDepth", "LayerScale", "LayerScale2d", "GELU",
    "GELUTanh", "QuickGELU", "Mish", "HardMish", "HardSwish", "Swish",
    "HardSigmoid", "Sigmoid", "Tanh", "PReLU", "InplaceAbn"
)
MIXING_NAMES = ("Conv", "Mlp", "Head")

# 位置ごとの特徴を最後に置いたまま計算する, timm と torchvision の部品のクラスの名
# 前
OTHER_SEQUENCES = (
    "Attention", "AttentionRope", "DiffAttention", "Mlp", "GluMlp", "SwiGLU",
    "MLP"
)

# ほかの, 軸の並びを変えない部品 (大きさの変わる軸があるものも含む)
SAME_ORDER = (
    nn.Softmax, nn.Softmax2d, nn.Softmin, nn.LogSoftmax, nn.GLU, ops.Equal,
    ops.Exp, ops.Rescale, ops.Standardize, ops.ToRange, ops.CheckSize,
    ops.CumSum, ops.L2Normalize, ops.Chunk, ops.PeriodicResize,
    ops.PeriodicResizeLike, ToRealImag, ToPolar
)

# 全ての入力を要素ごとに計算する部品と, 要素の順を変えずに形を変える部品
ELEMENTWISE = (
    ops.Add, ops.Multiply, ops.Reparameterize, FromRealImag, FromPolar
)
RESHAPING = (ops.Reshape, nn.Flatten, nn.Unflatten)

# 特徴を 1 番目の軸に置き, 残りの軸を位置ごとに計算する部品
CONVOLUTIONS = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d,
    nn.ConvTranspose3d
)
POOLINGS = (
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool1d, nn.AvgPool2d,
    nn.AvgPool3d, nn.LPPool1d, nn.LPPool2d, nn.AdaptiveAvgPool1d,
    nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.AdaptiveMaxPool1d,
    nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d, nn.Upsample
)

# 系列の部品と, 出力の位置の並びが従うポート
SEQUENCES = {
    nn.RNNBase: "input", nn.MultiheadAttention: "query",
    nn.TransformerEncoder: "src", nn.TransformerEncoderLayer: "src",
    nn.TransformerDecoder: "tgt", nn.TransformerDecoderLayer: "tgt",
    nn.Transformer: "tgt"
}

# 件の軸を 2 番目に置く設定 (batch_first) を持つ部品
ORDERED = (nn.RNNBase, nn.MultiheadAttention, nn.Transformer)

# 余白のマスクを渡すポートと, そのマスクが表す値のポート (先に見つかったもの). 名前
# に padding のあるポートは余白が 1, ほかは使う位置が 1
MASK_PORTS = {
    "src_key_padding_mask": ("src",), "tgt_key_padding_mask": ("tgt",),
    "memory_key_padding_mask": ("memory",), "key_padding_mask": ("key",),
    "attention_mask": ("input_ids", "input_values", "input_features"),
    "decoder_attention_mask": ("decoder_input_ids",)
}


@dataclass(eq=False)
class Line:
    # 軸に沿った 1 つの並び. sources はこの並びを計算した元の並びと, 同じ位置どうし
    # が対応するかとの組
    sources: list[tuple["Line", bool]] = field(default_factory=list)
    # この並びか, この並びから計算した先の並びに付いたマスク. マスクの中身の印 (余白
    # の位置が分からなければ None) と, 付いた並びとこの並びの同じ位置どうしが対応す
    # るかから
    marks: dict[tuple[Optional[tuple], bool], "Marked"] = field(
        default_factory=dict
    )
    # 件の軸と混ざった並びか ((件数 × 位置) に並べ直した軸など)
    mixed: bool = False
    # 1 つに合わせた軸なら, 合わせる前の並びと大きさ
    parts: tuple[tuple["Line", int], ...] = ()


class Marked(NamedTuple):
    # 使う位置が 1 のマスク (件数, 位置. 余白の位置が分からなければ None) と, それが
    # 付いた並び
    mask: Optional[torch.Tensor]
    lines: set[Line]


class Spread(NamedTuple):
    # 値の軸ごとの並びと大きさ
    lines: tuple[Line, ...]
    sizes: tuple[int, ...]


def line_from(lines: list[Line], same: bool) -> Line:
    """
    ほかの並びから計算した, 新しい並びを作る関数

    Parameters
    ----------
    lines: list[Line]
        元の並び
    same: bool
        同じ位置どうしが対応するか

    Returns
    ----------
    line: Line
        新しい並び
    """
    line = Line(mixed=any(one.mixed for one in lines))
    for one in lines:
        line.sources.append((one, same))

    return line


def origins_of(line: Line) -> list[tuple[Line, bool]]:
    """
    並びの, 元の並びを全てたどって返す関数

    Parameters
    ----------
    line: Line
        並び

    Returns
    ----------
    origins: list[tuple[Line, bool]]
        元の並び (line も含む) と, line と同じ位置どうしが対応するかとの組. 両方の
        道があれば, 組は 2 つ
    """
    origins = {(line, True): None}
    ahead = [(line, True)]
    while ahead:
        one, same = ahead.pop()
        for source, fits in one.sources:
            place = (source, same and fits)
            if place not in origins:
                origins[place] = None
                ahead.append(place)

    return list(origins)


def attach(line: Line, mask: Optional[torch.Tensor]) -> None:
    """
    並びに, 余白のマスクを付ける関数

    余白を調べるたびに先の並びを全てたどると, 深いモデルで遅くなるので, 付けたとき
    に, 元の並びの全てに書いておく

    Parameters
    ----------
    line: Line
        並び
    mask: Optional[torch.Tensor]
        使う位置が 1 のマスク (件数, 位置). どの位置が余白かが分からなければ None

    Returns
    ----------
    None
    """
    if mask is not None and bool(mask.all()):
        return
    key = None if mask is None else (tuple(mask.shape), hashlib.sha256(
        mask.cpu().numpy().tobytes()
    ).digest())
    for origin, same in origins_of(line):
        origin.marks.setdefault(
            (key, same), Marked(mask, set())
        ).lines.add(line)


def padding_of(line: Line) -> tuple[Optional[torch.Tensor], bool]:
    """
    並びの, 余白のマスクを返す関数

    元の並びのどれかに余白があれば, この並びにもある. 後の部品で初めてマスクが渡さ
    れることもあるので, 元の並びのそれぞれから計算した先のマスクも見る. 先で合流し
    た別の並びにだけ付いたマスクは, この並びには関係しない.

    位置の分かるマスクが 1 つあっても, 位置の分からない余白が別の元の並びから合流し
    ていれば, 分からないとする. 分かる方だけで平均すると, もう一方の余白が値に混ざ
    るため

    Parameters
    ----------
    line: Line
        並び

    Returns
    ----------
    padding: tuple[Optional[torch.Tensor], bool]
        使う位置が 1 のマスク (件数, 位置. 余白が無ければ None) と, 余白の位置が分
        かるか
    """
    # 位置の分かるマスクと, 位置の分からない余白のある元の並び. hidden は, 元の並び
    # から分かれた別の並びに付いたマスクでしか, 余白があると分からないもの
    masks: dict[tuple, Optional[torch.Tensor]] = {}
    vague: list[tuple[Line, Optional[tuple]]] = []
    hidden: list[tuple[Line, Optional[tuple]]] = []
    unknown = False
    origins = origins_of(line)
    for origin, risen in origins:
        for (key, fallen), marked in origin.marks.items():
            if key is not None and risen and fallen:
                masks.setdefault(key, marked.mask)
                continue
            unknown = True
            if fallen:
                vague.append((origin, key))
            elif not risen:
                hidden.append((origin, key))
    if len(masks) != 1:
        padding = (None, not masks and not unknown)
        return padding

    # 位置の分からない余白も, それより後で, この並びと位置の対応する元か先の並びにマ
    # スクが付いていれば, そのマスクの位置にある. 件数と長さが同じなのに中身の違う
    # マスクなら, 別の並びの余白
    (chosen, mask), = masks.items()
    linked = {origin for origin, same in origins if same}
    if (chosen, True) in line.marks:
        linked |= line.marks[chosen, True].lines
    shared = any(key == chosen for _, key in vague)
    known = all(key == chosen or (
        shared or key is None or key[0] != chosen[0]
    ) and any(
        linked & origin.marks[chosen, same].lines for same in (True, False)
        if (chosen, same) in origin.marks
    ) for origin, key in [*vague, *hidden])
    padding = (mask, True) if known else (None, False)

    return padding


def items_second(module: nn.Module) -> bool:
    """
    3 次元の値で, 件の軸が 2 番目に来る部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        系列の部品

    Returns
    ----------
    second: bool
        batch_first を False にした部品なら True
    """
    second = any(
        not inner.batch_first for inner in module.modules()
        if isinstance(inner, ORDERED)
    )

    return second


def is_other(module: nn.Module) -> bool:
    """
    timm か torchvision の部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    other: bool
        当てはまれば True
    """
    other = type(module).__module__.split(".")[0] in OTHER_PACKAGES

    return other


def is_finishing(module: nn.Module) -> bool:
    """
    値の並びと形を変えない, 正規化, 活性化関数, 値をそのまま渡す部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    fits: bool
        当てはまれば True
    """
    if isinstance(module, (*NORMS, *ACTIVATIONS, *PASSING)):
        return True
    name = type(module).__name__
    fits = is_other(module) and (name in OTHER_NAMES or (
        "Norm" in name and not any(part in name for part in MIXING_NAMES)
    ))

    return fits


def lead_port(module: nn.Module, ports: list[str]) -> Optional[str]:
    """
    出力の並びが従うポートの名前を返す関数

    Parameters
    ----------
    module: nn.Module
        部品
    ports: list[str]
        入力元のあるポートの名前 (部品の引数の順)

    Returns
    ----------
    name: Optional[str]
        ポートの名前. 入力が無ければ None
    """
    name = next((port for kind, port in SEQUENCES.items()
                 if isinstance(module, kind)), None)
    if name is None and "decoder_input_ids" in ports:
        # 文を作る公開のモデルの出力は, デコーダーの入力の位置に並ぶ
        name = "decoder_input_ids"
    if name is None:
        name = next(iter(ports), None)

    return name


def axis_origins(
    module: nn.Module, ndim: int
) -> Optional[list[Optional[int]]]:
    """
    部品の出力の軸ごとに, 入力の何番目の軸から来るかを返す関数

    Parameters
    ----------
    module: nn.Module
        入力が 1 つか, 並びの従う入力が決まっている部品
    ndim: int
        その入力の軸の数

    Returns
    ----------
    origins: Optional[list[Optional[int]]]
        出力の軸ごとの, 入力の軸の番号 (新しく作った特徴の軸は None). 分からない部
        品なら None
    """
    whole: list[Optional[int]] = list(range(ndim))
    if is_finishing(module) or isinstance(module, (*SAME_ORDER, *POOLINGS)):
        return whole
    if isinstance(module, (nn.Embedding, ops.SinusoidalEmbedding)):
        return [*whole, None]
    if isinstance(module, (nn.Linear, nn.Bilinear, nn.RNNCellBase,
                           ComplexLinear)):
        return [*whole[:-1], None]
    if isinstance(module, (*CONVOLUTIONS, ToChannels, FromChannels)):
        return [0, None, *whole[2:]]
    if isinstance(module, tuple(SEQUENCES)) or (
        is_other(module) and type(module).__name__ in OTHER_SEQUENCES
    ):
        return [*whole[:-1], None]
    if isinstance(module, ops.Positions):
        return [0, 1]
    if isinstance(module, TextFeatures):
        return [0, 2, None]
    if isinstance(module, HuggingFaceModel) and ndim == 2:
        # 文の番号の並びか波形から, 位置ごとの特徴
        return [0, 1, None]
    if isinstance(module, ops.Transpose):
        first, second = module.dim0 % ndim, module.dim1 % ndim
        whole[first], whole[second] = whole[second], whole[first]
        return whole
    if isinstance(module, ops.Permute):
        return [dim % ndim for dim in module.dims]
    if isinstance(module, (ops.Mean, ops.Max, ops.Index)):
        place = module.dim % ndim
        if getattr(module, "keepdim", False):
            whole[place] = None
        else:
            whole.pop(place)
        return whole
    if isinstance(module, ops.FeatureMean):
        return [0, 2] if ndim == 3 else [0, 1]

    return None


@dataclass
class AxisMap:
    # 件数と, 件の並び
    count: int
    items: Line = field(default_factory=Line)

    def given(self, value: Any, listed: bool = True) -> Optional[Spread]:
        """
        モデルの入力の, 軸ごとの並びを返す関数

        Parameters
        ----------
        value: Any
            入力の値
        listed: bool = True
            先頭に件が並ぶはずの入力か (位置の番号などは違う)

        Returns
        ----------
        spread: Optional[Spread]
            先頭の大きさが件数と同じなら, 先頭が件の並び. テンソルでなければ None
        """
        if not isinstance(value, torch.Tensor) or value.is_nested:
            return None
        lines = [Line() for _ in value.shape]
        if listed and lines and value.shape[0] == self.count:
            lines[0] = self.items
        spread = Spread(tuple(lines), tuple(value.shape))

        return spread

    def broadcast(
        self, spreads: list[Spread], sizes: tuple[int, ...],
        joined: Optional[int] = None
    ) -> Spread:
        """
        要素ごとに計算した値か, つないだ値の, 軸ごとの並びを返す関数

        Parameters
        ----------
        spreads: list[Spread]
            入力の並び. 軸の数が違えば, 後ろの軸からそろえる
        sizes: tuple[int, ...]
            出力の大きさ
        joined: Optional[int] = None
            つないだ軸 (要素ごとの計算なら None)

        Returns
        ----------
        spread: Spread
            出力の並び. 違う並びが合流した軸は, どちらとも位置の対応する新しい並び
        """
        lines = []
        for place, size in enumerate(sizes):
            back = place - len(sizes)
            found = [
                (one.lines[back], one.sizes[back]) for one in spreads
                if -back <= len(one.lines)
            ]
            if place == joined:
                lines.append(self.derived(*(line for line, _ in found)))
                continue
            same = [line for line, own in found if own == size]
            if any(line is self.items for line in same):
                lines.append(self.items)
                continue
            same = list(dict.fromkeys(same))
            lines.append(same[0] if len(same) == 1 else line_from(same, True))
        spread = Spread(tuple(lines), sizes)

        return spread

    def derived(self, *lines: Line) -> Line:
        """
        件の並びを除いた並びから計算した, 位置の対応が分からない並びを作る関数

        Parameters
        ----------
        *lines: Line
            元の並び

        Returns
        ----------
        line: Line
            新しい並び. 件の並びから計算したなら, 件と混ざった印を付ける
        """
        line = line_from(
            [one for one in lines if one is not self.items], False
        )
        line.mixed |= any(one is self.items for one in lines)

        return line

    def reshaped(self, spread: Spread, sizes: tuple[int, ...]) -> Spread:
        """
        要素の順を変えずに形を変えた値の, 軸ごとの並びを返す関数

        Parameters
        ----------
        spread: Spread
            元の並び
        sizes: tuple[int, ...]
            出力の大きさ

        Returns
        ----------
        spread: Spread
            出力の並び. 分けも合わせもしなかった軸は, 元の並びのまま. 合わせた軸を同
            じ大きさに分け直したら, 合わせる前の並びに戻る
        """
        lines: list[Line] = []
        old = list(zip(spread.lines, spread.sizes))
        while len(lines) < len(sizes):
            start = end = len(lines)
            if old and old[0][1] == sizes[start]:
                lines.append(old.pop(0)[0])
                continue
            if old and old[0][0].parts:
                old[:1] = old[0][0].parts
                continue
            if sizes[start] == 1:
                lines.append(Line())
                continue

            # 前から, 大きさの積が同じになる所までを 1 組にする
            group: list[tuple[Line, int]] = []
            total, wanted = 1, sizes[start]
            while total != wanted:
                if total < wanted and old:
                    group.append(old.pop(0))
                    total *= group[-1][1]
                elif end + 1 < len(sizes):
                    end += 1
                    wanted *= sizes[end]
                else:
                    break

            # (大きさ 1 の軸は, 件の軸でなければ並びに関係しない)
            group = [one for one in group
                     if one[1] != 1 or one[0] is self.items]
            sources = [line for line, _ in group]
            if end == start and len(group) == 1:
                lines += sources
            elif end == start:
                lines.append(self.derived(*sources))
                lines[-1].parts = tuple(group)
            else:
                lines += [self.derived(*sources)
                          for _ in range(start, end + 1)]
        reshaped = Spread(tuple(lines), sizes)

        return reshaped

    def lost(self, spreads: list[Spread], sizes: tuple[int, ...]) -> Spread:
        """
        中の計算が分からない部品の出力の, 軸ごとの並びを返す関数

        Parameters
        ----------
        spreads: list[Spread]
            全ての入力の並び
        sizes: tuple[int, ...]
            出力の大きさ

        Returns
        ----------
        spread: Spread
            全ての入力とつながった並び. 件の軸は, 入力と同じ所か先頭にあるとみな
            せるときだけ
        """
        sources = [line for one in spreads for line in one.lines]
        lines = [self.derived(*sources) for _ in sizes]

        # 先頭が (件数 × 位置) のままなら, 件の軸は無い
        merged = next((
            one.lines[0] for one in spreads
            if sizes and one.sizes[:1] == sizes[:1] and one.lines[0].mixed
        ), None)
        if merged is not None:
            for line in lines:
                line.mixed = False
            lines[0] = merged
            spread = Spread(tuple(lines), sizes)
            return spread

        # 件の軸の候補. 先頭以外にあった値や, (件数 × 位置) などに並べ直した後で元に
        # 戻した値は, 件数と同じ大きさの軸が前の 2 つのうち 1 つだけのときに限る.
        # 3 番目より後にあった値は, 出力でもそこにありそうなので決めない
        places = {one.lines.index(self.items) for one in spreads
                  if self.items in one.lines}
        fits = [place for place in (0, 1) if sizes[place:place + 1] == (
            self.count,
        )]
        place = None
        if places == {0}:
            place = 0 if 0 in fits else None
        elif max(places, default=0) < 2 and (self.items in sources or any(
            one.lines[0].mixed for one in spreads if one.lines
        )):
            place = fits[0] if len(fits) == 1 else None
        if place is not None:
            lines[place] = self.items
            for line in lines:
                line.mixed = False
        spread = Spread(tuple(lines), sizes)

        return spread

    def output(
        self, module: nn.Module, given: dict[str, list[Spread]], value: Any,
        main: bool = True
    ) -> Spread:
        """
        部品の出力の, 軸ごとの並びを返す関数

        Parameters
        ----------
        module: nn.Module
            部品
        given: dict[str, list[Spread]]
            入力のポートの名前から並び (部品の引数の順)
        value: Any
            出力の値
        main: bool = True
            最初の出力か. ほかの出力 (注意の重みなど) は, 決まりのあるものだけを追
            う

        Returns
        ----------
        spread: Spread
            出力の並び. テンソルでない値 (値の組など) は, 中の値が件ごとに並ぶかだ
            けを表す並び
        """
        everything = list(chain.from_iterable(given.values()))
        if not isinstance(value, torch.Tensor) or value.is_nested:
            return self.lost(everything, (self.count, 0))
        sizes = tuple(value.shape)
        lead = next(iter(given.get(lead_port(module, list(given)) or "", [])),
                    None)
        if lead is None or not sizes:
            return Spread(tuple(Line() for _ in sizes), sizes)
        if isinstance(module, ELEMENTWISE):
            return self.broadcast(everything, sizes)
        if isinstance(module, ops.Concat):
            return self.broadcast(everything, sizes, module.dim % len(sizes))
        if isinstance(module, ops.Stack):
            place = module.dim % len(sizes)
            lines = list(self.broadcast(
                everything, sizes[:place] + sizes[place + 1:]
            ).lines)
            lines.insert(place, Line())
            return Spread(tuple(lines), sizes)
        if isinstance(module, ops.MatMul) and len(everything) == 2 and all(
            len(one.lines) >= 2 for one in everything
        ):
            left, right = everything
            shared = self.broadcast([
                Spread(one.lines[:-2], one.sizes[:-2]) for one in everything
            ], sizes[:-2]).lines
            return Spread((*shared, left.lines[-2], right.lines[-1]), sizes)
        if isinstance(module, RESHAPING):
            return self.reshaped(lead, sizes)
        if isinstance(module, ops.Select) and lead.sizes[1:] == sizes:
            return Spread(lead.lines[1:], sizes)
        if isinstance(module, tuple(SEQUENCES)):
            batch = int(items_second(module)) if len(lead.lines) == 3 else -1
            if self.items in lead.lines and (
                lead.lines[batch] is not self.items
            ):
                # 件の軸を位置とみなして計算したので, 件どうしが混ざっている
                mixed = self.derived(*lead.lines)
                return Spread((mixed,) * len(sizes), sizes)
            fits = not main and len(lead.lines) == 3
            if fits and isinstance(module, nn.RNNBase):
                # 層ごとの最後の状態 (h_n, c_n) は, 件の軸が 2 番目
                lines = [Line() for _ in sizes]
                lines[-2] = lead.lines[batch]
                return Spread(tuple(lines), sizes)
            if fits and isinstance(module, nn.MultiheadAttention):
                # 注意の重みは, 件 (と頭) ごとの, 注意を向ける位置と向けられる位置
                lines = [Line() for _ in sizes]
                lines[0], lines[-2] = lead.lines[batch], lead.lines[1 - batch]
                for one in given.get("key", [])[:1]:
                    lines[-1] = one.lines[1 - batch]
                return Spread(tuple(lines), sizes)
        origins = axis_origins(module, len(lead.lines))
        if origins is None or len(origins) != len(sizes) or not (
            main or isinstance(module, SAME_ORDER)
        ):
            return self.lost(everything, sizes)

        # 大きさの変わった軸は, 位置の対応が分からない
        lines = []
        for origin, size in zip(origins, sizes):
            if origin is None:
                lines.append(Line())
            elif lead.sizes[origin] == size:
                lines.append(lead.lines[origin])
            else:
                lines.append(self.derived(lead.lines[origin]))
        spread = Spread(tuple(lines), sizes)

        return spread

    def note_masks(
        self, module: nn.Module, given: dict[str, list[Spread]],
        values: dict[str, Any]
    ) -> None:
        """
        部品に渡した余白のマスクを, そのマスクが表す値の位置の並びに付ける関数

        Parameters
        ----------
        module: nn.Module
            部品
        given: dict[str, list[Spread]]
            入力のポートの名前から並び
        values: dict[str, Any]
            入力のポートの名前から値

        Returns
        ----------
        None
        """
        for port, owners in MASK_PORTS.items():
            owner = next((name for name in owners if name in given), None)
            mask = values.get(port)
            if owner is None or not isinstance(mask, torch.Tensor):
                continue
            # 小数の余白のマスクは, 足す値 (使う位置が 0)
            used = mask == 0 if "padding" in port else mask != 0
            self.mark(given[owner][0], used)
        if isinstance(module, TextFeatures) and "text" in given:
            # (件数, 2, 長さ) の 2 行目がマスク
            spread, text = given["text"][0], values["text"]
            if len(spread.lines) == 3:
                self.mark(Spread(spread.lines[::2], spread.sizes[::2]),
                          text[:, 1] != 0)

    def mark(self, spread: Spread, used: torch.Tensor) -> None:
        """
        値の位置の並びに, マスクを付ける関数

        Parameters
        ----------
        spread: Spread
            値の並び. 位置の軸は, 先頭の 2 つの軸の, 件の軸でない方
        used: torch.Tensor
            使う位置が 1 のマスク

        Returns
        ----------
        None
        """
        if len(spread.lines) < 2:
            return
        place = 0 if spread.lines[1] is self.items else 1
        if used.shape == (self.count, spread.sizes[place]):
            attach(spread.lines[place], used)
        elif not bool(used.all()):
            attach(spread.lines[place], None)
