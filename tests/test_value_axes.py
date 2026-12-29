# 値の軸ごとの並びを追う部分. 部品の出力の軸が, 入力のどの軸の並びのままかを確か
# める
import pytest
import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.complex_units import ToChannels, ToRealImag
from ml_modelcontrol.hub import build_unit
from ml_modelcontrol.registry import get_unit
from ml_modelcontrol.value_axes import (
    AxisMap, Line, Spread, attach, is_finishing, join, kin_line, lead_port,
    same_line
)

COUNT = 3


class Unknown(nn.Module):
    # 中の計算を知らない部品
    def __init__(self, *sizes: int) -> None:
        # 親クラスのコンストラクタを呼び出し, 出力の大きさを保存
        super(Unknown, self).__init__()
        self.sizes = sizes

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決まった大きさの値を返す関数

        Parameters
        ----------
        input: torch.Tensor
            入力 (使わない)

        Returns
        ----------
        output: torch.Tensor
            0 の並び
        """
        output = torch.zeros(self.sizes)

        return output


def drawn(spread: Spread, sources: Spread) -> str:
    """
    並びを, 入力の軸の番号で書き表す関数

    Parameters
    ----------
    spread: Spread
        出力の並び
    sources: Spread
        入力の並び

    Returns
    ----------
    text: str
        出力の軸ごとに, 入力の軸と同じ並びならその番号, 位置の対応が分からない
        が, つながっていれば ~, 関係が無ければ -
    """
    text = ""
    for line in spread.lines:
        same = [place for place, one in enumerate(sources.lines)
                if same_line(one) is same_line(line)]
        kin = any(kin_line(one) is kin_line(line) for one in sources.lines)
        text += str(same[0]) if same else "~" if kin else "-"

    return text


@pytest.mark.parametrize(("module", "shape", "wanted"), [
    (nn.Linear(5, 6), (3, 4, 5), "01-"),
    (nn.Embedding(9, 6), (3, 4), "01-"),
    (ops.SinusoidalEmbedding(6), (3, 4), "01-"),
    (nn.LayerNorm(5), (3, 4, 5), "012"),
    (nn.Softmax(dim=1), (3, 4, 5), "012"),
    (nn.Conv1d(5, 6, 3, padding=1), (3, 5, 4), "0-2"),
    (nn.Conv1d(5, 6, 3), (3, 5, 4), "0-~"),
    (nn.Conv2d(5, 6, (1, 2)), (3, 5, 4, 7), "0-2~"),
    (nn.ConvTranspose1d(5, 6, 2, stride=2), (3, 5, 4), "0-~"),
    (nn.MaxPool1d(2), (3, 5, 4), "01~"),
    (nn.AdaptiveAvgPool1d(1), (3, 5, 4), "01~"),
    (nn.GLU(dim=1), (3, 6, 4), "0~2"),
    (ops.Chunk(chunks=2, index=0, dim=1), (3, 4, 5), "0~2"),
    (ops.Permute([2, 0, -2]), (3, 4, 5), "201"),
    (ops.Transpose(0, -1), (3, 4, 5), "210"),
    (ops.Mean(1), (3, 4, 5), "02"),
    (ops.Mean(-2, keepdim=True), (3, 4, 5), "0-2"),
    (ops.Max(1), (3, 4, 5), "02"),
    (ops.Index(dim=1, index=0), (3, 4, 5), "02"),
    (ops.FeatureMean(), (3, 4, 5), "02"),
    (ops.FeatureMean(), (3, 5, 4, 7), "01"),
    (ops.Positions(), (3, 4, 5), "01"),
    (ops.Reshape([4, 2, 3]), (3, 4, 6), "01~~"),
    (ops.Reshape([4, 6, 1]), (3, 4, 6), "012-"),
    (ops.Reshape([6, 4]), (3, 4, 6), "0~~"),
    (ops.Reshape([1, 4]), (3, 4), "0-1"),
    (nn.Flatten(), (3, 4, 6), "0~"),
    (nn.Flatten(2), (3, 4, 6, 2), "01~"),
    (nn.Unflatten(2, (2, 3)), (3, 4, 6), "01~~"),
    (nn.LSTM(5, 6, batch_first=True), (3, 4, 5), "01-"),
    (nn.GRU(5, 6), (4, 3, 5), "01-"),
    (nn.GRUCell(5, 6), (3, 5), "0-"),
    (nn.TransformerEncoderLayer(4, 1, 8, batch_first=True), (3, 5, 4),
     "01-"),
    (Unknown(3, 4, 5), (3, 4, 5), "0~~"),
    (Unknown(3, 7), (3, 4, 5), "0~")
])
def test_axes_of_units(
    module: nn.Module, shape: tuple[int, ...], wanted: str
) -> None:
    """
    部品ごとの, 出力の軸と入力の軸の対応を確かめる関数

    Parameters
    ----------
    module: nn.Module
        部品
    shape: tuple[int, ...]
        入力の形 (3 の軸が件)
    wanted: str
        drawn の書き方の, 正しい対応

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    counts = isinstance(module, nn.Embedding)
    value = torch.ones(shape, dtype=torch.int64 if counts else torch.float32)
    spread = Spread(tuple(
        axes.items if size == COUNT else Line() for size in shape
    ), shape)
    with torch.no_grad():
        output = module.eval()(value)
    output = output[0] if isinstance(output, tuple) else output
    port = "src" if hasattr(module, "self_attn") else "input"
    found = axes.output(module, {port: [spread]}, output)
    assert found.sizes == tuple(output.shape)
    assert drawn(found, spread) == wanted


def test_port_of_places() -> None:
    """
    出力の位置が従う入力のポートを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    attention = nn.MultiheadAttention(4, 1)
    assert lead_port(attention, ["query", "key", "value"]) == "query"
    decoder = nn.TransformerDecoderLayer(4, 1, 8)
    assert lead_port(decoder, ["tgt", "memory"]) == "tgt"
    assert lead_port(nn.Identity(), ["input_ids", "attention_mask"]) == (
        "input_ids"
    )
    # 文を作るモデルでは, デコーダーの入力の位置
    assert lead_port(nn.Identity(), ["input_ids", "decoder_input_ids"]) == (
        "decoder_input_ids"
    )
    assert lead_port(nn.Identity(), []) is None


def test_axes_of_two_inputs() -> None:
    """
    2 つの入力を合わせる部品では, 同じ位置に並ぶ軸を同じ並びとみなすことを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    left = axes.given(torch.zeros(3, 4, 5))

    # 足りない軸は後ろからそろえる. 大きさ 1 の軸は, 並びに関係しない
    right = axes.given(torch.zeros(4, 1))
    found = axes.output(ops.Add(), {"xs": [left, right]},
                        torch.zeros(3, 4, 5))
    assert drawn(found, left) == "012"
    assert same_line(right.lines[0]) is same_line(left.lines[1])
    assert same_line(right.lines[1]) is not same_line(left.lines[2])

    # つなぐ軸だけが新しくなる
    other = axes.given(torch.zeros(3, 4, 2))
    found = axes.output(ops.Concat(dim=-1), {"xs": [left, other]},
                        torch.zeros(3, 4, 7))
    assert drawn(found, left) == "01~"
    assert same_line(other.lines[1]) is same_line(left.lines[1])
    found = axes.output(ops.Stack(dim=1), {"xs": [left, left]},
                        torch.zeros(3, 2, 4, 5))
    assert drawn(found, left) == "0-12"

    # 注意の重みと値の積は, 重みの行と値の列
    weights, values = (axes.given(torch.zeros(3, 2, 4, size))
                       for size in (6, 5))
    found = axes.output(ops.MatMul(), {
        "input": [weights], "other": [values]
    }, torch.zeros(3, 2, 4, 5))
    assert drawn(found, weights) == "012-"
    assert found.lines[3] is values.lines[3]


def test_axes_of_other_ports() -> None:
    """
    2 つ以上の出力を持つ部品の, 残りの出力の並びを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    first = axes.given(torch.zeros(3, 4, 5))
    second = Spread((Line(), axes.items, Line()), (4, 3, 5))
    for module, spread in (
        (nn.LSTM(5, 6, batch_first=True), first), (nn.LSTM(5, 6), second)
    ):
        found = axes.output(module, {"input": [spread]},
                            torch.zeros(1, 3, 6), main=False)
        assert found.lines[1] is axes.items
        assert axes.items not in (found.lines[0], found.lines[2])
    found = axes.output(ToRealImag(), {"input": [first]},
                        torch.zeros(3, 4, 5), main=False)
    assert drawn(found, first) == "012"
    found = axes.output(ToChannels(), {"input": [first]},
                        torch.zeros(3, 8, 5))
    assert drawn(found, first) == "0-2"

    # 注意の重み. 件の軸は先頭で, 残りの軸の対応は決めない
    found = axes.output(
        nn.MultiheadAttention(4, 1), {"query": [second], "key": [second]},
        torch.zeros(3, 4, 4), main=False
    )
    assert found.lines[0] is axes.items
    assert drawn(found, second)[1:] == "~~"


def test_items_are_not_guessed() -> None:
    """
    件の軸は, 並べ直した後でも 1 つに決まるときだけ見つけ, 大きさが件数と同じだ
    けの軸を件とみなさないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    given = axes.given(torch.zeros(3, 4, 5))
    assert given.lines[0] is axes.items
    assert axes.items not in axes.given(torch.zeros(4, 3)).lines

    # (件数 × 位置) に並べ直した値には件の軸が無く, 元に戻すと見つかる
    merged = axes.lost([given], (12, 5))
    assert axes.items not in merged.lines
    again = axes.lost([merged], (3, 4, 5))
    assert again.lines[0] is axes.items

    # 位置の数も件数と同じなら, 決めない
    assert axes.items not in axes.lost([merged], (3, 3, 5)).lines

    # 件の軸が 2 番目の値. 部品の後も 2 番目にあるとみなせるときだけ
    second = Spread((Line(), axes.items, Line()), (4, 3, 5))
    assert axes.lost([second], (4, 3, 6)).lines[1] is axes.items
    assert axes.lost([second], (3, 4, 6)).lines[0] is axes.items
    assert axes.items not in axes.lost([second], (3, 3, 6)).lines

    # 件と関係の無い値からは, 件数と同じ大きさでも件とみなさない
    free = axes.given(torch.zeros(4, 5))
    assert axes.items not in axes.lost([free], (3, 5)).lines


def test_masks_follow_lines() -> None:
    """
    同じ並びにはマスクが伝わり, 対応の分からなくなった並びには余白の印だけが付
    き, 食い違うマスクは印が付くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    given = axes.given(torch.zeros(3, 5, 4))
    longer = axes.output(nn.Conv1d(5, 6, 3), {"input": [given]},
                         torch.zeros(3, 6, 2))
    other, free = Line(), Line()
    join(other, given.lines[2])

    # 全ての位置を使うマスクは, 無いのと同じ
    attach(other, torch.ones(3, 4, dtype=torch.bool))
    assert not kin_line(other).padded
    mask = torch.arange(4) < torch.tensor([[4], [2], [1]])
    attach(other, mask)
    assert torch.equal(same_line(given.lines[2]).mask, mask)
    assert same_line(longer.lines[2]).mask is None
    assert kin_line(longer.lines[2]).padded
    assert not kin_line(free).padded and not kin_line(axes.items).padded

    # 後から同じ並びになった 2 つのマスク
    attach(free, mask)
    join(free, other)
    assert not same_line(other).clash
    apart = Line()
    attach(apart, ~mask)
    join(apart, other)
    assert same_line(other).clash and same_line(free).clash


@pytest.mark.parametrize(("unit", "params", "wanted"), [
    ("timm.LayerNorm2d", {"num_channels": 4}, True),
    ("timm.DropPath", {}, True),
    ("timm.HardSwish", {}, True),
    ("timm.LayerScale", {"dim": 4}, True),
    ("timm.EvoNorm2dS0", {"num_features": 4, "groups": 2}, True),
    ("tv.StochasticDepth", {"p": 0.1, "mode": "row"}, True),
    ("timm.ConvNormAct", {"in_channels": 4, "out_channels": 4}, False),
    ("timm.GlobalResponseNormMlp", {"in_features": 4}, False),
    ("timm.SEModule", {"channels": 16}, False)
])
def test_finishing_parts_of_packages(
    unit: str, params: dict, wanted: bool
) -> None:
    """
    timm と torchvision の部品のうち, 正規化, 活性化関数, 値をそのまま渡す部品だけ
    を見分けることを確かめる関数

    Parameters
    ----------
    unit: str
        部品の名前
    params: dict
        引数
    wanted: bool
        見分けるべきか

    Returns
    ----------
    None
    """
    pytest.importorskip("timm" if unit.startswith("timm") else "torchvision")
    module = build_unit(get_unit(unit), params)
    assert is_finishing(module) == wanted


def test_plain_parts_are_finishing() -> None:
    """
    値を大きく変える部品を, 続きの部品とみなさないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert all(map(is_finishing, (
        nn.GroupNorm(2, 4), nn.ReLU(), nn.Dropout(), ops.Sine(), ops.Scale(2)
    )))
    # どの特徴が大きいかしか残らない部品と, 重みを持つ計算
    assert not any(map(is_finishing, (
        nn.Softmax(dim=-1), nn.Linear(2, 2), nn.MaxPool1d(2), ops.Exp()
    )))
