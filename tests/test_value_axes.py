# 値の軸ごとの並びを追う部分. 部品の出力の軸が, 入力のどの軸の並びのままかを確か
# める
from typing import Optional

import pytest
import torch
from torch import nn

from ml_modelcontrol import ops
from ml_modelcontrol.complex_units import ToChannels, ToRealImag
from ml_modelcontrol.hub import build_unit
from ml_modelcontrol.registry import get_unit
from ml_modelcontrol.value_axes import (
    AxisMap, Line, Spread, attach, is_finishing, lead_port, line_from,
    padding_of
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
        found, waiting = {}, [(line, True)]
        while waiting:
            one, same = waiting.pop()
            found[one] = found.get(one, False) or same
            waiting += [(source, same and fits)
                        for source, fits in one.sources]
        places = [place for place, one in enumerate(sources.lines)
                  if one in found]
        same = [place for place in places if found[sources.lines[place]]]
        text += str(same[0]) if same else "~" if places else "-"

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
    (ops.Reshape([4, 6]), (3, 4, 1, 6), "013"),
    (ops.Reshape([24]), (3, 4, 1, 6), "0~"),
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
    2 つの入力を合わせる部品では, 同じ位置に並ぶ軸が, どちらの入力とも対応するこ
    とを確かめる関数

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
    assert drawn(found, right) == "-0-"
    assert found.lines[2] is left.lines[2]

    # 合流した後のマスクは, どちらの入力にも使う. 入力の片方だけのマスクは, もう片
    # 方には使わない
    mask = torch.arange(4) < torch.tensor([[4], [2], [1]])
    attach(right.lines[0], mask)
    assert padding_of(left.lines[1]) == (None, True)
    assert padding_of(found.lines[1])[0] is mask
    attach(found.lines[1], mask.clone())
    assert torch.equal(padding_of(left.lines[1])[0], mask)

    # つなぐ軸だけが新しくなる
    other = axes.given(torch.zeros(3, 4, 2))
    found = axes.output(ops.Concat(dim=-1), {"xs": [left, other]},
                        torch.zeros(3, 4, 7))
    assert drawn(found, left) == "01~"
    assert drawn(found, other) == "01~"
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

    # 注意の重み. 件, 注意を向ける位置, 向けられる位置の順
    key = Spread((Line(), axes.items, Line()), (6, 3, 5))
    for shape in ((3, 4, 6), (3, 2, 4, 6)):
        found = axes.output(
            nn.MultiheadAttention(4, 1), {"query": [second], "key": [key]},
            torch.zeros(shape), main=False
        )
        assert found.lines[0] is axes.items
        assert found.lines[-2] is second.lines[0]
        assert found.lines[-1] is key.lines[0]

    # 値の組からの取り出し
    states = Spread((Line(), axes.items, Line()), (2, 3, 5))
    found = axes.output(ops.Select(-1), {"input": [states]},
                        torch.zeros(3, 5))
    assert drawn(found, states) == "12"


@pytest.mark.parametrize("module", [
    nn.LSTM(5, 5), nn.TransformerEncoderLayer(5, 1, 8, batch_first=True),
    nn.MultiheadAttention(5, 1, batch_first=True)
])
@pytest.mark.parametrize("main", [True, False])
def test_items_taken_as_places(module: nn.Module, main: bool) -> None:
    """
    件の軸を位置とみなして計算する部品の値を, 件ごとの値とみなさないことを確かめ
    る関数

    Parameters
    ----------
    module: nn.Module
        系列の部品
    main: bool
        最初の出力か

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    flat = axes.given(torch.zeros(3, 5))
    wrong = axes.given(torch.zeros(3, 4, 5))
    if not isinstance(module, nn.LSTM):
        wrong = Spread((Line(), axes.items, Line()), (4, 3, 5))
    port = lead_port(module, ["input"])
    for spread in (flat, wrong):
        found = axes.output(module, {port: [spread]},
                            torch.zeros(spread.sizes), main)
        assert axes.items not in found.lines
        # 後ろの部品でも, 件の軸に戻らない
        after = axes.output(nn.Linear(5, 5), {"input": [found]},
                            torch.zeros(spread.sizes))
        assert axes.items not in after.lines


@pytest.mark.parametrize("count", [1, COUNT])
def test_merged_axes_come_back(count: int) -> None:
    """
    合わせた軸を同じ大きさに分け直したら元の並びに戻り, 戻らない間は, 特徴の数が
    件数と同じでも件とみなさないことを確かめる関数

    Parameters
    ----------
    count: int
        件数

    Returns
    ----------
    None
    """
    axes = AxisMap(count)
    given = axes.given(torch.zeros(count, 4, 6, 2))
    total = 4 * count
    merged = axes.output(nn.Flatten(0, 1), {"input": [given]},
                         torch.zeros(total, 6, 2))
    assert drawn(merged, given)[1:] == "23"
    assert axes.items not in merged.lines
    after = axes.output(nn.Conv1d(6, 5, 2), {"input": [merged]},
                        torch.zeros(total, 5, 1))
    after = axes.output(Unknown(), {"input": [after]},
                        torch.zeros(total, count))
    assert axes.items not in after.lines
    back = axes.output(nn.Unflatten(0, (-1, 4)), {"input": [after]},
                       torch.zeros(count, 4, count))
    assert back.lines[:2] == given.lines[:2]

    # 残りの軸と一緒に分け直しても, 件の軸は戻る
    back = axes.output(ops.Reshape([4 * count]), {"input": [after]},
                       torch.zeros(count, 4 * count))
    assert back.lines[0] is axes.items and not back.lines[1].mixed

    # 大きさの違う分け方
    wrong = axes.output(nn.Unflatten(0, (2, -1)), {"input": [after]},
                        torch.zeros(2, total // 2, count))
    assert axes.items not in wrong.lines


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

    # 件の軸が 3 番目以降の値. 前の軸の大きさが件数と同じでも決めない
    third = Spread((Line(), Line(), axes.items), (3, 4, 3))
    for sizes in ((3, 4, 3), (4, 3, 3), (3, 6)):
        assert axes.items not in axes.lost([third], sizes).lines

    # (件数 × 位置) の軸が先頭に無ければ, 先頭の大きさが件数と同じでも決めない
    turned = Spread((Line(), merged.lines[0]), (3, 12))
    assert merged.lines[0].mixed
    assert axes.items not in axes.lost([turned], (3, 12)).lines

    # 件と関係の無い値からは, 件数と同じ大きさでも件とみなさない
    free = axes.given(torch.zeros(4, 5))
    assert axes.items not in axes.lost([free], (3, 5)).lines


def test_masks_follow_lines() -> None:
    """
    同じ位置に並ぶ値にはマスクが伝わり, 位置の対応が分からなくなった値では余白の
    位置が分からないことと, 食い違うマスクはどちらも使わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(COUNT)
    first = Line()
    after, longer = line_from([first], True), line_from([first], False)
    last = line_from([longer], True)

    # 全ての位置を使うマスクは, 無いのと同じ
    attach(after, torch.ones(3, 4, dtype=torch.bool))
    assert padding_of(first) == (None, True)
    mask = torch.arange(4) < torch.tensor([[4], [2], [1]])
    attach(after, mask)
    for line in (first, after):
        assert padding_of(line)[0] is mask and padding_of(line)[1]
    for line in (longer, last):
        assert padding_of(line) == (None, False)
    assert padding_of(axes.items) == (None, True)

    # 長さの変わった後の値に付いたマスクは, その値だけに使う
    short = mask[:, :2]
    attach(last, short)
    assert padding_of(longer)[0] is short and padding_of(first)[0] is mask

    # 合流した後の値だけに, 両方の余白が関係する
    other = Line()
    attach(other, ~mask)
    both = line_from([after, other], True)
    assert padding_of(both) == (None, False)
    assert padding_of(other)[1] and padding_of(after)[0] is mask
    joined = line_from([Line(), after], False)
    assert padding_of(joined) == (None, False)
    assert padding_of(joined.sources[0][0]) == (None, True)

    # 値と大きさの合わないマスク
    for used in (short, mask):
        given = axes.given(torch.zeros(3, 5, 4))
        axes.mark(given, used)
        assert padding_of(given.lines[1]) == (None, False)
    axes.mark(given, torch.ones(3, 9, dtype=torch.bool))
    assert padding_of(axes.given(torch.zeros(3, 5)).lines[1]) == (None, True)

    # 位置の分からない余白だけがある並び
    attach(joined.sources[0][0], None)
    assert padding_of(joined.sources[0][0]) == (None, False)


def test_padding_of_unknown_place_is_kept_out() -> None:
    """
    位置の分からない余白が合流した並びでは, 分かる方のマスクだけで決めず, 後の並び
    に付いたマスクがあれば, それに従うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    mask = torch.arange(4) < torch.tensor([[4], [2], [1]])

    def merged(*hidden: Optional[torch.Tensor]) -> tuple[Line, Line, Line]:
        # 位置の変わった, 余白のある並びと, マスクの付いた並びの合流
        far, near = Line(), Line()
        for one in hidden:
            attach(far, one)
        attach(near, mask)
        return line_from([line_from([far], False), near], True), far, near

    # 位置の分からない余白, 長さの違うマスク, 同じ長さで中身の違うマスク
    longer = (torch.arange(8) < 5).expand(3, -1)
    for hidden, wanted in (
        ((None,), True), ((longer,), True), ((~mask,), False),
        ((~mask, mask.clone()), True)
    ):
        both, _, near = merged(*hidden)
        assert padding_of(both) == (None, False)
        assert padding_of(near)[0] is mask

        # 合流した先に付いたマスクは, 同じ長さの違うマスクだけがあるのでなければ,
        # 両方の余白を表す
        after = line_from([both], True)
        attach(after, mask.clone())
        for line in (both, after, line_from([after], True)):
            assert padding_of(line)[1] is wanted
        assert padding_of(near)[0] is mask

    # 同じマスクが付いていれば, 位置の変わった方にも余白は残っていない
    both, _, _ = merged(mask.clone())
    assert padding_of(both)[0] is mask

    # この並びにつながらない別の枝のマスクでは, 位置は決まらない
    both, far, near = merged(longer)
    branch = line_from([far, near], True)
    attach(branch, mask.clone())
    assert padding_of(both) == (None, False)

    # 位置の変わった後の値に付いたマスクでも決まらない
    attach(line_from([both], False), mask.clone())
    assert padding_of(both) == (None, False)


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
