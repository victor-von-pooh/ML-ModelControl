"""
大きい写真や立体の畳み込みを, 分けて計算しても値と勾配が変わらないことを確認するテスト
"""
import pytest
import torch
from torch import nn

from ml_modelcontrol import build_model, export_python, get_unit, large_convs

# 部品の名前, 引数, 入力の形. 縞ごとの計算の境目が, 窓と歩幅と端の 0 で変わる
CASES = [
    ("nn.Conv2d", {"kernel_size": 3, "padding": 1}, (3, 4, 9, 7)),
    ("nn.Conv2d", {"kernel_size": 5, "stride": 2, "padding": 2, "groups": 2},
     (2, 4, 12, 9)),
    ("nn.Conv2d", {"kernel_size": 2, "dilation": 3, "bias": False},
     (2, 4, 16, 12)),
    ("nn.Conv3d", {"kernel_size": 3, "padding": 1}, (2, 4, 7, 6, 5)),
    ("nn.Conv3d", {"kernel_size": [2, 3, 1], "stride": [3, 1, 2],
                   "padding": [1, 0, 0]}, (2, 4, 8, 6, 5)),
    ("complex.Conv2d", {"kernel_size": 3, "padding": 1}, (2, 4, 8, 7)),
    ("complex.Conv3d", {"kernel_size": 3, "stride": 2, "padding": 1},
     (1, 4, 8, 6, 6))
]


def make_layer(unit: str, params: dict) -> nn.Module:
    """
    部品を, 決まった重みで作る関数

    Parameters
    ----------
    unit: str
        部品の名前
    params: dict
        チャンネルの数を除いた引数

    Returns
    ----------
    layer: nn.Module
        部品
    """
    torch.manual_seed(0)
    layer = get_unit(unit).builder(in_channels=4, out_channels=6, **params)

    return layer


@pytest.fixture
def always(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """
    どの PC でも, 小さい入力から分けて計算するようにする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest の fixture

    Returns
    ----------
    rows: list[int]
        分けて計算した行の数 (計算するたびに足す)
    """
    rows: list[int] = []
    whole = large_convs.conv_rows

    def counted(
        layer: nn.Module, value: torch.Tensor, start: int, stop: int
    ) -> torch.Tensor:
        """
        行の数を書き足してから計算する関数

        Parameters
        ----------
        layer: nn.Module
            部品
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
        rows.append(stop - start)
        output = whole(layer, value, start, stop)

        return output

    monkeypatch.setattr(large_convs, "SPLITS", True)
    monkeypatch.setattr(large_convs, "conv_rows", counted)

    return rows


@pytest.mark.parametrize("unit, params, shape", CASES)
@pytest.mark.parametrize("room", [1, 6000])
def test_split_convolution_is_the_same(
    unit: str, params: dict, shape: tuple, room: int, always: list[int],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 行ずつに分けても, 何行かずつに分けても, 分けないときと同じ値と勾配になる
    """
    layer = make_layer(unit, params)
    dtype = layer.weight.dtype
    results = []
    for size in (2 ** 40, room):
        monkeypatch.setattr(large_convs, "ROOM", size)
        torch.manual_seed(1)
        value = torch.randn(shape, dtype=dtype, requires_grad=True)
        layer.zero_grad()
        output = layer(value)
        output.abs().square().sum().backward()
        results.append((output.detach(), value.grad, layer.weight.grad))
        assert bool(always) is (size == room)
    # 分けると足す順が変わり, 丸めの差が出る (CI の PC で一番大きい差は 1.0967e-05).
    # 初めの基準の 1e-5 では狭いので, 2e-5 まで許す
    for before, after in zip(*results):
        torch.testing.assert_close(after, before, rtol=1.3e-6, atol=2e-5)
    if room == 1:
        assert set(always) == {1} and len(always) == (
            shape[0] * results[0][0].shape[2]
        )


def test_small_or_special_inputs_are_not_split(
    always: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    小さい入力, CPU でない値, 0 でない値を端に足す層, Mac でない PC では分けない
    """
    value = torch.randn(1, 4, 8, 8)
    plain = make_layer("nn.Conv2d", {"kernel_size": 3, "padding": 1})
    plain(value)
    assert not always
    monkeypatch.setattr(large_convs, "ROOM", 1)
    for params in (
        {"kernel_size": 3, "padding": 1, "padding_mode": "circular"},
        {"kernel_size": 3, "padding": "same"},
        {"kernel_size": 1, "padding": 2}
    ):
        make_layer("nn.Conv2d", params)(value)
    plain.to("meta")(value.to("meta"))
    assert not always
    with pytest.raises(RuntimeError):
        plain(torch.randn(1, 3, 8, 8))
    monkeypatch.setattr(large_convs, "SPLITS", False)
    make_layer("nn.Conv2d", {"kernel_size": 3})(value)
    assert not always


def test_built_model_splits_and_exports_plain_layers(
    always: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    定義から組み立てたモデルで分けて計算し, 重みの名前と, 書き出す Python のコード
    は元の層のまま
    """
    monkeypatch.setattr(large_convs, "ROOM", 1)
    spec = {
        "format_version": 1, "name": "volume",
        "inputs": {"x": {"shape": [1, 2, 6, 6, 6]}},
        "nodes": {"conv": {
            "unit": "nn.Conv3d", "inputs": "x",
            "params": {"in_channels": 2, "out_channels": 3, "kernel_size": 3}
        }},
        "outputs": {"y": "conv"}
    }
    model = build_model(spec, seed=0)
    assert model(torch.randn(1, 2, 6, 6, 6)).shape == (1, 3, 4, 4, 4)
    assert always == [1] * 4
    assert list(model.state_dict()) == ["nodes.conv.weight", "nodes.conv.bias"]
    code = export_python(spec)
    assert "nn.Conv3d(" in code and "large_convs" not in code


def test_exported_convolution_takes_any_count(
    always: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き出すときは分けない. 書き出したモデルは, 書き出したときと違う件数も受け取り,
    元の層と同じ値を返す
    """
    monkeypatch.setattr(large_convs, "ROOM", 1)
    layer = make_layer("nn.Conv2d", {"kernel_size": 3, "padding": 1}).eval()
    exported = torch.export.export(
        layer, (torch.randn(2, 4, 8, 7),),
        dynamic_shapes=({0: torch.export.Dim("count", min=1, max=16)},)
    ).module()
    assert not always
    for count in (1, 5):
        value = torch.randn(count, 4, 8, 7)
        torch.testing.assert_close(exported(value), layer(value), rtol=1e-4,
                                   atol=1e-4)
    assert always
