"""
標準の定義の, 近くの点だけを見る同じ規則 (near) のテスト
"""
from typing import Any

import pytest
import torch

from ml_modelcontrol import (
    build_model, default_spec, export_python, validate
)
from test_screen_text import assert_screen_sentence

# 空間の軸の数から, 種類の名前
KINDS = {1: "wave", 2: "image", 3: "grid"}


def field(
    sizes: tuple[int, ...], channels: int = 1, **marks: Any
) -> dict[str, Any]:
    """
    格子 1 つの書き方を返す関数

    Parameters
    ----------
    sizes: tuple[int, ...]
        空間の大きさ
    channels: int = 1
        チャンネルの数
    **marks: Any
        near や periodic などの項目

    Returns
    ----------
    item: dict[str, Any]
        default_spec の受け取るものか出すものに書く辞書
    """
    item = {"shape": [channels, *sizes], "kind": KINDS[len(sizes)], **marks}

    return item


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("sizes, near", [
    ((12,), 1), ((12,), 3), ((9, 10), 1), ((9, 10), 2), ((7, 8, 9), 1)
])
def test_only_near_points_are_seen(
    sizes: tuple[int, ...], near: int, wave: bool, periodic: bool
) -> None:
    """
    1 点の値を変えると, 書いた数の点先までの値だけが全て変わる. 端がつながる格
    子では, 反対側の端にも届く

    Parameters
    ----------
    sizes: tuple[int, ...]
        空間の大きさ
    near: int
        何点先までを見るか
    wave: bool
        値が複素数か
    periodic: bool
        端がつながるか

    Returns
    ----------
    None
    """
    marks = {"complex": True} if wave else {}
    spec = default_spec(
        {"s": field(sizes, 2, near=near, periodic=periodic, **marks)},
        {"n": field(sizes, 3, **marks)}, width=8, depth=3
    )
    assert not [issue for issue in validate(spec)
                if issue["severity"] == "error"]
    kind = torch.complex128 if wave else torch.float64
    model = build_model(spec, seed=0).to(kind).eval()
    values = torch.randn(1, 2, *sizes, dtype=kind)

    # 角の点から, 軸ごとに near まで離れた点だけが動く
    moved = values.clone()
    moved[(0, slice(None), *[0] * len(sizes))] += 1
    with torch.no_grad():
        gap = (model(s=moved) - model(s=values)).abs().amax(dim=(0, 1))
    reached = torch.ones(sizes, dtype=torch.bool)
    for axis, size in enumerate(sizes):
        away = torch.arange(size)
        if periodic:
            away = torch.minimum(away, size - away)
        shape = [size if index == axis else 1 for index in range(len(sizes))]
        reached &= (away <= near).reshape(shape)
    assert torch.equal(gap > 0, reached)


@pytest.mark.parametrize("sizes", [(16,), (10, 12), (6, 7, 8)])
def test_same_rule_on_other_sizes(sizes: tuple[int, ...]) -> None:
    """
    学習と違う大きさの格子にも同じ規則が使え, 大きな格子から切り出した所では,
    端から離れた点の値が同じになる. 全ての重みに勾配が届く

    Parameters
    ----------
    sizes: tuple[int, ...]
        学習する格子の大きさ

    Returns
    ----------
    None
    """
    spec = default_spec({"s": field(sizes, near=1)}, {"n": field(sizes)},
                        width=8)
    model = build_model(spec, seed=0).double().eval()
    wide = torch.randn(2, 1, *(2 * size + 1 for size in sizes),
                       dtype=torch.float64)
    cut = wide[(..., *(slice(2, 2 + size) for size in sizes))]
    inside = (..., *(slice(1, size - 1) for size in sizes))
    with torch.no_grad():
        whole = model(s=wide)
        part = model(s=cut)
    assert whole.shape == wide.shape
    shifted = whole[(..., *(slice(2, 2 + size) for size in sizes))]
    torch.testing.assert_close(part[inside], shifted[inside])
    model(s=wide).square().mean().backward()
    assert all(tensor.grad.abs().sum() > 0 for tensor in model.parameters())


def test_ring_moves_together() -> None:
    """
    端がつながる格子では, 入力をずらすと出力も同じだけずれる. 複数の格子を受け
    取り, 書き出したコードも同じ値を出す
    """
    marks = {"near": 2, "periodic": True}
    spec = default_spec(
        {"s": field((8, 9), 2, **marks), "f": field((8, 9), **marks)},
        {"n": field((8, 9), 2, low=0, high=5), "g": field((8, 9))}, width=8
    )
    assert "2 点先まで見る" in spec["description"]
    assert_screen_sentence(spec["description"])
    model = build_model(spec, seed=0).eval()
    batch = {"s": torch.randn(2, 2, 8, 9), "f": torch.randn(2, 1, 8, 9)}
    namespace: dict[str, Any] = {}
    exec(export_python(spec, class_name="Model"), namespace)
    copied = namespace["Model"]().eval()
    copied.load_state_dict(model.state_dict())
    with torch.no_grad():
        result = model(**batch)
        moved = model(**{name: value.roll((3, 5), (2, 3))
                         for name, value in batch.items()})
        same = copied(**batch)
    for name in ("n", "g"):
        torch.testing.assert_close(
            moved[name], result[name].roll((3, 5), (2, 3)), atol=1e-5,
            rtol=1e-5
        )
        torch.testing.assert_close(same[name], result[name])


@pytest.mark.parametrize("inputs, outputs, words", [
    ({"s": field((8,), near=1), "f": field((8,))}, {"n": field((8,))},
     "near か periodic が違います"),
    ({"s": field((8,), near=1, periodic=True), "f": field((8,), near=1)},
     {"n": field((8,))}, "near か periodic が違います"),
    ({"s": field((8,), near=1)}, {"n": {"shape": [2]}}, "n は数の並びです"),
    ({"s": {"shape": [8], "kind": "vector", "near": 1}}, {"n": field((8,))},
     "s は数の並びです"),
    ({"s": field((8,), near=1)}, {"n": field((6,))}, "空間の大きさ"),
    ({"s": field((8,), near=0)}, {"n": field((8,))}, "1 以上の整数"),
    ({"s": field((8,), near=1.5)}, {"n": field((8,))}, "1 以上の整数"),
    ({"s": field((8,), near=True)}, {"n": field((8,))}, "1 以上の整数"),
    ({"s": field((2, 8), near=3, periodic=True)}, {"n": field((2, 8))},
     "3. 以上にしてください"),
])
def test_refused(inputs: dict, outputs: dict, words: str) -> None:
    """
    組めない書き方は, 理由と直し方の文で断る

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    words: str
        エラーの文にある言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=words) as error:
        default_spec(inputs, outputs)
    assert_screen_sentence(str(error.value))
