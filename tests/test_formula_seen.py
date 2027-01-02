from typing import Callable

import pytest
import torch

from ml_modelcontrol import build_model, compare_seen, measure_seen, validate


def rays(count: int, generator: torch.Generator) -> torch.Tensor:
    """
    向きから受ける電波にノイズを足した, 複素数の値を返す関数

    Parameters
    ----------
    count: int
        件数
    generator: torch.Generator
        乱数の生成器

    Returns
    ----------
    values: torch.Tensor
        形 (件数, 8) の値
    """
    angles = torch.rand(count, 1, generator=generator) * 2 - 1
    turns = torch.pi * torch.sin(angles) * torch.arange(8)
    noise = torch.randn(count, 8, 2, generator=generator) * 0.1

    return torch.polar(torch.ones_like(turns), turns) + (
        torch.view_as_complex(noise)
    )


# 1 件の値の作り方
MAKERS = {
    "電波": rays,
    "ノイズ": lambda count, generator: torch.randn(
        count, 16, generator=generator
    ),
    "画像": lambda count, generator: torch.rand(
        count, 1, 8, 8, generator=generator
    ),
    "離れた値": lambda count, generator: 300 + torch.randn(
        count, 4, generator=generator
    ),
    "1 つの数": lambda count, generator: 1 + torch.rand(
        count, generator=generator
    ),
}


@pytest.mark.parametrize("make", MAKERS.values(), ids=list(MAKERS))
def test_new_items_are_inside_and_other_units_are_outside(
    make: Callable[[int, torch.Generator], torch.Tensor]
) -> None:
    """
    同じ作り方の新しい 1 万件は範囲の外とほとんど言われず, 単位が 10 倍違う値は
    必ず言われることを確かめる関数

    Parameters
    ----------
    make: Callable[[int, torch.Generator], torch.Tensor]
        値の作り方

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    seen = measure_seen(make(128, generator) for _ in range(8))
    assert seen["count"] == 1024
    values = make(10_000, generator)
    gap = compare_seen(seen, values)
    assert gap.outside.shape == gap.ratios.shape == (10_000,)
    assert gap.outside.double().mean() < 0.002 and gap.shift is None

    # 単位が違う値は1 件ずつでも, 全体としても見分ける
    for scale in (10, 0.1, 1000):
        gap = compare_seen(seen, values * scale)
        assert gap.outside.all()
        assert gap.shift == pytest.approx(scale, rel=0.1)


def test_sizes_over_many_digits_are_compared_together() -> None:
    """
    1 件の大きさが何桁もばらつく課題では, 1 件ずつでは外れたと言えない単位の違
    いを, 渡した件の全体の大きさで見分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    values = torch.exp(2 * torch.randn(2048, 1, generator=generator))
    seen = measure_seen([values[:1024]])
    others = values[1024:] * 0.1
    assert compare_seen(seen, others).outside.double().mean() < 0.1
    assert compare_seen(seen, others).shift == pytest.approx(0.1, rel=0.3)

    # 数件では, たまたま小さい件が集まったのと区別できないので言わない
    assert compare_seen(seen, others[:7]).shift is None


def test_same_values_have_a_margin() -> None:
    """
    学習で見た値がどれも同じでも, 近い値は外と言わないことと, 全て 0 のときに倍
    率が無限大にならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    seen = measure_seen([torch.full((4, 3), 5.0)])
    values = torch.tensor([[5.4], [4.6], [5.6], [4.4]]).expand(4, 3)
    assert compare_seen(seen, values).outside.tolist() == [
        False, False, True, True
    ]
    seen = measure_seen([torch.zeros(4, 3)])
    gap = compare_seen(seen, torch.tensor([0.0, 1.0]).repeat(8))
    assert gap.outside.tolist() == [False, True] * 8
    assert gap.ratios.tolist() == [1] * 16 and gap.shift is None


@pytest.mark.parametrize("batches, words", [
    ([], "1 件以上渡して"), ([torch.zeros(0, 3)], "1 件以上を並べて"),
    ([torch.tensor(1.0)], "1 件以上を並べて"),
    ([torch.tensor([1.0, torch.nan])], "空か無限大"),
])
def test_unmeasurable_values_are_told(
    batches: list[torch.Tensor], words: str
) -> None:
    """
    範囲を測れない値を渡したら, 理由を伝えて止まることを確かめる関数

    Parameters
    ----------
    batches: list[torch.Tensor]
        渡す値
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=words):
        measure_seen(batches)


@pytest.mark.parametrize("source", [{}, {"source": "電波"}])
def test_measured_values_are_given_to_a_name_in_the_middle(
    source: dict
) -> None:
    """
    式の途中の名前の代わりに, 測った値を渡して計算できることを確かめる関数

    Parameters
    ----------
    source: dict
        ファイルで渡すときの, 読み方を借りるデータの名前

    Returns
    ----------
    None
    """
    waves = rays(6, torch.Generator().manual_seed(0))
    spec = {
        "format_version": 4, "name": "受けた強さ",
        "formula": "sum(abs(波)^2, dim=1)",
        "inputs": {"波": {"shape": [2, 8], "dtype": "complex64",
                         "seen": measure_seen([waves]), **source}},
        "needs": [], "outputs": {"value": {"shape": [2], "dtype": "float32"}}
    }
    assert not validate(spec)
    torch.testing.assert_close(build_model(spec)(waves),
                               waves.abs().square().sum(dim=1))
