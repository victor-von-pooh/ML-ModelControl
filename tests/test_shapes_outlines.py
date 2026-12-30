"""
2 つの軸に並ぶ値から平面の形の輪郭を取り出し, DXF のファイルに書く部品のテスト
"""

import math
from pathlib import Path

import numpy as np
import pytest

from ml_modelcontrol.shapes.outlines import (
    Line, Outline, outline_of, thinned
)

# 格子の座標. -1 から 1 を 200 に分ける
LINE = np.linspace(-1, 1, 201)


def read_dxf(path: Path) -> list[tuple[np.ndarray, bool]]:
    """
    DXF の折れ線を読み直す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    lines: list[tuple[np.ndarray, bool]]
        線ごとの, 点の座標と, 閉じているか
    """
    rows = path.read_text(encoding="ascii").splitlines()
    rows = list(zip(map(int, rows[::2]), rows[1::2]))
    assert rows[-1] == (0, "EOF") and (1, "AC1009") in rows
    points: list = []
    closed, name = [], ""
    for code, value in rows[rows.index((2, "ENTITIES")):]:
        if code == 0:
            name = value
            points += [[]] if name == "POLYLINE" else []
        elif name == "POLYLINE" and code == 70:
            closed.append(value == "1")
        elif name == "VERTEX" and code in (10, 20):
            points[-1].append(float(value))
    lines = [(np.array(line).reshape(-1, 2), shut)
             for line, shut in zip(points, closed)]

    return lines


def test_lines_around_forms() -> None:
    """
    外側の線は左回り, 穴の線は右回りで閉じ, まっすぐな所の点を間引いても面積が合
    うことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y = np.meshgrid(LINE, LINE, indexing="ij")
    length = np.sqrt(x ** 2 + y ** 2)
    ring = np.maximum(length - 0.8, 0.3 - length)
    corner = np.sqrt((x - 1) ** 2 + (y - 1) ** 2) - 0.2
    outline = outline_of(np.minimum(ring, corner), [LINE, LINE], solid=True)
    assert outline.is_closed()
    assert outline.areas() == pytest.approx([
        math.pi * 0.64, math.pi * 0.01, -math.pi * 0.09
    ], rel=3e-3)
    assert outline.sizes() == pytest.approx([1.8, 1.8], abs=1e-3)
    assert max(len(line.points) for line in outline.lines) < 150

    # まっすぐな辺は, 両端の角だけになる
    box = outline_of(np.maximum(abs(x) - 0.5, abs(y) - 0.25), [LINE, LINE],
                     solid=True)
    line, = box.lines
    assert len(line.points) <= 8
    assert box.areas() == pytest.approx([0.5], rel=1e-3)
    assert box.length() == pytest.approx(3, rel=1e-2)
    half, = outline_of(x, [LINE, LINE], solid=True).lines
    assert sorted(map(tuple, half.points.round(9).tolist())) == [
        (-1, -1), (-1, 1), (0, -1), (0, 1)
    ]


def test_open_lines_and_missing_values() -> None:
    """
    範囲の端で切れる線は開いたままにし, 値にならない点は外とみなすことを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y = np.meshgrid(LINE, LINE, indexing="ij")
    outline = outline_of(x - y / 2, [LINE, LINE])
    line, = outline.lines
    assert not outline.is_closed() and len(line.points) == 2
    assert outline.length() == pytest.approx(math.hypot(1, 2), rel=1e-6)
    assert len(outline.areas()) == 0

    values = np.full((6, 6), -1.0)
    values[2, 3], values[5, 5] = math.nan, math.inf
    outline = outline_of(values, [np.arange(6.0)] * 2, solid=True)
    assert outline.areas() == pytest.approx([25 - 0.125, -0.5])


def test_thinning_keeps_the_shape() -> None:
    """
    間引いた線が, 元の点から許すずれより離れないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    turn = np.linspace(0, 6, 4_000)
    points = np.stack([turn * np.cos(turn), turn * np.sin(turn)], axis=1)
    line = thinned(points, 0.01)
    assert not line.closed and len(line.points) < 100
    ends = np.interp(turn, turn[[
        int(np.hypot(*(points - point).T).argmin()) for point in line.points
    ]], np.arange(len(line.points)))
    first = np.floor(ends).astype(int).clip(max=len(line.points) - 2)
    way = line.points[first + 1] - line.points[first]
    away = points - line.points[first]
    gaps = abs(way[:, 0] * away[:, 1] - way[:, 1] * away[:, 0])
    assert (gaps / np.hypot(*way.T)).max() <= 0.01 + 1e-9


def test_small_and_large_numbers_are_written(tmp_path: Path) -> None:
    """
    小さい数と大きい数も, 指数を使わずに 10 桁まで書くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    points = np.array([[0, 1.234567891e-7], [12_345_678.25, 0], [-3.5, 1e6]])
    Outline([Line(points, True)]).save_dxf(tmp_path / "a.dxf")
    assert "e" not in (tmp_path / "a.dxf").read_text().replace("Line", "")
    (found, closed), = read_dxf(tmp_path / "a.dxf")
    assert found == pytest.approx(points, rel=1e-9)
    assert closed
