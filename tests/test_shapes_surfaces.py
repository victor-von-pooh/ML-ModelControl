"""
格子の点ごとの値から面を取り出し, STL のファイルに書く部品のテスト
"""

import math
from pathlib import Path

import numpy as np
import pytest

from ml_modelcontrol.shapes.surfaces import (
    HEADER, RECORD, Surface, surface_of
)

# 座標の範囲と, 軸 1 つの点の数
LINE = np.linspace(-1, 1, 65)

# 球の半径と, 輪の中心の線の半径と太さの半径
BALL, RING, TUBE = 0.7, 0.6, 0.25


def grid(*axes: np.ndarray) -> list[np.ndarray]:
    """
    格子の点ごとの座標を作る関数

    Parameters
    ----------
    axes: np.ndarray
        軸ごとの座標 (書かなければ, 3 つとも -1 から 1)

    Returns
    ----------
    places: list[np.ndarray]
        x, y, z の値
    """
    places = np.meshgrid(*(axes or [LINE] * 3), indexing="ij")

    return places


def ball() -> np.ndarray:
    """
    球の表面で 0 になり, 中で負になる値を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    values: np.ndarray
        格子の点ごとの値
    """
    values = np.sqrt(sum(place ** 2 for place in grid())) - BALL

    return values


def shared_edges(surface: Surface) -> np.ndarray:
    """
    辺ごとに, その辺を持つ三角形の数を数える関数

    Parameters
    ----------
    surface: Surface
        取り出した面

    Returns
    ----------
    counts: np.ndarray
        辺ごとの三角形の数
    """
    pairs = np.concatenate([
        surface.faces[:, [0, 1]], surface.faces[:, [1, 2]],
        surface.faces[:, [2, 0]]
    ])
    counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)[1]

    return counts


def test_ball_has_true_volume_and_area() -> None:
    """
    球の体積と表面積が, 正しい値と 0.3% 以内で合うことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    surface = surface_of(ball(), [LINE] * 3)
    assert surface.volume() == pytest.approx(
        4 / 3 * math.pi * BALL ** 3, rel=3e-3
    )
    assert surface.area() == pytest.approx(4 * math.pi * BALL ** 2, rel=3e-3)
    assert surface.is_closed()
    assert (shared_edges(surface) == 2).all()

    # 頂点は球の上にあり, 法線は外を向く
    lengths = np.linalg.norm(surface.points, axis=1)
    assert lengths == pytest.approx(np.full(len(lengths), BALL), abs=2e-3)
    middles = surface.corners().mean(axis=1)
    assert ((middles * surface.normals()).sum(axis=1) > 0).all()


def test_ring_keeps_its_hole() -> None:
    """
    穴のある輪の体積と表面積が合い, 穴がふさがらないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y, z = grid()
    values = np.hypot(np.hypot(x, y) - RING, z) - TUBE
    surface = surface_of(values, [LINE] * 3)
    assert surface.volume() == pytest.approx(
        2 * math.pi ** 2 * RING * TUBE ** 2, rel=1e-2
    )
    assert surface.area() == pytest.approx(
        4 * math.pi ** 2 * RING * TUBE, rel=1e-2
    )

    # 頂点 - 辺 + 三角形の数は, 穴の無い形では 2, 穴が 1 つの形では 0
    edges = len(shared_edges(surface))
    assert len(surface.points) - edges + len(surface.faces) == 0


def test_axes_give_the_size() -> None:
    """
    軸ごとに範囲と点の数が違っても, 座標のままの大きさになることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = [np.linspace(0, 20, 50), np.linspace(-3, 3, 60),
            np.linspace(100, 110, 70)]
    x, y, z = grid(*axes)
    values = ((x - 9) / 8) ** 2 + (y / 2) ** 2 + ((z - 105) / 4) ** 2 - 1
    surface = surface_of(values, axes)
    assert surface.volume() == pytest.approx(
        4 / 3 * math.pi * 8 * 2 * 4, rel=1e-2
    )
    assert surface.points.min(axis=0) == pytest.approx([1, -2, 101], abs=0.1)
    assert surface.points.max(axis=0) == pytest.approx([17, 2, 109], abs=0.1)


def test_reversed_values_still_face_outward() -> None:
    """
    中で正になる式でも, 閉じた面なら表が外を向くことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    surface = surface_of(-ball(), [LINE] * 3)
    assert surface.volume() == pytest.approx(
        4 / 3 * math.pi * BALL ** 3, rel=3e-3
    )

    # 中の詰まった立体としては, 球をくり抜いた箱
    block = surface_of(-ball(), [LINE] * 3, solid=True)
    assert block.is_closed()
    assert block.volume() == pytest.approx(
        8 - 4 / 3 * math.pi * BALL ** 3, rel=3e-3
    )


def test_ends_are_open_or_filled() -> None:
    """
    範囲の端で切れた面は開いたままで, 立体としては端の面でふさがることを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, _, z = grid()
    values = np.maximum(np.abs(x) - 0.5, z - 0.31)
    assert not surface_of(values, [LINE] * 3).is_closed()
    block = surface_of(values, [LINE] * 3, solid=True)
    assert block.is_closed()
    assert (shared_edges(block) == 2).all()
    assert block.volume() == pytest.approx(1 * 2 * 1.31, rel=5e-3)

    # 端の面は, 範囲の端の座標に平らに置く
    assert block.points[:, 1].min() == -1 and block.points[:, 1].max() == 1
    assert block.points[:, 2].min() == -1

    # 範囲の全てが中なら, 範囲と同じ大きさの箱
    whole = surface_of(np.full((9, 9, 9), -1.0), [LINE[::8]] * 3, solid=True)
    assert whole.is_closed()
    assert whole.volume() == pytest.approx(8, rel=5e-2)


def test_close_sheets_stay_apart() -> None:
    """
    2 枚の面が 1 つのマスを通っても, くっつかないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 角だけで隣り合う 2 つの点の周りの, 8 つの頂点を持つ小さい面が 2 つ
    values = np.ones((4, 4, 4))
    values[1, 1, 1] = values[2, 2, 2] = -1
    surface = surface_of(values, [np.arange(4.0)] * 3)
    assert surface.is_closed()
    assert (shared_edges(surface) == 2).all()
    assert len(surface.points) == 16
    assert len(surface.faces) == 24

    # 面が何度も近づく形 (ジャイロイド) でも, どの辺も三角形は 2 枚
    x, y, z = (8 * place for place in grid())
    values = (np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z)
              + np.sin(z) * np.cos(x))
    surface = surface_of(values, [LINE] * 3, solid=True)
    assert surface.is_closed()
    assert (shared_edges(surface) == 2).all()


def test_pieces_are_counted() -> None:
    """
    離れた塊と, 中の空洞を, 体積で見分けることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y, z = grid()
    near = np.sqrt((x + 0.5) ** 2 + y ** 2 + z ** 2)
    far = np.sqrt((x - 0.6) ** 2 + y ** 2 + z ** 2)

    # 中が空の球と, 離れた小さい球
    values = np.minimum(np.maximum(near - 0.4, 0.2 - near), far - 0.3)
    volumes = surface_of(values, [LINE] * 3, solid=True).pieces()
    assert volumes == pytest.approx([
        4 / 3 * math.pi * 0.4 ** 3, 4 / 3 * math.pi * 0.3 ** 3,
        -4 / 3 * math.pi * 0.2 ** 3
    ], rel=0.03)
    assert len(surface_of(ball(), [LINE] * 3).pieces()) == 1

    # 一筆書きのように長くつながった塊も 1 つと数える
    noise = np.random.default_rng(0).normal(size=(40, 40, 40))
    surface = surface_of(noise, [np.arange(40)] * 3, solid=True)
    volumes = surface.pieces()
    assert volumes.sum() == pytest.approx(surface.volume())
    assert 1 < len(volumes) < 2_000 and volumes[0] > 0.9 * surface.volume()


def test_noise_has_no_holes() -> None:
    """
    でたらめな値から取り出した面にも, 穴が開かないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = np.random.default_rng(0).normal(size=(20, 21, 22))
    axes = [np.arange(float(size)) for size in values.shape]
    surface = surface_of(values, axes, solid=True)
    assert surface.is_closed()
    assert surface.volume() > 0


def test_missing_values_are_outside() -> None:
    """
    値にならない点と無限大の点を外とみなし, 頂点が必ず数になることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y, z = grid()
    with np.errstate(invalid="ignore"):
        values = np.abs(z) - np.sqrt(BALL ** 2 - x ** 2 - y ** 2)
    values[:, :, 0] = np.inf
    assert np.isnan(values).any()
    surface = surface_of(values, [LINE] * 3)
    assert np.isfinite(surface.points).all()
    assert surface.is_closed()
    assert surface.volume() == pytest.approx(
        4 / 3 * math.pi * BALL ** 3, rel=3e-2
    )


def test_no_surface_gives_no_triangles(tmp_path: Path) -> None:
    """
    面が無ければ, 三角形が 0 枚の面とファイルになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    surface = surface_of(np.ones((5, 5, 5)), [LINE[::16]] * 3, solid=True)
    assert surface.faces.shape == (0, 3)
    assert surface.area() == surface.volume() == 0
    surface.save_stl(tmp_path / "empty.stl")
    assert (tmp_path / "empty.stl").stat().st_size == 84


def test_stl_holds_the_same_shape(tmp_path: Path) -> None:
    """
    書いた STL を読み直すと, 同じ体積と, 長さ 1 の外向きの法線になることを確認す
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    surface = surface_of(ball(), [LINE] * 3)
    surface.save_stl(tmp_path / "ball.stl")
    held = (tmp_path / "ball.stl").read_bytes()
    assert held.startswith(HEADER) and not held.startswith(b"solid")
    assert int.from_bytes(held[80:84], "little") == len(surface.faces)
    assert len(held) == 84 + 50 * len(surface.faces)

    records = np.frombuffer(held[84:], RECORD)
    corners = records["corners"].astype(float)
    crosses = np.cross(corners[:, 1] - corners[:, 0],
                       corners[:, 2] - corners[:, 0])
    volume = (corners[:, 0] * crosses).sum() / 6
    assert volume == pytest.approx(surface.volume(), rel=1e-5)
    lengths = np.linalg.norm(records["normal"], axis=1)
    assert lengths == pytest.approx(np.ones(len(lengths)), abs=1e-5)
    assert ((records["normal"] * crosses).sum(axis=1) > 0).all()


@pytest.mark.parametrize("values, axes", [
    (np.ones((5, 5)), [LINE[:5]] * 2),
    (np.ones((5, 5, 5)), [LINE[:5], LINE[:5], LINE[:4]]),
    (np.ones((5, 5, 1)), [LINE[:5], LINE[:5], LINE[:1]])
])
def test_wrong_shapes_are_refused(values: np.ndarray, axes: list) -> None:
    """
    軸の数や点の数が合わない値を断ることを確認する関数

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値
    axes: list
        軸ごとの座標

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="3 つの軸の座標"):
        surface_of(values, axes)
