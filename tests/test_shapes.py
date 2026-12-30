"""
1 件の配列から立体か平面の形を取り出し, STL か DXF のファイルに書く部品のテスト. 書
いたファイルを読み直し, 体積や面積と範囲を, 条件を満たすマスから決まる値と比べる
"""

import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from ml_modelcontrol.shapes import Outline, Surface, cells, shape, shape_of
from ml_modelcontrol.shapes.surfaces import RECORD
from test_screen_text import assert_screen_sentence
from test_shapes_outlines import read_dxf

# 立体と平面の形の書き方
SOLID = {"form": "surface", "relation": ">="}
PLATE = {"form": "outline", "relation": ">="}


def block(*ranges: tuple[int, int], size: tuple[int, ...]) -> np.ndarray:
    """
    決めた範囲のマスだけが 1 の配列を作る関数

    Parameters
    ----------
    ranges: tuple[int, int]
        軸ごとの, 始めと終わりの番号
    size: tuple[int, ...]
        配列の大きさ

    Returns
    ----------
    values: np.ndarray
        0 と 1 の配列
    """
    values = np.zeros(size)
    values[tuple(slice(*part) for part in ranges)] = 1

    return values


def read_stl(path: Path) -> tuple[float, np.ndarray]:
    """
    STL が囲む体積と, 頂点の範囲を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    shape: tuple[float, np.ndarray]
        体積と, x, y, z の最小と最大
    """
    held = path.read_bytes()
    corners = np.frombuffer(held[84:], RECORD)["corners"].astype(float)
    crosses = np.cross(corners[:, 1] - corners[:, 0],
                       corners[:, 2] - corners[:, 0])
    volume = float((corners[:, 0] * crosses).sum() / 6)
    points = corners.reshape(-1, 3)
    ends = np.stack([points.min(axis=0), points.max(axis=0)])

    return volume, ends


def test_solid_is_written(tmp_path: Path) -> None:
    """
    3 つの軸の配列が, 1 マスの大きさを掛けた立体の STL になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    values = block((2, 10), (0, 16), (5, 15), size=(12, 16, 20))
    made = shape_of(0.5 - values[None], {**SOLID, "cell": [1, 2, 2.5]})
    assert isinstance(made.found, Surface) and made.suffix == ".stl"
    made.save(tmp_path / "a.stl")
    volume, ends = read_stl(tmp_path / "a.stl")

    # 角と辺が丸くなる分だけ小さい
    assert volume == pytest.approx(8 * 32 * 25, rel=0.04)
    assert ends == pytest.approx(
        np.array([[2, 0, 12.5], [10, 32, 37.5]]), abs=0.1
    )
    assert made.sentences[0].startswith(
        "x の長さ 8、y の長さ 32、z の長さ 25、体積 6,"
    )
    assert made.sentences[1:] == [
        "配列の 3 つの軸 (12 x 16 x 20) を、並びの順に x、y、z にしました。1 マス"
        "の大きさは 1 x 2 x 2.5 です。",
        "形が配列の端まで届いているので、端を平らな面でふさぎました。",
        "STL には単位が無く、1 を 1 mm として開くソフトが多いので、開いた後に大き"
        "さを確認してください。"
    ]


def test_outline_keeps_its_direction(tmp_path: Path) -> None:
    """
    2 つの軸の配列が, 画像と同じ向きの DXF になり, 穴の線も残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像の左上に寄せた四角と, その中の穴
    values = block((1, 9), (2, 14), size=(20, 30))
    values[3:7, 5:9] = 0
    made = shape_of(0.5 - values, {**PLATE, "cell": [2, 2]})
    assert isinstance(made.found, Outline) and made.suffix == ".dxf"
    made.save(tmp_path / "a.dxf")
    lines = read_dxf(tmp_path / "a.dxf")
    assert [closed for _, closed in lines] == [True, True]
    outer = max((points for points, _ in lines), key=np.ptp)
    assert outer.min(axis=0) == pytest.approx([4, 22])
    assert outer.max(axis=0) == pytest.approx([28, 38])
    assert made.sentences[0].startswith("横 24、縦 16、面積 3")
    assert made.sentences[0].endswith(
        "の形です。閉じた線は 2 本で、そのうち穴の線は 1 本です。"
    )
    assert "配列 (縦 20 x 横 30) を画像と同じ向きに置き" in made.sentences[1]


@pytest.mark.parametrize("relation, sign", [
    (">=", -1), (">", -1), ("<=", 1), ("<", 1)
])
def test_empty_shapes_are_told(relation: str, sign: int) -> None:
    """
    形が決まらない件では, ファイルを作らずに, 比べた値の範囲を伝えることを確認する
    関数

    Parameters
    ----------
    relation: str
        比べる記号
    sign: int
        左から右を引いた値を, 差の値にするときに掛ける符号

    Returns
    ----------
    None
    """
    gaps = np.linspace(0.1, 0.4, 24).reshape(4, 6)
    low, high = sorted((sign * 0.1, sign * 0.4))
    with pytest.raises(ValueError, match=re.escape(
        f"条件を満たすマスがありません (左から右を引いた値は {low} から {high} です)。"
        "ファイルは作れません。"
    )):
        shape_of(gaps, {**PLATE, "relation": relation})
    with pytest.raises(ValueError, match="全てのマスが条件を満たすので"):
        shape_of(-gaps, {**PLATE, "relation": relation})


def test_empty_ranges_are_told() -> None:
    """
    範囲を分けた点の値で形が決まらないときも, 理由を伝えることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hint = {**PLATE, "axes": [{"name": name, "low": 0, "high": 1}
                              for name in "xy"]}
    for values, words in (
        (np.ones((5, 6)), "条件を満たす点がありません (左から右を引いた値は -1 "),
        (-np.ones((5, 6)), "範囲の全ての点が条件を満たすので、形が決まりませ"),
        (np.full((5, 6), math.nan), "どの点でも値になりませんでした。")
    ):
        with pytest.raises(ValueError) as caught:
            shape_of(values, hint)
        assert str(caught.value).startswith(words)


def test_missing_and_even_values_are_told() -> None:
    """
    値にならない配列と, 等しい所の無い == の式の理由を伝えることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="どのマスでも値になりませんでした"):
        shape_of(np.full((4, 4), math.nan), PLATE)
    with pytest.raises(ValueError, match="値が等しくなる所がありません"):
        shape_of(np.linspace(0.1, 1, 16).reshape(4, 4),
                 {**PLATE, "relation": "=="})


@pytest.mark.parametrize("size, hint, words", [
    ((2, 8, 8), PLATE, "1 件の値の形が 2 x 8 x 8 なので、平面の形にできません"),
    ((8, 8), SOLID, "長さが 2 以上の軸が 3 つ必要です"),
    ((1, 8, 8), SOLID, "1 件の値の形が 1 x 8 x 8 なので、立体にできません"),
    ((), SOLID, "1 件の値の形が 1 なので")
])
def test_other_sizes_are_refused(
    size: tuple[int, ...], hint: dict, words: str
) -> None:
    """
    軸の数が合わない値を, 理由を伝えて断ることを確認する関数

    Parameters
    ----------
    size: tuple[int, ...]
        値の形
    hint: dict
        形の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=re.escape(words)):
        shape_of(np.zeros(size), hint)


def test_large_values_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    メモリが足りなくなる大きさの配列を, 計算の前に断ることを確認する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        上限を小さくするもの

    Returns
    ----------
    None
    """
    monkeypatch.setattr(shape, "MOST_VALUES", 900)
    with pytest.raises(ValueError, match="1 件の値が 960 個 "):
        shape_of(np.zeros((8, 10, 12)), SOLID)


def test_notes_before_use() -> None:
    """
    離れた塊, 中の空洞, 細い所, 値にならないマス, 切れた面を伝えることを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 中が空の箱と, 離れた細い棒
    values = block((2, 14), (2, 14), (2, 14), size=(30, 16, 16))
    values[5:11, 5:11, 5:11] = 0
    values[20:22, 7:8, 2:14] = 1
    gaps = 0.5 - values
    gaps[0, 0, 0] = math.nan
    told = "".join(shape_of(gaps, SOLID).sentences)
    assert "つながっていない 2 個の塊に分かれています (一番大きな塊は、" in told
    assert "外からふさがった空洞が、中に 1 個あります。" in told
    assert "値にならないマスが 1 個あり、外とみなしました。" in told
    assert "端を平らな面で" not in told

    # 1 マスの棒だけの形
    values = block((2, 28), (7, 8), (7, 8), size=(30, 16, 16))
    told = "".join(shape_of(0.5 - values, SOLID).sentences)
    assert "幅が 1 マスか 2 マスの所は細くなり、体積は条件を満たすマスの" in told

    # 値が続けて変わる == の式は, 端で切れた面か線
    slope = np.arange(8.0) - 3.3
    told = shape_of(np.broadcast_to(slope, (6, 7, 8)),
                    {**SOLID, "relation": "=="}).sentences
    assert told[0].startswith(
        "x の長さ 5.5、y の長さ 6.5、z の長さ 0、表面積 35.75 の面です。"
    )
    assert "面が配列の端で切れていて、閉じた立体になっていません。" in told
    told = shape_of(np.broadcast_to(slope, (6, 8)),
                    {**PLATE, "relation": "=="}).sentences
    assert told[0] == ("横 0、縦 6、線の長さの合計 6 の形です。線は 1 本です。")
    assert "線が配列の端で切れていて、閉じた形になっていません。" in told


def test_points_keep_the_range(tmp_path: Path) -> None:
    """
    範囲を分けた点の値からは, 範囲のとおりの座標と大きさの形を取り出すことを確認す
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # x が 1.5, y が -1, 高さが 4 を真ん中とする, 半径 0.8 の玉
    lines = [np.linspace(*ends) for ends in (
        (0, 3, 31), (-2, 0, 21), (3, 5, 41)
    )]
    x, y, z = np.meshgrid(*lines, indexing="ij")
    gaps = np.sqrt((x - 1.5) ** 2 + (y + 1) ** 2 + (z - 4) ** 2) - 0.8
    axes = [{"name": name, "low": low, "high": high, "count": count}
            for name, low, high, count in (
                ("x", 0, 3, 31), ("y", -2, 0, 21), ("高さ", 3, 5, 41)
            )]
    made = shape_of(gaps, {"form": "surface", "relation": "<=", "axes": axes})
    made.save(tmp_path / "a.stl")
    volume, ends = read_stl(tmp_path / "a.stl")
    assert volume == pytest.approx(4 / 3 * math.pi * 0.8 ** 3, rel=0.02)
    assert ends == pytest.approx(
        np.array([[0.7, -1.8, 3.2], [2.3, -0.2, 4.8]]), abs=0.01
    )
    assert made.sentences[1:-1] == [
        "x が 0 から 3、y が -2 から 0、z (高さ) が 3 から 5 の範囲を調べました。"
        "1 マスの大きさは 0.1 x 0.1 x 0.05 です。"
    ]

    # 平面の形は, 始めの軸が横になり, 上下を逆にしない. 端に届く形も伝える
    made = shape_of(x[:, :, 0] - 1 - y[:, :, 0] / 2, {
        "form": "outline", "relation": "<=", "axes": axes[:2]
    })
    assert made.found.areas().sum() == pytest.approx(1)
    corners = np.concatenate([line.points for line in made.found.lines])
    assert corners.max(axis=0) == pytest.approx([1, 0])
    assert corners[corners[:, 0] > 0.9][:, 1].min() > -0.3
    assert "形が範囲の端まで届いているので、端を直線で閉じました。" in (
        made.sentences
    )


def test_numbered_cells_are_filled() -> None:
    """
    番号どうしを == で比べる配列は, 等しいマスの集まりを中の詰まった形にすることを
    確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    numbers = np.zeros((20, 20), dtype=int)
    numbers[4:12, 6:16] = 2
    numbers[14:18, 2:18] = 1
    made = shape_of(numbers - 2, {**PLATE, "relation": "=="})
    assert made.found.areas() == pytest.approx([80], rel=0.03)
    assert "等しいマスの集まりを、中を塗った形にしています。" in (
        made.sentences[1]
    )


@pytest.mark.parametrize("low, high, width", [
    # 外が 1, 中が -1 か -3. どちらも境目は, 値が 0 になる所
    (-1, 1, 10), (-3, 1, 10.5),
    # 中が 0 (3 個以上, のように等しいときも条件を満たす数)
    (0, 1, 10)
])
def test_whole_numbers_keep_the_size(
    low: int, high: int, width: float
) -> None:
    """
    整数だけの配列でも, 形の大きさが, 値の変わる所と合うことを確認する関数

    Parameters
    ----------
    low: int
        条件を満たすマスの値
    high: int
        ほかのマスの値
    width: float
        取り出した形の幅

    Returns
    ----------
    None
    """
    values = high + (low - high) * block((5, 15), (5, 15), size=(20, 20))
    made = shape_of(values, {**PLATE, "relation": "<="})
    assert made.found.sizes() == pytest.approx([width, width])


def test_sentences_are_for_the_screen() -> None:
    """
    どの文も, 画面の句読点の決まりに合うことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for size, hint in (((12, 14, 16), SOLID), ((14, 16), PLATE)):
        for relation in ("==", ">=", "<="):
            values = np.random.default_rng(0).normal(size=size)
            values.flat[0] = math.nan
            made = shape_of(values, {**hint, "relation": relation})
            for sentence in made.sentences:
                assert_screen_sentence(sentence)


def test_cells_beside_missing_values() -> None:
    """
    値にならないマスの隣のマスは, 間を補っても元の値のままであることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = np.array([[[1.0, 4.0, math.nan, 2.0]]])
    assert cells.finer(values, 2)[0, 0] == pytest.approx([
        1, 2, 3, 4, math.nan, math.nan, math.nan, math.nan, math.nan, 2
    ], nan_ok=True)


def test_torch_is_not_loaded() -> None:
    """
    形を取り出すだけなら PyTorch を読まないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = ("import sys, ml_modelcontrol.shapes\n"
            "assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
