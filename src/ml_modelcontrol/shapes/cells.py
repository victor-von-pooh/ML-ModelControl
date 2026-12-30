# 3 つの軸を持つ配列 (モデルが出す立体や, 材料の置き方を求めた密度の表など) から立
# 体の表面を, 縦と横の 2 つの軸を持つ配列から平面の形の輪郭を取り出す部分
#
# 値は 1 マスの真ん中のものとみなし, 端のマスは外側の面まで同じ値が続くとみなす.
# 立体では, 配列の軸を並びの順に x, y, z にする. 平面の形は, 画像として見たとき
# と同じ向きになるように, 横を x, 縦を下からの y にする
from typing import Optional, Sequence, Union

import numpy as np

from ml_modelcontrol.shapes.outlines import Outline, outline_of
from ml_modelcontrol.shapes.surfaces import Surface, surface_of

# 取り出す形の種類 (立体の表面, 平面の形の輪郭) と, 種類ごとの配列の軸の数
SURFACE, OUTLINE = "surface", "outline"
SIZES = {SURFACE: 3, OUTLINE: 2}

# 細い所のある配列で, 1 マスを分ける数と, 分けた後の軸 1 つの長さの上限. 1 マスか
# 2 マスの棒は, 角が丸くなって大きく細るので, 間の値を比例で補ってから取り出す
FINER, MOST_CELLS = 3, 256

# 取り出した形の体積と, 条件を満たすマスの体積の合計との差がこの割合を超えたら, 分け
# て取り出し直す
UNEVEN = 0.05

# 番号 (分類の結果など) の配列かを調べるときに, 軸ごとに選ぶマスの数
PROBES = 4_096

# 整数を番号とみなす, 値の幅の上限と, 隣も同じ値になる割合の下限. 桁の大きい値
# (Pa で書いた応力など) も, 小数の桁が足りずに全て整数になるが, 幅は広く, 隣とは違
# う値になる
NARROW, LEAST_KEPT = 64, 0.5


class Cells:
    # 式の左右の差が並ぶ配列と, 1 マスの大きさ
    def __init__(
        self, gaps: np.ndarray, relation: str,
        widths: Optional[Sequence[float]] = None
    ):
        # 差の値 (条件を満たす側で負) を保存. 大きな配列でメモリを使い切らないよ
        # うに, 途中の値も 32 bit で持つ
        self.gaps = np.asarray(gaps, dtype=np.float32)
        self.flat = self.gaps.ndim == SIZES[OUTLINE]
        if self.flat:
            self.gaps = self.gaps[::-1].T

        # 比べる記号と, x, y, z の順の 1 マスの大きさを保存
        self.relation = relation
        self.widths = tuple(widths or (1,) * self.gaps.ndim)
        self.axes = self.places(1)

        # 中の詰まった形か (不等号の式か). 番号どうしを == で比べる式 (分類の結果
        # など) も, 等しいマスの集まりを中の詰まった形にする
        self.alike = relation == "==" and is_numbered(
            self.gaps, *neighbors(self.gaps, PROBES)
        )
        self.solid = relation != "==" or self.alike
        self.values = self.signed()

    def signed(self) -> np.ndarray:
        """
        条件を満たすマスで必ず負になる値を返す関数

        差が 0 のマスも条件を満たすが, 面を取り出す部分は, 負の値だけを中とみな
        す

        Parameters
        ----------
        None

        Returns
        ----------
        values: np.ndarray
            マスごとの値
        """
        gaps = self.gaps
        if self.alike or self.solid and not (gaps < 0).any():
            # 差が 0 か, 0 でないかだけで決まる式では, マスの境目を面にする
            values = np.where(gaps == 0, np.float32(-0.5), np.float32(0.5))
        elif not self.solid:
            values = gaps
        elif (gaps == 0).any() and (gaps == np.round(gaps)).all():
            # 0 も条件を満たす整数では, 0 と 1 の真ん中を面にする
            values = gaps - 0.5
        else:
            values = np.where(gaps == 0, -np.finfo(gaps.dtype).tiny, gaps)

        return values

    def is_shaped(self) -> bool:
        """
        形が決まるかを, 面を取り出す前に返す関数

        外側にも 1 マス分を足して取り出すので, 条件を満たすマスと満たさないマス
        の両方があれば, 境目に必ず面ができる

        Parameters
        ----------
        None

        Returns
        ----------
        shaped: bool
            決まるなら True
        """
        inside = self.values < 0
        shaped = bool(inside.any() and not inside.all())

        return shaped

    def places(self, parts: int) -> list[np.ndarray]:
        """
        軸ごとの, 格子の座標を返す関数

        Parameters
        ----------
        parts: int
            1 マスを分ける数

        Returns
        ----------
        axes: list[np.ndarray]
            端の面と, マスの真ん中から次の真ん中までを分けた点の座標
        """
        axes = [
            np.concatenate([[0], np.linspace(
                0.5, size - 0.5, (size - 1) * parts + 1
            ), [size]]) * width
            for size, width in zip(self.gaps.shape, self.widths)
        ]

        return axes

    def grid(self) -> np.ndarray:
        """
        格子の点ごとの値を返す関数

        取り出した形の体積が, 条件を満たすマスの合計と違うときは, 1 マスを分けた
        格子に替える

        Parameters
        ----------
        None

        Returns
        ----------
        values: np.ndarray
            軸ごとに並ぶ値. 条件を満たす側で負になる
        """
        values = np.pad(self.values, 1, mode="edge")

        # 平面の形では, 細い所も元の幅のまま取り出せるので分けない
        fine = not self.flat and max(self.values.shape) * FINER <= MOST_CELLS
        if fine and abs(self.share(self.extracted(values)) - 1) > UNEVEN:
            values = self.values
            for axis in range(values.ndim):
                values = finer(values, axis)
            values = np.pad(values, 1, mode="edge")
            self.axes = self.places(FINER)

        return values

    def extracted(self, values: np.ndarray) -> Union[Surface, Outline]:
        """
        格子の点ごとの値から, 面か輪郭を取り出す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値 (grid の結果)

        Returns
        ----------
        found: Union[Surface, Outline]
            取り出した面か輪郭
        """
        take = outline_of if self.flat else surface_of
        found = take(values, self.axes, self.solid)

        return found

    def share(self, found: Union[Surface, Outline]) -> float:
        """
        取り出した形の体積か面積の, 条件を満たすマスの合計に対する割合を返す関数

        Parameters
        ----------
        found: Union[Surface, Outline]
            取り出した面か輪郭

        Returns
        ----------
        share: float
            割合 (面や線だけの式と, 条件を満たすマスが無いときは 1)
        """
        size = float((self.values < 0).sum() * np.prod(self.widths))
        if not self.solid or not size:
            return 1.0
        share = (float(found.areas().sum()) if self.flat
                 else found.volume()) / size

        return share


def neighbors(
    values: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    乱数で選んだマスと, その隣のマスの値を返す関数

    Parameters
    ----------
    values: np.ndarray
        マスごとの値
    count: int
        軸ごとに選ぶマスの数

    Returns
    ----------
    pairs: tuple[np.ndarray, np.ndarray]
        選んだマスの値と, どれか 1 つの軸で次のマスの値
    """
    draws = np.random.default_rng(0)
    first, second = [], []
    for axis in np.eye(values.ndim, dtype=int):
        places = draws.integers(0, values.shape - axis, (count, values.ndim))
        first.append(values[tuple(places.T)])
        second.append(values[tuple((places + axis).T)])
    pairs = np.concatenate(first), np.concatenate(second)

    return pairs


def is_numbered(
    gaps: np.ndarray, first: np.ndarray, second: np.ndarray
) -> bool:
    """
    比べる値の差が, 場所ごとに決まる番号 (分類の結果など) の差かを返す関数

    Parameters
    ----------
    gaps: np.ndarray
        左と右の差
    first: np.ndarray
        隣どうしを比べる, 選んだ点の差
    second: np.ndarray
        選んだ点の隣の差

    Returns
    ----------
    numbered: bool
        全ての値が整数で, 値の幅が狭いか, 隣も同じ値なら True (値にならない所
        があれば False)
    """
    if not (gaps == np.round(gaps)).all():
        return False

    # 外側を 0 にした応力のように, 1 つの値だけが広く続くこともあるので, 割合は値
    # の種類ごとに求めて平均する
    kinds = np.unique(first, return_inverse=True)[1]
    shares = np.bincount(kinds, first == second) / np.bincount(kinds)
    numbered = bool(np.ptp(gaps) <= NARROW or shares.mean() >= LEAST_KEPT)

    return numbered


def finer(values: np.ndarray, axis: int) -> np.ndarray:
    """
    隣どうしの値の間を, 比例で補う関数

    Parameters
    ----------
    values: np.ndarray
        マスごとの値
    axis: int
        補う軸

    Returns
    ----------
    joined: np.ndarray
        補った値
    """
    values = np.moveaxis(values, axis, 0)
    first, last = values[:-1], values[1:]

    # 元の値はそのまま使う (隣が値にならないマスでも, 値が消えないように)
    parts = [first, *(first + (last - first) * part / FINER
                      for part in range(1, FINER))]
    joined = np.stack(parts, axis=1).reshape(-1, *values.shape[1:])
    joined = np.moveaxis(np.concatenate([joined, values[-1:]]), 0, axis)

    return joined
