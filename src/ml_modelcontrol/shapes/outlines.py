# 平面の形の輪郭を, 2 つの軸に並ぶ値から取り出し, DXF (図面) のファイルに書く部分
from pathlib import Path
from typing import NamedTuple, Sequence, Union

from contourpy import LineType, contour_generator
import numpy as np

# まっすぐ並ぶ点を間引くときに許すずれ (1 マスの幅の何倍か)
ROOM = 0.05


class Line(NamedTuple):
    # 折れ線 1 本の, (点の数, 2) の座標と, 終わりの点から始めの点につながるか
    points: np.ndarray
    closed: bool


class Outline:
    # 折れ線の集まりで表した輪郭
    def __init__(self, lines: Sequence[Line]):
        # 線を保存. 中を囲む線は左回り, 穴の線は右回り
        self.lines = list(lines)

    def is_closed(self) -> bool:
        """
        全ての線が閉じているかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        closed: bool
            閉じていれば True
        """
        closed = all(line.closed for line in self.lines)

        return closed

    def areas(self) -> np.ndarray:
        """
        閉じた線ごとの, 囲む面積を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        areas: np.ndarray
            線ごとの面積 (大きい順). 穴の線では負
        """
        areas = []
        for line in self.lines:
            if line.closed:
                (x, y), (right, up) = line.points.T, np.roll(
                    line.points, -1, axis=0
                ).T
                areas.append(float((x * up - right * y).sum()) / 2)
        areas = np.sort(np.array(areas, dtype=float))[::-1]

        return areas

    def length(self) -> float:
        """
        全ての線の長さの合計を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        length: float
            合計
        """
        length = 0.0
        for points, closed in self.lines:
            ends = points[:1] if closed else points[:0]
            steps = np.diff(np.concatenate([points, ends]), axis=0)
            length += float(np.hypot(*steps.T).sum())

        return length

    def sizes(self) -> np.ndarray:
        """
        全ての線が入る四角の, 横と縦の長さを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        sizes: np.ndarray
            x と y の長さ
        """
        points = np.concatenate([line.points for line in self.lines])
        sizes = points.max(axis=0) - points.min(axis=0)

        return sizes

    def save_dxf(self, path: Union[str, Path]) -> None:
        """
        線を DXF のファイルに書く関数

        どの CAD や加工機でも開けるように, 一番古い書き方 (R12) の折れ線にする.
        この書き方には単位を書く所が無いので, 1 が 1 mm であることは注釈に書く

        Parameters
        ----------
        path: Union[str, Path]
            書くファイルのパス

        Returns
        ----------
        None
        """
        points = np.concatenate([line.points for line in self.lines])
        rows = [(999, "1 unit = 1 mm"), (0, "SECTION"), (2, "HEADER"),
                (9, "$ACADVER"), (1, "AC1009")]
        for name, corner in (("$EXTMIN", points.min(axis=0)),
                             ("$EXTMAX", points.max(axis=0))):
            rows += [(9, name), *placed(corner)]
        rows += [(0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES")]
        for line in self.lines:
            rows += [(0, "POLYLINE"), (8, "0"), (66, 1), *placed((0, 0)),
                     (70, int(line.closed))]
            for point in line.points:
                rows += [(0, "VERTEX"), (8, "0"), *placed(point)]
            rows += [(0, "SEQEND"), (8, "0")]
        rows += [(0, "ENDSEC"), (0, "EOF")]
        Path(path).write_text(
            "".join(f"{code:>3}\n{value}\n" for code, value in rows),
            encoding="ascii"
        )


def placed(point: Sequence[float]) -> list[tuple[int, str]]:
    """
    点の座標を, DXF の x, y, z の行にする関数

    Parameters
    ----------
    point: Sequence[float]
        x と y

    Returns
    ----------
    rows: list[tuple[int, str]]
        行の番号と, 指数を使わずに書いた数
    """
    rows = [
        (code, np.format_float_positional(value, precision=10, unique=False,
                                          fractional=False, trim="0"))
        for code, value in zip((10, 20, 30), (*point, 0.0))
    ]

    return rows


def outline_of(
    values: np.ndarray, axes: Sequence[np.ndarray], solid: bool = False
) -> Outline:
    """
    2 つの軸に並ぶ値が 0 になる所の輪郭を取り出す関数

    値にならない点は外とみなす

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値. 中で負, 外で正になる
    axes: Sequence[np.ndarray]
        軸ごとの, 格子の座標
    solid: bool = False
        中を塗った形とみなし, 範囲の端も線で閉じるか

    Returns
    ----------
    outline: Outline
        取り出した輪郭
    """
    # 値にならない点と無限大の点との間は比例で決められないので, 境目がほぼ真ん中
    # に来る大きさの値にする
    held = np.abs(values[np.isfinite(values)])
    usual = float(np.median(held)) if len(held) else 1.0
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=usual or 1.0,
                           posinf=usual or 1.0, neginf=-(usual or 1.0))
    room = min(float(np.diff(axis).max()) for axis in axes) * ROOM
    if solid:
        # 範囲の外は全て外とみなし, 端の点と同じ座標で囲む
        values = np.pad(values, 1, constant_values=usual or 1.0)
        axes = [np.pad(axis, 1, mode="edge") for axis in axes]
    generator = contour_generator(axes[1], axes[0], values, name="serial",
                                  line_type=LineType.Separate)
    lines = [thinned(points[:, ::-1], room) for points in generator.lines(0)]
    outline = Outline([line for line in lines
                       if len(line.points) > (2 if line.closed else 1)])

    return outline


def thinned(points: np.ndarray, room: float) -> Line:
    """
    まっすぐ並ぶ点を間引いた線を返す関数

    残す点を結ぶ線から一番遠い点を, 許すずれに収まるまで足していく (Douglas と
    Peucker の方法)

    Parameters
    ----------
    points: np.ndarray
        (点の数, 2) の座標. 閉じた線では, 始めと終わりが同じ点
    room: float
        許すずれ

    Returns
    ----------
    line: Line
        間引いた線
    """
    closed = bool((points[0] == points[-1]).all())
    if closed:
        # 角から始めると, まっすぐな辺の途中に点が残らない
        points = np.roll(points[:-1], -int(points[:-1].sum(axis=1).argmin()),
                         axis=0)
        points = np.concatenate([points, points[:1]])
    kept = np.zeros(len(points), dtype=bool)
    kept[[0, -1]] = True
    spans = [(0, len(points) - 1)]
    while spans:
        first, last = spans.pop()
        if last - first < 2:
            continue
        away = points[first + 1:last] - points[first]
        way = points[last] - points[first]
        shares = (away @ way / max(way @ way, 1e-300)).clip(0, 1)
        gaps = np.hypot(*(away - shares[:, None] * way).T)
        far = int(gaps.argmax())
        if gaps[far] > room:
            place = first + 1 + far
            kept[place] = True
            spans += [(first, place), (place, last)]
    points = points[kept]
    line = Line(points[:-1] if closed else points, closed)

    return line
