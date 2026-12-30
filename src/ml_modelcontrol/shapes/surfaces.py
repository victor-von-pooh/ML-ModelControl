# 格子の点ごとの値から, 値が 0 になる面を取り出し, STL のファイルに書く部分. 値が
# 負の側を中, ほかを外とみなす
#
# 面が通るマスごとに頂点を置き, 隣り合うマスの頂点を三角形でつなぐ (dual marching
# cubes). マスを四面体に分ける方法より三角形が少なく, ファイルが小さい. 尖った角は
# マス 1 つ分ほど丸くなる
import itertools
from pathlib import Path
from typing import Sequence, Union

import numpy as np

# マスの 8 つの角と, 角から座標が増える向きに伸びる 12 本の辺 (始めの角と軸)
CORNERS = tuple(itertools.product((0, 1), repeat=3))
EDGES = tuple(
    (corner, axis) for corner in CORNERS for axis in range(3)
    if corner[axis] == 0
)

# STL の始めの 80 バイトに書く名前と, 三角形 1 枚分の並び. 始めを solid にする
# と, 文字で書いた STL とみなすソフトがある
HEADER = b"ML-ModelControl"
RECORD = np.dtype([
    ("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("spare", "<u2")
])


class Surface:
    # 三角形の集まりで表した面
    def __init__(self, points: np.ndarray, faces: np.ndarray):
        # 頂点の座標 (頂点の数, 3) と, 三角形ごとの頂点の番号 (三角形の数, 3) を
        # 保存. 番号は, 外から見て反時計回りに並ぶ
        self.points = points
        self.faces = faces

    def corners(self) -> np.ndarray:
        """
        三角形ごとの, 3 つの頂点の座標を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        corners: np.ndarray
            (三角形の数, 3, 3) の座標
        """
        corners = self.points[self.faces]

        return corners

    def normals(self) -> np.ndarray:
        """
        三角形ごとの, 外を向いた法線を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        normals: np.ndarray
            (三角形の数, 3) の法線. 長さは三角形の面積の 2 倍
        """
        first, second, third = self.corners().transpose(1, 0, 2)
        normals = np.cross(second - first, third - first)

        return normals

    def area(self) -> float:
        """
        表面積を計算する関数

        Parameters
        ----------
        None

        Returns
        ----------
        area: float
            表面積
        """
        area = float(np.linalg.norm(self.normals(), axis=1).sum() / 2)

        return area

    def volume(self) -> float:
        """
        面が囲む体積を計算する関数

        Parameters
        ----------
        None

        Returns
        ----------
        volume: float
            体積. 閉じていない面では意味を持たない
        """
        volume = float((self.corners()[:, 0] * self.normals()).sum() / 6)

        return volume

    def pieces(self) -> np.ndarray:
        """
        つながった三角形の集まりごとの, 囲む体積を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        volumes: np.ndarray
            集まりごとの体積 (大きい順). 中の空洞を囲む面では負. 閉じていない面
            では, 数だけが意味を持つ
        """
        # 三角形でつながる頂点の番号を, 集まりの中で一番小さいものにそろえる
        owners = np.arange(len(self.points))
        pairs = np.concatenate([self.faces[:, :2], self.faces[:, 1:]]).T
        while True:
            low, high = np.sort(owners[pairs], axis=0)
            apart = low < high
            if not apart.any():
                break
            np.minimum.at(owners, high[apart], low[apart])
            while (owners != owners[owners]).any():
                owners = owners[owners]
        parts = (self.corners()[:, 0] * self.normals()).sum(axis=1) / 6
        numbers = np.unique(owners[self.faces[:, 0]], return_inverse=True)[1]
        volumes = np.sort(np.bincount(numbers, parts))[::-1]

        return volumes

    def is_closed(self) -> bool:
        """
        面に穴が開いていないかを返す関数

        どの辺も, 隣り合う三角形が逆の向きにたどっていれば, 穴が無く, 表裏もそ
        ろっている

        Parameters
        ----------
        None

        Returns
        ----------
        closed: bool
            穴が無ければ True
        """
        starts = self.faces.T.ravel()
        stops = np.roll(self.faces, -1, axis=1).T.ravel()
        count = len(self.points)
        closed = np.array_equal(
            np.sort(starts * count + stops), np.sort(stops * count + starts)
        )

        return closed

    def save_stl(self, path: Union[str, Path]) -> None:
        """
        バイナリの STL のファイルに書く関数

        STL には単位が無いので, 座標の数をそのまま書く

        Parameters
        ----------
        path: Union[str, Path]
            書く先のファイル

        Returns
        ----------
        None
        """
        normals = self.normals()
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        records = np.zeros(len(self.faces), RECORD)
        records["normal"] = normals / np.where(lengths > 0, lengths, 1)
        records["corners"] = self.corners()
        with open(path, "wb") as file:
            file.write(HEADER.ljust(80, b"\0"))
            file.write(np.uint32(len(records)).astype("<u4").tobytes())
            file.write(records.tobytes())


def surface_of(
    values: np.ndarray, axes: Sequence[np.ndarray], solid: bool = False
) -> Surface:
    """
    格子の点ごとの値から, 値が 0 になる面を取り出す関数

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値 (3 つの軸). 値にならない点 (nan) は外とみなす
    axes: Sequence[np.ndarray]
        軸ごとの, 小さい順に並んだ座標
    solid: bool = False
        中の詰まった立体とみなして, 格子の端で切れた所も面でふさぐか. False な
        ら, 端で切れた所は開いたままにする

    Returns
    ----------
    surface: Surface
        取り出した面 (無ければ三角形が 0 枚)

    Raises
    ----------
    ValueError
        値の形と座標の数が合わない場合
    """
    values = np.asarray(values, dtype=float)
    axes = [np.asarray(axis, dtype=float) for axis in axes]
    sizes = tuple(map(len, axes))
    if len(sizes) != 3 or min(sizes) < 2 or values.shape != sizes:
        raise ValueError(
            "面を取り出すには、3 つの軸の座標と、同じ数だけ並んだ値が必要です "
            f"(値は {list(values.shape)}、座標は {list(sizes)})。"
        )

    # 端と同じ座標に外の点を足すと, 切れた所が端の平らな面でふさがる
    if solid:
        values = np.pad(values, 1, constant_values=np.inf)
        axes = [np.pad(axis, 1, mode="edge") for axis in axes]

    # 面が通るマスに頂点を置いてつなぐ
    inside = values < 0
    cells, kinds = crossed_cells(inside)
    vertices = numbered(kinds)
    places = crossings(values, cells, vertices)
    points = np.stack([
        np.interp(place, np.arange(len(axis)), axis)
        for place, axis in zip(places.T, axes)
    ], axis=1)
    surface = Surface(points, joined_faces(inside, cells, vertices))

    # 中と外を逆に書いた式の閉じた面は, 裏返して表を外に向ける
    if surface.is_closed() and surface.volume() < 0:
        surface.faces = surface.faces[:, ::-1]

    return surface


def crossed_cells(inside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    角に中の点と外の点の両方があるマスを返す関数

    Parameters
    ----------
    inside: np.ndarray
        格子の点ごとの, 中かどうか

    Returns
    ----------
    cells: np.ndarray
        (マスの数, 3) の, マスの始めの角の番号
    kinds: np.ndarray
        マスごとの, どの角が中かを表す 1 から 254 の数 (n 番目の角が中なら 2 の
        n 乗を足す)
    """
    kinds = np.zeros([size - 1 for size in inside.shape], dtype=np.uint8)
    for number, corner in enumerate(CORNERS):
        part = inside[tuple(
            slice(at, size - 1 + at) for at, size in zip(corner, inside.shape)
        )]
        kinds |= part.astype(np.uint8) << number
    cells = np.argwhere((kinds > 0) & (kinds < 255))
    kinds = kinds[tuple(cells.T)]

    return cells, kinds


def sheets_of(kind: int) -> list[int]:
    """
    マスの 12 本の辺が, マスを通る何枚目の面と交わるかを返す関数

    マスの 6 つの側面で, 面と交わる辺どうしをつないで分ける. 側面の 4 本の辺が
    全て交わるときは, 中の角を挟む 2 本をつなぐ. 隣のマスも同じ決め方になるの
    で, 2 つのマスの面は側面でそろう

    Parameters
    ----------
    kind: int
        どの角が中かを表す数

    Returns
    ----------
    sheets: list[int]
        辺ごとの, 0 から数えた面の番号 (交わらない辺は -1)
    """
    held = {corner for number, corner in enumerate(CORNERS)
            if kind >> number & 1}
    ends = [
        (corner, tuple(np.add(corner, np.eye(3, dtype=int)[axis]).tolist()))
        for corner, axis in EDGES
    ]
    crossed = [number for number, (start, stop) in enumerate(ends)
               if (start in held) != (stop in held)]

    # 同じ面と分かった辺の番号を, 小さい方にそろえる
    owners = {number: number for number in crossed}
    for axis, side in itertools.product(range(3), (0, 1)):
        near = [number for number in crossed
                if all(end[axis] == side for end in ends[number])]
        for one, other in itertools.combinations(near, 2):
            shared = {*ends[one]} & {*ends[other]} & held
            if len(near) == 2 or shared:
                kept, gone = sorted((owners[one], owners[other]))
                owners = {number: kept if owner == gone else owner
                          for number, owner in owners.items()}
    order = sorted({*owners.values()})
    sheets = [order.index(owners[number]) if number in owners else -1
              for number in range(len(EDGES))]

    return sheets


def numbered(kinds: np.ndarray) -> np.ndarray:
    """
    マスを通る面ごとに頂点を 1 つ置き, 辺がつながる頂点の番号を返す関数

    頂点をマスに 1 つだけにすると, 2 枚の面が通るマスで面どうしがくっつき, 薄い
    所がつぶれる

    Parameters
    ----------
    kinds: np.ndarray
        マスごとの, どの角が中かを表す数

    Returns
    ----------
    vertices: np.ndarray
        (マスの数, 12) の, 辺ごとの頂点の番号 (交わらない辺は -1)
    """
    table = np.full((256, len(EDGES)), -1)
    for kind in np.unique(kinds).tolist():
        table[kind] = sheets_of(kind)
    sheets = table[kinds]
    counts = sheets.max(axis=1, initial=-1) + 1
    firsts = np.cumsum(counts) - counts
    vertices = np.where(sheets < 0, -1, sheets + firsts[:, None])

    return vertices


def crossings(
    values: np.ndarray, cells: np.ndarray, vertices: np.ndarray
) -> np.ndarray:
    """
    頂点の場所を, つながる辺が面と交わる点の平均にして返す関数

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値
    cells: np.ndarray
        面が通るマス
    vertices: np.ndarray
        マスの辺ごとの頂点の番号

    Returns
    ----------
    places: np.ndarray
        (頂点の数, 3) の, 格子の番号で数えた場所
    """
    size = vertices.max(initial=-1) + 1
    total, counts = np.zeros((size, 3)), np.zeros((size, 1))
    for (corner, axis), numbers in zip(EDGES, vertices.T):
        hits = numbers >= 0
        starts = cells[hits] + corner
        stops = starts + np.eye(3, dtype=int)[axis]
        first = values[tuple(starts.T)]
        last = values[tuple(stops.T)]

        # 値が 0 になる所を, 両端の値から比例で求める. 片方が値にならない辺で
        # は分からないので, 真ん中とみなす
        known = np.isfinite(first) & np.isfinite(last)
        shares = np.full(len(first), 0.5)
        shares[known] = first[known] / (first[known] - last[known])
        places = starts.astype(float)
        places[:, axis] += shares

        # 1 本の辺が同じ頂点に 2 回つながることは無いので, そのまま足せる
        total[numbers[hits]] += places
        counts[numbers[hits]] += 1
    places = total / counts

    return places


def joined_faces(
    inside: np.ndarray, cells: np.ndarray, vertices: np.ndarray
) -> np.ndarray:
    """
    面と交わる格子の辺ごとに, 周りの 4 つのマスの頂点を三角形 2 枚でつなぐ関数

    Parameters
    ----------
    inside: np.ndarray
        格子の点ごとの, 中かどうか
    cells: np.ndarray
        面が通るマス
    vertices: np.ndarray
        マスの辺ごとの頂点の番号

    Returns
    ----------
    faces: np.ndarray
        (三角形の数, 3) の頂点の番号. 中から外への向きを表にする
    """
    # 全てのマスの分を持つので, 番号は 32 bit にしてメモリを減らす
    rows = np.full([size - 1 for size in inside.shape], -1, dtype=np.int32)
    rows[tuple(cells.T)] = np.arange(len(cells))
    steps, faces = np.eye(3, dtype=int), []
    for axis in range(3):
        # 値が中と外で替わる辺. 格子の端の辺は, 周りのマスが 4 つ無いので除く
        near = np.moveaxis(inside, axis, 0)
        changed = np.zeros_like(near)
        changed[:-1, 1:-1, 1:-1] = (near[:-1] != near[1:])[:, 1:-1, 1:-1]
        edges = np.argwhere(np.moveaxis(changed, 0, axis))

        # 辺の向きに進むと右に回る順の, 周りのマスの頂点
        second, third = steps[(axis + 1) % 3], steps[(axis + 2) % 3]
        around = np.stack([
            vertices[rows[tuple((edges - back).T)],
                     EDGES.index((tuple(back.tolist()), axis))]
            for back in (0 * second, second, second + third, third)
        ], axis=1)
        entering = ~inside[tuple(edges.T)]
        around[entering] = around[entering][:, ::-1]
        faces += [around[:, [0, 1, 2]], around[:, [0, 2, 3]]]
    faces = np.concatenate(faces)

    return faces
