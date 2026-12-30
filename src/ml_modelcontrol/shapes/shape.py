# 1 件の配列から取り出した立体か平面の形に, 大きさと, 使う前に知っておくことの文を
# 添える部分. 文は, 推論の結果の画面に出る
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Union

import numpy as np

from ml_modelcontrol.shapes.cells import (
    OUTLINE, SIZES, SURFACE, Cells, Points, Span
)
from ml_modelcontrol.shapes.outlines import Outline
from ml_modelcontrol.shapes.surfaces import Surface

# 形の種類ごとの, 書くファイルの拡張子
SUFFIXES = {SURFACE: ".stl", OUTLINE: ".dxf"}

# 形を取り出せる配列の, 値の数の上限. 途中の計算に使うメモリが 2 GB ほどに収まる数
MOST_VALUES = 64_000_000

# 取り出した形の体積と, 条件を満たすマスの体積の合計との差が, この割合を超えたら伝
# える
TOLD = 0.1


class Shape(NamedTuple):
    # 取り出した面か輪郭と, 大きさなどを伝える文
    found: Union[Surface, Outline]
    sentences: list[str]

    @property
    def suffix(self) -> str:
        """
        書くファイルの拡張子を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        suffix: str
            .stl か .dxf
        """
        flat = isinstance(self.found, Outline)
        suffix = SUFFIXES[OUTLINE if flat else SURFACE]

        return suffix

    def save(self, path: Union[str, Path]) -> None:
        """
        立体は STL, 平面の形は DXF のファイルに書く関数

        Parameters
        ----------
        path: Union[str, Path]
            書くファイル

        Returns
        ----------
        None
        """
        if isinstance(self.found, Outline):
            self.found.save_dxf(path)
        else:
            self.found.save_stl(path)


def shape_of(values: np.ndarray, hint: Mapping[str, Any]) -> Shape:
    """
    1 件の配列から, 立体の表面か平面の形の輪郭を取り出す関数

    Parameters
    ----------
    values: np.ndarray
        式の左右の差. 条件を満たす側で負になる. 立体なら 3 つ, 平面の形なら 2 つの
        軸を持つ (先頭に長さ 1 のチャンネルの軸があってもよい)
    hint: Mapping[str, Any]
        form (SURFACE か OUTLINE), relation (式の比べる記号. == か不等号), cell
        (x, y, z の順の 1 マスの大きさ. 無ければ全て 1). 範囲を等間隔に分けた点の
        値なら, cell の代わりに axes (配列の軸の順に, 座標の name, low, high)

    Returns
    ----------
    shape: Shape
        取り出した形

    Raises
    ----------
    ValueError
        配列の軸の数が合わない場合, 大きすぎる場合, 形が決まらない場合 (文は画面
        に出る)
    """
    # チャンネルの軸を除いて, 形の軸だけにそろえる
    values, count = np.asarray(values), SIZES[hint["form"]]
    word = "立体" if hint["form"] == SURFACE else "平面の形"
    sizes = " x ".join(map(str, values.shape))
    if values.ndim == count + 1 and len(values) == 1:
        values = values[0]
    if values.ndim != count or min(values.shape) < 2:
        raise ValueError(
            f"1 件の値の形が {sizes or 1} なので、{word}にできません。長さが 2 以"
            f"上の軸が {count} つ必要です。"
        )
    if values.size > MOST_VALUES:
        raise ValueError(
            f"1 件の値が {values.size:,} 個 ({sizes}) あるので、{word}を取り出す"
            f"とメモリが足りなくなることがあります。{MOST_VALUES:,} 個までの配列"
            "で使ってください。"
        )

    # 形の取り出しと, 伝える文
    cells: Cells = Points(values, hint["relation"], [
        Span(axis["name"], axis["low"], axis["high"]) for axis in hint["axes"]
    ]) if hint.get("axes") else Cells(
        values, hint["relation"], hint.get("cell")
    )
    if not cells.is_shaped():
        raise ValueError(f"{empty_text(cells)}ファイルは作れません。")
    grid = cells.grid()
    found = cells.extracted(grid)
    sentences = [
        size_text(found, cells.solid), placed_text(cells),
        *notes_of(cells, grid, found), unit_text(cells)
    ]
    shape = Shape(found, sentences)

    return shape


def number_text(value: float) -> str:
    """
    大きさの数を, 4 桁に丸めて書いた文を返す関数

    Parameters
    ----------
    value: float
        数

    Returns
    ----------
    text: str
        数の文
    """
    text = f"{float(f'{value:.4g}'):,g}"

    return text


def spread_text(cells: Cells) -> str:
    """
    比べる式の, 左の値から右の値を引いた数の範囲を書いた文を返す関数

    Parameters
    ----------
    cells: Cells
        1 件の配列

    Returns
    ----------
    text: str
        文 (値になるマスが無ければ空)
    """
    held = cells.gaps[np.isfinite(cells.gaps)]
    if not len(held):
        return ""
    low, high = float(held.min()), float(held.max())
    if cells.relation in (">=", ">"):
        low, high = -high, -low
    text = f"左から右を引いた値は {low:.3g} から {high:.3g} です"

    return text


def empty_text(cells: Cells) -> str:
    """
    形が決まらない理由の文を返す関数

    Parameters
    ----------
    cells: Cells
        1 件の配列

    Returns
    ----------
    text: str
        文
    """
    spread = spread_text(cells)
    place, whole = ("点", "範囲の全ての点") if isinstance(cells, Points) else (
        "マス", "全てのマス"
    )
    if not spread:
        text = f"どの{place}でも値になりませんでした。"
    elif not cells.solid:
        text = f"値が等しくなる所がありません ({spread})。"
    elif (cells.values < 0).all():
        text = f"{whole}が条件を満たすので、形が決まりません ({spread})。"
    else:
        text = f"条件を満たす{place}がありません ({spread})。"

    return text


def size_text(found: Union[Surface, Outline], solid: bool) -> str:
    """
    取り出した形の大きさの文を返す関数

    Parameters
    ----------
    found: Union[Surface, Outline]
        取り出した面か輪郭
    solid: bool
        中の詰まった形か (面や線だけの式でないか)

    Returns
    ----------
    text: str
        文. 閉じていない形では, 体積や面積を書かない
    """
    if isinstance(found, Outline):
        areas, (width, height) = found.areas(), found.sizes()
        holes = int((areas < 0).sum())
        parts = [f"横 {number_text(width)}", f"縦 {number_text(height)}"]
        if solid:
            parts.append(f"面積 {number_text(areas.sum())}")
        parts.append(f"線の長さの合計 {number_text(found.length())}")
        lines = f"{'閉じた' if solid else ''}線は {len(found.lines):,} 本" + (
            f"で、そのうち穴の線は {holes:,} 本" if solid and holes else ""
        )
        text = f"{'、'.join(parts)} の形です。{lines}です。"
    else:
        ends = found.points.max(axis=0) - found.points.min(axis=0)
        parts = [f"{letter} の長さ {number_text(size)}"
                 for letter, size in zip("xyz", ends)]
        if found.is_closed():
            parts.append(f"体積 {number_text(found.volume())}")
        parts.append(f"表面積 {number_text(found.area())}")
        text = (f"{'、'.join(parts)} の{'立体' if solid else '面'}です。三角形は "
                f"{len(found.faces):,} 枚です。")

    return text


def placed_text(cells: Cells) -> str:
    """
    配列の軸をどの座標にしたかと, 1 マスの大きさの文を返す関数

    Parameters
    ----------
    cells: Cells
        1 件の配列

    Returns
    ----------
    text: str
        文
    """
    sizes = cells.values.shape
    widths = [*map(number_text, cells.widths)]
    cell = widths[0] if len({*widths}) == 1 else " x ".join(widths)
    text = spans_text(cells) if isinstance(cells, Points) else (
        f"配列 (縦 {sizes[1]} x 横 {sizes[0]}) を画像と同じ向きに置き、横を x、縦"
        "を下からの y にしました。"
    ) if cells.flat else (
        f"配列の 3 つの軸 ({' x '.join(map(str, sizes))}) を、並びの順に x、y、z "
        "にしました。"
    )
    text += f"1 マスの大きさは {cell} です。"
    if cells.alike:
        filling = "中を塗った形" if cells.flat else "中の詰まった立体"
        text += f"等しいマスの集まりを、{filling}にしています。"

    return text


def spans_text(cells: Points) -> str:
    """
    形を調べた座標の範囲の文を返す関数

    Parameters
    ----------
    cells: Points
        1 件の配列

    Returns
    ----------
    text: str
        文. 座標の名前が x, y, z と違えば, 対応も書く
    """
    ranges = "、".join(
        f"{letter if span.name == letter else f'{letter} ({span.name})'} が "
        f"{number_text(span.low)} から {number_text(span.high)}"
        for letter, span in zip("xyz", cells.spans)
    )
    text = f"{ranges} の範囲を調べました。"

    return text


def unit_text(cells: Cells) -> str:
    """
    ファイルを開くソフトが, 座標の 1 をどの長さとみなすかの文を返す関数

    Parameters
    ----------
    cells: Cells
        1 件の配列

    Returns
    ----------
    text: str
        文
    """
    text = (
        "DXF (図面) では、座標の 1 を 1 mm とみなします。"
        if cells.flat else
        "STL には単位が無く、1 を 1 mm として開くソフトが多いので、開いた後に大き"
        "さを確認してください。"
    )

    return text


def notes_of(
    cells: Cells, grid: np.ndarray, found: Union[Surface, Outline]
) -> list[str]:
    """
    取り出した形を使う前に知っておくことの文を返す関数

    Parameters
    ----------
    cells: Cells
        1 件の配列
    grid: np.ndarray
        格子の点ごとの値 (cells.grid の結果)
    found: Union[Surface, Outline]
        取り出した面か輪郭

    Returns
    ----------
    notes: list[str]
        文 (無ければ空)
    """
    inside = grid < 0
    reached = any(inside.take(end, axis=axis).any()
                  for axis in range(inside.ndim) for end in (0, -1))
    closed = found.is_closed()
    place = "範囲" if isinstance(cells, Points) else "配列"
    notes = []
    if cells.solid and reached:
        way = "直線で閉じました" if cells.flat else "平らな面でふさぎました"
        notes.append(f"形が{place}の端まで届いているので、端を{way}。")
    elif not closed:
        notes.append(
            f"線が{place}の端で切れていて、閉じた形になっていません。"
            if cells.flat else
            f"面が{place}の端で切れていて、閉じた立体になっていません。"
        )
    if cells.solid:
        sizes = found.areas() if cells.flat else found.pieces()
        notes += pieces_of(sizes, cells.flat)
    share = cells.share(found)
    if abs(share - 1) > TOLD:
        thin, narrow = (
            "所は角が落ち", "すき間は角が埋まり"
        ) if cells.flat else ("所は細くなり", "すき間は狭くなり")
        notes.append(
            f"幅が 1 マスか 2 マスの{thin if share < 1 else narrow}、"
            f"{'面積' if cells.flat else '体積'}は条件を満たすマスの合計の "
            f"{share:.0%} です。"
        )
    broken = int(np.isnan(cells.gaps).sum())
    if broken:
        notes.append(
            f"値にならない{'点' if isinstance(cells, Points) else 'マス'}が "
            f"{broken:,} 個あり、外とみなしました。"
        )

    return notes


def pieces_of(sizes: np.ndarray, flat: bool) -> list[str]:
    """
    いくつに分かれているかと, 中の空洞の数の文を返す関数

    離れた塊があると, 1 つの部品として作れない. 図では, 小さい塊や中の空洞に気付け
    ない

    Parameters
    ----------
    sizes: np.ndarray
        塊ごとの体積か, 線ごとの面積 (大きい順. 空洞と穴では負)
    flat: bool
        平面の形か

    Returns
    ----------
    texts: list[str]
        文 (1 つの塊で, 空洞が無ければ空)
    """
    texts, held = [], sizes[sizes > 0]
    part, amount = ("形", "面積") if flat else ("塊", "体積")
    if len(held) > 1:
        # 残りが小さな粒だけのときに, 100% と書いて 1 つに見せない
        share = held[0] / held.sum()
        said = f"{share:.1%}" if share < 0.9995 else "99.9% 以上"
        texts.append(
            f"つながっていない {len(held):,} 個の{part}に分かれています (一番大き"
            f"な{part}は、{amount}の {said})。"
        )
    hollows = int((sizes < 0).sum())
    if hollows and not flat:
        texts.append(
            f"外からふさがった空洞が、中に {hollows:,} 個あります。"
        )

    return texts
