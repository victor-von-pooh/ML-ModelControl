# 値の範囲の書き方の確認. 定義を書くだけの部分 (defaults) からも使うので,
# PyTorch を読まない
import math
from numbers import Real
from typing import Any

# 32 bit の浮動小数点数で計算しても, 端が無限大にならない一番大きい数と, 幅が
# 0 にならない一番狭い幅
LARGEST = 3.4e38
NARROWEST = 1e-37


def range_problem(low: Any, high: Any) -> str:
    """
    範囲の両端の, 直す所を返す関数

    Parameters
    ----------
    low: Any
        範囲の下の端 (数 1 つか, 要素ごとの数か None の並び. None は端が無い
        要素)
    high: Any
        範囲の上の端 (low と同じ形)

    Returns
    ----------
    problem: str
        画面に出す文 (無ければ空)
    """
    listed = isinstance(low, (list, tuple))
    if low is None or high is None or (
        listed != isinstance(high, (list, tuple))
        or listed and (len(low) != len(high) or not low)
    ):
        return (
            "low と high の両方に、数を 1 つずつ書くか、出力の要素と同じ数だけ並べ"
            "てください。"
        )
    for index, ends in enumerate(zip(low, high) if listed else [(low, high)]):
        place = f" ({index + 1} 個目の要素)" if listed else ""
        if listed and None in ends:
            continue
        if not all(
            isinstance(end, Real) and not isinstance(end, bool)
            and -math.inf < end < math.inf for end in ends
        ):
            return (
                f"low {ends[0]} と high {ends[1]} は、どちらも有限の数にして"
                f"ください{place}。端の無い要素があるときは、要素ごとに並べて、"
                "その要素を null (Python では None) にしてください。"
            )
        if not ends[0] < ends[1]:
            return (
                f"low {ends[0]} は high {ends[1]} より小さくしてください"
                f"{place}。"
            )
        if max(map(abs, ends)) > LARGEST or ends[1] - ends[0] < NARROWEST:
            return (
                f"low {ends[0]} と high {ends[1]} は、-{LARGEST} から {LARGEST} "
                f"の数にして、{NARROWEST} 以上離してください{place}。"
            )

    return ""
