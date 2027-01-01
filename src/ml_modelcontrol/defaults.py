# 受け取るものと出すものの形から, そのまま学習を始められるモデルの定義を
# 書く. 問題の設定の画面も使うので, PyTorch を読まない
import keyword
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Optional, Union

from ml_modelcontrol.ranges import range_problem

# 種類の名前と, 画面に出す呼び名. 形はどれも, バッチの軸を除いた 1 件の形
KIND_NAMES: dict[str, str] = {
    "vector": "数の並び",
    "coordinate": "座標",
    "image": "画像",
    "wave": "波形",
    "series": "時系列",
    "grid": "格子",
    "points": "点の集まり",
}

# 種類ごとの, 1 件の形に書く軸の並びと, 軸の数の下限と上限 (None で上限なし)
KIND_AXES: dict[str, tuple[str, int, Optional[int]]] = {
    "vector": ("数の個数", 0, None),
    "coordinate": ("座標の個数", 0, 1),
    "image": ("チャンネル、高さ、幅", 3, 3),
    "wave": ("チャンネル、長さ", 2, 2),
    "series": ("時刻の数、列の数", 2, 2),
    "grid": ("チャンネル、格子の軸ごとの大きさ", 2, 4),
    "points": ("点の数、1 点が持つ値の数", 2, 2),
}

# 畳み込みで読む種類のうち, チャンネルが先頭のものと, 最後のもの
CHANNEL_FIRST = ("image", "wave", "grid")
CHANNEL_LAST = ("series",)

# 1 チャンネルか 1 列だけなら, その軸を省いて書ける種類と, 省いた形の軸の並び
SINGLE_AXES: dict[str, str] = {
    "image": "高さ、幅", "wave": "長さ", "series": "時刻の数",
    "grid": "格子の軸の大きさ",
}

# 畳み込みで縮めるのをやめる軸ごとの大きさと, 1/4 ずつ縮める大きさの境目
NEAR = 4
FAR = 32

# チャンネルが多くても, 一番細かい段を width より広げない位置の数の境目
WIDE_CELLS = 64 * 64

# 一番細かい段を, 計算の量が同じくらいになるまで広げる位置の数の境目
FEW_CELLS = 32 * 32

# 読み直すと学習に使うメモリが 2 倍近くに増えるので読み直さない位置の数
DEEP_CELLS = 128 * 128

# 定義の入力と出力に使える名前 (PyTorch を読まずに, validate と同じ決まりを
# 持つ)
NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# 書き出す Python のコードと, モデルを呼ぶときに使う名前. 受け取るものには
# 付けられない (validate の EXPORT_NAMES と同じ)
EXPORT_NAMES = ("self", "torch", "nn", "ops", "result", "_pick")

# 座標と出すものの範囲の, 下の端と上の端を書く項目
LIMIT_KEYS = ("low", "high")

# 座標が範囲を動く間に値が上下する回数 (山と谷の 1 組で 1 回) を書く項目
CYCLE_KEY = "cycles"

# 格子の端がつながる (右の端の先が左の端になる) ことを書く項目
PERIODIC_KEY = "periodic"

# 格子のそれぞれの点が, 何点先までを見て値を決めるかを書く項目
NEAR_KEY = "near"

# 端がつながる格子を読む畳み込みの, 2 段目からの空ける間隔 (格子が間隔の 4 倍
# より小さいものは使わない)
DILATIONS = (2, 4, 8, 16)

# 細かく上下する値を学ぶときの, 活性化関数 sin の中で掛ける数. 層を重ねても
# 値の広がりが保たれる大きさ
SINE_FREQUENCY = 2.5


@dataclass
class Part:
    # 受け取るものか出すもの 1 つの読み取り. limits は範囲の下の端と上の端,
    # cycles は値が上下する回数, near は何点先までを見るか. single は 1 つだけ
    # のチャンネルか列の軸を省いて書いたか (shape には省いた軸も入れておく)
    name: str
    kind: str
    shape: tuple[int, ...]
    limits: Optional[tuple[Any, Any]] = None
    complex: bool = False
    cycles: Optional[Union[int, float]] = None
    periodic: bool = False
    near: Optional[int] = None
    single: bool = False

    @property
    def written(self) -> tuple[int, ...]:
        """
        書いてあったままの, 1 件の形を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        shape: tuple[int, ...]
            1 つだけのチャンネルか列の軸を省いて書いたなら, その軸の無い形
        """
        shape = self.shape
        if self.single:
            shape = shape[:-1] if self.kind in CHANNEL_LAST else shape[1:]

        return shape


@dataclass
class Feature:
    # 位置を残した特徴の, ノードの名前, チャンネルの数, 空間の大きさ
    node: str
    channels: int
    sizes: tuple[int, ...]


@dataclass
class Field:
    # 空間の大きさが同じ入力の組の, つないだ入力と, 細かい順の段ごとの特徴
    source: Feature
    levels: list[Feature] = field(default_factory=list)


@dataclass
class Draft:
    # 書きかけの定義のノードと, 使った名前 (入力の名前を含む). fine は一番細
    # かい段のチャンネルの数, numbers はつないだ数の並びと座標, told はそれを
    # 全ての段に渡すときの特徴
    width: int
    depth: int
    activation: str
    complex: bool = False
    fine: int = 0
    numbers: Optional[Feature] = None
    told: Optional[Feature] = None
    nodes: dict[str, dict] = field(default_factory=dict)
    taken: set[str] = field(default_factory=set)

    def add(
        self, name: str, unit: str,
        source: Union[str, list[str], dict[str, str]], **params: Any
    ) -> str:
        """
        ノードを 1 つ足す関数

        Parameters
        ----------
        name: str
            付けたい名前 (使った名前と重なるときは, 後ろに番号を付ける)
        unit: str
            部品の名前
        source: Union[str, list[str], dict[str, str]]
            入力元の名前 (並びなら, 複数を受け取る部品に全てつなぐ. 辞書な
            ら, 部品が受け取る値の名前ごとにつなぐ)
        **params: Any
            部品の引数

        Returns
        ----------
        node: str
            足したノードの名前
        """
        # 使う人が付けた入力の名前と重ならない名前
        node, count = name, 2
        while node in self.taken:
            node, count = f"{name}_{count}", count + 1
        self.taken.add(node)

        # 引数の無い部品には params を書かない
        self.nodes[node] = {"unit": unit}
        if params:
            self.nodes[node]["params"] = params
        self.nodes[node]["inputs"] = (
            {"xs": list(source)} if isinstance(source, list) else source
        )

        return node

    def layer(
        self, name: str, unit: str, source: str, activation: str = "nn.GELU",
        **params: Any
    ) -> str:
        """
        重みを持つ層と活性化関数を続けて足す関数

        活性化関数は 2 回微分しても値が消えない滑らかなものだけを使う.
        複素数の計算では complex.Cardioid に替える

        Parameters
        ----------
        name: str
            層の名前 (活性化関数は後ろに _act を付ける)
        unit: str
            層の部品の名前
        source: str
            入力元の名前
        activation: str = "nn.GELU"
            活性化関数の部品の名前
        **params: Any
            層の引数

        Returns
        ----------
        node: str
            活性化関数のノードの名前
        """
        if self.complex:
            unit, activation = as_complex(unit), "complex.Cardioid"
        node = self.activate(
            f"{name}_act", self.add(name, unit, source, **params), activation
        )

        return node

    def activate(self, name: str, source: str, activation: str) -> str:
        """
        活性化関数を足す関数

        Parameters
        ----------
        name: str
            活性化関数の名前
        source: str
            入力元の名前
        activation: str
            活性化関数の部品の名前

        Returns
        ----------
        node: str
            活性化関数のノードの名前
        """
        inside = {"frequency": SINE_FREQUENCY} if (
            activation == "op.Sine"
        ) else {}
        node = self.add(name, activation, source, **inside)

        return node


def as_complex(unit: str) -> str:
    """
    実数の層の部品の名前を, 複素数の重みの部品の名前にする関数

    Parameters
    ----------
    unit: str
        nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d のどれか

    Returns
    ----------
    name: str
        例: complex.Linear
    """
    name = f"complex.{unit.removeprefix('nn.')}"

    return name


def default_spec(
    inputs: Mapping[str, Mapping], outputs: Mapping[str, Mapping],
    width: int = 64, depth: int = 3
) -> dict:
    """
    受け取るものと出すものの形から, そのまま動くモデルの定義を書く関数

    良いモデルを選ぶ関数ではなく, 合う例の無い課題で学習を始めるための出発点
    を書く. どの形の組でも定義の検査を通り, 全ての重みに勾配が届く. PyTorch
    は読まない. 組み立てたモデルは名前を付けて呼び (model(**batch)), 出すもの
    が 1 つならその値, 2 つ以上なら名前ごとの値の辞書を返す

    種類ごとの読み方は次のとおり.

    - 画像, 波形, 時系列, 格子: 畳み込みで縮めながら読む
    - 点の集まり: 点ごとに読み, 並び順に依らない最大値でまとめる
    - 数の並びと座標: そのままつなぐ

    読んだ特徴を 1 つにつないで全結合の層に通し, 出すものごとに分ける. 画像や
    格子を出すときは, 空間の軸の数が同じ入力があれば細かい段の特徴も使う
    (U-Net 型). 活性化関数は何回でも微分できるものだけを使うので, 出力を座標で
    2 回微分する式も学べる

    印を書くと, 次のようにモデルが変わる.

    - complex: 途中の値も重みも複素数にし, 活性化関数を complex.Cardioid に
      替える
    - low と high: 座標はモデルの先頭で -1 から 1 に直し, 出すものはモデルの
      最後で元の範囲に広げる. 書かないものには, 何も変えない値の
      op.Standardize を置く
    - cycles: 全結合の層の活性化関数を sin に替える. 複素数を受け取るモデルに
      は書けない
    - periodic: 端を反対側の値で詰めて間隔を空けた畳み込みを重ねる. 複素数は
      書けず, depth も使わない
    - near: 出した値が, その数より離れた点の値に依らないモデルにする. depth は
      点ごとに混ぜる層の数になる

    periodic と near は受け取るもの全てに書き, 受け取るものと出すものをどれも
    空間の大きさが同じ波形, 画像, 格子にする

    バッチの軸の前には, (時刻, バッチ, 列) のように軸を足して渡せる (受け取る
    ものも出すものも数の並び, 座標, 点の集まりだけのとき)

    Parameters
    ----------
    inputs: Mapping[str, Mapping]
        受け取るものの名前ごとの, shape (バッチの軸を除いた 1 件の形) と kind
        (KIND_NAMES の種類. 省くと guess_input の決まりで決める). kind を書け
        ば, 1 チャンネルの画像, 波形, 格子と 1 列の時系列は, その軸を省ける.
        ほかに low, high, cycles, periodic, near, complex も書ける
    outputs: Mapping[str, Mapping]
        出すものの名前ごとの shape と kind (省くと guess_output の決まりで決
        める. 座標は選べない). ほかに complex と, 実数なら low と high も書け
        る (low と high は, 数 1 つでも最後の軸の要素ごとの並びでもよい)
    width: int = 64
        特徴の幅 (全結合の層の幅と, 畳み込みのチャンネルの数の上限)
    depth: int = 3
        特徴をつないだ後の全結合の層の数

    Returns
    ----------
    spec: dict
        モデルの定義 (validate, build_model, dump_spec にそのまま渡せる)

    Raises
    ----------
    ValueError
        名前, 形, 種類, 範囲, cycles, periodic, near, complex, width, depth を
        読めない場合と, 受け取るものか出すものが無い場合
    """
    # 名前と形と種類の読み取り
    for label, value in (("width", width), ("depth", depth)):
        if not is_size(value):
            raise ValueError(f"{label} は 1 以上の整数にしてください: {value!r}。")
    received = read_inputs(inputs)
    produced = read_outputs(outputs, received)

    # 受け取るものの種類ごとに読み, 1 本の特徴にまとめる
    activation = "nn.GELU"
    if any(part.kind == "coordinate" for part in received):
        activation = "nn.Tanh"
    if any(part.cycles for part in received):
        activation = "op.Sine"
    draft = Draft(
        int(width), int(depth), activation,
        any(part.complex for part in received),
        fine=fine_channels(int(width), received, produced),
        taken={part.name for part in received}
    )
    if any(part.near for part in received):
        heads = write_near(draft, received, produced)
    elif any(part.periodic for part in received):
        heads = write_periodic(draft, received, produced)
    else:
        heads = write_heads(draft, received, produced)
    enter_singles(draft, received)
    enter_standard(draft, received)
    for part in produced:
        if part.single:
            first = -len(part.shape)
            heads[part.name] = draft.add(
                f"{part.name}_flat", "nn.Flatten", heads[part.name],
                start_dim=first, end_dim=first + 1
            )
        if part.limits:
            low, high = part.limits
            heads[part.name] = draft.add(
                f"{part.name}_range", "op.ToRange", heads[part.name], low=low,
                high=high
            )
        else:
            heads[part.name] = draft.add(
                f"{part.name}_unstandard", "op.Standardize", heads[part.name],
                **column_params(part), inverse=True
            )
    spec = {
        "format_version": 1, "name": "default",
        "description": describe_parts(received, produced),
        "inputs": {
            part.name: {
                "shape": [2, *part.written],
                **({"dtype": "complex64"} if part.complex else {})
            } for part in received
        },
        "nodes": draft.nodes, "outputs": heads
    }

    return spec


def enter_singles(draft: Draft, received: list[Part]) -> None:
    """
    1 つだけのチャンネルか列の軸を省いて書いた受け取るものに, その軸を足す関数

    軸の番号は, バッチの軸の無い 1 件だけの値も渡せるように後ろから数える

    Parameters
    ----------
    draft: Draft
        出すものまで書き終えた定義 (ノードを足す)
    received: list[Part]
        受け取るもの

    Returns
    ----------
    None
    """
    for part in received:
        if not part.single:
            continue
        size = [-1, 1] if part.kind in CHANNEL_LAST else [1, -1]
        put_first(draft, part, "channel", "nn.Unflatten",
                  dim=-len(part.written), unflattened_size=size)


def enter_standard(draft: Draft, received: list[Part]) -> None:
    """
    受け取るものを, 平均を引いて幅で割ってから使うようにする関数

    平均と幅は画像, 波形, 格子ならチャンネルごと, ほかは最後の軸の列ごとに持
    つ. 初めは何も変えない値なので, 入れなければこの部品の無いモデルと同じ値
    を出す. 範囲か, 上下する回数を書いた座標には置かない

    Parameters
    ----------
    draft: Draft
        出すものまで書き終えた定義 (ノードを足す)
    received: list[Part]
        受け取るもの

    Returns
    ----------
    None
    """
    for part in received:
        if part.limits or part.cycles:
            continue
        put_first(draft, part, "standard", "op.Standardize",
                  **column_params(part))


def column_params(part: Part) -> dict[str, int]:
    """
    平均と幅を, 列かチャンネルごとに持つ部品の引数を返す関数

    Parameters
    ----------
    part: Part
        受け取るものか, 出すもの

    Returns
    ----------
    params: dict[str, int]
        op.Standardize の size と trailing (1 つだけなら空)
    """
    first = part.kind in CHANNEL_FIRST
    sizes = [1, *part.shape]
    size = sizes[1] if first else sizes[-1]
    if size == 1:
        return {}
    params = {"size": size}
    if first:
        params["trailing"] = len(part.shape) - 1

    return params


def put_first(
    draft: Draft, part: Part, label: str, unit: str, **params: Any
) -> None:
    """
    受け取るもののすぐ後に, ノードを 1 つ挟む関数

    中の層は変えず, 入力を直接読むノードの入力元だけを, 挟んだノードに替える

    Parameters
    ----------
    draft: Draft
        出すものまで書き終えた定義 (ノードを足す)
    part: Part
        受け取るもの
    label: str
        ノードの名前の後ろに付ける言葉
    unit: str
        部品の名前
    **params: Any
        部品の引数

    Returns
    ----------
    None
    """
    inner = {**draft.nodes}
    name = draft.add(f"{part.name}_{label}", unit, part.name, **params)
    for node in inner.values():
        node["inputs"] = renamed_source(node["inputs"], part.name, name)
    draft.nodes = {name: draft.nodes[name], **inner}


def renamed_source(source: Any, old: str, new: str) -> Any:
    """
    ノードの入力元のうち, 1 つの名前だけを替える関数

    Parameters
    ----------
    source: Any
        入力元 (名前, 名前の並び, 部品が受け取る値の名前ごとの入力元)
    old: str
        替える名前
    new: str
        替えた後の名前

    Returns
    ----------
    renamed: Any
        替えた入力元
    """
    if isinstance(source, Mapping):
        renamed: Any = {key: renamed_source(item, old, new)
                        for key, item in source.items()}
    elif isinstance(source, list):
        renamed = [renamed_source(item, old, new) for item in source]
    else:
        renamed = new if source == old else source

    return renamed


def write_heads(
    draft: Draft, received: list[Part], produced: list[Part]
) -> dict[str, str]:
    """
    受け取るものを 1 本の特徴にまとめ, 出すものごとの頭を書く関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    heads: dict[str, str]
        出すものの名前ごとの, 値を出すノードの名前
    """
    if deep_axes(received, produced):
        tell_numbers(draft, received)
    fields = read_fields(draft, received, produced)
    clouds = {
        part.name: read_points(draft, part)
        for part in received if part.kind == "points"
    }
    shared = mix_features(draft, received, fields, clouds)
    heads = {}
    for part in produced:
        cloud = matching_cloud(part, received)
        if part.kind in (*CHANNEL_FIRST, *CHANNEL_LAST):
            heads[part.name] = write_field(draft, part, shared, fields)
        elif cloud is not None:
            heads[part.name] = write_points(
                draft, part, shared, clouds[cloud.name]
            )
        else:
            heads[part.name] = write_vector(draft, part, shared)

    return heads


def write_periodic(
    draft: Draft, received: list[Part], produced: list[Part]
) -> dict[str, str]:
    """
    端がつながる格子を受け取り, 同じ大きさの格子を出すノードを書く関数

    入力を学習の細かさに直してつなぎ, 端を詰めた畳み込みを間隔を空けて重ねる

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    heads: dict[str, str]
        出すものの名前ごとの, 値を出すノードの名前

    Raises
    ----------
    ValueError
        periodic がそろわない場合, 空間の大きさがそろわない場合と, 実数の格子
        でないものか 4 より小さい軸がある場合
    """
    for part in received:
        if not part.periodic:
            raise ValueError(
                f"受け取るもの {part.name} に periodic がありません。端がつながる"
                "格子のモデルでは、受け取るもの全てに periodic を true と書いて"
                "ください。"
            )
    parts = [*received, *produced]
    for part in parts:
        if part.kind not in CHANNEL_FIRST or part.complex:
            raise ValueError(
                f"{part.name} は実数の波形、画像、格子ではありません。端がつな"
                "がる格子のモデルは実数の波形、画像、格子だけを受け取り、出し"
                "ます。periodic を外してください。"
            )
    sizes = list(received[0].shape[1:])
    for part in parts:
        if list(part.shape[1:]) != sizes:
            raise ValueError(
                f"{part.name} の空間の大きさ {list(part.shape[1:])} が、"
                f"{received[0].name} の {sizes} と違います。端がつながる格子の"
                "モデルでは、受け取るものと出すものの空間の大きさをそろえて"
                "ください。"
            )
    if min(sizes) < 4:
        raise ValueError(
            f"端がつながる格子の空間の大きさはどの軸も 4 以上にしてください: "
            f"{sizes}。"
        )

    # 学習の細かさに直してつなぐ
    fine = [
        draft.add(f"{part.name}_fine", "op.PeriodicResize", part.name,
                  size=sizes)
        for part in received
    ]
    node = fine[0] if len(fine) == 1 else draft.add(
        "fields", "op.Concat", fine, dim=1
    )

    # 端を詰めた畳み込みを, 間隔を広げながら重ねる
    unit = f"nn.Conv{len(sizes)}d"
    channels = sum(part.shape[0] for part in received)
    steps = [1, *(step for step in DILATIONS if 4 * step <= min(sizes))]
    for index, step in enumerate(steps, start=1):
        node = draft.layer(
            f"conv{index}", unit, node, in_channels=channels,
            out_channels=draft.width, kernel_size=5, padding=2 * step,
            padding_mode="circular", **({"dilation": step} if step > 1 else {})
        )
        channels = draft.width

    # 出すものごとに分け, 受け取った細かさに戻す
    heads = {
        part.name: draft.add(
            f"{part.name}_back", "op.PeriodicResizeLike", {
                "input": draft.add(
                    f"{part.name}_out", unit, node, in_channels=channels,
                    out_channels=part.shape[0], kernel_size=1
                ),
                "like": received[0].name
            }
        )
        for part in produced
    }

    return heads


def write_near(
    draft: Draft, received: list[Part], produced: list[Part]
) -> dict[str, str]:
    """
    近くの点だけを見る同じ規則で, 同じ大きさの格子を出すノードを書く関数

    近くの点を見る畳み込みは 1 つだけにし, 続く層は点ごとに計算する (重ねると
    見る広さが広くなるため)

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    heads: dict[str, str]
        出すものの名前ごとの, 値を出すノードの名前

    Raises
    ----------
    ValueError
        near か periodic がそろわない場合, 空間の大きさがそろわない場合, 格子
        でないものがある場合と, 端がつながる格子が near より小さい場合
    """
    near, periodic = received[0].near, received[0].periodic
    for part in received:
        if (part.near, part.periodic) != (near, periodic):
            raise ValueError(
                f"受け取るもの {part.name} と {received[0].name} の near か "
                "periodic が違います。近くの点だけを見るモデルでは、受け取るもの"
                "全てに同じ値を書いてください。"
            )
    parts, sizes = [*received, *produced], received[0].shape[1:]
    for part in parts:
        if part.kind not in CHANNEL_FIRST:
            raise ValueError(
                f"{part.name} は{KIND_NAMES[part.kind]}です。近くの点だけを見る"
                "モデルは波形、画像、格子だけを受け取り、出します。near を外す"
                "か、kind を wave、image、grid のどれかにしてください。"
            )
        if part.shape[1:] != sizes:
            raise ValueError(
                f"{part.name} の空間の大きさ {list(part.shape[1:])} が、"
                f"{received[0].name} の {list(sizes)} と違います。近くの点だけを"
                "見るモデルでは、受け取るものと出すものの空間の大きさをそろえて"
                "ください。"
            )
    if periodic and min(sizes) < near:
        raise ValueError(
            f"端がつながる格子の空間の大きさ {list(sizes)} は、どの軸も near "
            f"({near}) 以上にしてください。"
        )

    # 近くの点を見る層と, 点ごとに混ぜる層
    joined = join_features(draft, "fields", [
        Feature(enter_part(draft, part), part.shape[0], sizes)
        for part in received
    ])
    unit = f"nn.Conv{len(sizes)}d"
    node = draft.layer(
        "near", unit, joined.node, in_channels=joined.channels,
        out_channels=draft.width, kernel_size=2 * near + 1, padding=near,
        **({"padding_mode": "circular"} if periodic else {})
    )
    for index in range(draft.depth - 1):
        node = draft.layer(
            f"mix{index + 1}", unit, node, in_channels=draft.width,
            out_channels=draft.width, kernel_size=1
        )
    heads = {
        part.name: add_head(
            draft, part, unit, node, in_channels=draft.width,
            out_channels=part.shape[0], kernel_size=1
        )
        for part in produced
    }

    return heads


def is_size(value: Any) -> bool:
    """
    1 以上の整数かを返す関数

    Parameters
    ----------
    value: Any
        値 (NumPy の整数も可)

    Returns
    ----------
    valid: bool
        1 以上の整数なら True (真偽値は False)
    """
    valid = (
        isinstance(value, Integral) and not isinstance(value, bool)
        and value >= 1
    )

    return valid


def read_part(
    name: Any, item: Any, label: str, extra: tuple[str, ...] = (),
    owner: str = "座標なら"
) -> Part:
    """
    受け取るものか出すもの 1 つの, 名前と形と種類を読む関数

    Parameters
    ----------
    name: Any
        名前
    item: Any
        shape と kind の辞書
    label: str
        エラーの文での呼び方 (受け取るもの か 出すもの)
    extra: tuple[str, ...] = ()
        shape と kind のほかに書ける項目の名前
    owner: str = "座標なら"
        extra の項目を書ける場合を表す言葉 (エラーの文に使う)

    Returns
    ----------
    part: Part
        読んだ中身 (kind を省いた場合, 種類は空の文字)

    Raises
    ----------
    ValueError
        名前, 項目, 形, 種類を読めない場合と, 軸の数が種類に合わない場合
    """
    # 定義に書ける名前か
    if not isinstance(name, str) or not NAME_PATTERN.match(name) or (
        keyword.iskeyword(name)
    ):
        raise ValueError(
            f"{label}の名前 {name!r} は英字か _ で始まり英数字と _ だけから"
            "なる名前 (予約語を除く) にしてください。"
        )

    # 項目と形
    if not isinstance(item, Mapping) or not {"shape"} <= set(item) <= {
        "shape", "kind", "complex", *extra
    }:
        more = "。複素数なら complex も書けます" + (
            f"。{owner} {'、'.join(extra[:-1])} と {extra[-1]} も書けます"
            if extra else ""
        )
        raise ValueError(
            f"{label} {name} は shape と kind (省略可) の辞書にしてください"
            f"{more}。"
        )
    shape = item["shape"]
    listed = isinstance(shape, Iterable) and not isinstance(shape, str)
    if not listed or not all(is_size(size) for size in shape):
        raise ValueError(
            f"{label} {name} の shape {shape!r} を読めません。バッチの軸を"
            "除いた 1 件の形を、1 以上の整数で並べてください。"
        )
    sizes = tuple(int(size) for size in shape)

    # 種類と, 種類ごとの軸の数. 1 チャンネルの波形や画像はその軸を省ける
    kind, single = item.get("kind") or "", False
    if kind and (not isinstance(kind, str) or kind not in KIND_NAMES):
        raise ValueError(
            f"{label} {name} の kind {kind!r} は使えません。使えるのは "
            f"{'、'.join(KIND_NAMES)} です。"
        )
    if kind:
        axes, least, most = KIND_AXES[kind]
        single = kind in SINGLE_AXES and len(sizes) == least - 1
        if single:
            sizes = (*sizes, 1) if kind in CHANNEL_LAST else (1, *sizes)
        elif len(sizes) < least or most is not None and len(sizes) > most:
            unit = "1 列" if kind in CHANNEL_LAST else "1 チャンネル"
            raise ValueError(
                f"{label} {name} の shape {list(sizes)} は{KIND_NAMES[kind]}"
                f"の形ではありません。バッチの軸を除いた 1 件の形を「{axes}」"
                "で書いてください。" + (
                    f"{unit}なら「{SINGLE_AXES[kind]}」だけでも書けます。"
                    if kind in SINGLE_AXES else ""
                )
            )

    # 値が複素数か
    imaginary = item.get("complex", False)
    if not isinstance(imaginary, bool):
        raise ValueError(
            f"{label} {name} の complex は true か false にしてください: "
            f"{imaginary!r}。"
        )
    if imaginary and kind == "coordinate":
        raise ValueError(
            f"{label} {name} は座標なので、complex を書けません。複素数の値な"
            "ら kind を vector にしてください。"
        )
    part = Part(name, kind, sizes, complex=imaginary, single=single)

    return part


def read_limits(part: Part, item: Mapping) -> Optional[tuple]:
    """
    座標の範囲を読む関数

    Parameters
    ----------
    part: Part
        受け取るもの (種類は決めた後)
    item: Mapping
        受け取るものの辞書

    Returns
    ----------
    limits: Optional[tuple]
        範囲の下の端と上の端 (書いていなければ None)

    Raises
    ----------
    ValueError
        座標でないものに書いた場合と, low と high を読めない場合
    """
    given = [item.get(key) for key in LIMIT_KEYS]
    if all(value is None for value in given):
        return None
    if part.kind != "coordinate":
        raise ValueError(
            f"受け取るもの {part.name} は{KIND_NAMES[part.kind]}なので、low と "
            "high を書けません。座標なら kind を coordinate にしてください。"
        )

    # 定義に書けるように, NumPy の数は Python の数にする
    if not all(
        isinstance(value, Real) and not isinstance(value, bool)
        and math.isfinite(value) for value in given
    ):
        raise ValueError(
            f"受け取るもの {part.name} の範囲を読めません。low と high の両方"
            "に、範囲の下の端と上の端の数を 1 つずつ書いてください。"
        )
    low, high = (
        int(value) if isinstance(value, Integral) else float(value)
        for value in given
    )
    if not low < high:
        raise ValueError(
            f"受け取るもの {part.name} の low {low} は high {high} より小さく"
            "してください。"
        )
    limits = (low, high)

    return limits


def read_cycles(
    part: Part, item: Mapping, imaginary: bool
) -> Optional[Union[int, float]]:
    """
    座標の範囲の中で, 値が上下する回数を読む関数

    Parameters
    ----------
    part: Part
        受け取るもの (種類は決めた後)
    item: Mapping
        受け取るものの辞書
    imaginary: bool
        受け取るものに複素数があるか

    Returns
    ----------
    cycles: Optional[Union[int, float]]
        回数 (書いていなければ None)

    Raises
    ----------
    ValueError
        座標でないものか, 複素数を受け取るモデルに書いた場合と, 0 より大きい
        有限の数でない場合
    """
    given = item.get(CYCLE_KEY)
    if given is None:
        return None
    if part.kind != "coordinate":
        raise ValueError(
            f"受け取るもの {part.name} は{KIND_NAMES[part.kind]}なので、cycles "
            "を書けません。座標なら kind を coordinate にしてください。"
        )
    if not isinstance(given, Real) or isinstance(given, bool) or not (
        math.isfinite(given) and given > 0
    ):
        raise ValueError(
            f"受け取るもの {part.name} の cycles には、座標が範囲の端から端ま"
            "で動く間に値が上下する回数 (山と谷の 1 組で 1 回) を、0 より大き"
            f"い数で書いてください: {given!r}。"
        )
    # 複素数の活性化関数は位相を残すものなので, sin に替えられない
    if imaginary:
        raise ValueError(
            f"複素数を受け取るモデルでは、座標 {part.name} に cycles を書けま"
            "せん。cycles を外すか、複素数を実部と虚部の 2 つに分けて渡してく"
            "ださい。"
        )
    cycles = int(given) if isinstance(given, Integral) else float(given)

    return cycles


def read_output_limits(part: Part, item: Mapping) -> Optional[tuple]:
    """
    出すものの範囲を読む関数

    Parameters
    ----------
    part: Part
        出すもの (種類は決めた後)
    item: Mapping
        出すものの辞書

    Returns
    ----------
    limits: Optional[tuple]
        範囲の下の端と上の端 (数 1 つか, 要素ごとの数と None の並び)

    Raises
    ----------
    ValueError
        複素数に書いた場合, low と high を読めない場合と, 並べた数が最後の軸
        の要素の数と違う場合
    """
    # 定義に書けるように, NumPy の数と配列は Python の数と並びにする
    low, high = (
        value.tolist() if hasattr(value, "tolist") else value
        for value in (item.get(key) for key in LIMIT_KEYS)
    )
    if low is None and high is None:
        return None
    if part.complex:
        raise ValueError(
            f"出すもの {part.name} は複素数なので、low と high を書けません。範"
            "囲を決めるなら、実部と虚部を、別々の実数の出すものにしてください。"
        )
    problem = range_problem(low, high)
    if problem:
        raise ValueError(f"出すもの {part.name} の範囲を読めません。{problem}")
    if not isinstance(low, (list, tuple)):
        return low, high

    # 要素ごとの範囲は要素が最後の軸に並ぶ種類だけ
    low, high = (
        [value.item() if hasattr(value, "item") else value for value in ends]
        for ends in (low, high)
    )
    if part.kind in CHANNEL_FIRST or not part.shape:
        raise ValueError(
            f"出すもの {part.name} の範囲を読めません。要素ごとの low と high "
            "を書けるのは数の並び、時系列、点の集まりだけです。ほかの形には、"
            "数を 1 つずつ書いてください。"
        )
    if len(low) != part.shape[-1]:
        raise ValueError(
            f"出すもの {part.name} の範囲を読めません。low と high の数が合いま"
            f"せん。shape の最後の数と同じ {part.shape[-1]} 個ずつ並べてくださ"
            "い。"
        )
    limits = None if all(
        None in ends for ends in zip(low, high)
    ) else (low, high)

    return limits


def read_inputs(inputs: Any) -> list[Part]:
    """
    受け取るものを全て読み, 省いた種類を決める関数

    Parameters
    ----------
    inputs: Any
        受け取るものの名前ごとの shape と kind

    Returns
    ----------
    received: list[Part]
        受け取るもの (書いた順)

    Raises
    ----------
    ValueError
        1 つも無い場合, 読めないものがある場合と, 使えない名前を付けた場合
    """
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("受け取るものを 1 つ以上書いてください。")
    # periodic と near は座標でないものに書くので, 座標の読み取りに渡さない
    received = [
        read_part(
            name, {key: value for key, value in item.items()
                   if key not in (PERIODIC_KEY, NEAR_KEY)
                   } if isinstance(item, Mapping) else item,
            "受け取るもの", (*LIMIT_KEYS, CYCLE_KEY)
        )
        for name, item in inputs.items()
    ]
    for part in received:
        if part.name in EXPORT_NAMES:
            raise ValueError(
                f"受け取るものの名前 {part.name} はモデルのコードで使う名前"
                f"と重なります。{part.name}_input のような別の名前に変えて"
                "ください。"
            )

    # 数 1 つの入力だけなら, 方程式の x や t とみなす
    single = all(math.prod(part.shape) == 1 and len(part.shape) < 2
                 for part in received)
    for part in received:
        part.kind = part.kind or guess_input(
            part.shape, single and not part.complex
        )
        part.limits = read_limits(part, inputs[part.name])
        part.cycles = read_cycles(part, inputs[part.name],
                                  any(other.complex for other in received))
        periodic = inputs[part.name].get(PERIODIC_KEY, False)
        if not isinstance(periodic, bool):
            raise ValueError(
                f"受け取るもの {part.name} の periodic は、true か false にして"
                f"ください: {periodic!r}。"
            )
        part.periodic = periodic
        near = inputs[part.name].get(NEAR_KEY)
        if near is not None and not is_size(near):
            raise ValueError(
                f"受け取るもの {part.name} の near には、何点先までを見るかを、1 "
                f"以上の整数で書いてください: {near!r}。"
            )
        part.near = None if near is None else int(near)

    return received


def guess_input(shape: tuple[int, ...], single: bool) -> str:
    """
    種類を省いた受け取るものの種類を, 形から決める関数

    2 つの軸の形は ML-EDA の配列に合わせて波形とみなし, 先頭のほうが大きい
    ときだけ時系列とみなす. 点の集まりは kind を書いたときだけになる

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の形
    single: bool
        受け取るものが全て数 1 つか

    Returns
    ----------
    kind: str
        種類
    """
    if single:
        kind = "coordinate"
    elif len(shape) == 2:
        kind = "series" if shape[0] > shape[1] else "wave"
    else:
        kind = {3: "image", 4: "grid"}.get(len(shape), "vector")

    return kind


def read_outputs(outputs: Any, received: list[Part]) -> list[Part]:
    """
    出すものを全て読み, 省いた種類を決める関数

    Parameters
    ----------
    outputs: Any
        出すものの名前ごとの shape と kind
    received: list[Part]
        受け取るもの

    Returns
    ----------
    produced: list[Part]
        出すもの (書いた順)

    Raises
    ----------
    ValueError
        1 つも無い場合, 読めないものがある場合と, 座標か上下する回数を書いた
        場合
    """
    if not isinstance(outputs, Mapping) or not outputs:
        raise ValueError("出すものを 1 つ以上書いてください。")
    for name, item in outputs.items():
        if isinstance(item, Mapping) and CYCLE_KEY in item:
            raise ValueError(
                f"出すもの {name} には、cycles を書けません。値が上下する回数 "
                "(山と谷の 1 組で 1 回) は受け取るもののうち座標の方に書いて"
                "ください。"
            )
    produced = [
        read_part(name, item, "出すもの", LIMIT_KEYS, "実数の範囲を決めるなら")
        for name, item in outputs.items()
    ]
    for part in produced:
        if part.kind == "coordinate":
            raise ValueError(
                f"出すもの {part.name} の kind に coordinate は使えません。"
                "座標の値を出すなら vector にしてください。"
            )
        # 軸を省いて書いた入力と同じ形なら, 出すものも同じ書き方とみなす
        same = None if part.kind else next((
            other for other in received
            if other.single and other.written == part.shape
        ), None)
        if same is not None:
            part.kind, part.shape, part.single = same.kind, same.shape, True
        part.kind = part.kind or guess_output(part.shape, received)
        part.limits = read_output_limits(part, outputs[part.name])

    return produced


def guess_output(shape: tuple[int, ...], received: list[Part]) -> str:
    """
    種類を省いた出すものの種類を, 形と受け取るものから決める関数

    2 つの軸の形は, 並びの長さが同じ入力があればその入力と同じ種類にする

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の形
    received: list[Part]
        受け取るもの

    Returns
    ----------
    kind: str
        種類
    """
    # 並びの軸は時系列と点の集まりでは先頭, 波形と 1 次元の格子では最後
    kind = guess_input(shape, single=False)
    if len(shape) == 2:
        for part in received:
            leading = part.kind in ("series", "points")
            trailing = part.kind in CHANNEL_FIRST and len(part.shape) == 2
            if leading and part.shape[0] == shape[0] or (
                trailing and part.shape[1] == shape[1]
            ):
                kind = part.kind
                break

    return kind


def field_shape(part: Part) -> tuple[int, ...]:
    """
    畳み込みで読む種類の形を, チャンネルを先頭にした並びで返す関数

    Parameters
    ----------
    part: Part
        受け取るものか出すもの

    Returns
    ----------
    shape: tuple[int, ...]
        (チャンネル, 空間...)
    """
    shape = part.shape[::-1] if part.kind in CHANNEL_LAST else part.shape

    return shape


def field_axes(parts: list[Part]) -> set[int]:
    """
    画像, 波形, 時系列, 格子の, 空間の軸の数を集める関数

    Parameters
    ----------
    parts: list[Part]
        受け取るものか出すもの

    Returns
    ----------
    axes: set[int]
        空間の軸の数 (波形と時系列は 1, 画像は 2, 格子は 1 から 3)
    """
    axes = {
        len(part.shape) - 1 for part in parts
        if part.kind in (*CHANNEL_FIRST, *CHANNEL_LAST)
    }

    return axes


def deep_axes(received: list[Part], produced: list[Part]) -> set[int]:
    """
    段を畳み込みで読み直す課題の, 空間の軸の数を返す関数

    Parameters
    ----------
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    axes: set[int]
        受け取るものと出すもののどちらにもある, 1 か 2 の軸の数
    """
    if any(part.complex for part in received):
        return set()
    axes = (field_axes(received) & field_axes(produced)) - {3}

    return axes


def enter_part(draft: Draft, part: Part) -> str:
    """
    受け取るものを, 最初の層が読める値にする関数

    範囲を書いた座標は -1 から 1 に直し, 上下する回数を書いた座標は値の幅を
    広げる. 複素数の計算に混ぜる実数の値は虚部が 0 の複素数にする

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        受け取るもの

    Returns
    ----------
    node: str
        最初の層が読む, 入力かノードの名前
    """
    node = part.name
    if part.limits:
        low, high = part.limits
        node = draft.add(f"{node}_range", "op.Rescale", node, low=low,
                         high=high)
    if part.cycles:
        # -1 から 1 の間に sin が 1 回上下するのは, 中の値が 2 pi 動くとき
        node = draft.add(
            f"{part.name}_cycles", "op.Scale", node,
            factor=float(f"{math.pi * part.cycles / SINE_FREQUENCY:.6g}")
        )
    if draft.complex and not part.complex:
        node = draft.add(f"{part.name}_complex", "complex.FromRealImag",
                         {"real": node})

    return node


def read_fields(
    draft: Draft, received: list[Part], produced: list[Part]
) -> list[Field]:
    """
    画像, 波形, 時系列, 格子を, 空間の大きさが同じものごとにまとめて
    畳み込みで読む関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    fields: list[Field]
        組ごとの, つないだ入力と段ごとの特徴
    """
    # 空間の大きさが同じ入力の組 (時系列は軸を入れ替える)
    groups: dict[tuple[int, ...], list[Feature]] = {}
    for part in received:
        if part.kind not in (*CHANNEL_FIRST, *CHANNEL_LAST):
            continue
        channels, *sizes = field_shape(part)
        node = enter_part(draft, part)
        if part.kind in CHANNEL_LAST:
            node = draft.add(f"{node}_swap", "op.Transpose", node, dim0=1,
                             dim1=2)
        groups.setdefault(tuple(sizes), []).append(
            Feature(node, channels, tuple(sizes))
        )

    # 空間の軸の数が同じものを出すときだけ, 元の細かさの段を残す
    wanted = field_axes(produced)
    fields = []
    for sizes, members in groups.items():
        source = join_features(draft, f"{members[0].node}_stack", members)
        fields.append(Field(source, shrink_field(
            draft, source, keep=len(sizes) in wanted
        )))

    return fields


def join_features(
    draft: Draft, name: str, features: list[Feature]
) -> Feature:
    """
    空間の大きさが同じ特徴を, チャンネルの軸でつなぐ関数

    空間の軸が無い特徴は, バッチの前に軸を足して渡せるように後ろから数える

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        つなぐノードの名前
    features: list[Feature]
        特徴 (1 つなら, ノードを足さずにそのまま返す)

    Returns
    ----------
    joined: Feature
        つないだ特徴
    """
    if len(features) == 1:
        return features[0]
    node = draft.add(name, "op.Concat", [item.node for item in features],
                     dim=1 if features[0].sizes else -1)
    channels = sum(item.channels for item in features)

    joined = Feature(node, channels, features[0].sizes)

    return joined


def add_conv(
    draft: Draft, name: str, source: Feature, channels: int,
    strides: Optional[list[int]] = None
) -> Feature:
    """
    畳み込みと活性化関数を足す関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        畳み込みのノードの名前
    source: Feature
        読む特徴
    channels: int
        出すチャンネルの数
    strides: Optional[list[int]] = None
        空間の軸ごとの縮める割合 (1, 2, 4. None は縮めない)

    Returns
    ----------
    feature: Feature
        空間の大きさが, 割った数の切り上げになった特徴
    """
    # 1/4 に縮める軸だけ, 飛ばす所が無いようにカーネルを広げる
    strides = strides or [1] * len(source.sizes)
    kernels = [7 if stride == 4 else 3 for stride in strides]
    moved = {"stride": axis_value(strides)} if max(strides) > 1 else {}
    node = draft.layer(
        name, f"nn.Conv{len(source.sizes)}d", source.node,
        in_channels=source.channels, out_channels=channels,
        kernel_size=axis_value(kernels),
        padding=axis_value([kernel // 2 for kernel in kernels]), **moved
    )
    sizes = tuple(
        math.ceil(size / stride)
        for size, stride in zip(source.sizes, strides, strict=True)
    )
    feature = Feature(node, channels, sizes)

    return feature


def refine_level(draft: Draft, name: str, feature: Feature) -> Feature:
    """
    段の特徴を, 大きさを変えずに畳み込みで読み直し, 元の特徴に足す関数

    読み直した値を元の特徴に足す. 正規化は値の大きさを消すので入れない. 複素
    数と, 3 次元の格子か DEEP_CELLS より位置の多い段はそのまま返す. 数の並びや
    座標もあれば全ての位置に足す

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        段のノードの名前
    feature: Feature
        段の特徴

    Returns
    ----------
    refined: Feature
        同じチャンネルの数と空間の大きさの特徴
    """
    if draft.complex or len(feature.sizes) > 2 or (
        math.prod(feature.sizes) > DEEP_CELLS
    ):
        return feature
    unit = f"nn.Conv{len(feature.sizes)}d"
    same = {
        "in_channels": feature.channels, "out_channels": feature.channels,
        "kernel_size": 3, "padding": 1
    }
    inside = draft.add(f"{name}_refine1", unit, feature.node, **same)
    if draft.told is not None:
        spread = spread_vector(
            draft, f"{name}_told", draft.told, feature.channels, feature.sizes
        )
        inside = draft.add(f"{name}_told_add", "op.Add", [inside, spread])
    inside = draft.activate(f"{name}_refine1_act", inside, draft.activation)
    change = draft.add(f"{name}_refine2", unit, inside, **same)
    refined = Feature(
        draft.add(f"{name}_sum", "op.Add", [feature.node, change]),
        feature.channels, feature.sizes
    )

    return refined


def spread_vector(
    draft: Draft, name: str, vector: Feature, channels: int,
    sizes: tuple[int, ...]
) -> str:
    """
    位置の無い特徴を, 段の特徴の全ての位置に足せる形にする関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        ノードの名前の始まり
    vector: Feature
        位置の無い特徴
    channels: int
        段の特徴のチャンネルの数
    sizes: tuple[int, ...]
        段の特徴の空間の大きさ

    Returns
    ----------
    node: str
        空間の軸を 1 にした, 足す値のノードの名前
    """
    changed = draft.add(
        f"{name}_fc", as_complex("nn.Linear") if draft.complex else
        "nn.Linear", vector.node, in_features=vector.channels,
        out_features=channels
    )
    node = draft.add(f"{name}_whole", "op.Reshape", changed,
                     shape=[channels, *[1] * len(sizes)])

    return node


def axis_value(values: list[int]) -> Union[int, list[int]]:
    """
    空間の軸ごとの値を, 全て同じなら 1 つの数にする関数

    Parameters
    ----------
    values: list[int]
        空間の軸ごとの値

    Returns
    ----------
    value: Union[int, list[int]]
        部品の引数に書く値
    """
    value = values[0] if len(set(values)) == 1 else list(values)

    return value


def fine_channels(
    width: int, received: list[Part], produced: list[Part]
) -> int:
    """
    一番細かい段のチャンネルの数を決める関数

    チャンネルの数が多い入力と, 位置の数が少ないまま位置を残して出す課題は,
    細い段を通すと中身が失われるので, 段を広げる

    Parameters
    ----------
    width: int
        特徴の幅
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    channels: int
        一番細かい段のチャンネルの数 (下限は 8, 上限は width の 2 倍)
    """
    shapes = [field_shape(part) for part in [*received, *produced]
              if part.kind in (*CHANNEL_FIRST, *CHANNEL_LAST)]
    many = max((shape[0] for shape in shapes), default=0)
    cells = max((math.prod(shape[1:]) for shape in shapes), default=0)

    # 位置が多いと, 一番細かい段の計算が学習の時間のほとんどを占める
    limit = width if cells > WIDE_CELLS else 2 * width
    narrow = min(width, max(8, width // 4))
    if deep_axes(received, produced):
        narrow = max(narrow, min(
            width, round(narrow * math.sqrt(FEW_CELLS / cells))
        ))
    channels = max(narrow, min(limit, many // 4))

    return channels


def shrink_field(draft: Draft, source: Feature, keep: bool) -> list[Feature]:
    """
    入力を, 空間の大きさが NEAR 以下になるまで畳み込みで縮める関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    source: Feature
        つないだ入力
    keep: bool
        元の細かさの段を置き, どの段も畳み込みで読み直すか

    Returns
    ----------
    levels: list[Feature]
        細かい順の段ごとの特徴 (1 つ以上)
    """
    # 縮める割合の並び (縮める軸が無い小さな入力も, 1 回は読む)
    plan = []
    sizes = source.sizes
    if keep or max(sizes) <= NEAR:
        plan.append([1] * len(sizes))
    while max(sizes) > NEAR:
        strides = [
            4 if size > FAR else 2 if size > NEAR else 1 for size in sizes
        ]
        sizes = tuple(
            math.ceil(size / stride)
            for size, stride in zip(sizes, strides, strict=True)
        )
        plan.append(strides)

    # 粗い段ほどチャンネルを増やす (上限は width か, 一番細かい段の数の大きい方)
    levels = []
    current = source
    for index, strides in enumerate(plan):
        channels = min(max(draft.width, draft.fine), draft.fine * 2 ** index)
        current = add_conv(
            draft, f"{source.node}_conv{index + 1}", current, channels,
            strides
        )
        if keep:
            current = refine_level(draft, f"{source.node}_conv{index + 1}",
                                   current)
        levels.append(current)

    return levels


def read_points(draft: Draft, part: Part) -> str:
    """
    点の集まりを, 点ごとの特徴にする関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        点の集まり

    Returns
    ----------
    node: str
        点ごとの特徴 (バッチ, 点の数, width) のノードの名前
    """
    # 全結合は最後の軸にかかるので, 点ごとに同じ重みで読む
    first = draft.layer(
        f"{part.name}_point1", "nn.Linear", enter_part(draft, part),
        in_features=part.shape[1], out_features=draft.width
    )
    node = draft.layer(
        f"{part.name}_point2", "nn.Linear", first,
        in_features=draft.width, out_features=draft.width
    )

    return node


def read_numbers(draft: Draft, received: list[Part]) -> Optional[Feature]:
    """
    数の並びと座標を, 1 本の並びにそろえてからつなぐ関数

    バッチの前に足した軸を残すため, 軸は後ろから数える

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの

    Returns
    ----------
    numbers: Optional[Feature]
        つないだ並び. 数の並びも座標も無ければ None
    """
    flats = []
    for part in received:
        if part.kind not in ("vector", "coordinate"):
            continue
        node = enter_part(draft, part)
        if not part.shape:
            node = draft.add(f"{node}_column", "nn.Unflatten", node, dim=-1,
                             unflattened_size=[-1, 1])
        elif len(part.shape) > 1:
            node = draft.add(f"{node}_flat", "nn.Flatten", node,
                             start_dim=-len(part.shape))
        flats.append(Feature(node, math.prod(part.shape), ()))
    numbers = join_features(draft, "numbers", flats) if flats else None

    return numbers


def tell_numbers(draft: Draft, received: list[Part]) -> None:
    """
    数の並びと座標を全ての段に渡す準備をする関数

    一番粗い段だけに渡すと, 数で形を大きく動かす課題で動きを学べないため

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足し, numbers と told を入れる)
    received: list[Part]
        受け取るもの

    Returns
    ----------
    None
    """
    draft.numbers = read_numbers(draft, received)
    if draft.numbers is None:
        return
    first = draft.layer(
        "told1", "nn.Linear", draft.numbers.node, draft.activation,
        in_features=draft.numbers.channels, out_features=draft.width
    )
    draft.told = Feature(draft.layer(
        "told2", "nn.Linear", first, draft.activation,
        in_features=draft.width, out_features=draft.width
    ), draft.width, ())


def mix_features(
    draft: Draft, received: list[Part], fields: list[Field],
    clouds: dict[str, str]
) -> str:
    """
    全ての受け取るものの特徴を 1 本につなぎ, 全結合の層で混ぜる関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    received: list[Part]
        受け取るもの
    fields: list[Field]
        畳み込みで読んだ組
    clouds: dict[str, str]
        点の集まりの名前ごとの, 点ごとの特徴のノード

    Returns
    ----------
    node: str
        混ぜた特徴 (バッチ, width) のノードの名前
    """
    # 数の並びと座標はそのままつなぐ
    numbers = draft.numbers or read_numbers(draft, received)
    ends = [numbers] if numbers else []

    # 畳み込みの一番粗い段 (平均せずに並べる) と, 点ごとの特徴の最大値
    for item in fields:
        last = item.levels[-1]
        cells = last.channels * math.prod(last.sizes)
        flat = draft.add(f"{item.source.node}_flat", "nn.Flatten", last.node)
        ends.append(Feature(draft.layer(
            f"{item.source.node}_fc", "nn.Linear", flat, draft.activation,
            in_features=cells, out_features=draft.width
        ), draft.width, ()))
    for name, node in clouds.items():
        # 複素数には大小が無いので, 平均でまとめる
        label, unit = ("mean", "op.Mean") if draft.complex else (
            "max", "op.Max"
        )
        ends.append(Feature(
            draft.add(f"{name}_{label}", unit, node, dim=-2), draft.width, ()
        ))

    # ほかの特徴とつなぐ数の並びは, 特徴の数の差で埋もれないよう幅をそろえる
    if numbers and len(ends) > 1:
        ends[0] = Feature(draft.layer(
            "numbers_fc", "nn.Linear", ends[0].node, draft.activation,
            in_features=ends[0].channels, out_features=draft.width
        ), draft.width, ())
    joined = join_features(draft, "join", ends)
    node, size = joined.node, joined.channels
    for index in range(draft.depth):
        node = draft.layer(
            f"mix{index + 1}", "nn.Linear", node, draft.activation,
            in_features=size, out_features=draft.width
        )
        size = draft.width

    return node


def add_head(
    draft: Draft, part: Part, unit: str, source: str, **params: Any
) -> str:
    """
    特徴から, 実数か複素数の値を出す層を足す関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        出すもの
    unit: str
        実数の層の部品の名前
    source: str
        特徴のノードの名前
    **params: Any
        層の引数

    Returns
    ----------
    node: str
        値を出すノードの名前
    """
    name = part.name
    if draft.complex == part.complex:
        node = draft.add(f"{name}_head",
                         as_complex(unit) if part.complex else unit, source,
                         **params)
    elif part.complex:
        # 途中の値が実数なら, 実部と虚部を別の層で出して組にする
        node = draft.add(f"{name}_head", "complex.FromRealImag", {
            side: draft.add(f"{name}_{side}", unit, source, **params)
            for side in ("real", "imag")
        })
    else:
        # 途中の値が複素数なら, 実部, 虚部, 大きさから実数を出す
        pair = draft.add(f"{name}_pair", "complex.ToRealImag", source)
        polar = draft.add(f"{name}_polar", "complex.ToPolar", source)
        node = draft.add(f"{name}_head", "op.Add", [
            draft.add(f"{name}_{side}", unit, f"{split}:{side}", **params)
            for split, side in ((pair, "real"), (pair, "imag"),
                                (polar, "magnitude"))
        ])

    return node


def write_vector(draft: Draft, part: Part, shared: str) -> str:
    """
    混ぜた特徴から, 決まった数の値を出す頭を足す関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        出すもの
    shared: str
        混ぜた特徴のノードの名前

    Returns
    ----------
    node: str
        出力のノードの名前
    """
    node = add_head(
        draft, part, "nn.Linear", shared, in_features=draft.width,
        out_features=math.prod(part.shape)
    )
    if not part.shape:
        node = draft.add(f"{part.name}_shape", "nn.Flatten", node,
                         start_dim=-2)
    elif len(part.shape) > 1:
        node = draft.add(f"{part.name}_shape", "nn.Unflatten", node, dim=-1,
                         unflattened_size=list(part.shape))

    return node


def matching_cloud(part: Part, received: list[Part]) -> Optional[Part]:
    """
    点ごとに出せるときの, 点の数が同じ入力を返す関数

    Parameters
    ----------
    part: Part
        出すもの
    received: list[Part]
        受け取るもの

    Returns
    ----------
    cloud: Optional[Part]
        点の数が同じ点の集まり (無い場合と, 点の集まりを出さない場合は None)
    """
    cloud = None
    if part.kind == "points":
        cloud = next((
            item for item in received
            if item.kind == "points" and item.shape[0] == part.shape[0]
        ), None)

    return cloud


def write_points(draft: Draft, part: Part, shared: str, cloud: str) -> str:
    """
    点ごとの特徴に全体の特徴を足し, 点ごとに値を出す頭を足す関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        出すもの
    shared: str
        混ぜた特徴のノードの名前
    cloud: str
        点ごとの特徴のノードの名前

    Returns
    ----------
    node: str
        出力のノードの名前
    """
    # 全体の特徴を, 点の軸を 1 にして全ての点に足す
    whole = draft.add(f"{part.name}_whole", "nn.Unflatten", shared, dim=-1,
                      unflattened_size=[1, draft.width])
    both = draft.add(f"{part.name}_add", "op.Add", [cloud, whole])
    hidden = draft.layer(
        f"{part.name}_fc", "nn.Linear", both, in_features=draft.width,
        out_features=draft.width
    )
    node = add_head(
        draft, part, "nn.Linear", hidden, in_features=draft.width,
        out_features=part.shape[1]
    )

    return node


def write_field(
    draft: Draft, part: Part, shared: str, fields: list[Field]
) -> str:
    """
    画像, 波形, 時系列, 格子を出す頭を足す関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    part: Part
        出すもの
    shared: str
        混ぜた特徴のノードの名前
    fields: list[Field]
        畳み込みで読んだ組

    Returns
    ----------
    node: str
        出力のノードの名前
    """
    # 空間の軸の数が同じ組のうち, 大きさが同じものか, 一番細かいもの
    channels, *sizes = field_shape(part)
    wanted = tuple(sizes)
    usable = [item for item in fields if len(item.source.sizes) == len(wanted)]
    main = max(usable, default=None, key=lambda item: (
        item.source.sizes == wanted, math.prod(item.source.sizes)
    ))
    if main is None:
        feature = start_grid(draft, part.name, shared, wanted)
    else:
        feature = climb_levels(draft, part.name, shared, main, wanted)
    feature = grow_field(draft, part.name, feature, wanted)

    # 大きさの違うほかの組は正解の大きさにそろえて最後に合わせる
    others = [
        resize(draft, f"{part.name}_{item.source.node}", item.source, wanted)
        for item in usable if item is not main
    ]
    if others:
        joined = join_features(draft, f"{part.name}_join", [feature, *others])
        feature = add_conv(draft, f"{part.name}_last", joined,
                           feature.channels)

    # 値を出す畳み込みと, 時系列の軸の並び
    node = add_head(
        draft, part, f"nn.Conv{len(wanted)}d", feature.node,
        in_channels=feature.channels, out_channels=channels, kernel_size=1
    )
    if part.kind in CHANNEL_LAST:
        node = draft.add(f"{part.name}_swap", "op.Transpose", node, dim0=1,
                         dim1=2)

    return node


def start_grid(
    draft: Draft, name: str, shared: str, wanted: tuple[int, ...]
) -> Feature:
    """
    混ぜた特徴から, 広げ始める小さな格子を作る関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        出すものの名前
    shared: str
        混ぜた特徴のノードの名前
    wanted: tuple[int, ...]
        出すものの空間の大きさ

    Returns
    ----------
    feature: Feature
        軸ごとの大きさが NEAR 以下の格子
    """
    # バッチの前に軸を足した値を違う形で返さないように, 後ろの軸だけを分ける
    sizes = tuple(min(NEAR, size) for size in wanted)
    filled = draft.layer(
        f"{name}_fc", "nn.Linear", shared, in_features=draft.width,
        out_features=draft.width * math.prod(sizes)
    )
    node = draft.add(f"{name}_grid", "nn.Unflatten", filled, dim=-1,
                     unflattened_size=[draft.width, *sizes])
    feature = Feature(node, draft.width, sizes)

    return feature


def climb_levels(
    draft: Draft, name: str, shared: str, main: Field,
    wanted: tuple[int, ...]
) -> Feature:
    """
    一番粗い段に全体の特徴を足し, 細かい段の特徴を合わせながら広げる関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        出すものの名前
    shared: str
        混ぜた特徴のノードの名前
    main: Field
        段ごとの特徴を使う組
    wanted: tuple[int, ...]
        出すものの空間の大きさ

    Returns
    ----------
    feature: Feature
        元の細かさか, 出すものの細かさに届いた段の特徴
    """
    # 全体の特徴を, 空間の軸を 1 にして全ての位置に足す
    *finer, last = main.levels
    spread = spread_vector(
        draft, name, Feature(shared, draft.width, ()), last.channels, wanted
    )
    feature = Feature(
        draft.add(f"{name}_add", "op.Add", [last.node, spread]),
        last.channels, last.sizes
    )

    # 出すものより細かい段には上がらない
    for index, level in enumerate(reversed(finer)):
        if all(
            size >= goal
            for size, goal in zip(feature.sizes, wanted, strict=True)
        ):
            break
        raised = resize(draft, f"{name}_up{index + 1}", feature, level.sizes)
        joined = join_features(draft, f"{name}_cat{index + 1}",
                               [raised, level])
        feature = add_conv(draft, f"{name}_merge{index + 1}", joined,
                           level.channels)
        feature = refine_level(draft, f"{name}_merge{index + 1}", feature)

    return feature


def grow_field(
    draft: Draft, name: str, feature: Feature, wanted: tuple[int, ...]
) -> Feature:
    """
    特徴を, 畳み込みを挟みながら, 出すものの大きさまで広げる関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        出すものの名前
    feature: Feature
        広げる特徴
    wanted: tuple[int, ...]
        出すものの空間の大きさ

    Returns
    ----------
    feature: Feature
        空間の大きさが wanted の特徴 (初めから同じなら, 渡した特徴のまま)
    """
    # 1 回に広げるのは 2 倍まで (16 倍より足りない軸は 4 倍ずつ, 出すもののほ
    # うが小さい軸は 1 回)
    step = 1
    while feature.sizes != wanted:
        sizes = tuple(
            min(goal, size * (4 if goal > size * 16 else 2))
            for size, goal in zip(feature.sizes, wanted, strict=True)
        )
        raised = resize(draft, f"{name}_grow{step}", feature, sizes)
        channels = feature.channels
        if step > 1:
            channels = max(channels // 2, min(channels, draft.fine))
        feature = add_conv(draft, f"{name}_conv{step}", raised, channels)
        step += 1

    return feature


def resize(
    draft: Draft, name: str, feature: Feature, sizes: tuple[int, ...]
) -> Feature:
    """
    特徴を, 補間で決めた空間の大きさにする関数

    Parameters
    ----------
    draft: Draft
        書きかけの定義 (ノードを足す)
    name: str
        補間のノードの名前
    feature: Feature
        大きさを変える特徴
    sizes: tuple[int, ...]
        変えた後の空間の大きさ

    Returns
    ----------
    resized: Feature
        大きさをそろえた特徴 (初めから同じなら, 渡した特徴のまま)
    """
    if feature.sizes == sizes:
        return feature
    mode = {1: "linear", 2: "bilinear", 3: "trilinear"}[len(sizes)]
    node = feature.node
    if draft.complex:
        # 補間は複素数を受け取らないので, 実部と虚部を並べて渡す
        node = draft.add(f"{name}_real", "complex.ToChannels", node)
    node = draft.add(
        name, "nn.Upsample", node,
        size=sizes[0] if len(sizes) == 1 else list(sizes), mode=mode
    )
    if draft.complex:
        node = draft.add(f"{name}_complex", "complex.FromChannels", node)
    resized = Feature(node, feature.channels, sizes)

    return resized


def describe_parts(received: list[Part], produced: list[Part]) -> str:
    """
    定義の説明の文を作る関数

    Parameters
    ----------
    received: list[Part]
        受け取るもの
    produced: list[Part]
        出すもの

    Returns
    ----------
    text: str
        画面に出す説明
    """
    # 名前, 種類, 形, 範囲と, 座標で上下する回数の並び
    lists = []
    for parts in (received, produced):
        items = []
        for part in parts:
            sizes = " × ".join(str(size) for size in part.written)
            shown = f" {sizes}" if math.prod(part.shape) > 1 else ""
            if part.limits:
                low, high = part.limits
                shown += "、範囲は要素ごと" if isinstance(low, list) else (
                    f"、範囲 {low}〜{high}"
                )
            if part.cycles:
                shown += f"、上下する回数 {part.cycles}"
            if part.periodic:
                shown += "、端がつながる"
            if part.near:
                shown += f"、{part.near} 点先まで見る"
            kind = KIND_NAMES[part.kind]
            if part.complex:
                # 「複素数の数の並び」とは書かない
                kind = "複素数の" + kind.removeprefix("数の")
            items.append(f"{part.name} ({kind}{shown})")
        lists.append("、".join(items))
    text = (
        "受け取るものと出すものの形から自動で書いた、学習を始めるための出発点。"
        f"受け取るものは {lists[0]}。出すものは {lists[1]}。"
        "課題に合わせて層の数や幅を変えて使う。"
    )

    return text
