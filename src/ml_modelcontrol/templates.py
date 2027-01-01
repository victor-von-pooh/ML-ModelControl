import copy
from collections.abc import Iterable, Sequence
from numbers import Integral
from typing import Any, Optional

from ml_modelcontrol.spec import load_example

# テンプレートごとの, データに合わせて書き換える引数の名前と, 書き換える場所. 場所は
# (種類, 名前, 鍵, 倍率) で, 種類 input は入力の shape の鍵番目の軸, param は
# ノードの引数, shape はノードの引数 shape の鍵番目の要素, item はノードの引数
# の並びの 1 つの要素で, 鍵が (引数, 番号) (値 × 倍率を書く)
TEMPLATE_ARGS: dict[str, dict[str, list[tuple[str, str, Any, int]]]] = {
    "vae": {
        "features": [("input", "x", 1, 1), ("param", "enc1", "in_features", 1),
                     ("param", "dec2", "out_features", 1)],
        "latent": [("param", "enc2", "out_features", 2),
                   ("param", "dec1", "in_features", 1)],
    },
    "gan_generator": {
        "noise": [("input", "z", 1, 1), ("param", "fc1", "in_features", 1)],
        "features": [("param", "fc2", "out_features", 1)],
    },
    "gan_discriminator": {
        "features": [("input", "x", 1, 1),
                     ("param", "fc1", "in_features", 1)],
    },
    "diffusion_denoiser": {
        "features": [("input", "x", 1, 1), ("param", "x_fc", "in_features", 1),
                     ("param", "head", "out_features", 1)],
    },
    "conditional_diffusion_denoiser": {
        "features": [("input", "x", 1, 1), ("param", "x_fc", "in_features", 1),
                     ("param", "head", "out_features", 1)],
        "condition": [("input", "cond", 1, 1),
                      ("param", "cond_fc", "in_features", 1)],
    },
    "contrastive_encoder": {
        "features": [("input", "x", 1, 1),
                     ("param", "fc1", "in_features", 1)],
    },
    "two_tower_retrieval": {
        "users": [("input", "user", 1, 1),
                  ("param", "user_fc1", "in_features", 1)],
        "items": [("input", "item", 1, 1),
                  ("param", "item_fc1", "in_features", 1)],
    },
    "policy_value": {
        "observations": [("input", "obs", 1, 1),
                         ("param", "fc1", "in_features", 1)],
        "actions": [("param", "policy", "out_features", 1)],
    },
    "tabular_autoencoder": {
        "features": [("input", "x", 1, 1), ("param", "enc1", "in_features", 1),
                     ("param", "dec2", "out_features", 1)],
        "bottleneck": [("param", "enc2", "out_features", 1),
                       ("param", "dec1", "in_features", 1)],
    },
    "tabular_uplift": {
        "features": [("input", "x", 1, 1),
                     ("param", "treated1", "in_features", 1),
                     ("param", "control1", "in_features", 1)],
    },
    "tabular_uplift_s": {
        "features": [("input", "x", 1, 1),
                     ("param", "outcome1", "in_features", 1)],
    },
    "tabular_price": {
        "features": [("input", "x", 1, 1),
                     ("param", "units1", "in_features", 1)],
    },
    "tabular_demand": {
        "features": [("input", "x", 1, 1),
                     ("param", "demand1", "in_features", 1)],
        "levels": [("param", "demand2", "out_features", 1)],
    },
    "unet_segmentation": {
        "channels": [("input", "image", 1, 1),
                     ("param", "enc1a", "in_channels", 1)],
        "classes": [("param", "head", "out_channels", 1)],
    },
    "point_cloud_predictor": {
        "points_in": [("input", "observed", 1, 1)],
        "points_out": [("param", "decode2", "out_features", 3),
                       ("shape", "cloud", 0, 1)],
    },
    "point_cloud_classifier": {
        "points": [("input", "points", 1, 1)],
        "classes": [("param", "head2", "out_features", 1)],
    },
    "denoise_audio": {
        "channels": [("input", "x", 1, 1),
                     ("param", "enc", "in_channels", 1),
                     ("param", "head", "out_channels", 1)],
    },
    "field_to_field_2d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "enc1a", "in_channels", 1),
                        ("param", "skip", "in_channels", 1)],
        "channels_out": [("param", "head", "out_channels", 1),
                         ("param", "skip", "out_channels", 1)],
        "height": [("item", "up1", ("size", 0), 1),
                   ("item", "up2", ("size", 0), 1),
                   ("item", "up3", ("size", 0), 1),
                   ("item", "up_x", ("size", 0), 1)],
        "width": [("item", "up1", ("size", 1), 1),
                  ("item", "up2", ("size", 1), 1),
                  ("item", "up3", ("size", 1), 1),
                  ("item", "up_x", ("size", 1), 1)],
    },
    "field_to_field_1d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "enc1a", "in_channels", 1),
                        ("param", "skip", "in_channels", 1)],
        "channels_out": [("param", "head", "out_channels", 1),
                         ("param", "skip", "out_channels", 1)],
        "length": [("param", "up1", "size", 1), ("param", "up2", "size", 1),
                   ("param", "up3", "size", 1), ("param", "up_x", "size", 1)],
    },
    "wave_to_wave_2d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "lift", "in_channels", 1),
                        ("param", "skip", "in_channels", 1)],
        "channels_out": [("param", "head", "out_channels", 1),
                         ("param", "skip", "out_channels", 1)],
        "height": [("item", "h_up", ("size", 0), 1),
                   ("item", "x_up", ("size", 0), 1)],
        "width": [("item", "h_up", ("size", 1), 1),
                  ("item", "x_up", ("size", 1), 1)],
    },
    "wave_to_wave_1d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "lift", "in_channels", 1),
                        ("param", "skip", "in_channels", 1)],
        "channels_out": [("param", "head", "out_channels", 1),
                         ("param", "skip", "out_channels", 1)],
        "length": [("param", "h_up", "size", 1),
                   ("param", "x_up", "size", 1)],
    },
    "field_to_value_2d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "conv1", "in_channels", 1)],
        "outputs": [("param", "head", "out_features", 1)],
    },
    "field_to_value_1d": {
        "channels_in": [("input", "x", 1, 1),
                        ("param", "conv1", "in_channels", 1)],
        "outputs": [("param", "head", "out_features", 1)],
    },
    "image_vae": {
        "channels": [("input", "x", 1, 1),
                     ("param", "enc_in", "in_channels", 1),
                     ("param", "dec_out", "out_channels", 1)],
        "latent_channels": [("param", "enc_out", "out_channels", 2),
                            ("param", "dec_in", "in_channels", 1)],
        "last_stride": [("param", "enc_down3", "stride", 1),
                        ("param", "dec_up1", "scale_factor", 1),
                        ("param", "enc_size", "multiple", 4)],
    },
    "image_tokenizer": {
        "channels": [("input", "x", 1, 1),
                     ("param", "enc_in", "in_channels", 1),
                     ("param", "dec_out", "out_channels", 1)],
        "last_stride": [("param", "enc_down3", "stride", 1),
                        ("param", "dec_up1", "scale_factor", 1),
                        ("param", "enc_size", "multiple", 4)],
    },
}


# テンプレートの書き換える引数 (TEMPLATE_ARGS の引数の名前の全て) の日本語の名前.
# 画面と問題の設定の段階の文は, 写さずにここから読む
ARG_NAMES: dict[str, str] = {
    "features": "学習に使う列の数",
    "latent": "潜在の幅",
    "noise": "ノイズの幅",
    "condition": "条件の次元",
    "users": "学習用のユーザーの数",
    "items": "学習用のアイテムの数",
    "observations": "観測の要素の数",
    "actions": "行動の数か次元の数",
    "bottleneck": "縮めた幅",
    "levels": "学ぶ水準の数",
    "channels": "チャンネル数",
    "classes": "クラス数",
    "points": "点の数",
    "points_in": "入力の点の数",
    "points_out": "出す点の数",
    "channels_in": "入力のチャンネル数",
    "channels_out": "出すチャンネル数",
    "height": "出す配列の高さ",
    "width": "出す配列の幅",
    "length": "出す配列の長さ",
    "outputs": "出力の数",
    "latent_channels": "潜在のチャンネル数",
    "last_stride": "3 回目に縮める倍率",
}


# 決まった値だけを書ける引数の, 書ける値 (画像を縮める例の倍率は, 全体で
# 1/4 と 1/8 だけ)
ARG_CHOICES: dict[str, tuple[int, ...]] = {"last_stride": (1, 2)}


# 数値の配列のテンプレートごとの, 空間の軸の順に並べた引数の名前 (正解の大きさを書く)
ARRAY_AXES: dict[str, tuple[str, ...]] = {
    "field_to_field_2d": ("height", "width"),
    "field_to_field_1d": ("length",),
    "wave_to_wave_2d": ("height", "width"),
    "wave_to_wave_1d": ("length",),
}


# ARRAY_AXES のうち, 入力と正解が複素数 (complex64) の配列のテンプレート
COMPLEX_ARRAYS = ("wave_to_wave_2d", "wave_to_wave_1d")


# 数値の配列から 1 件に 1 つの値やクラスを出すテンプレートごとの, 空間の軸の数
VALUE_AXES: dict[str, int] = {"field_to_value_2d": 2, "field_to_value_1d": 1}


# 数値の配列のテンプレートの, 入力の空間の軸ごとの一番小さい大きさ. 1/2 に 2 回
# 縮めるので, これより小さいと縮めた格子に点が残らない
MIN_ARRAY_SIZE = 4


# 軸がテンプレートより 1 つ多いときの, 件の軸を残した形の直し方
COUNTED_SHAPE = (
    "渡した形の先頭が件の数かバッチの大きさなら、それを除いた 1 件の形を"
    "渡してください。"
)


def example_args(name: str) -> dict[str, int]:
    """
    テンプレートの, データに合わせて書き換える引数の名前と今の値を返す関数

    Parameters
    ----------
    name: str
        テンプレートの名前 (TEMPLATE_ARGS にある同梱の例)

    Returns
    ----------
    values: dict[str, int]
        引数の名前ごとの, 同梱の例の値

    Raises
    ----------
    KeyError
        書き換えられるテンプレートでない場合
    """
    # 最初の場所の値を倍率で割った値
    places = template_places(name)
    spec = load_example(name)
    values = {
        arg: read_place(spec, found[0]) // found[0][3]
        for arg, found in places.items()
    }

    return values


def adapt_example(name: str, values: dict[str, Any]) -> dict:
    """
    テンプレートの, データに合わせて書き換える引数を渡した値にした定義を返す関数

    関わるノードの引数と入力の shape を全てそろえて書き換えるので, 使う側は
    ノードの名前を知らなくてよい

    Parameters
    ----------
    name: str
        テンプレートの名前 (TEMPLATE_ARGS にある同梱の例)
    values: dict[str, Any]
        引数の名前ごとの値 (1 以上の整数. NumPy の整数も可. 書かない引数は
        同梱の例のまま)

    Returns
    ----------
    spec: dict
        書き換えた定義 (同梱の例のコピー)

    Raises
    ----------
    KeyError
        書き換えられるテンプレートでない場合
    ValueError
        知らない引数の名前, 1 以上の整数でない値と, ARG_CHOICES に無い値の
        場合
    """
    # 名前と値の確認 (真偽値と小数は断る)
    places = template_places(name)
    unknown = sorted(set(values) - set(places))
    if unknown:
        raise ValueError(
            f"{name} では書き換えられない引数です: {'、'.join(unknown)} "
            f"(書き換えられるのは {'、'.join(places)})。"
        )
    checked = {}
    for arg, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or (
            value < 1
        ):
            raise ValueError(f"{arg} は 1 以上の整数にしてください。")
        choices = ARG_CHOICES.get(arg)
        if choices and value not in choices:
            raise ValueError(
                f"{arg} は {' か '.join(map(str, choices))} にしてください。"
            )
        checked[arg] = int(value)

    # コピーの定義の, 引数ごとの全ての場所の書き換え
    spec = copy.deepcopy(load_example(name))
    for arg, value in checked.items():
        for place in places[arg]:
            write_place(spec, place, value * place[3])

    return spec


def array_values(
    name: str, input_shape: Sequence[int],
    target_shape: Optional[Sequence[int]] = None,
    outputs: Optional[int] = None
) -> dict[str, int]:
    """
    数値の配列のテンプレートの, 入力と正解の形に合わせた引数の値を求める関数

    返した値は, そのまま adapt_example に渡せる. 形から値を求める計算は
    ここだけに置き, 使う側は写さない. 定義の入力の shape のうち, 高さ, 幅,
    長さは入力の例の値で, モデルの計算には使わないので, 引数には含めない

    Parameters
    ----------
    name: str
        テンプレートの名前 (ARRAY_AXES か VALUE_AXES にある同梱の例)
    input_shape: Sequence[int]
        入力の 1 件の形. (チャンネル, 空間...) の順で, バッチの軸は除く
    target_shape: Optional[Sequence[int]] = None
        正解の 1 件の形 (並びは入力と同じ. 正解の配列の無いデータセットは
        None)
    outputs: Optional[int] = None
        1 件に出す数の個数 (クラスの数, 値の数か分位点の数. VALUE_AXES の
        テンプレートだけが使う)

    Returns
    ----------
    values: dict[str, int]
        引数の名前ごとの値 (チャンネルの数は channels_in と channels_out,
        正解の大きさは空間が 2 次元なら height と width, 1 次元なら length.
        VALUE_AXES のテンプレートは channels_in と outputs)

    Raises
    ----------
    KeyError
        数値の配列のテンプレートでない場合
    ValueError
        テンプレートが要る正解の形か出力の数が無い場合, 形を読めない場合, 空間の軸の
        数がテンプレートと違う場合と, 入力が小さすぎる場合
    """
    # テンプレートの確認と, 形の読み取り
    if name in VALUE_AXES:
        return single_values(name, input_shape, outputs)
    if name not in ARRAY_AXES:
        raise KeyError(
            f"{name} は数値の配列のテンプレートではありません (テンプレート: "
            f"{'、'.join([*ARRAY_AXES, *VALUE_AXES])})。"
        )
    if target_shape is None:
        # 値を出すテンプレートは実数だけを受け取るので, 複素数のテンプレートでは案内しない
        single = "、".join(fitting_templates(len(ARRAY_AXES[name]), VALUE_AXES))
        other = "" if name in COMPLEX_ARRAYS else (
            "1 件に 1 つの値やクラスを予測する課題なら、テンプレートを "
            f"{single} に替えてください。"
        )
        raise ValueError(
            f"正解の配列の形がありません。{name} は、入力の配列から正解の配列"
            "を出すように学ぶテンプレートです。データの分析の段階で正解の配列も選んで、"
            f"データセットを書き出し直してください。{other}"
        )
    given = read_array_shape(input_shape, "入力")
    wanted = read_array_shape(target_shape, "正解")

    # 空間の軸の数と, 縮められる大きさかの確認 (複素数のテンプレートは縮めない)
    check_array_axes(name, len(given) - 1, len(wanted) - 1)
    if name not in COMPLEX_ARRAYS:
        check_array_size(name, given[1:])

    # チャンネルの数と, 正解の空間の大きさ
    values = {
        "channels_in": given[0], "channels_out": wanted[0],
        **dict(zip(ARRAY_AXES[name], wanted[1:], strict=True))
    }

    return values


def single_values(
    name: str, input_shape: Sequence[int], outputs: Optional[int]
) -> dict[str, int]:
    """
    1 件に 1 つの値やクラスを出すテンプレートの, 引数の値を求める関数

    Parameters
    ----------
    name: str
        テンプレートの名前 (VALUE_AXES にある同梱の例)
    input_shape: Sequence[int]
        入力の 1 件の形. (チャンネル, 空間...) の順で, バッチの軸は除く
    outputs: Optional[int]
        1 件に出す数の個数

    Returns
    ----------
    values: dict[str, int]
        channels_in と outputs

    Raises
    ----------
    ValueError
        出力の数が無いか 1 以上の整数でない場合, 形を読めない場合, 空間の軸の
        数がテンプレートと違う場合と, 入力が小さすぎる場合
    """
    # 出力の数の確認 (真偽値と小数は断る)
    if outputs is None:
        raise ValueError(
            f"出力の数がありません。{name} には、クラスを予測するならクラスの数、"
            "値を予測するなら値の数を渡してください。"
        )
    if isinstance(outputs, bool) or not isinstance(outputs, Integral) or (
        outputs < 1
    ):
        raise ValueError(
            f"出力の数 {outputs} を読めません。1 以上の整数にしてください。"
        )

    # 形の読み取りと, 空間の軸の数と大きさの確認
    given = read_array_shape(input_shape, "入力")
    axes = len(given) - 1
    if axes != VALUE_AXES[name]:
        extra = COUNTED_SHAPE if axes == VALUE_AXES[name] + 1 else ""
        raise ValueError(axes_message(name, axes, VALUE_AXES) + extra)
    check_array_size(name, given[1:])
    values = {"channels_in": given[0], "outputs": int(outputs)}

    return values


def fitting_templates(given: int, axes: dict[str, int]) -> list[str]:
    """
    空間の軸の数に合うテンプレートの名前を返す関数

    Parameters
    ----------
    given: int
        入力の空間の軸の数
    axes: dict[str, int]
        テンプレートごとの空間の軸の数

    Returns
    ----------
    names: list[str]
        合うテンプレートの名前 (無ければ空)
    """
    names = [name for name, count in axes.items() if count == given]

    return names


def axes_message(name: str, given: int, axes: dict[str, int]) -> str:
    """
    空間の軸の数がテンプレートと違うことと, 直し方の文を返す関数

    Parameters
    ----------
    name: str
        選んだテンプレートの名前
    given: int
        入力の空間の軸の数
    axes: dict[str, int]
        替える先に選べるテンプレートごとの, 空間の軸の数 (選んだテンプレートも含む)

    Returns
    ----------
    message: str
        画面の文
    """
    # 軸の数に合うテンプレートがあればその名前, 無ければ形の直し方
    fitting = fitting_templates(given, axes)
    if fitting:
        advice = f"テンプレートを {'、'.join(fitting)} に替えてください。"
    elif given == 0:
        advice = (
            "データの分析の段階で、チャンネルの軸の選び方を確認してください。"
            "位置や時刻の並びでない数値なら、表の列として扱ってください。"
        )
    else:
        advice = (
            f"空間の軸が {given} の配列に使えるテンプレートはありません。断面ごとに "
            "1 件に分けて、空間の軸を 2 にしてください。"
        )
    message = (
        f"配列の空間の軸の数が {given} なので、空間の軸が {axes[name]} の配列に"
        f"使う {name} には合いません。{advice}"
    )

    return message


def check_array_size(name: str, sizes: Sequence[int]) -> None:
    """
    入力の空間の大きさが, テンプレートで縮められる大きさかを確かめる関数

    Parameters
    ----------
    name: str
        テンプレートの名前
    sizes: Sequence[int]
        入力の空間の軸ごとの大きさ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        MIN_ARRAY_SIZE より小さい軸がある場合
    """
    # 短い軸は, チャンネルの軸の選び違いのことがある
    if min(sizes) < MIN_ARRAY_SIZE:
        raise ValueError(
            f"入力の配列の空間の大きさ {size_text(sizes)} が小さすぎます。"
            f"{name} は 1/4 まで縮めて特徴を取るので、空間の軸がどれも "
            f"{MIN_ARRAY_SIZE} 以上の、細かく刻んだ配列を使ってください。短い軸"
            "が空間でなくチャンネルなら、データの分析の段階でチャンネルの軸を"
            "選び直してください。"
        )


def read_array_shape(shape: Sequence[int], label: str) -> tuple[int, ...]:
    """
    配列の 1 件の形を, Python の整数の並びにする関数

    Parameters
    ----------
    shape: Sequence[int]
        1 件の形 (チャンネル, 空間...)
    label: str
        エラーの文での呼び方 (入力か正解)

    Returns
    ----------
    sizes: tuple[int, ...]
        軸ごとの大きさ

    Raises
    ----------
    ValueError
        並びでない形 (None など), 空の形, 1 以上の整数でない大きさの場合
        (バッチの軸の None も含む)
    """
    # 真偽値と小数は断る. 並びでない形は空の形と同じ扱い
    listed = isinstance(shape, Iterable)
    sizes = tuple(shape) if listed else ()
    if not sizes or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size < 1
        for size in sizes
    ):
        shown = list(sizes) if listed else shape
        raise ValueError(
            f"{label}の配列の形 {shown} を読めません。バッチの軸を除いた 1 件の"
            "形を、チャンネル、空間の軸の順に、1 以上の整数で並べてください。"
        )
    sizes = tuple(int(size) for size in sizes)

    return sizes


def check_array_axes(name: str, given: int, wanted: int) -> None:
    """
    入力と正解の空間の軸の数が, テンプレートに合うことを確かめる関数

    Parameters
    ----------
    name: str
        テンプレートの名前 (ARRAY_AXES にある同梱の例)
    given: int
        入力の空間の軸の数
    wanted: int
        正解の空間の軸の数

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        入力と正解で軸の数が違う場合と, テンプレートの軸の数と違う場合
    """
    # 軸がテンプレートより 1 つ多いのは, 先頭に件の軸を残した形のことがある
    axes = len(ARRAY_AXES[name])
    extra = COUNTED_SHAPE if axes + 1 in (given, wanted) else ""

    # 入力と正解で違うのは, チャンネルの軸の選び違いが多いので先に案内
    if given != wanted:
        raise ValueError(
            f"空間の軸の数が、入力は {given}、正解は {wanted} で違います。"
            f"{name} は、入力と正解の空間の軸の数が同じ配列に使います。"
            "データの分析の段階で、チャンネルの軸の選び方を確認してください。"
            f"{extra}"
        )
    if given == axes:
        return

    # 替える先は, 選んだテンプレートと同じ種類の値 (実数か複素数) を扱うもの
    counts = {
        other: len(names) for other, names in ARRAY_AXES.items()
        if (other in COMPLEX_ARRAYS) == (name in COMPLEX_ARRAYS)
    }
    raise ValueError(axes_message(name, given, counts) + extra)


def size_text(sizes: Sequence[int]) -> str:
    """
    軸ごとの大きさを, 画面の文に入れる文字にする関数

    Parameters
    ----------
    sizes: Sequence[int]
        軸ごとの大きさ

    Returns
    ----------
    text: str
        大きさを × でつないだ文字 (例: 32 × 32)
    """
    text = " × ".join(str(size) for size in sizes)

    return text


def template_places(name: str) -> dict[str, list[tuple[str, str, Any, int]]]:
    """
    テンプレートの, 引数ごとの書き換える場所を返す関数

    Parameters
    ----------
    name: str
        テンプレートの名前

    Returns
    ----------
    places: dict[str, list[tuple[str, str, Any, int]]]
        引数の名前ごとの場所

    Raises
    ----------
    KeyError
        書き換えられるテンプレートでない場合
    """
    # 表にあるテンプレートだけ
    if name not in TEMPLATE_ARGS:
        raise KeyError(
            f"{name} は書き換えられるテンプレートではありません (テンプレート: "
            f"{'、'.join(TEMPLATE_ARGS)})。"
        )
    places = TEMPLATE_ARGS[name]

    return places


def read_place(spec: dict, place: tuple[str, str, Any, int]) -> int:
    """
    定義の, 書き換える場所の今の値を返す関数

    Parameters
    ----------
    spec: dict
        定義
    place: tuple[str, str, Any, int]
        (種類, 名前, 鍵, 倍率)

    Returns
    ----------
    value: int
        今の値
    """
    # 入力の shape の軸, ノードの引数, 引数の並びの要素, 引数 shape の要素
    kind, owner, key, _ = place
    if kind == "input":
        value = int(spec["inputs"][owner]["shape"][key])
    elif kind == "param":
        value = int(spec["nodes"][owner]["params"][key])
    elif kind == "item":
        param, index = key
        value = int(spec["nodes"][owner]["params"][param][index])
    else:
        value = int(spec["nodes"][owner]["params"]["shape"][key])

    return value


def write_place(
    spec: dict, place: tuple[str, str, Any, int], value: int
) -> None:
    """
    定義の, 書き換える場所に値を書く関数

    Parameters
    ----------
    spec: dict
        定義 (書き換える)
    place: tuple[str, str, Any, int]
        (種類, 名前, 鍵, 倍率)
    value: int
        書く値 (倍率をかけた後)

    Returns
    ----------
    None
    """
    # 入力の shape の軸, ノードの引数, 引数の並びの要素, 引数 shape の要素
    kind, owner, key, _ = place
    if kind == "input":
        spec["inputs"][owner]["shape"][key] = value
    elif kind == "param":
        spec["nodes"][owner]["params"][key] = value
    elif kind == "item":
        param, index = key
        spec["nodes"][owner]["params"][param][index] = value
    else:
        spec["nodes"][owner]["params"]["shape"][key] = value
