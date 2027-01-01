import numpy as np
import pytest
import torch

from ml_modelcontrol import (
    TEMPLATE_ARGS, adapt_example, array_values, build_model, example_args,
    infer, load_example, validate
)
from ml_modelcontrol.infer import example_input
from ml_modelcontrol.templates import (
    ARG_CHOICES, ARRAY_AXES, VALUE_AXES, read_place, write_place
)
from test_screen_text import assert_screen_sentence


# 件の軸を残した形を array_values に渡したときの案内
COUNTED = "それを除いた 1 件の形を渡してください。"


# テンプレートごとの, 書き換えた引数がそのまま出る出力の幅 (出力, 軸, 引数). 入力の
# 側の書き忘れは形の推定で, 出力の側の書き忘れはこの確認で見つける
OUTPUT_WIDTHS = {
    "vae": [("recon", 1, "features"), ("mu", 1, "latent")],
    "gan_generator": [("fake", 1, "features")],
    "diffusion_denoiser": [("noise", 1, "features")],
    "conditional_diffusion_denoiser": [("noise", 1, "features")],
    "policy_value": [("logits", 1, "actions")],
    "tabular_autoencoder": [("recon", 1, "features")],
    "tabular_demand": [("quantiles", 1, "levels")],
    "unet_segmentation": [("logits", 1, "classes")],
    "point_cloud_predictor": [("cloud", 1, "points_out")],
    "point_cloud_classifier": [("logits", 1, "classes")],
    "denoise_audio": [("denoised", 1, "channels")],
    "field_to_field_2d": [("y", 1, "channels_out"), ("y", 2, "height"),
                          ("y", 3, "width")],
    "field_to_field_1d": [("y", 1, "channels_out"), ("y", 2, "length")],
    "wave_to_wave_2d": [("y", 1, "channels_out"), ("y", 2, "height"),
                        ("y", 3, "width")],
    "wave_to_wave_1d": [("y", 1, "channels_out"), ("y", 2, "length")],
    "field_to_value_2d": [("y", 1, "outputs")],
    "field_to_value_1d": [("y", 1, "outputs")],
}


@pytest.mark.parametrize("name", sorted(TEMPLATE_ARGS))
def test_adapt_every_template(name: str) -> None:
    """
    テンプレートごとに, 全ての書き換える引数を同梱の例と違う値にした定義が, 確認,
    形の推定, 組み立てと順伝播を通ることを確かめる関数

    Parameters
    ----------
    name: str
        テンプレートの名前

    Returns
    ----------
    None
    """
    # 今の値と違う値 (U-Net のチャンネル数などは小さく)
    current = example_args(name)
    assert set(current) == set(TEMPLATE_ARGS[name])
    values = {arg: value + 3 for arg, value in current.items()}
    for arg in set(values) & set(ARG_CHOICES):
        values[arg] = min(set(ARG_CHOICES[arg]) - {current[arg]})
    spec = adapt_example(name, values)
    assert validate(spec) == []
    result = infer(spec)
    for output, axis, arg in OUTPUT_WIDTHS.get(name, []):
        shape = result["outputs"][output]["shape"]
        assert shape[axis] == values[arg], (name, output)
    model = build_model(spec, seed=0)
    with torch.no_grad():
        model(**example_input(spec))
    assert example_args_of(spec, name) == values

    # 同梱の例は書き換わらない
    assert example_args(name) == current


def example_args_of(spec: dict, name: str) -> dict:
    """
    書き換えた定義から, 書き換える引数の値を読み直す関数

    Parameters
    ----------
    spec: dict
        書き換えた定義
    name: str
        テンプレートの名前

    Returns
    ----------
    values: dict
        引数の名前ごとの値 (全ての場所で同じ値であることも確かめる)
    """
    # 場所ごとの値を倍率で割り, 引数ごとに 1 つ
    values = {}
    for arg, places in TEMPLATE_ARGS[name].items():
        found = {read_place(spec, place) // place[3] for place in places}
        assert len(found) == 1, (name, arg, found)
        values[arg] = found.pop()

    return values


def test_adapt_output_shapes() -> None:
    """
    書き換えた値が出力の形に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 異常の検知の再構成, VAE の潜在, 領域のクラス, 点群の点の数, 需要の水準
    cases = [
        ("tabular_autoencoder", {"features": 10}, "recon", [8, 10]),
        ("vae", {"latent": 4}, "mu", [8, 4]),
        ("unet_segmentation", {"classes": 5, "channels": 1}, "logits",
         [4, 5, 32, 32]),
        ("point_cloud_predictor", {"points_out": 100}, "cloud",
         [4, 100, 3]),
        ("tabular_demand", {"levels": 5, "features": 7}, "quantiles",
         [8, 5]),
        ("two_tower_retrieval", {"users": 30, "items": 50},
         "item_embedding", [8, 16]),
    ]
    for name, values, output, shape in cases:
        result = infer(adapt_example(name, values))
        assert result["outputs"][output]["shape"] == shape, name


def test_adapt_errors() -> None:
    """
    知らないテンプレート, 知らない引数, 1 以上の整数でない値で止まることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 書き換えられないテンプレートは KeyError, 引数と値のエラーは ValueError
    with pytest.raises(KeyError, match="書き換えられるテンプレートではありません"):
        adapt_example("cnn_classifier", {"features": 3})
    with pytest.raises(ValueError, match="書き換えられない引数"):
        adapt_example("vae", {"width": 3})
    for value in (0, -1, 2.0, True, "3"):
        with pytest.raises(ValueError, match="1 以上の整数"):
            adapt_example("vae", {"features": value})

    # NumPy の整数は受け付け, 定義には Python の整数で書く
    spec = adapt_example("vae", {"features": np.int64(12)})
    assert spec["inputs"]["x"]["shape"] == [8, 12]
    assert type(spec["inputs"]["x"]["shape"][1]) is int
    assert load_example("vae")["inputs"]["x"]["shape"] == [8, 16]


def test_arg_names_cover_template_args() -> None:
    """
    テンプレートの書き換える引数の全てに日本語の名前があることを確かめる関数

    Returns
    ----------
    None
    """
    from ml_modelcontrol import ARG_NAMES, TEMPLATE_ARGS

    args = {arg for places in TEMPLATE_ARGS.values() for arg in places}
    assert set(ARG_NAMES) == args
    assert all(ARG_NAMES.values())


def test_item_place() -> None:
    """
    引数の並びの 1 つの要素だけを読み書きし, 他の要素を変えないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 並びの 2 番目だけの書き換え (倍率は呼ぶ側がかける)
    spec = {"nodes": {"up": {"params": {"size": [30, 40]}}}}
    place = ("item", "up", ("size", 1), 1)
    assert read_place(spec, place) == 40
    write_place(spec, place, 50)
    assert spec["nodes"]["up"]["params"] == {"size": [30, 50]}


@pytest.mark.parametrize("name, given, wanted, values", [
    # 同じ形, 高解像度化とチャンネルの違い, 粗い正解, 4 の倍数でない大きさ
    ("field_to_field_2d", (1, 32, 32), (1, 32, 32),
     {"channels_in": 1, "channels_out": 1, "height": 32, "width": 32}),
    ("field_to_field_2d", (3, 16, 24), (2, 64, 96),
     {"channels_in": 3, "channels_out": 2, "height": 64, "width": 96}),
    ("field_to_field_2d", [1, 40, 40], [1, 5, 5],
     {"channels_in": 1, "channels_out": 1, "height": 5, "width": 5}),
    ("field_to_field_2d", (2, 4, 33), (1, 7, 33),
     {"channels_in": 2, "channels_out": 1, "height": 7, "width": 33}),
    ("field_to_field_1d", (1, 256), (1, 256),
     {"channels_in": 1, "channels_out": 1, "length": 256}),
    ("field_to_field_1d", (4, 50), (2, 333),
     {"channels_in": 4, "channels_out": 2, "length": 333}),
])
def test_array_values(
    name: str, given: tuple, wanted: tuple, values: dict
) -> None:
    """
    入力と正解の形から求めた引数の値で書き換えた定義が, 入力の形から正解の
    形を出すことを確かめる関数

    Parameters
    ----------
    name: str
        テンプレートの名前
    given: tuple
        入力の 1 件の形
    wanted: tuple
        正解の 1 件の形
    values: dict
        求まる引数の値

    Returns
    ----------
    None
    """
    # 求めた値 (全ての引数がそろう) と, 書き換えた定義の確認と形の推定
    found = array_values(name, given, wanted)
    assert found == values
    assert set(found) == set(TEMPLATE_ARGS[name])
    spec = adapt_example(name, found)
    assert validate(spec) == []
    result = infer(spec)
    assert result["outputs"]["y"]["shape"][1:] == list(wanted)

    # 入力の例と違う高さと幅の入力でも, 正解の形で返す
    model = build_model(spec, seed=0)
    with torch.no_grad():
        assert model(torch.randn(2, *given)).shape == (2, *wanted)

    # NumPy の整数の形も受け付け, Python の整数で返す
    found = array_values(name, np.array(given), np.array(wanted))
    assert found == values
    assert all(type(value) is int for value in found.values())


@pytest.mark.parametrize("name, given, outputs", [
    # 値 1 つ, 複数のチャンネルとクラス, 一番小さい大きさ, 4 の倍数でない大きさ
    ("field_to_value_2d", (1, 32, 32), 1),
    ("field_to_value_2d", (3, 16, 24), 5),
    ("field_to_value_2d", [2, 4, 33], 3),
    ("field_to_value_1d", (1, 256), 1),
    ("field_to_value_1d", (3, 50), 4),
    ("field_to_value_1d", [2, 4], 3),
])
def test_array_values_of_single(
    name: str, given: tuple, outputs: int
) -> None:
    """
    入力の形と出力の数から求めた引数の値で書き換えた定義が, 1 件に出力の数
    だけの値を出すことを確かめる関数

    Parameters
    ----------
    name: str
        テンプレートの名前
    given: tuple
        入力の 1 件の形
    outputs: int
        出力の数

    Returns
    ----------
    None
    """
    # 正解の形は要らない. 渡しても使わない
    found = array_values(name, given, outputs=outputs)
    assert found == {"channels_in": given[0], "outputs": outputs}
    assert set(found) == set(TEMPLATE_ARGS[name])
    assert array_values(name, given, given, outputs) == found
    spec = adapt_example(name, found)
    assert validate(spec) == []
    assert infer(spec)["outputs"]["y"]["shape"][1:] == [outputs]

    # 入力の例と違う高さと幅の入力でも, 出力の数は同じ
    model = build_model(spec, seed=0)
    with torch.no_grad():
        assert model(torch.randn(2, *given)).shape == (2, outputs)

    # NumPy の整数も受け付け, Python の整数で返す
    found = array_values(name, np.array(given), outputs=np.int64(outputs))
    assert all(type(value) is int for value in found.values())


def test_array_values_of_single_errors() -> None:
    """
    値やクラスを出すテンプレートで, 出力の数が無い場合, 空間の軸の数が合わない場合と
    小さすぎる場合に, 直し方の分かる画面の文で止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # テンプレート, 入力の形, 出力の数と, 文に入る直し方
    flat, line = "field_to_value_2d", "field_to_value_1d"
    cases = [
        (flat, (1, 32, 32), None, "クラスを予測するならクラスの数"),
        (flat, (1, 32, 32), 0, "出力の数 0 を読めません"),
        (flat, (1, 32, 32), 2.0, "1 以上の整数に"),
        (flat, (1, 32, 32), True, "1 以上の整数に"),
        (flat, (1, 256), 3, f"テンプレートを {line} に替えて"),
        (line, (1, 32, 32), 3, f"テンプレートを {flat} に替えて"),
        (line, (200, 1, 256), 3, COUNTED),
        (flat, (200, 1, 32, 32), 3, COUNTED),
        (flat, (1, 8, 8, 8), 3, "断面ごとに 1 件に分けて"),
        (line, (32,), 3, "表の列として扱って"),
        (flat, (1, 3, 32), 3, "4 以上の、細かく刻んだ配列"),
        (line, (1, 3), 3, "4 以上の、細かく刻んだ配列"),
        (line, (None, 1, 256), 3, "バッチの軸を除いた"),
    ]
    for name, given, outputs, text in cases:
        with pytest.raises(ValueError) as error:
            array_values(name, given, outputs=outputs)
        message = str(error.value)
        assert text in message, (given, outputs, message)
        assert_screen_sentence(message)

    # 正解の配列が無いのに配列を出すテンプレートを選んだときは, 値を出すテンプレートも案内
    for name, other in (("field_to_field_2d", flat),
                        ("field_to_field_1d", line)):
        with pytest.raises(ValueError, match=f"テンプレートを {other} に替えて"):
            array_values(name, (1, 32, 32), None)


def test_array_values_errors() -> None:
    """
    正解の形が無い場合, 空間の軸の数が合わない場合, 小さすぎる場合と形を
    読めない場合に, 直し方の分かる画面の文で止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # テンプレート, 入力の形, 正解の形と, 文に入る直し方
    flat, line = "field_to_field_2d", "field_to_field_1d"
    cases = [
        (flat, (1, 32, 32), None, "正解の配列も選んで"),
        (flat, (1, 32), (1, 32), f"テンプレートを {line} に替えて"),
        (line, (1, 32, 32), (1, 32, 32), f"テンプレートを {flat} に替えて"),
        (flat, (1, 8, 8, 8), (1, 8, 8, 8), "断面ごとに 1 件に分けて"),
        (flat, (32,), (32,), "表の列として扱って"),
        (flat, (1, 32, 32), (1, 32), "チャンネルの軸の選び方を確認"),
        (flat, (1, 3, 32), (1, 32, 32), "4 以上の、細かく刻んだ配列"),
        (line, (1, 3), (1, 32), "4 以上の、細かく刻んだ配列"),
        (flat, (None, 1, 32, 32), (1, 32, 32), "バッチの軸を除いた"),
        (flat, (1, 32, 32), (), "正解の配列の形"),
        (flat, (1, 32.0, 32), (1, 32, 32), "1 以上の整数で"),
        (flat, (True, 32, 32), (1, 32, 32), "1 以上の整数で"),
        (flat, (1, 0, 32), (1, 32, 32), "1 以上の整数で"),
        (flat, None, (1, 32, 32), "入力の配列の形 None を読めません"),
        (flat, 32, (1, 32, 32), "入力の配列の形 32 を読めません"),
        (flat, (200, 1, 32, 32), (200, 1, 32, 32), COUNTED),
        (flat, (200, 1, 32, 32), (1, 32, 32), COUNTED),
        (line, (200, 1, 256), (200, 1, 256), COUNTED),
    ]
    for name, given, wanted, text in cases:
        with pytest.raises(ValueError) as error:
            array_values(name, given, wanted)
        message = str(error.value)
        assert text in message, (given, wanted, message)
        assert_screen_sentence(message)

    # 件の軸の案内は, 軸がテンプレートより 1 つ多い形だけ
    with pytest.raises(ValueError) as error:
        array_values(flat, (1, 32), (1, 32))
    assert COUNTED not in str(error.value)

    # 数値の配列のテンプレートでない名前
    with pytest.raises(KeyError, match="数値の配列のテンプレートではありません"):
        array_values("denoise_audio", (1, 32), (1, 32))


def test_array_axes_cover_templates() -> None:
    """
    数値の配列のテンプレートの表が, 書き換える引数の表と合うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 空間の軸の引数と, 入力の例の空間の軸の数
    for name, names in ARRAY_AXES.items():
        assert set(names) <= set(TEMPLATE_ARGS[name])
        shape = load_example(name)["inputs"]["x"]["shape"]
        assert len(shape) == len(names) + 2
    for name, count in VALUE_AXES.items():
        assert set(TEMPLATE_ARGS[name]) == {"channels_in", "outputs"}
        shape = load_example(name)["inputs"]["x"]["shape"]
        assert len(shape) == count + 2
    assert not set(ARRAY_AXES) & set(VALUE_AXES)
