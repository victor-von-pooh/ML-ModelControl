# 式でつないだモデルの定義 (バージョン 4) の確認と計算
from pathlib import Path
from typing import Any

import pytest
import torch

from ml_modelcontrol import (
    SpecError, build_model, describe_spec_units, dump_spec, embed_subgraph,
    export_python, infer, load_spec, validate
)
from ml_modelcontrol.formula.model import FormulaModel


def layers(size: int, outputs: int, inputs: tuple = ("x",),
           kind: str = "float32") -> dict:
    """
    全結合の層 1 つと tanh の, ノードで書いた定義を作る関数

    Parameters
    ----------
    size: int
        入力 1 つの列の数
    outputs: int
        出力の列の数
    inputs: tuple = ("x",)
        入力の名前
    kind: str = "float32"
        入力の型 (complex64 なら複素数の層)

    Returns
    ----------
    spec: dict
        定義
    """
    real = kind == "float32"
    nodes: dict = {"fc": {
        "unit": "nn.Linear" if real else "complex.Linear",
        "params": {"in_features": size * len(inputs),
                   "out_features": outputs}, "inputs": inputs[0]
    }}
    if len(inputs) > 1:
        nodes["fc"]["inputs"] = "joined"
        nodes = {"joined": {"unit": "op.Concat", "params": {"dim": -1},
                            "inputs": {"xs": list(inputs)}}, **nodes}
    last = "fc"
    if real:
        nodes["act"], last = {"unit": "nn.Tanh", "inputs": "fc"}, "act"
    spec = {
        "inputs": {name: {"shape": [2, size], "dtype": kind}
                   for name in inputs},
        "nodes": nodes, "outputs": {"out": last}
    }

    return spec


# 座標から温度を返すモデルの, 流れる熱の量
HEAT = {
    "format_version": 4, "name": "熱の流れ", "formula": "-D * d(u, x)",
    "inputs": {"x": {"shape": [2, 1], "low": 0, "high": 1},
               "t": {"shape": [2, 1], "low": 0, "high": 2}},
    "models": {"u": {"spec": layers(1, 1, ("x", "t")), "inputs": ["x", "t"]}},
    "fixed": {"D": {"shape": []}}, "needs": [],
    "outputs": {"value": {"shape": [2, 1], "dtype": "float32"}}
}

# ノイズから点を作るモデル
CLOUD = {
    "format_version": 4, "formula": "scale * G(z)", "inputs": {},
    "values": {"z": "normal(件数, 3)"},
    "models": {"G": {"spec": layers(3, 2)}},
    "fixed": {"scale": {"shape": [2]}}, "needs": ["generator", "count"]
}

# 途中の名前に測った値を渡すときの, 学習で見た値の範囲
SEEN = {"low": 0.0, "high": 1.5, "size_low": 0.8, "size_high": 1.2,
        "size_mid": 1.0, "count": 1024}


def built(spec: dict, **fixed: Any) -> FormulaModel:
    """
    定義から組み立て, 決まった値を入れたモデルを返す関数

    Parameters
    ----------
    spec: dict
        定義
    **fixed: Any
        決まった値

    Returns
    ----------
    model: FormulaModel
        評価の状態のモデル
    """
    model = build_model(spec, seed=0, load_weights=False)
    state = model.state_dict()
    state.update({f"fixed.{name}": torch.as_tensor(value)
                  for name, value in fixed.items()})
    model.load_state_dict(state)

    return model.eval()


def test_models_are_joined_by_formula() -> None:
    """
    式でつないだ値が, モデルを順に呼んだ値と同じになり, 重みの名前がモデルと値
    の名前で始まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 4, "formula": "(G(code) + shift) * train",
        "inputs": {"image": {"shape": [2, 6]}}, "values": {"code": "E(image)"},
        "models": {"E": {"spec": layers(6, 2)}, "G": {"spec": layers(2, 6)}},
        "fixed": {"shift": {"shape": [6]}, "train": {"shape": []}}
    }
    assert validate(spec) == []
    model = built(spec, shift=torch.arange(6.0), train=2.0)
    assert sorted(model.state_dict()) == [
        "fixed.shift", "fixed.train", "models.E.nodes.fc.bias",
        "models.E.nodes.fc.weight", "models.G.nodes.fc.bias",
        "models.G.nodes.fc.weight"
    ]
    image = torch.randn(5, 6)
    expected = (model.models["G"](model.models["E"](image))
                + torch.arange(6.0)) * 2
    assert torch.equal(model(image), expected)
    assert torch.equal(model(image=image), expected)

    # 同じ形のモデルが 2 つあっても, 別の重みから始まる
    twins = built({**spec, "models": {
        "E": {"spec": layers(6, 6)}, "G": {"spec": layers(6, 6)}
    }})
    first, second = (net.nodes["fc"].weight for net in twins.models.values())
    assert not torch.equal(first, second)


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_slope_without_gradient(context: Any) -> None:
    """
    勾配を切った中から呼んでも, 式の中の微分を計算することを確かめる関数

    Parameters
    ----------
    context: Any
        勾配を切る文脈

    Returns
    ----------
    None
    """
    assert validate(HEAT) == []
    model = built(HEAT, D=0.5)
    x, t = torch.rand(4, 1, requires_grad=True), torch.rand(4, 1)
    slope, = torch.autograd.grad(model.models["u"](x=x, t=t).sum(), x)
    with context():
        value = model(x=x.detach() * 1, t=t * 1)
    assert not value.requires_grad
    torch.testing.assert_close(value, -0.5 * slope)


def test_number_is_written_in_definition() -> None:
    """
    定義に書いた 1 つの数が, 個数にも番号にも使え, 重みの名前に入らないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 4, "formula": "x[:, k] * ones(n)[0] * rate",
        "inputs": {"x": {"shape": [2, 3]}},
        "fixed": {"k": {"value": 1}, "n": {"value": 4}, "rate": {"value": 0.1}}
    }
    assert validate(spec) == []
    model, x = built(spec), torch.rand(5, 3)
    assert not model.state_dict()
    assert torch.equal(model(x), x[:, 1] * 0.1)


def test_noise_and_count_are_given() -> None:
    """
    乱数の生成器と件数を渡して, 決まった数の値を作れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert not [issue for issue in validate(CLOUD)
                if issue["severity"] == "error"]
    model = built(CLOUD, scale=[1.0, 3.0])
    assert model.needs == ["generator", "count"]
    noise = torch.randn(5, 3, generator=torch.Generator().manual_seed(7))
    value = model(count=5, generator=torch.Generator().manual_seed(7))
    expected = model.models["G"](noise) * torch.tensor([1.0, 3.0])
    assert torch.equal(value, expected)
    with pytest.raises(TypeError, match="count に作る件の数"):
        model()


def test_noise_on_the_model_device() -> None:
    """
    件数だけを受け取る式で, 引いた乱数をモデルのあるデバイスに移してから計算する
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # GPU の無い所でも確かめられるように, 値を持たない meta に置く
    spec = {key: value for key, value in CLOUD.items() if key != "fixed"}
    model = built({**spec, "formula": "G(z)"}).to("meta")
    value = model(count=5, generator=torch.Generator().manual_seed(7))
    assert (value.device.type, value.shape) == ("meta", (5, 2))


def test_complex_values() -> None:
    """
    複素数の入力, 重み, 決まった値を計算でき, 実数を渡しても複素数に直すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 4, "formula": "G(受け) * gain + G(real(受け))",
        "inputs": {"受け": {"shape": [2, 3], "dtype": "complex64"}},
        "models": {"G": {"spec": layers(3, 2, kind="complex64")}},
        "fixed": {"gain": {"shape": [], "dtype": "complex64"}}
    }
    assert validate(spec) == []
    model = built(spec, gain=torch.tensor(1 + 2j))
    given = torch.randn(4, 3, dtype=torch.complex64)
    network = model.models["G"]
    expected = network(x=given) * (1 + 2j) + network(x=given.real + 0j)
    torch.testing.assert_close(model(given), expected)
    assert torch.equal(model(given.real), model(given.real + 0j))


def test_loop_is_computed() -> None:
    """
    繰り返しの状態を, 定義の回数だけ進めて計算することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 4, "formula": "pos[-1]",
        "inputs": {"start": {"shape": [2, 2]}},
        "fixed": {"rate": {"shape": []}},
        "loops": {"動き": {"steps": 4, "state": {
            "pos": {"start": "start", "next": "pos - rate * pos * step"}
        }}}
    }
    assert validate(spec) == []
    start = torch.rand(3, 2)
    expected = start.clone()
    for step in range(4):
        expected = expected - 0.1 * expected * step
    torch.testing.assert_close(built(spec, rate=0.1)(start), expected)


def test_rows_of_different_tables(tmp_path: Path) -> None:
    """
    頂点と辺のように行の数が違う値を渡す定義に, 何の表の 1 行ごとの値かを書け,
    ファイルに書いて読み直しても残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    number = {"shape": [2], "dtype": "int64"}
    spec = {
        "format_version": 4, "formula": "h + sum_at(h[src] * w, dst, h)",
        "inputs": {
            "h": {"shape": [2], "source": "荷重", "table": "nodes"},
            "w": {"shape": [2], "source": "太さ", "table": "edges"},
            "src": {**number, "table": "edges", "points_to": "nodes"},
            "dst": {**number, "table": "edges", "points_to": "nodes"}
        },
        "outputs": {"value": {"shape": [2], "table": "nodes"}}
    }
    dump_spec(spec, tmp_path / "graph.yaml")
    read = load_spec(tmp_path / "graph.yaml")
    assert validate(read) == [] and read["inputs"] == spec["inputs"]
    value = build_model(read)(
        torch.tensor([1.0, 2.0, 4.0]), torch.tensor([0.5, 3.0]),
        torch.tensor([0, 2]), torch.tensor([1, 1])
    )
    assert value.tolist() == [1.0, 14.5, 4.0]


@pytest.mark.parametrize("change, place, words", [
    ({"formula": "D * d(u, x"}, "formula", "括弧の数"),
    ({"formula": "D * heat"}, "formula", "名前 heat が、inputs、models"),
    ({"nodes": {}}, "nodes", "不明な項目 nodes があります"),
    ({"needs": ["count"]}, "needs", "合わせて [] にしてください"),
    ({"inputs": {"x": {"shape": [2, 1]}, "D": {"shape": [2, 1]}}},
     "fixed.D", "名前 D が 2 か所にあります"),
    ({"inputs": {"x": {"shape": [2, 1], "low": 1, "high": 0}}},
     "inputs.x.low", "high より小さい数"),
    ({"inputs": {"x": {"shape": [2, 1], "seen": {"low": 0, "high": 1}}}},
     "inputs.x.seen", "数を全て書いた辞書に"),
    ({"inputs": {"x": {"shape": [2, 1], "seen": {**SEEN, "low": 5}}}},
     "inputs.x.seen", "low を high 以下に"),
    ({"inputs": {"x": {"shape": [2, 1], "seen": {**SEEN, "count": 0}}}},
     "inputs.x.seen", "count を 1 以上の整数に"),
    ({"inputs": {"x": {"shape": [2, 1], "low": 0, "high": 1, "seen": SEEN}}},
     "inputs.x.seen", "座標の範囲 (low と high) と一緒に書けません"),
    ({"inputs": {"x": {"dtype": "float32"}}}, "inputs.x.shape",
     "shape を書いてください"),
    ({"fixed": {"D": {"shape": [], "dtype": "real"}}}, "fixed.D.dtype",
     "のどれかにしてください"),
    ({"fixed": {"D": {"shape": [], "size": 1}}}, "fixed.D.size",
     "不明な項目 size があります"),
    ({"fixed": {"D": {"shape": [], "value": 1}}}, "fixed.D.value",
     "どちらか 1 つだけ"),
    ({"fixed": {"D": {"shape": None}}}, "fixed.D.value",
     "どちらか 1 つだけ"),
    ({"fixed": {"D": {"value": "1"}}}, "fixed.D.value", "1 つの数に"),
    ({"models": {"u": {"spec": HEAT}}}, "models.u.spec",
     "ノードで書いた定義"),
    ({"models": {"u": {"spec": {**layers(1, 1), "outputs": {"out": "no"}}}}},
     "models.u.spec.outputs.out", "モデル u: "),
    ({"models": {"values": {"spec": layers(1, 1)}}}, "models.values",
     "組み立てたモデルの属性と重なる"),
    ({"loops": {"動き": {"steps": 0, "state": {}}}}, "loops.動き.steps",
     "1 以上の整数"),
    ({"inputs": {**HEAT["inputs"], "x": {"shape": [2, 1], "table": 1}}},
     "inputs.x.table", "表の名前に"),
    ({"inputs": {**HEAT["inputs"], "x": {"shape": [2, 1], "table": "点"}}},
     "inputs.t.table", "入力 t に table を書いてください。入力 x が"),
    ({"outputs": {"value": {"shape": [2, 1], "table": "点"}}},
     "inputs.x.table", "出力 value が何の表の 1 行ごとの値かを"),
    ({"inputs": {**HEAT["inputs"], "x": {
        "shape": [2], "table": "点", "points_to": "形"
    }}}, "inputs.x.points_to", "行の番号を入れた入力にだけ"),
    ({"inputs": {**HEAT["inputs"], "x": {
        "shape": [2], "dtype": "int64", "points_to": "形"
    }}}, "inputs.x.points_to", "table も書いてください"),
    ({"values": ["2 * x"]}, "values", "名前と式の辞書"),
    ({"values": {"a b": "2 * x"}}, "values.a b", "式で使えません"),
])
def test_wrong_definitions_are_told(
    change: dict, place: str, words: str
) -> None:
    """
    式でつないだモデルの定義の間違いを, 場所と一緒に伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        正しい定義から変える項目
    place: str
        伝える場所
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    spec = {**HEAT, **change}
    errors = [issue for issue in validate(spec)
              if issue["severity"] == "error"]
    assert (place, True) in [
        (issue["location"], words in issue["message"]) for issue in errors
    ], errors
    with pytest.raises(SpecError):
        build_model(spec)


def test_wrong_inputs_are_told() -> None:
    """
    渡した値の数, 名前, 型が合わないときに, 何を渡すかを伝えることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built(HEAT, D=0.5)
    x = torch.rand(3, 1)
    for args, kwargs in (((x,), {}), ((x, x, x), {}), ((x,), {"x": x}),
                         ((), {"x": x, "y": x})):
        with pytest.raises(TypeError, match="渡す値は x、t にしてください"):
            model(*args, **kwargs)
    with pytest.raises(TypeError, match="t には float32 の値"):
        model(x, x + 0j)


def test_inputs_named_like_arguments() -> None:
    """
    generator や count という名前の入力も渡せることと, 式が乱数や件数を使うとき
    は別の名前にするように伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    inputs = {name: {"shape": [2, 1]} for name in ("count", "generator")}
    spec = {"format_version": 4, "name": "名前", "inputs": inputs,
            "formula": "count - 2 * generator"}
    model = build_model(spec)
    a, b = torch.rand(3, 1), torch.rand(3, 1)
    for value in (model(a, b), model(count=a, generator=b)):
        torch.testing.assert_close(value, a - 2 * b)
    with pytest.raises(TypeError, match="渡す値は count、generator に"):
        model(count=a)
    errors = [issue for issue in validate({
        **spec, "formula": "count + generator * normal(件数, 1)"
    }) if issue["severity"] == "error"]
    assert {issue["location"] for issue in errors} == {
        "inputs.count", "inputs.generator"
    }
    assert "別の名前にしてください" in errors[0]["message"]


def test_version_of_definition(tmp_path: Path) -> None:
    """
    式でつないだ定義だけをバージョン 4 で書き出し, ノードで書いた定義のバージョ
    ンは変えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    text = dump_spec(HEAT, tmp_path / "heat.yaml")
    assert text.startswith("format_version: 4\nname: 熱の流れ\nformula: ")
    assert load_spec(tmp_path / "heat.yaml") == HEAT
    assert dump_spec(layers(1, 1)).startswith("format_version: 1\n")
    for version in (1, 3):
        with pytest.raises(ValueError, match="format_version: 4 にして"):
            load_spec({**HEAT, "format_version": version})


def test_places_that_need_nodes() -> None:
    """
    ノードを扱う関数が, 式でつないだ定義を理由を付けて断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for call in (infer, export_python):
        with pytest.raises(ValueError, match="式でつないだモデルの定義"):
            call(HEAT)
    for pair in ((HEAT, layers(1, 1)), (layers(1, 1), HEAT)):
        with pytest.raises(ValueError, match="部分モデルにもできません"):
            embed_subgraph(pair[0], "part", pair[1])
    assert describe_spec_units(HEAT) == []
