# 使い終わったノードの値を捨てても答えが変わらず, 同時に持つ値が増えないこと
import weakref
from typing import Any

import pytest
import torch
import yaml

from ml_modelcontrol import (
    build_model, infer, list_examples, load_example, load_spec
)
from ml_modelcontrol.infer import example_input
from ml_modelcontrol.model import GraphModel
from ml_modelcontrol.spec import parse_ref

# 1 つの値を, すぐ後と離れた所の両方で使うモデル. first は後ろの 3 か所で使い,
# again は first と同じ部品を使う. middle_sum は, 途中の値で, モデルの出力でもある
SKIPPED = """
format_version: 2
name: skipped
inputs:
  x: {shape: [2, 8]}
nodes:
  first: {unit: nn.Linear, params: {in_features: 8, out_features: 8},
          inputs: x}
  act: {unit: nn.Tanh, inputs: first}
  again: {unit: nn.Linear, params: {in_features: 8, out_features: 8},
          share: first, inputs: act}
  middle_sum: {unit: op.Add, inputs: {xs: [again, first]}}
  low: {unit: nn.Sigmoid, inputs: middle_sum}
  unused: {unit: nn.Sigmoid, inputs: low}
  joined: {unit: op.Concat, params: {dim: 1}, inputs: {xs: [low, first]}}
  head: {unit: nn.Linear, params: {in_features: 16, out_features: 3},
         inputs: joined}
outputs:
  y: head
  middle: middle_sum
"""


def chain(depth: int) -> dict:
    """
    層を 1 列につないだモデルの定義を作る関数

    Parameters
    ----------
    depth: int
        層の数

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    nodes = {
        f"layer{number}": {
            "unit": "nn.Linear",
            "params": {"in_features": 4, "out_features": 4},
            "inputs": f"layer{number - 1}" if number else "x"
        } for number in range(depth)
    }
    spec = load_spec({
        "format_version": 1, "name": "chain",
        "inputs": {"x": {"shape": [2, 4]}}, "nodes": nodes,
        "outputs": {"y": f"layer{depth - 1}"}
    })

    return spec


def count_held(model: GraphModel) -> list[int]:
    """
    ノードを計算するたびに, まだ残っているノードの値の数を数える関数

    Parameters
    ----------
    model: GraphModel
        数えるモデル (それぞれのノードが, 1 つのテンソルを返すもの)

    Returns
    ----------
    held: list[int]
        残っている値の数 (モデルを計算すると, その場で書き加える)
    """
    held: list[int] = []
    seen: list[weakref.ref] = []

    def note(module: Any, args: tuple, output: torch.Tensor) -> None:
        seen.append(weakref.ref(output))
        held.append(sum(item() is not None for item in seen))

    for node in dict.fromkeys(model.nodes.values()):
        node.register_forward_hook(note)

    return held


def keep_all(model: GraphModel, values: dict[str, Any]) -> dict[str, Any]:
    """
    全てのノードの値を最後まで持って計算する関数 (比べる相手)

    Parameters
    ----------
    model: GraphModel
        モデル
    values: dict[str, Any]
        入力の値

    Returns
    ----------
    outputs: dict[str, Any]
        出力の名前から値
    """
    values = dict(values)
    for name in model.order:
        values[name] = model.run_node(name, values)
    outputs = {name: model.resolve(values, parse_ref(ref))
               for name, ref in model.outputs.items()}

    return outputs


@pytest.mark.parametrize("depth", [3, 12])
def test_chain_holds_two_values(depth: int) -> None:
    """
    層の数を増やしても, 同時に持つ値が, 計算に使う値と計算した値の 2 つまでの
    ことを確かめる関数

    Parameters
    ----------
    depth: int
        層の数

    Returns
    ----------
    None
    """
    model = build_model(chain(depth), seed=0).eval()
    held = count_held(model)
    with torch.no_grad():
        model(torch.randn(2, 4))
        assert held == [1] + [2] * (depth - 1)

        # 途中の値から始める計算でも同じ
        held.clear()
        model.compute({"layer0": torch.randn(2, 4)})
    assert len(held) == depth - 1 and max(held) == 2


def test_value_stays_until_last_use() -> None:
    """
    離れた所でも使う値, 同じ部品を使うノードの値, モデルの出力になる途中の値が,
    使い終わるまで残ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(yaml.safe_load(SKIPPED), seed=0).eval()
    assert model.nodes["again"] is model.nodes["first"]
    x = torch.randn(2, 8)
    with torch.no_grad():
        wanted, found = keep_all(model, {"x": x}), model(x)
        part = model.compute({"x": x}, "middle")
    assert list(found) == ["y", "middle"]
    assert all(torch.equal(found[name], wanted[name]) for name in wanted)
    assert torch.equal(part["middle"], wanted["middle"])

    # first は joined まで, middle_sum は最後まで残る. どこでも使わない unused は,
    # 計算した所で捨てる
    assert model.finished == {
        "first": [], "act": [], "again": ["act"], "middle_sum": ["again"],
        "low": [], "unused": ["unused"], "joined": ["first", "low"],
        "head": ["joined"]
    }


def test_gradients_are_unchanged() -> None:
    """
    学習の間に値を捨てても, 勾配が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(yaml.safe_load(SKIPPED), seed=0)
    x, slopes = torch.randn(2, 8), []
    for run in (lambda: keep_all(model, {"x": x}), lambda: model(x)):
        model.zero_grad()
        sum(value.square().sum() for value in run().values()).backward()
        slopes.append([param.grad.clone() for param in model.parameters()])
    assert len(slopes[0]) == 4
    assert all(torch.equal(*pair) for pair in zip(*slopes))


@pytest.mark.parametrize("name", [
    "unet_segmentation", "vae", "residual_mlp", "lstm_classifier",
    "transformer_encoder", "stacked_blocks", "two_tower_retrieval",
    "policy_value", "image_vae", "field_to_field_2d", "diffusion_denoiser"
])
def test_examples_are_unchanged(name: str) -> None:
    """
    飛ばしてつなぐ形, 2 つ以上の出力, 値の組を返す部品, 部分モデルのある見本で,
    答えが変わらないことを確かめる関数

    Parameters
    ----------
    name: str
        見本の名前

    Returns
    ----------
    None
    """
    assert name in {example["name"] for example in list_examples()}
    spec = load_example(name)
    model = build_model(spec, seed=0).eval()
    values = {
        key: torch.randn(value.shape) if value.is_floating_point() else value
        for key, value in example_input(spec).items()
    }
    with torch.no_grad():
        wanted, found = keep_all(model, values), model(**values)
    found = found if isinstance(found, dict) else {next(iter(wanted)): found}
    assert found.keys() == wanted.keys()
    assert all(torch.equal(found[key], wanted[key]) for key in wanted)


def test_infer_still_reports_every_node() -> None:
    """
    形の推定が, 使い終わったノードの形も返すことと, 書き間違えた出力があっても
    止まらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = yaml.safe_load(SKIPPED)
    result = infer(spec)
    assert result["ok"]
    assert all(entry["outputs"] for entry in result["nodes"].values())
    spec["outputs"]["wrong"] = 5
    result = infer(spec)
    assert result["outputs"]["wrong"]["kind"] == "error"
    assert result["outputs"]["y"]["shape"] == [2, 3]
