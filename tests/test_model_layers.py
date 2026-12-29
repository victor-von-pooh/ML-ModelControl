# 定義から組み立てたモデルを 1 回計算し, 重みを持つ部品ごとの特徴を取り出す関数.
# どの値を取り出すかは, 部品を手で順に計算した値と比べて確かめる
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    LayerError, build_model, load_example, model_layers, stages
)
from ml_modelcontrol.stages import summed
from test_formula_model import layers as one_layer


def built(inputs: dict, nodes: dict, output: str, **more: Any) -> nn.Module:
    """
    ノードの定義から, 評価の状態のモデルを作る関数

    Parameters
    ----------
    inputs: dict
        入力の名前から形
    nodes: dict
        ノードの名前から, 部品, 引数, 入力元の組
    output: str
        出力の入力元
    **more: Any
        定義のほかの項目

    Returns
    ----------
    model: nn.Module
        モデル
    """
    model = build_model({
        "format_version": 3, "inputs": {
            name: {"shape": shape, "dtype": kind}
            for name, (shape, kind) in inputs.items()
        }, "nodes": {
            name: {"unit": unit, "params": params, "inputs": source}
            for name, (unit, params, source) in nodes.items()
        }, "outputs": {"y": output}, **more
    }, seed=0).eval()

    return model


def test_value_is_after_activation() -> None:
    """
    畳み込みの値は, 続く正規化と活性化関数の後の, 位置の平均になることを確かめる
    関数. 畳み込みの直後の平均は入力の平均から決まり, 波の細かさが分からない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 1, 64], "float32")}, {
        "conv": ("nn.Conv1d", {"in_channels": 1, "out_channels": 8,
                               "kernel_size": 5}, "x"),
        "norm": ("nn.BatchNorm1d", {"num_features": 8}, "conv"),
        "act": ("nn.ReLU", {}, "norm"),
        "pool": ("nn.MaxPool1d", {"kernel_size": 2}, "act"),
        "conv2": ("nn.Conv1d", {"in_channels": 8, "out_channels": 6,
                                "kernel_size": 3}, "pool"),
        "mean": ("op.Mean", {"dim": 2}, "conv2"),
        "head": ("nn.Linear", {"in_features": 6, "out_features": 2}, "mean")
    }, "head")
    x = torch.randn(4, 1, 64)
    result = model_layers(model, x)
    assert list(result.found) == [("conv", None), ("conv2", None),
                                  ("head", None)]
    assert result.skipped == {}
    nodes = model.nodes
    with torch.no_grad():
        first = nodes["act"](nodes["norm"](nodes["conv"](x)))
        second = nodes["conv2"](nodes["pool"](first))
        torch.testing.assert_close(result.found["conv", None],
                                   first.mean(dim=2))
        torch.testing.assert_close(result.found["conv2", None],
                                   second.mean(dim=2))
        torch.testing.assert_close(result.found["head", None], model(x))


def test_shortcuts_are_added() -> None:
    """
    近道のある部分モデルの部品の値は, 足した後の値になり, 名前は . でつながること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(load_example("stacked_blocks"), seed=0).eval()
    x = torch.randn(5, 32)
    result = model_layers(model, x)
    assert [name for name, _ in result.found] == [
        "stem", "block1.fc", "block2.fc", "block3.fc", "head"
    ]
    with torch.no_grad():
        stem = model.nodes["stem"](x)
        first = model.nodes["block1"](stem)
        torch.testing.assert_close(result.found["stem", None], stem)
        torch.testing.assert_close(result.found["block1.fc", None], first)
        torch.testing.assert_close(
            result.found["block2.fc", None], model.nodes["block2"](first)
        )


def test_shared_value_is_kept() -> None:
    """
    2 か所で使われる値は, 片方の活性化関数の後で取り替えず, その部品の値のまま取り
    出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3], "float32")}, {
        "first": ("nn.Linear", {"in_features": 3, "out_features": 6}, "x"),
        "act": ("nn.ReLU", {}, "first"),
        "left": ("nn.Linear", {"in_features": 6, "out_features": 2}, "act"),
        "right": ("nn.Linear", {"in_features": 6, "out_features": 2},
                  "first"),
        "both": ("op.Add", {}, {"xs": ["left", "right"]})
    }, "both")
    x = torch.randn(4, 3)
    found = model_layers(model, x).found
    with torch.no_grad():
        torch.testing.assert_close(found["first", None],
                                   model.nodes["first"](x))
    assert (found["first", None] < 0).any()


@pytest.mark.parametrize("first", [True, False])
def test_stacked_layers_are_numbered(first: bool) -> None:
    """
    重ねた Transformer の層が 1 から番号で並び, 余白の位置を除いて平均し, 件の軸が
    2 番目でも同じ値になることを確かめる関数

    Parameters
    ----------
    first: bool
        件の軸を先頭に置くか

    Returns
    ----------
    None
    """
    order = {"unit": "nn.TransformerEncoderLayer", "params": {
        "d_model": 8, "nhead": 2, "dim_feedforward": 16, "dropout": 0.0,
        "batch_first": first
    }}
    source = "embed" if first else "turned"
    nodes = {
        "pad": ("op.Equal", {"value": 0}, "ids"),
        "embed": ("nn.Embedding", {"num_embeddings": 20,
                                   "embedding_dim": 8}, "ids"),
        "turned": ("op.Transpose", {"dim0": 0, "dim1": 1}, "embed"),
        "encoder": ("nn.TransformerEncoder", {
            "encoder_layer": order, "num_layers": 3
        }, {"src": source, "src_key_padding_mask": "pad"})
    }
    if first:
        nodes.pop("turned")
    model = built({"ids": ([4, 6], "int64")}, nodes, "encoder")
    ids = torch.tensor([[3, 4, 5, 6, 7, 8], [3, 9, 0, 0, 0, 0],
                        [5, 5, 5, 1, 0, 0], [2, 0, 0, 0, 0, 0]])
    fast = torch.backends.mha.get_fastpath_enabled()
    result = model_layers(model, ids)
    assert list(result.found) == [("embed", None), ("encoder", 1),
                                  ("encoder", 2), ("encoder", 3)]
    used = (ids != 0)[..., None].float()
    with torch.no_grad():
        value = model.nodes["embed"](ids)
        masked = (value * used).sum(dim=1) / used.sum(dim=1)
        torch.testing.assert_close(result.found["embed", None], masked)
        value = value if first else value.transpose(0, 1)
        for number, layer in enumerate(model.nodes["encoder"].layers, 1):
            value = layer(value, src_key_padding_mask=ids == 0)
            turned = value if first else value.transpose(0, 1)
            # 余白の位置は計算の仕方で 0 になることがあるので, 除いた平均で比べる
            masked = (turned * used).sum(dim=1) / used.sum(dim=1)
            torch.testing.assert_close(
                result.found["encoder", number], masked, atol=1e-5, rtol=1e-4
            )

    # 目印と速い計算の設定は元に戻る
    assert torch.backends.mha.get_fastpath_enabled() == fast
    assert not any(module._forward_hooks for module in model.modules())


def test_items_in_second_axis() -> None:
    """
    系列を先頭に置く LSTM の値を件ごとに平均することと, その後の部品で件の軸を決
    められないときは, 違う軸で平均せずに理由を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([7, 4, 3], "float32")}, {
        "lstm": ("nn.LSTM", {"input_size": 3, "hidden_size": 5}, "x"),
        "fc": ("nn.Linear", {"in_features": 5, "out_features": 6},
               "lstm:output")
    }, "fc")

    # 系列が先頭の入力は, 件の並ぶ入力を入れ替えて渡す
    turned = built({"x": ([4, 7, 3], "float32")}, {
        "turn": ("op.Transpose", {"dim0": 0, "dim1": 1}, "x"),
        "lstm": ("nn.LSTM", {"input_size": 3, "hidden_size": 5}, "turn"),
        "fc": ("nn.Linear", {"in_features": 5, "out_features": 6},
               "lstm:output")
    }, "fc")
    turned.load_state_dict(model.state_dict())
    x = torch.randn(4, 7, 3)
    result = model_layers(turned, x)
    with torch.no_grad():
        hidden = model.nodes["lstm"](x.transpose(0, 1))[0]
        torch.testing.assert_close(result.found["lstm", None],
                                   hidden.mean(dim=0))
        torch.testing.assert_close(result.found["fc", None],
                                   model.nodes["fc"](hidden).mean(dim=0))

    # 件数と長さが同じだと, 全結合の値の件の軸が分からない
    result = model_layers(turned, torch.randn(7, 7, 3))
    assert list(result.found) == [("lstm", None)]
    assert "1 件ごとに並んでいない" in result.skipped["fc"]


def test_output_and_model_stay_the_same() -> None:
    """
    取り出しても, 重み, 学習の状態, 目印, 次に計算する値が変わらず, 勾配も残らな
    いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(load_example("unet_segmentation"), seed=0).eval()
    x = torch.rand(2, *model.input_shapes["x"]) if (
        "x" in model.input_shapes
    ) else torch.rand(2, *next(iter(model.input_shapes.values())))
    before = {name: value.clone() for name, value in
              model.state_dict().items()}
    with torch.no_grad():
        wanted = model(x)
    result = model_layers(model, x)
    again = model_layers(model, x)
    for key, value in result.found.items():
        assert value.shape[0] == 2 and value.ndim == 2
        assert not value.requires_grad
        torch.testing.assert_close(value, again.found[key])
    with torch.no_grad():
        torch.testing.assert_close(model(x), wanted)
    assert not model.training
    assert all(torch.equal(value, before[name])
               for name, value in model.state_dict().items())


def test_learning_state_is_kept() -> None:
    """
    学習の途中のモデルから取り出しても, 評価の状態と同じ値になり, 正規化の平均も
    学習の状態も変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3], "float32")}, {
        "first": ("nn.Linear", {"in_features": 3, "out_features": 8}, "x"),
        "norm": ("nn.BatchNorm1d", {"num_features": 8}, "first"),
        "drop": ("nn.Dropout", {"p": 0.5}, "norm"),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "drop")
    }, "head")
    x = torch.randn(4, 3) + 5
    wanted = model_layers(model, x).found
    before = {name: value.clone() for name, value in
              model.state_dict().items()}
    model.train()
    model.nodes["drop"].eval()
    found = model_layers(model, x).found
    assert list(found) == list(wanted)
    assert all(torch.equal(found[key], wanted[key]) for key in wanted)
    assert model.training and model.nodes["norm"].training
    assert not model.nodes["drop"].training
    assert all(torch.equal(value, before[name])
               for name, value in model.state_dict().items())


def test_channels_are_found_without_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    中の層を選べない画像のモデルでは, 特徴を最後に置くモデルでも, 位置だけを平均
    した出口の特徴を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        層を選べないモデルに見せる道具

    Returns
    ----------
    None
    """
    pytest.importorskip("transformers")
    from test_public_layers import save_timm
    whole = save_timm(tmp_path)
    model = built({"x": ([2, 3, 32, 64], "float32")}, {"swin": (
        "hf.AutoVisionModel",
        {"model_name": str(tmp_path), "local_files_only": True}, "x"
    )}, "swin:last_hidden_state")

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise LayerError("層を選べません。")

    monkeypatch.setattr(stages, "layer_features", refuse)
    x = torch.rand(2, 3, 32, 64)
    found = model_layers(model, x).found
    with torch.no_grad():
        hidden = whole(pixel_values=x).last_hidden_state
    assert hidden.shape == (2, 4, 8, 16)
    torch.testing.assert_close(found["swin", None], hidden.mean(dim=(1, 2)))


@pytest.mark.parametrize("chosen", [None, 1])
def test_public_models_are_opened(
    tmp_path: Path, chosen: Optional[int]
) -> None:
    """
    公開のモデルの部品は中の層ごとに並び, 層を選んだ部品では, 計算に使う層までに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    chosen: Optional[int]
        部品の引数 layer

    Returns
    ----------
    None
    """
    transformers = pytest.importorskip("transformers")
    transformers.BertModel(transformers.BertConfig(
        hidden_size=8, num_hidden_layers=3, num_attention_heads=2,
        intermediate_size=8, vocab_size=30, max_position_embeddings=16
    )).save_pretrained(tmp_path)
    params = {"model_name": str(tmp_path), "local_files_only": True}
    if chosen is not None:
        params["layer"] = chosen
    model = built({"ids": ([3, 5], "int64"), "used": ([3, 5], "int64")}, {
        "bert": ("hf.AutoModel", params,
                 {"input_ids": "ids", "attention_mask": "used"}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2},
                 "bert:last_hidden_state")
    }, "head")
    ids = torch.randint(1, 30, (3, 5))
    used = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]])
    result = model_layers(model, ids, used)
    last = 3 if chosen is None else chosen
    assert list(result.found) == [
        *(("bert", number) for number in range(last + 1)), ("head", None)
    ]
    with torch.no_grad():
        hidden = model.nodes["bert"](
            input_ids=ids, attention_mask=used
        ).last_hidden_state
        weight = used[..., None].float()
        torch.testing.assert_close(
            result.found["bert", last],
            (hidden * weight).sum(dim=1) / weight.sum(dim=1)
        )


def test_formula_models_are_opened() -> None:
    """
    式の中のモデルも部品ごとに取り出すことと, 式の中で 2 回計算するモデルは理由を
    付けて除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 4, "formula": "g(f(x)) + g(x)",
        "inputs": {"x": {"shape": [2, 3]}},
        "models": {"f": {"spec": one_layer(3, 3)},
                   "g": {"spec": one_layer(3, 1)}}
    }
    model = build_model(spec, seed=0).eval()
    x = torch.randn(4, 3)
    result = model_layers(model, x)
    assert list(result.found) == [("f.fc", None)]
    assert "2 回" in result.skipped["g"]
    with torch.no_grad():
        torch.testing.assert_close(result.found["f.fc", None],
                                   model.models["f"](x))
    assert not any(module._forward_pre_hooks for module in model.modules())


class Turned(nn.Module):
    # 中では特徴を最後に置き, 出口で 1 番目の軸に戻す部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Turned, self).__init__()
        self.fc = nn.Linear(4, 6)


def test_axis_of_unknown_part() -> None:
    """
    中の構造を知らない部品では, 重みの層が出す特徴の数と同じ大きさの軸を選び, 2 つ
    あれば決めずに理由を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = torch.randn(3, 6, 5, 7)
    found, reason = summed(Turned(), value, 3, None)
    torch.testing.assert_close(found, value.mean(dim=(2, 3)))
    assert reason == ""
    value = torch.randn(3, 5, 6)
    torch.testing.assert_close(summed(Turned(), value, 3, None)[0],
                               value.mean(dim=1))
    found, reason = summed(Turned(), torch.randn(3, 6, 6), 3, None)
    assert found is None and "どの軸" in reason

    # 件ごとに並ばない値と, 数でない値
    assert summed(Turned(), torch.randn(4, 6), 3, None)[0] is None
    assert summed(Turned(), torch.ones(3, dtype=torch.bool), 3, None)[1]
    assert summed(Turned(), None, 3, None)[0] is None


def test_complex_values_are_split() -> None:
    """
    複素数の値は, 実部と虚部を並べた特徴になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(one_layer(3, 2, kind="complex64"), seed=0).eval()
    x = torch.randn(4, 3, dtype=torch.complex64)
    found = model_layers(model, x).found["fc", None]
    with torch.no_grad():
        value = model(x)
    torch.testing.assert_close(found, torch.cat([value.real, value.imag], 1))


def test_other_models_stop() -> None:
    """
    定義から組み立てていないモデルと, 件の並びの無い入力を, 理由を付けて断ること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="定義から組み立てた"):
        model_layers(nn.Linear(2, 2), torch.ones(1, 2))
    model = build_model(load_example("mlp"), seed=0)
    with pytest.raises(ValueError, match="件の並びが無い"):
        model_layers(model)
