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
from ml_modelcontrol.model import GraphModel
from ml_modelcontrol.stages import NO_AXIS, NOT_ITEMS, summed
from ml_modelcontrol.value_axes import AxisMap, Line, Spread, attach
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

    # 件数と長さが同じでも, 件の軸を取り違えない
    x = torch.randn(7, 7, 3)
    result = model_layers(turned, x)
    with torch.no_grad():
        hidden = model.nodes["lstm"](x.transpose(0, 1))[0]
        torch.testing.assert_close(result.found["fc", None],
                                   model.nodes["fc"](hidden).mean(dim=0))

    # 件の軸を系列として計算する部品の値は, 件が混ざっている
    result = model_layers(model, x)
    assert result.skipped["lstm", None] == NOT_ITEMS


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
    assert "2 回" in result.skipped["g", None]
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

        # 重みの無い層は, 特徴の数を決めるのに使わない
        self.norm = nn.BatchNorm1d(5, affine=False)


class Shrunk(nn.Module):
    # 特徴が 1 番目の軸に並ぶ層を持つ部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Shrunk, self).__init__()
        self.conv = nn.Conv2d(4, 6, 1)


class Mixed(nn.Module):
    # 畳み込みを通してから, 最後の軸に置いた特徴を計算する部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Mixed, self).__init__()
        self.conv = nn.Conv2d(6, 6, 1)
        self.fc = nn.Linear(6, 6)


class Scaled(nn.Module):
    # 畳み込みの値にかける数と足す数を, 最後に書いた全結合で作る部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Scaled, self).__init__()
        self.first, self.second = nn.Conv2d(6, 4, 1), nn.Conv2d(4, 6, 1)
        self.both = nn.Linear(6, 12)


class Patches(nn.Module):
    # 畳み込みを通してから特徴を最後の軸に置き, 値の大きさをそろえる部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Patches, self).__init__()
        self.conv = nn.Conv2d(3, 6, 1)
        self.norm = nn.LayerNorm(6)


class Written(nn.Module):
    # 値の大きさをそろえる計算を自分で書き, その数を normalized_shape に持つ部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Written, self).__init__()
        self.scale = nn.Parameter(torch.ones(6))
        self.normalized_shape = 6
        self.fc = nn.Linear(4, 6)


class Guided(nn.Module):
    # 入力に使う正規化を, 重みの層の後に書いた部品
    def __init__(self) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(Guided, self).__init__()
        self.fc = nn.Linear(5, 6)
        self.norm = nn.LayerNorm(5)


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
    axes = AxisMap(3)

    def tried(value: Any, module: nn.Module = Turned()) -> tuple:
        spread = axes.given(torch.as_tensor(value))
        return summed(module, value, spread, axes.items)

    value = torch.randn(3, 6, 5, 7)
    found, reason = tried(value)
    torch.testing.assert_close(found, value.mean(dim=(2, 3)))
    assert reason == ""
    value = torch.randn(3, 5, 6)
    torch.testing.assert_close(tried(value)[0], value.mean(dim=1))
    assert tried(torch.randn(3, 6, 6)) == (None, NO_AXIS)

    # 画像の値でも, 特徴が 1 番目に並ぶ層を持たない部品では, 最後の軸も見る
    value = torch.randn(3, 5, 7, 6)
    torch.testing.assert_close(tried(value)[0], value.mean(dim=(1, 2)))
    assert tried(torch.randn(3, 6, 5, 6)) == (None, NO_AXIS)

    # 途中だけに持つ部品でも, 出口の並びは最後の重みの層で決まる
    torch.testing.assert_close(tried(value, Mixed())[0],
                               value.mean(dim=(1, 2)))
    torch.testing.assert_close(tried(value, Patches())[0],
                               value.mean(dim=(1, 2)))
    for module in (Mixed(), Patches()):
        assert tried(torch.randn(3, 6, 5, 6), module) == (None, NO_AXIS)

    # 前の層と違う数の正規化は, 部品の出す数とみなさない
    for module in (Written(), Guided()):
        torch.testing.assert_close(tried(value, module)[0],
                                   value.mean(dim=(1, 2)))

    # 最後の軸が全結合の出す数と合っても, 1 番目の軸が畳み込みの特徴の数なら, 幅か
    # もしれないので決めない
    for sizes in ((3, 6, 5, 12), (3, 6, 12), (3, 6, 5, 7)):
        assert tried(torch.randn(*sizes), Scaled()) == (None, NO_AXIS)
    value = torch.randn(3, 5, 7, 12)
    torch.testing.assert_close(tried(value, Scaled())[0],
                               value.mean(dim=(1, 2)))

    # 最後に持つ部品では, 幅が特徴の数と同じでも特徴とみなさない
    assert tried(torch.randn(3, 5, 7, 6), Shrunk()) == (None, NO_AXIS)
    value = torch.randn(3, 6, 5, 6)
    torch.testing.assert_close(
        tried(value, Shrunk())[0], value.mean(dim=(2, 3))
    )

    # 1 件に 1 つの数, 件ごとに並ばない値, 数でない値
    value = torch.randn(3)
    torch.testing.assert_close(tried(value)[0], value[:, None])
    assert tried(torch.randn(4, 6)) == (None, NOT_ITEMS)
    value = torch.randn(6, 3)
    second = Spread((Line(), axes.items), (6, 3))
    found, _ = summed(Turned(), value, second, axes.items)
    torch.testing.assert_close(found, value.T)
    assert tried(torch.ones(3, dtype=torch.bool))[0] is None


@pytest.mark.parametrize(("unit", "params", "shape", "axis"), [
    # 最後の軸の特徴を計算する部品と, 1 番目にも最後にも置ける部品
    ("tv.MLP", {"in_channels": 4, "hidden_channels": [8, 4]}, (6, 7, 4), 3),
    ("timm.SwiGLU", {"in_features": 4}, (6, 7, 4), 3),
    ("timm.Mlp", {"in_features": 4}, (6, 7, 4), 3),
    ("timm.Mlp", {"in_features": 4}, (4, 7, 4), None),
    ("timm.Mlp", {"in_features": 4, "use_conv": True}, (4, 6, 7), 1),
    ("timm.GlobalResponseNormMlp", {"in_features": 4}, (6, 7, 4), 3),
    ("timm.PatchEmbed", {"img_size": 8, "patch_size": 4, "in_chans": 3,
                         "embed_dim": 5, "output_fmt": "NHWC",
                         "flatten": False}, (3, 8, 8), 3),
    ("timm.PatchEmbed", {"img_size": 8, "patch_size": 4, "in_chans": 3,
                         "embed_dim": 5}, (3, 8, 8), 2),
    # 最後の重みの層が出す特徴の数が, 出力と違う画像の部品
    ("timm.SplitAttn", {"in_channels": 4, "kernel_size": 3}, (4, 6, 7), 1),
    ("timm.LayerNorm2d", {"num_channels": 4}, (4, 6, 7), 1),
    ("timm.RmsNorm", {"channels": 4}, (6, 7, 4), 3),
    # 最後に書いた正規化が, 頭ごとに分けた値にだけ使う部品. 長さは頭ごとの数と同じ
    ("timm.DiffAttention", {"dim": 16, "num_heads": 2}, (8, 16), 2),
    # 画像の特徴を最後に置くモデルと, 1 番目に置くモデル
    ("timm.Model", {"model_name": "swin_tiny_patch4_window7_224",
                    "pretrained": False, "num_classes": 0,
                    "global_pool": ""}, (3, 224, 224), 3),
    ("timm.Model", {"model_name": "sequencer2d_s", "pretrained": False,
                    "num_classes": 0, "global_pool": ""}, (3, 224, 224), 3),
    ("timm.Model", {"model_name": "resnet10t", "pretrained": False,
                    "num_classes": 0, "global_pool": ""}, (3, 64, 64), 1),
    # 重みの形から特徴の軸が分からない部品
    ("nn.LayerNorm", {"normalized_shape": [4, 6, 7]}, (4, 6, 7), None),
    ("nn.LayerNorm", {"normalized_shape": 7}, (4, 6, 7), 3),
    ("nn.PReLU", {}, (4, 6), None),
    ("nn.PReLU", {"num_parameters": 4}, (4, 6), 1)
])
def test_axis_of_image_parts(
    unit: str, params: dict, shape: tuple[int, ...], axis: Optional[int]
) -> None:
    """
    特徴を 1 番目にも最後にも置く画像の部品で, 高さや幅を特徴と取り違えず, 決めら
    れないときは理由を返すことを確かめる関数

    Parameters
    ----------
    unit: str
        部品の名前
    params: dict
        引数
    shape: tuple[int, ...]
        1 件の入力の形
    axis: Optional[int]
        出力の, 特徴の軸 (決められなければ None)

    Returns
    ----------
    None
    """
    package = {"timm": "timm", "tv": "torchvision"}.get(unit.split(".")[0])
    if package is not None:
        pytest.importorskip(package)
    model = built({"x": ([3, *shape], "float32")},
                  {"part": (unit, params, "x")}, "part")
    x = torch.randn(3, *shape)
    result = model_layers(model, x)
    if axis is None:
        assert result.skipped == {("part", None): NO_AXIS}
        return
    with torch.no_grad():
        value = model(x)
    others = [one for one in range(1, value.ndim) if one != axis]
    torch.testing.assert_close(result.found["part", None],
                               value.mean(dim=others))


def test_long_half_values_are_averaged() -> None:
    """
    半分の精度の値は, 足した途中で上限を超えないように, 精度を上げてから平均する
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = AxisMap(2)
    value = torch.full((2, 3000, 4), 100.0, dtype=torch.float16)
    spread = axes.given(value)
    attach(spread.lines[1], torch.arange(3000) < torch.tensor([[3000],
                                                               [2000]]))
    found, _ = summed(nn.Linear(4, 4), value, spread, axes.items)
    assert found.dtype == torch.float32
    torch.testing.assert_close(found, torch.full((2, 4), 100.0))


def test_places_are_not_items() -> None:
    """
    定義の形で先頭の大きさが最初の入力と違う入力 (位置の番号など) は, 件数とたま
    たま同じ大きさでも, 件とみなさないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    embed = {"num_embeddings": 9, "embedding_dim": 8}
    model = built({"ids": ([4, 6], "int64"), "places": ([6], "int64")}, {
        "word": ("nn.Embedding", embed, "ids"),
        "place": ("nn.Embedding", embed, "places"),
        "sum": ("op.Add", {}, {"xs": ["place", "word"]}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "sum")
    }, "head")
    for count in (4, 6):
        result = model_layers(model, torch.randint(0, 9, (count, 6)),
                              torch.arange(6))
        assert set(result.found) == {("word", None), ("head", None)}
        assert result.skipped == {("place", None): NOT_ITEMS}


@pytest.mark.parametrize("known", ["a", "b"])
def test_inputs_without_shape_are_items(known: str) -> None:
    """
    定義に形を書いていない入力も, 件が並ぶとみなして取り出すことを確かめる関数

    Parameters
    ----------
    known: str
        形を書く入力

    Returns
    ----------
    None
    """
    part = {"unit": "nn.Linear", "params": {"in_features": 3,
                                            "out_features": 2}}
    model = build_model({
        "format_version": 3,
        "inputs": {name: {"shape": [4, 3]} if name == known else {}
                   for name in ("a", "b")},
        "nodes": {"one": {**part, "inputs": "a"},
                  "two": {**part, "inputs": "b"}},
        "outputs": {"x": "one", "y": "two"}
    }, seed=0).eval()
    result = model_layers(model, torch.randn(4, 3), torch.randn(4, 3))
    assert set(result.found) == {("one", None), ("two", None)}
    assert result.skipped == {}


def test_frames_go_back_to_items() -> None:
    """
    コマごとに計算するために件とコマの軸を合わせた値は, 理由を付けて除き, 元の並
    びに戻した後の部品は取り出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3, 6, 9], "float32")}, {
        "flat": ("nn.Flatten", {"start_dim": 0, "end_dim": 1}, "x"),
        "conv": ("nn.Conv1d", {"in_channels": 6, "out_channels": 5,
                               "kernel_size": 3}, "flat"),
        "mean": ("op.Mean", {"dim": 2}, "conv"),
        "back": ("nn.Unflatten", {"dim": 0, "unflattened_size": [-1, 3]},
                 "mean"),
        "gru": ("nn.GRU", {"input_size": 5, "hidden_size": 7,
                           "batch_first": True}, "back"),
        "head": ("nn.Linear", {"in_features": 7, "out_features": 2},
                 "gru:output")
    }, "head")
    x = torch.randn(4, 3, 6, 9)
    result = model_layers(model, x)
    assert list(result.found) == [("gru", None), ("head", None)]
    assert result.skipped == {("conv", None): NOT_ITEMS}
    with torch.no_grad():
        torch.testing.assert_close(result.found["head", None],
                                   model(x).mean(dim=1))
    one = model_layers(model, x[1:2]).found
    for key, value in result.found.items():
        torch.testing.assert_close(one[key][0], value[1], atol=1e-5,
                                   rtol=1e-4)


def test_state_of_as_many_items() -> None:
    """
    隠れ層の大きさが件数と同じでも, 取り出した最後の状態の件の軸を見分けることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(load_example("lstm_classifier"), seed=0).eval()
    width = model.nodes["lstm"].hidden_size
    ids = torch.randint(0, 90, (width + 1, 5))
    wanted = model_layers(model, ids).found
    found = model_layers(model, ids[:width]).found
    assert list(found) == list(wanted) and ("head", None) in found
    for key, value in found.items():
        torch.testing.assert_close(value, wanted[key][:width], atol=1e-5,
                                   rtol=1e-4)


def test_features_without_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    中の層を選べないモデルの特徴の部品では, 部品が 1 件に 1 つにまとめた値を返す
    ことを確かめる関数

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
    from test_image_features import eyes_spec, save_eyes
    save_eyes(tmp_path)
    model = build_model(eyes_spec(tmp_path), seed=0).eval()

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise LayerError("層を選べません。")

    monkeypatch.setattr(stages, "layer_features", refuse)
    x = torch.rand(2, *next(iter(model.input_shapes.values())))
    found = model_layers(model, x).found
    (name, number), value = next(iter(found.items()))
    with torch.no_grad():
        outputs = model.nodes[name](x)
    assert number is None
    torch.testing.assert_close(value, outputs["summary"])
    assert not torch.allclose(value, outputs["features"].mean(dim=1))


def test_stack_that_cannot_be_copied(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    重ねた層の写しを作れないときは, 中の層だけを理由を付けて除くことを確かめる関
    数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        写しを作れなくする道具

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 6, 8], "float32")}, {
        "stack": ("nn.TransformerEncoder", {
            "encoder_layer": {
                "unit": "nn.TransformerEncoderLayer", "params": {
                    "d_model": 8, "nhead": 2, "dim_feedforward": 16,
                    "dropout": 0.0, "batch_first": True
                }
            }, "num_layers": 3
        }, "x")
    }, "stack")
    x = torch.randn(4, 6, 8)
    wanted = model_layers(model, x).found["stack", 3]
    monkeypatch.setattr(stages, "unmarked", None)
    result = model_layers(model, x)
    assert list(result.found) == [("stack", 3)]
    torch.testing.assert_close(result.found["stack", 3], wanted)
    assert result.skipped == {
        ("stack", 1): stages.NO_COPY, ("stack", 2): stages.NO_COPY
    }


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
        model_layers(model, torch.tensor(1.0))
    with pytest.raises(TypeError, match="入力 nope はありません"):
        model_layers(model, nope=torch.ones(2, 2))


@pytest.mark.parametrize("source", ["encoder", "norm"])
def test_last_layer_of_stack_is_its_output(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """
    重ねた部品の最後の番号は, 部品が持つ正規化と, 続く正規化の後の値になることを
    確かめる関数. 後ろの部品には普段の計算の値を渡し, 速い計算の設定にも, 元の部
    品にも触らない

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        速い計算の設定を変えたら止まるようにする道具
    source: str
        平均する値. 部品の出力か, 続く正規化の値

    Returns
    ----------
    None
    """
    order = {"unit": "nn.TransformerEncoderLayer", "params": {
        "d_model": 8, "nhead": 2, "dim_feedforward": 16, "dropout": 0.0,
        "batch_first": True
    }}
    model = built({"ids": ([4, 6], "int64")}, {
        "pad": ("op.Equal", {"value": 0}, "ids"),
        "embed": ("nn.Embedding", {"num_embeddings": 20,
                                   "embedding_dim": 8}, "ids"),
        "encoder": ("nn.TransformerEncoder", {
            "encoder_layer": order, "num_layers": 2,
            "norm": {"unit": "nn.LayerNorm", "params": {
                "normalized_shape": 8
            }}
        }, {"src": "embed", "src_key_padding_mask": "pad"}),
        "norm": ("nn.LayerNorm", {"normalized_shape": 8}, "encoder"),
        "mean": ("op.Mean", {"dim": 1}, source),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "mean")
    }, "head")
    ids = torch.tensor([[3, 4, 5, 6, 7, 8], [3, 9, 0, 0, 0, 0],
                        [5, 5, 5, 1, 0, 0], [2, 0, 0, 0, 0, 0]])
    # 層の出口も正規化した値なので, 部品が持つ正規化の後と見分けられるようにする
    nn.init.constant_(model.nodes["encoder"].norm.weight, 2.0)
    before = {name: dict(vars(module)) for name, module in
              model.named_modules()}
    monkeypatch.setattr(torch.backends.mha, "set_fastpath_enabled", None)
    result = model_layers(model, ids)
    assert list(result.found) == [("embed", None), ("encoder", 1),
                                  ("encoder", 2), ("head", None)]
    for name, module in model.named_modules():
        assert {key: id(value) for key, value in vars(module).items()} == {
            key: id(value) for key, value in before[name].items()
        }, name
    with torch.no_grad():
        # 余白の位置の値は速い計算だと 0 になるので, 余白も平均する頭の値は, 普
        # 段の計算と同じときだけ合う
        torch.testing.assert_close(result.found["head", None], model(ids))
        nodes, used = model.nodes, (ids != 0)[..., None].float()
        value = nodes["encoder"](
            nodes["embed"](ids), src_key_padding_mask=ids == 0
        )
        value = value if source == "encoder" else nodes["norm"](value)
        torch.testing.assert_close(
            result.found["encoder", 2],
            (value * used).sum(dim=1) / used.sum(dim=1)
        )


def test_value_is_followed_out_of_blocks() -> None:
    """
    部分モデルの出口の値は, 外側の正規化と活性化関数の後で取り出し, 部分モデルに
    入ってすぐの活性化関数も手前の部品の続きにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def linear(size: int) -> dict:
        return {"in_features": size, "out_features": 8}

    model = built({"x": ([4, 3], "float32")}, {
        "first": ("nn.Linear", linear(3), "x"),
        "block": ("sub.block", {}, {"x": "first"}),
        "norm": ("nn.GroupNorm", {"num_groups": 2, "num_channels": 8},
                 "block"),
        "last": ("op.Sine", {"frequency": 3.0}, "norm")
    }, "last", subgraphs={"block": {
        "inputs": {"x": {"shape": [4, 8]}}, "nodes": {
            "act": {"unit": "nn.ReLU", "inputs": "x"},
            "fc": {"unit": "nn.Linear", "params": linear(8),
                   "inputs": "act"},
            "add": {"unit": "op.Add", "inputs": {"xs": ["act", "fc"]}}
        }, "outputs": {"y": "add"}
    }})
    x = torch.randn(4, 3)
    found = model_layers(model, x).found
    assert list(found) == [("first", None), ("block.fc", None)]
    with torch.no_grad():
        torch.testing.assert_close(
            found["first", None], torch.relu(model.nodes["first"](x))
        )
        torch.testing.assert_close(found["block.fc", None], model(x))


def test_value_used_twice_around_blocks() -> None:
    """
    部分モデルの外と中のどちらかで 2 か所に渡る値は, 片方の活性化関数の後の値に取
    り替えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    params = {"in_features": 8, "out_features": 8}
    model = built({"x": ([4, 8], "float32")}, {
        "first": ("nn.Linear", params, "x"),
        "block": ("sub.block", {}, {"x": "first"}),
        "act": ("nn.ReLU", {}, "block:y"),
        "all": ("op.Multiply", {}, {"xs": ["first", "act", "block:z"]})
    }, "all", subgraphs={"block": {
        "inputs": {"x": {"shape": [4, 8]}}, "nodes": {
            "act": {"unit": "nn.ReLU", "inputs": "x"},
            "fc": {"unit": "nn.Linear", "params": params, "inputs": "act"},
            "flat": {"unit": "op.Mean", "params": {"dim": 1, "keepdim": True},
                     "inputs": "fc"}
        }, "outputs": {"y": "fc", "z": "flat"}
    }})
    x = torch.randn(4, 8)
    found = model_layers(model, x).found
    with torch.no_grad():
        value = model.nodes["first"](x)
        torch.testing.assert_close(found["first", None], value)
        torch.testing.assert_close(found["block.fc", None],
                                   model.nodes["block"](value)["y"])


def test_finished_values_are_released(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    使い終わった値を, 計算の終わりまで持ち続けないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        計算の終わりに残った値を見る道具

    Returns
    ----------
    None
    """
    left: list[set] = []
    taken = GraphModel.pick_outputs

    def pick(self: GraphModel, values: dict) -> Any:
        left.append(set(values))
        return taken(self, values)

    monkeypatch.setattr(GraphModel, "pick_outputs", pick)
    model = build_model(load_example("cnn_classifier"), seed=0).eval()
    shape = next(iter(model.input_shapes.values()))
    model(torch.rand(2, *shape))
    model_layers(model, torch.rand(2, *shape))
    assert left[1] == left[0] and len(left[0]) < len(model.order)


@pytest.mark.parametrize("port", ["output", "h_n"])
def test_only_taken_value_is_followed(port: str) -> None:
    """
    取り出した値と違うポートや, 形の違う値に続く部品では, 値を取り替えないことを
    確かめる関数

    Parameters
    ----------
    port: str
        活性化関数に渡す, LSTM の出力ポート

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 7, 3], "float32")}, {
        "lstm": ("nn.LSTM", {"input_size": 3, "hidden_size": 5,
                             "batch_first": True}, "x"),
        "act": ("nn.ReLU", {}, f"lstm:{port}")
    }, "act")
    x = torch.randn(4, 7, 3)
    found = model_layers(model, x).found["lstm", None]
    with torch.no_grad():
        value = model.nodes["lstm"](x)[0]
    value = torch.relu(value) if port == "output" else value
    torch.testing.assert_close(found, value.mean(dim=1))

    # 広げて足した後の値は, 足す前の部品の値ではない
    model = built({"x": ([4, 1, 3], "float32"), "y": ([4, 5, 6], "float32")},
                  {
        "fc": ("nn.Linear", {"in_features": 3, "out_features": 6}, "x"),
        "add": ("op.Add", {}, {"xs": ["fc", "y"]})
    }, "add")
    x, y = torch.randn(4, 1, 3), torch.randn(4, 5, 6)
    found = model_layers(model, x, y).found["fc", None]
    with torch.no_grad():
        torch.testing.assert_close(found, model.nodes["fc"](x)[:, 0])


def test_nearest_part_takes_the_sum() -> None:
    """
    2 つの部品の値を足した値は, 計算の順で後の部品の値になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    params = {"in_features": 3, "out_features": 6}
    model = built({"x": ([4, 3], "float32")}, {
        "left": ("nn.Linear", params, "x"),
        "right": ("nn.Linear", params, "x"),
        "both": ("op.Add", {}, {"xs": ["right", "left"]})
    }, "both")
    x = torch.randn(4, 3)
    found = model_layers(model, x).found
    order = model.order
    near, far = sorted(("left", "right"), key=order.index, reverse=True)
    with torch.no_grad():
        torch.testing.assert_close(found[near, None], model(x))
        torch.testing.assert_close(found[far, None], model.nodes[far](x))


def test_norm_without_owner_is_kept() -> None:
    """
    手前に重みを持つ部品の無い正規化は, 自分の部品として並ぶことを確かめる関数.
    手前の部品の値がほかにも使われるときは, 正規化を別の部品としては並べない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3, 9], "float32")}, {
        "norm": ("nn.BatchNorm1d", {"num_features": 3}, "x"),
        "conv": ("nn.Conv1d", {"in_channels": 3, "out_channels": 6,
                               "kernel_size": 3}, "norm"),
        "second": ("nn.BatchNorm1d", {"num_features": 6}, "conv"),
        "add": ("op.Add", {}, {"xs": ["conv", "second"]})
    }, "add")
    x = torch.randn(4, 3, 9)
    result = model_layers(model, x)
    assert list(result.found) == [("norm", None), ("conv", None)]
    assert result.skipped == {}
    with torch.no_grad():
        value = model.nodes["norm"](x)
        torch.testing.assert_close(result.found["norm", None],
                                   value.mean(dim=2))
        torch.testing.assert_close(result.found["conv", None],
                                   model.nodes["conv"](value).mean(dim=2))


def test_error_tells_every_name() -> None:
    """
    部分モデルの中で起きたエラーに, 中のノードと外側のノードの名前が付くことを確
    かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3], "float32")}, {
        "block": ("sub.block", {}, {"x": "x"})
    }, "block", subgraphs={"block": {
        "inputs": {"x": {"shape": [4, 3]}}, "nodes": {"fc": {
            "unit": "nn.Linear", "params": {"in_features": 3,
                                            "out_features": 2},
            "inputs": "x"
        }}, "outputs": {"y": "fc"}
    }})
    with pytest.raises(RuntimeError) as plain:
        model(torch.randn(4, 5))
    with pytest.raises(RuntimeError) as raised:
        model_layers(model, torch.randn(4, 5))
    notes = getattr(raised.value, "__notes__", [])
    assert notes == getattr(plain.value, "__notes__", [])
    if hasattr(raised.value, "add_note"):
        assert "fc" in notes[0] and "block" in notes[1]


def test_count_is_from_first_input() -> None:
    """
    件数は, 渡した順でなく定義の順で最初の入力から決まり, 件ごとに並ばない入力だ
    けから計算した値は理由を付けて除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"x": ([4, 3], "float32"), "table": ([7, 3], "float32")}, {
        "fc": ("nn.Linear", {"in_features": 3, "out_features": 2}, "x"),
        "rows": ("nn.Linear", {"in_features": 3, "out_features": 2}, "table"),
        "turn": ("op.Transpose", {"dim0": 0, "dim1": 1}, "rows"),
        "both": ("op.MatMul", {}, {"input": "fc", "other": "turn"})
    }, "both")
    result = model_layers(model, table=torch.randn(7, 3),
                          x=torch.randn(4, 3))
    assert [(name, len(value)) for (name, _), value in
            result.found.items()] == [("fc", 4)]
    assert result.skipped == {("rows", None): NOT_ITEMS}


def test_formula_keeps_marks_and_tells_unused() -> None:
    """
    式のモデルに付いた目印を変えず, 式の中で使わないモデルを理由を付けて並べるこ
    とを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model({
        "format_version": 4, "formula": "f(x)",
        "inputs": {"x": {"shape": [2, 3]}},
        "models": {"f": {"spec": one_layer(3, 3)},
                   "g": {"spec": one_layer(3, 1)}}
    }, seed=0).eval()
    calls: list[int] = []
    graph = model.models["f"]
    graph.register_forward_pre_hook(lambda *_: calls.append(1))
    marks = dict(graph._forward_pre_hooks)
    result = model_layers(model, torch.randn(4, 3))
    assert list(result.found) == [("f.fc", None)]
    assert result.skipped == {("g", None): "式の中で使われていません。"}
    assert graph._forward_pre_hooks == marks and model.models["f"] is graph
