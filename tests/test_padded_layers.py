# 部品ごとの特徴を取り出すときの, 余白の扱い. 余白を除くのはマスクと同じ並びの位置
# だけで, 位置の対応が分からなくなった値は取り出さないことを確かめる
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    build_model, load_example, model_layers, stages
)
from ml_modelcontrol.stages import NO_MASK
from test_model_layers import built

# 4 件の文. 0 が余白
IDS = torch.tensor([[3, 4, 5, 6, 7, 8], [3, 9, 0, 0, 0, 0],
                    [5, 5, 5, 1, 0, 0], [2, 0, 0, 0, 0, 0]])
SOURCE = torch.tensor([[1, 2, 3, 0, 0, 0], [1, 2, 3, 4, 5, 6],
                       [1, 0, 0, 0, 0, 0], [4, 4, 4, 4, 0, 0]])
EMBED = ("nn.Embedding", {"num_embeddings": 20, "embedding_dim": 8}, "ids")
PAD = ("op.Equal", {"value": 0}, "ids")
ATTENTION = ("nn.MultiheadAttention",
             {"embed_dim": 8, "num_heads": 2, "batch_first": True})
LAYER = {"d_model": 8, "nhead": 2, "dim_feedforward": 16, "dropout": 0.0,
         "batch_first": True}


def outputs_of(model: nn.Module, *args: torch.Tensor) -> dict[str, Any]:
    """
    ノードごとの値を, 普段の計算で集める関数

    Parameters
    ----------
    model: nn.Module
        モデル
    *args: torch.Tensor
        入力

    Returns
    ----------
    values: dict[str, Any]
        ノードの名前から値
    """
    values: dict[str, Any] = {}
    marks = [
        node.register_forward_hook(
            lambda _, given, value, name=name: values.update({name: value})
        ) for name, node in model.nodes.items()
    ]
    # 目印のある部品は, 余白の値を 0 にしない計算を使う
    with torch.no_grad():
        model(*args)
    for mark in marks:
        mark.remove()

    return values


def used_mean(value: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """
    余白を除いた位置の平均を返す関数

    Parameters
    ----------
    value: torch.Tensor
        (件数, 位置, 特徴) の値
    ids: torch.Tensor
        余白が 0 の番号 (件数, 位置)

    Returns
    ----------
    mean: torch.Tensor
        (件数, 特徴) の値
    """
    mean = torch.stack([row[one != 0].mean(dim=0)
                        for row, one in zip(value, ids)])

    return mean


def near(found: torch.Tensor, wanted: torch.Tensor) -> None:
    """
    計算の仕方の違いを除いて同じ値かを確かめる関数

    Parameters
    ----------
    found: torch.Tensor
        取り出した値
    wanted: torch.Tensor
        正しい値

    Returns
    ----------
    None
    """
    torch.testing.assert_close(found, wanted, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("stacked", [True, False])
def test_two_masks_are_not_mixed(stacked: bool) -> None:
    """
    エンコーダーとデコーダーのあるモデルでは, 長さが同じでも, それぞれの余白だけ
    を除くことを確かめる関数. マスクを使う部品より前に計算した値も同じ

    Parameters
    ----------
    stacked: bool
        デコーダーに, 層を重ねた部品を使うか

    Returns
    ----------
    None
    """
    given = {"tgt": "target", "memory": "encoder",
             "tgt_key_padding_mask": "tpad",
             "memory_key_padding_mask": "spad"}
    decoder = ("nn.TransformerDecoder", {
        "decoder_layer": {"unit": "nn.TransformerDecoderLayer",
                          "params": LAYER}, "num_layers": 2
    }, given) if stacked else ("nn.TransformerDecoderLayer", LAYER, given)
    model = built({"src": ([4, 6], "int64"), "ids": ([4, 6], "int64")}, {
        "source": (*EMBED[:2], "src"), "target": EMBED,
        "spad": (*PAD[:2], "src"), "tpad": PAD,
        "encoder": ("nn.TransformerEncoderLayer", LAYER,
                    {"src": "source", "src_key_padding_mask": "spad"}),
        "decoder": decoder,
        "head": ("nn.Linear", {"in_features": 8, "out_features": 3},
                 "decoder")
    }, "head")
    found = model_layers(model, SOURCE, IDS).found
    values = outputs_of(model, SOURCE, IDS)
    numbers = [1, 2] if stacked else [None]
    assert list(found) == [
        ("source", None), ("target", None), ("encoder", None),
        *(("decoder", number) for number in numbers), ("head", None)
    ]
    near(found["source", None], used_mean(values["source"], SOURCE))
    near(found["encoder", None], used_mean(values["encoder"], SOURCE))
    near(found["target", None], used_mean(values["target"], IDS))
    near(found["decoder", numbers[-1]], used_mean(values["decoder"], IDS))
    near(found["head", None], used_mean(values["head"], IDS))
    if stacked:
        with torch.no_grad():
            first = model.nodes["decoder"].layers[0](
                values["target"], values["encoder"],
                tgt_key_padding_mask=IDS == 0,
                memory_key_padding_mask=SOURCE == 0
            )
        near(found["decoder", 1], used_mean(first, IDS))


def test_other_values_keep_their_places() -> None:
    """
    マスクの長さとたまたま同じ数の位置が並ぶ, 画像, 波形, 注意を向ける側の値からは,
    何も除かないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({
        "ids": ([4, 6], "int64"), "image": ([4, 1, 2, 3], "float32"),
        "wave": ([4, 1, 6], "float32"), "query": ([4, 6, 8], "float32")
    }, {
        "pad": PAD, "embed": EMBED,
        "attention": (*ATTENTION, {
            "query": "query", "key": "embed", "value": "embed",
            "key_padding_mask": "pad"
        }),
        "conv2": ("nn.Conv2d", {"in_channels": 1, "out_channels": 8,
                                "kernel_size": 1}, "image"),
        "conv1": ("nn.Conv1d", {"in_channels": 1, "out_channels": 8,
                                "kernel_size": 3, "padding": 1}, "wave"),
        "flat": ("op.FeatureMean", {}, "conv2"),
        "mean": ("op.Mean", {"dim": 2}, "conv1"),
        "short": ("op.Mean", {"dim": 1}, "attention:output"),
        "all": ("op.Multiply", {}, {"xs": ["flat", "mean", "short"]})
    }, "all")
    given = (IDS, torch.randn(4, 1, 2, 3), torch.randn(4, 1, 6),
             torch.randn(4, 6, 8))
    result = model_layers(model, *given)
    values = outputs_of(model, *given)
    assert result.skipped == {}
    near(result.found["embed", None], used_mean(values["embed"], IDS))
    near(result.found["attention", None],
         values["attention"][0].mean(dim=1))
    near(result.found["conv2", None], values["conv2"].mean(dim=(2, 3)))
    near(result.found["conv1", None], values["conv1"].mean(dim=2))


def test_mask_moves_with_the_axis() -> None:
    """
    軸を入れ替えた後も, 位置の軸だけにマスクを使うことと, 長さが変わって余白の位
    置が分からなくなった値は, 理由を付けて除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"ids": ([4, 6], "int64")}, {
        "pad": PAD, "embed": EMBED,
        "attention": (*ATTENTION, {
            "query": "embed", "key": "embed", "value": "embed",
            "key_padding_mask": "pad"
        }),
        "turn": ("op.Transpose", {"dim0": 1, "dim1": 2}, "attention:output"),
        "same": ("nn.Conv1d", {"in_channels": 8, "out_channels": 6,
                               "kernel_size": 3, "padding": 1}, "turn"),
        # 特徴を位置の順に混ぜる部品. 出力の位置の軸は, 元の特徴の軸
        "mix": ("nn.Linear", {"in_features": 6, "out_features": 6}, "same"),
        "short": ("nn.Conv1d", {"in_channels": 6, "out_channels": 5,
                                "kernel_size": 3}, "same"),
        "last": ("op.Mean", {"dim": 2}, "short"),
        "head": ("nn.Linear", {"in_features": 5, "out_features": 6}, "last"),
        "flat": ("op.Mean", {"dim": 1}, "mix"),
        "both": ("op.Multiply", {}, {"xs": ["head", "flat"]})
    }, "both")
    result = model_layers(model, IDS)
    values = outputs_of(model, IDS)
    assert result.skipped == {("short", None): NO_MASK}
    near(result.found["attention", None],
         used_mean(values["attention"][0], IDS))
    near(result.found["same", None],
         used_mean(values["same"].transpose(1, 2), IDS))
    near(result.found["mix", None], values["mix"].mean(dim=1))
    near(result.found["head", None], values["head"])


def test_mask_goes_through_blocks() -> None:
    """
    部分モデルの中の部品で使うマスクも, 外側の値と, ほかの部分モデルの中の値に使
    うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(load_example("tiny_bert"), seed=0).eval()
    ids = torch.randint(1, 1000, (4, 16))
    for row, end in enumerate((5, 9, 2, 16)):
        ids[row, end:] = 0
    result = model_layers(model, ids)
    values = outputs_of(model, ids)
    assert result.skipped == {}
    near(result.found["tok", None], used_mean(values["tok"], ids))
    near(result.found["pos", None], used_mean(values["emb_norm"], ids))
    inner = outputs_of(model.nodes["block1"], values["emb_norm"], ids == 0)
    near(result.found["block1.attn", None], used_mean(inner["norm1"], ids))
    near(result.found["block1.ff2", None], used_mean(inner["norm2"], ids))
    near(result.found["block1.ff1", None],
         used_mean(nn.GELU()(inner["ff1"]), ids))


def test_mask_only_for_memory() -> None:
    """
    デコーダーに渡す別の値の余白のマスクだけがあるモデルでも, その値を作った部品
    の余白を除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"ids": ([4, 6], "int64"), "tgt": ([4, 6, 8], "float32")}, {
        "pad": PAD, "embed": EMBED,
        "decoder": ("nn.TransformerDecoderLayer", LAYER, {
            "tgt": "tgt", "memory": "embed",
            "memory_key_padding_mask": "pad"
        })
    }, "decoder")
    tgt = torch.randn(4, 6, 8)
    found = model_layers(model, IDS, tgt).found
    values = outputs_of(model, IDS, tgt)
    near(found["embed", None], used_mean(values["embed"], IDS))
    near(found["decoder", None], values["decoder"].mean(dim=1))


@pytest.mark.parametrize("how", ["concat", "flat", "add"])
def test_mask_stays_in_its_branch(how: str) -> None:
    """
    余白の無い並びと, 余白のある文を後で合わせるモデルでは, 合わせる前の値にもう片
    方のマスクを使わないことを確かめる関数

    Parameters
    ----------
    how: str
        合わせ方. 位置の順につなぐか, 1 列に並べてつなぐか, 足す

    Returns
    ----------
    None
    """
    layer = ("nn.TransformerEncoderLayer", LAYER)
    join = {
        "concat": {"both": ("op.Concat", {"dim": 1},
                            {"xs": ["image", "text"]})},
        "flat": {
            "left": ("nn.Flatten", {}, "image"),
            "right": ("nn.Flatten", {}, "text"),
            "both": ("op.Concat", {"dim": 1}, {"xs": ["left", "right"]})
        },
        "add": {"both": ("op.Add", {}, {"xs": ["text", "image"]})}
    }[how]
    model = built({"ids": ([4, 6], "int64"), "x": ([4, 6, 5], "float32")}, {
        "pad": PAD, "embed": EMBED,
        "text": (*layer, {"src": "embed", "src_key_padding_mask": "pad"}),
        "patch": ("nn.Linear", {"in_features": 5, "out_features": 8}, "x"),
        "image": (*layer, "patch"), **join
    }, "both")
    x = torch.randn(4, 6, 5)
    result = model_layers(model, IDS, x)
    values = outputs_of(model, IDS, x)
    near(result.found["embed", None], used_mean(values["embed"], IDS))
    near(result.found["patch", None], values["patch"].mean(dim=1))
    assert result.skipped == {}
    if how == "add":
        # 後に計算した方は, 足した後の値. 片方の余白の位置は使わない
        near(result.found[
            max(("text", "image"), key=model.order.index), None
        ], used_mean(values["both"], IDS))
    else:
        near(result.found["text", None], used_mean(values["text"], IDS))
        near(result.found["image", None], values["image"].mean(dim=1))


def test_two_masked_texts_are_added() -> None:
    """
    違う余白のある 2 つの文を最後に足しても, 足す前の値はそれぞれの余白を除いて取
    り出し, 足した後の値だけを除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    layer = ("nn.TransformerEncoderLayer", LAYER)
    model = built({"ids": ([4, 6], "int64"), "src": ([4, 6], "int64")}, {
        "pad": PAD, "embed": EMBED, "spad": (*PAD[:2], "src"),
        "source": (*EMBED[:2], "src"),
        "one": (*layer, {"src": "embed", "src_key_padding_mask": "pad"}),
        "two": (*layer, {"src": "source", "src_key_padding_mask": "spad"}),
        "both": ("op.Add", {}, {"xs": ["one", "two"]})
    }, "both")
    result = model_layers(model, IDS, SOURCE)
    values = outputs_of(model, IDS, SOURCE)
    first, last = sorted(("one", "two"), key=model.order.index)
    assert result.skipped == {(last, None): NO_MASK}
    near(result.found["embed", None], used_mean(values["embed"], IDS))
    near(result.found["source", None], used_mean(values["source"], SOURCE))
    near(result.found[first, None], used_mean(
        values[first], IDS if first == "one" else SOURCE
    ))


def test_shortened_text_joins_a_masked_text() -> None:
    """
    余白のある文を短くしてから, 別の余白のある文に足した値は, 残った余白の位置が分
    からないので取り出さず, 足す前の値は取り出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    layer = ("nn.TransformerEncoderLayer", LAYER)
    model = built({"ids": ([4, 6], "int64"), "src": ([4, 3], "int64")}, {
        "pad": PAD, "embed": EMBED, "spad": (*PAD[:2], "src"),
        "source": (*EMBED[:2], "src"),
        "one": (*layer, {"src": "embed", "src_key_padding_mask": "pad"}),
        "two": (*layer, {"src": "source", "src_key_padding_mask": "spad"}),
        "turned": ("op.Transpose", {"dim0": 1, "dim1": 2}, "one"),
        "short": ("nn.Conv1d", {"in_channels": 8, "out_channels": 8,
                                "kernel_size": 2, "stride": 2}, "turned"),
        "back": ("op.Transpose", {"dim0": 1, "dim1": 2}, "short"),
        "both": ("op.Add", {}, {"xs": ["two", "back"]}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "both")
    }, "head")
    source = SOURCE[:, :3]
    result = model_layers(model, IDS, source)
    values = outputs_of(model, IDS, source)
    assert set(result.skipped) == {
        (name, None) for name in ("two", "short", "head")
    }
    assert set(result.skipped.values()) == {NO_MASK}
    for name, ids in (("embed", IDS), ("one", IDS), ("source", source)):
        near(result.found[name, None], used_mean(values[name], ids))


def test_padding_told_only_by_another_branch() -> None:
    """
    元の文の余白が, 短くした別の枝に渡されたマスクでしか分からないときも, 別の余白
    のある文に足した値を取り出さず, 枝の値は取り出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    layer = ("nn.TransformerEncoderLayer", LAYER)
    turn = ("op.Transpose", {"dim0": 1, "dim1": 2})
    halved = ("nn.Conv1d", {"in_channels": 8, "out_channels": 8,
                            "kernel_size": 2, "stride": 2})
    model = built({
        "ids": ([4, 6], "int64"), "src": ([4, 3], "int64"),
        "short": ([4, 3], "bool")
    }, {
        "embed": EMBED, "turned": (*turn, "embed"),
        "left": (*halved, "turned"), "lback": (*turn, "left"),
        "one": (*layer, {"src": "lback", "src_key_padding_mask": "short"}),
        "right": (*halved, "turned"), "rback": (*turn, "right"),
        "spad": (*PAD[:2], "src"), "source": (*EMBED[:2], "src"),
        "two": (*layer, {"src": "source", "src_key_padding_mask": "spad"}),
        "both": ("op.Add", {}, {"xs": ["rback", "two"]}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "both"),
        "exit": ("nn.Linear", {"in_features": 8, "out_features": 2}, "one")
    }, "head")
    source, short = SOURCE[:, :3], IDS[:, ::2] == 0
    result = model_layers(model, IDS, source, short)
    values = outputs_of(model, IDS, source, short)
    for name in ("right", "head"):
        assert result.skipped[name, None] == NO_MASK
    near(result.found["one", None], used_mean(values["one"], ~short))
    near(result.found["source", None], used_mean(values["source"], source))


def test_attention_weights_as_output() -> None:
    """
    注意の重みも出力するモデルでも, 注意を向ける側の値からは, 向けられる側の余白を
    除かないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"ids": ([4, 6], "int64"), "query": ([4, 8, 8],
                                                       "float32")}, {
        "pad": PAD, "embed": EMBED,
        "proj": ("nn.Linear", {"in_features": 8, "out_features": 8},
                 "query"),
        "attention": (*ATTENTION, {
            "query": "proj", "key": "embed", "value": "embed",
            "key_padding_mask": "pad"
        }),
        "mix": ("nn.Linear", {"in_features": 6, "out_features": 8},
                "attention:weights"),
        "sum": ("op.Add", {}, {"xs": ["mix", "attention:output"]})
    }, "sum")
    query = torch.randn(4, 8, 8)
    result = model_layers(model, IDS, query)
    values = outputs_of(model, IDS, query)
    assert result.skipped == {}
    near(result.found["proj", None], values["proj"].mean(dim=1))
    near(result.found["attention", None],
         values["attention"][0].mean(dim=1))
    near(result.found["mix", None], values["sum"].mean(dim=1))


def test_values_are_averaged_after_last_mask(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    マスクを受け取る最後の部品を計算したら, 前の部品の値を持ち続けないことを確か
    める関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        途中で集めている値を見る道具

    Returns
    ----------
    None
    """
    layer = ("nn.TransformerEncoderLayer", LAYER)
    mask = {"src_key_padding_mask": "pad"}
    model = built({"ids": ([4, 6], "int64")}, {
        "pad": PAD, "embed": EMBED,
        "one": (*layer, {"src": "embed", **mask}),
        "two": (*layer, {"src": "one", **mask}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "two")
    }, "head")
    waiting: list[tuple[str, int]] = []
    put = stages.Collector.put

    def noted(self: Any, key: tuple, *given: Any) -> None:
        put(self, key, *given)
        waiting.append((key[0], sum(
            len(kept) == 3 for kept in self.kept.values()
        )))

    monkeypatch.setattr(stages.Collector, "put", noted)
    model_layers(model, IDS)
    assert waiting == [("embed", 1), ("one", 2), ("two", 3), ("head", 0)]


@pytest.mark.parametrize("kind", ["bool", "float"])
def test_given_masks(kind: str) -> None:
    """
    入力として渡した余白のマスクを, 1 が余白の真偽値でも, 注意に足す小数でも使う
    ことと, 2 つのマスクが食い違う値は除くことを確かめる関数

    Parameters
    ----------
    kind: str
        マスクの型

    Returns
    ----------
    None
    """
    both = {"query": "embed", "key": "embed", "value": "embed"}
    dtype = "bool" if kind == "bool" else "float32"
    model = built({
        "ids": ([4, 6], "int64"), "one": ([4, 6], dtype),
        "two": ([4, 6], dtype)
    }, {
        "embed": EMBED,
        "first": (*ATTENTION, {**both, "key_padding_mask": "one"}),
        "second": (*ATTENTION, {**both, "key_padding_mask": "two"}),
        "sum": ("op.Multiply", {}, {"xs": ["first:output", "second:output"]})
    }, "sum")
    pads = [IDS == 0, SOURCE == 0]
    if kind == "float":
        pads = [torch.zeros(4, 6).masked_fill(one, -torch.inf)
                for one in pads]
    found = model_layers(model, IDS, pads[0], pads[0]).found
    near(found["embed", None],
         used_mean(outputs_of(model, IDS, pads[0], pads[0])["embed"], IDS))
    result = model_layers(model, IDS, *pads)
    assert result.found == {}
    assert set(result.skipped.values()) == {NO_MASK}


def test_item_of_only_padding_stops() -> None:
    """
    全ての位置が余白の件があれば, 0 の並びを返さずに, 何件目かを伝えて止めること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = built({"ids": ([4, 6], "int64")}, {
        "pad": PAD, "embed": EMBED,
        "attention": (*ATTENTION, {
            "query": "embed", "key": "embed", "value": "embed",
            "key_padding_mask": "pad"
        })
    }, "attention:output")
    ids = IDS.clone()
    ids[2] = 0
    with pytest.raises(ValueError, match="3 件目は、全ての位置が余白"):
        model_layers(model, ids)
    with pytest.raises(ValueError, match="^全ての位置が余白"):
        model_layers(model, ids[2:3])


def test_mask_of_sound_model(tmp_path: Path) -> None:
    """
    音のモデルに渡した標本ごとのマスクを, 刻みごとのマスクに直して, 後ろの部品の
    値にも使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("transformers")
    from test_public_layers import make_body
    make_body("hubert")[1].save_pretrained(tmp_path)
    model = built({"wave": ([3, 800], "float32"), "used": ([3, 800],
                                                           "int64")}, {
        "body": ("hf.AutoAudioModel", {
            "model_name": str(tmp_path), "local_files_only": True
        }, {"input_values": "wave", "attention_mask": "used"}),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2},
                 "body:last_hidden_state")
    }, "head")
    ends = torch.tensor([800, 400, 600])
    used = (torch.arange(800) < ends[:, None]).long()
    wave = torch.randn(3, 800) * used
    result = model_layers(model, wave, used)
    assert result.skipped == {}
    body = model.nodes["body"].model
    steps = body._get_feat_extract_output_lengths(ends)
    value = outputs_of(model, wave, used)["head"]
    assert steps.tolist() != [value.shape[1]] * 3
    near(result.found["head", None], torch.stack([
        row[:int(step)].mean(dim=0) for row, step in zip(value, steps)
    ]))


def test_mask_of_text_features(tmp_path: Path) -> None:
    """
    文の特徴の部品に渡した番号とマスクの組から, 後ろの部品の値の余白を除くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    transformers = pytest.importorskip("transformers")
    transformers.BertModel(transformers.BertConfig(
        hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=8, vocab_size=30, max_position_embeddings=16
    )).save_pretrained(tmp_path)
    model = built({"text": ([4, 2, 6], "int64")}, {
        "body": ("hf.TextFeatures", {
            "model_name": str(tmp_path), "local_files_only": True
        }, "text"),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2},
                 "body:features")
    }, "head")
    text = torch.stack([IDS, (IDS != 0).long()], dim=1)
    found = model_layers(model, text).found
    assert list(found) == [("body", 0), ("body", 1), ("body", 2),
                           ("head", None)]
    near(found["head", None],
         used_mean(outputs_of(model, text)["head"], IDS))


def test_exit_of_headed_model(tmp_path: Path) -> None:
    """
    分類の頭の付いた公開のモデルでは, 中の層の後に, 頭の値も並ぶことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    transformers = pytest.importorskip("transformers")
    transformers.BertForTokenClassification(transformers.BertConfig(
        hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=8, vocab_size=30, max_position_embeddings=16,
        num_labels=5
    )).save_pretrained(tmp_path)
    model = built({"ids": ([4, 6], "int64"), "used": ([4, 6], "int64")}, {
        "body": ("hf.AutoModelForTokenClassification", {
            "model_name": str(tmp_path), "local_files_only": True
        }, {"input_ids": "ids", "attention_mask": "used"})
    }, "body")
    used = (IDS != 0).long()
    found = model_layers(model, IDS, used).found
    assert list(found) == [("body", 0), ("body", 1), ("body", 2),
                           ("body", None)]
    with torch.no_grad():
        near(found["body", None], used_mean(model(IDS, used), IDS))
