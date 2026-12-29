# 部品ごとの特徴を取り出すときの, 余白の扱い. 余白を除くのはマスクと同じ並びの位置
# だけで, 位置の対応が分からなくなった値は取り出さないことを確かめる
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from ml_modelcontrol import build_model, load_example, model_layers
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
    assert result.skipped == {"short": NO_MASK}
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
