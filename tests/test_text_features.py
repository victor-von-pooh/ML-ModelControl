# 公開の文のモデルから特徴を取り出す部品 (hf.TextFeatures). ネットワークは使わず,
# 重みが乱数の小さなモデルを保存して読む
import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from ml_modelcontrol import build_model, export_python, get_unit, infer
from ml_modelcontrol.external import TextFeatures

transformers = pytest.importorskip("transformers")

# 小さな Transformer の大きさ
SIZES = {"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
         "intermediate_size": 16}
WORDS = 32

# 配布元の設定に書く, 文の部品の並び
MODULES = "sentence_transformers.models."


def save_reader(
    folder: Path, kind: str = "bert", way: Optional[str] = "mean",
    extra: str = "Normalize"
) -> Any:
    """
    小さな文のモデルと, 文のまとめ方の設定を保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    kind: str = "bert"
        モデルの種類 (roberta は位置を 2 から数え, t5 はエンコーダーとデコー
        ダーを持つ)
    way: Optional[str] = "mean"
        まとめ方 (None なら, まとめ方の設定を置かない)
    extra: str = "Normalize"
        まとめた後に通す部品の名前

    Returns
    ----------
    model: Any
        保存したモデル (評価の状態)
    """
    torch.manual_seed(0)
    if kind == "t5":
        model = transformers.T5Model(transformers.T5Config(
            vocab_size=WORDS, d_model=8, d_kv=4, d_ff=16, num_layers=2,
            num_heads=2, decoder_start_token_id=0
        ))
    elif kind == "roberta":
        model = transformers.XLMRobertaModel(transformers.XLMRobertaConfig(
            vocab_size=WORDS, max_position_embeddings=18, **SIZES
        ))
    else:
        model = transformers.BertModel(transformers.BertConfig(
            vocab_size=WORDS, max_position_embeddings=16, **SIZES
        ))
    model.save_pretrained(folder)
    if way is not None:
        write_way(folder, {
            f"pooling_mode_{key}": key.startswith(way) for key in (
                "cls_token", "mean_tokens", "max_tokens",
                "mean_sqrt_len_tokens", "lasttoken"
            ) if key != "mean_sqrt_len_tokens" or way == "mean_sqrt"
        }, extra)

    return model.eval()


def write_way(folder: Path, setting: dict, extra: str = "Normalize") -> None:
    """
    文のまとめ方の設定を, 配布元と同じ置き方で書く関数

    Parameters
    ----------
    folder: Path
        モデルのディレクトリ
    setting: dict
        まとめ方の設定
    extra: str = "Normalize"
        まとめた後に通す部品の名前

    Returns
    ----------
    None
    """
    (folder / "modules.json").write_text(json.dumps([
        {"idx": index, "name": str(index), "path": path,
         "type": MODULES + kind} for index, (kind, path) in enumerate([
             ("Transformer", ""), ("Pooling", "1_Pooling"),
             (extra, f"2_{extra}")
         ])
    ]), encoding="utf-8")
    (folder / "1_Pooling").mkdir(exist_ok=True)
    (folder / "1_Pooling/config.json").write_text(
        json.dumps({"word_embedding_dimension": 8, **setting}),
        encoding="utf-8"
    )


def reader_spec(folder: Path, length: int = 6) -> dict:
    """
    保存したモデルの特徴と, 文 1 つにまとめた特徴を返す定義を作る関数

    Parameters
    ----------
    folder: Path
        モデルを保存したディレクトリ
    length: int = 6
        番号の数

    Returns
    ----------
    spec: dict
        定義
    """
    spec = {
        "format_version": 1, "name": "reader",
        "inputs": {"text": {"shape": [3, 2, length], "dtype": "int64"}},
        "nodes": {"reader": {
            "unit": "hf.TextFeatures", "params": {
                "model_name": str(folder), "local_files_only": True
            },
            "inputs": {"text": "text"}
        }},
        "outputs": {"features": "reader:features",
                    "summary": "reader:summary"}
    }

    return spec


def words(length: int = 6, before: bool = False) -> torch.Tensor:
    """
    長さの違う 3 つの文の, 番号とマスクを作る関数

    Parameters
    ----------
    length: int = 6
        そろえる長さ
    before: bool = False
        足りない分を, 後ろでなく前に足すか

    Returns
    ----------
    text: torch.Tensor
        番号とマスク (3, 2, 長さ)
    """
    text = torch.zeros(3, 2, length, dtype=torch.int64)
    for row, count in zip(text, (6, 4, 2)):
        place = slice(length - count, None) if before else slice(count)
        row[0, place] = torch.arange(count) * 3 + count
        row[1, place] = 1

    return text


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("way", ["mean", "cls", "max", "last"])
def test_summary_follows_the_source(
    tmp_path: Path, way: str, before: bool
) -> None:
    """
    文のまとめ方が, 配布元の設定に書いてあるとおりになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    way: str
        まとめ方
    before: bool
        足りない分を前に足した文か

    Returns
    ----------
    None
    """
    source, text = save_reader(tmp_path, way=way), words(before=before)
    with torch.no_grad():
        hidden = source(
            input_ids=text[:, 0], attention_mask=text[:, 1]
        ).last_hidden_state
        found = build_model(reader_spec(tmp_path)).eval()(text=text)
    rows = [values[mask == 1] for values, mask in zip(hidden, text[:, 1])]
    wanted = torch.stack([{
        "mean": lambda row: row.mean(0), "cls": lambda row: row[0],
        "max": lambda row: row.amax(0), "last": lambda row: row[-1]
    }[way](row) for row in rows])
    assert torch.allclose(found["summary"], wanted, atol=1e-5)
    assert torch.allclose(found["features"], hidden * text[:, 1, :, None],
                          atol=1e-5)
    assert len({tuple(row.tolist()) for row in found["summary"]}) == 3


def test_layers_are_picked(tmp_path: Path) -> None:
    """
    途中の層を番号で選ぶと, その層の値を同じ方法でまとめ, 最後の層の番号では書
    かないときと同じ値になることを確かめる関数. 重みの名前は番号で変わらない

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    source, text = save_reader(tmp_path, way="cls"), words()
    with torch.no_grad():
        rows = source(
            input_ids=text[:, 0], attention_mask=text[:, 1],
            output_hidden_states=True
        ).hidden_states
        parts = [TextFeatures(str(tmp_path), layer=layer).eval()
                 for layer in (0, 1, 2, None)]
        found = [part(text) for part in parts]
    names = {"way", *(f"body.model.{name}" for name in source.state_dict())}
    assert len(rows) == 3
    assert all({*part.state_dict()} == names for part in parts)
    for row, item in zip(rows, found):
        assert torch.allclose(item["summary"], row[:, 0], atol=1e-6)
    assert torch.equal(found[2]["summary"], found[3]["summary"])
    assert not torch.allclose(found[1]["summary"], found[2]["summary"],
                              atol=1e-3)
    with pytest.raises(ValueError, match="書けるのは 0 から 2 まで"):
        TextFeatures(str(tmp_path), layer=3).eval()(text)

    # まとめた後に別の層を通すモデルも, 番号を選べば使える. 後の層は通さない
    write_way(tmp_path, {"pooling_mode": "cls"}, "Dense")
    with torch.no_grad():
        kept = TextFeatures(str(tmp_path), layer=1).eval()(text)
    assert torch.equal(kept["summary"], found[1]["summary"])
    with pytest.raises(ValueError, match="layer に層の番号を書くと使えます"):
        TextFeatures(str(tmp_path))


def test_padding_does_not_matter(tmp_path: Path) -> None:
    """
    長さをそろえるために足した番号と, そろえる長さを変えても, 同じ文の特徴が変わ
    らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_reader(tmp_path)
    model = build_model(reader_spec(tmp_path)).eval()
    text = words()
    noisy = torch.where(text[:, 1:] == 0, torch.tensor([[[7], [0]]]), text)
    assert not torch.equal(noisy, text)
    with torch.no_grad():
        wanted = model(text=text)["summary"]
        for other in (noisy, words(16)):
            assert torch.allclose(model(text=other)["summary"], wanted,
                                  atol=1e-5)


def test_other_settings(tmp_path: Path) -> None:
    """
    新しい書き方の設定と, まとめ方の設定が無いモデルを読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_reader(tmp_path, way=None)
    found = {"none": TextFeatures(str(tmp_path))}
    for name, setting in (("max", {"pooling_mode": "max"}),
                          ("cls", {"pooling_mode": ["cls"]})):
        write_way(tmp_path, setting)
        found[name] = TextFeatures(str(tmp_path))
    ways = {name: TextFeatures.WAYS[int(module.way)]
            for name, module in found.items()}
    assert ways == {"none": "mean", "max": "max", "cls": "cls"}


@pytest.mark.parametrize(("setting", "extra", "message"), [
    ({"pooling_mode_mean_tokens": True}, "Dense", "Dense という層を通す"),
    ({"pooling_mode_mean_sqrt_len_tokens": True}, "Normalize",
     "まとめ方 .mean_sqrt_len. は、この部品では計算できません"),
    ({"pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": True},
     "Normalize", "まとめ方 .mean、max. は"),
    ({}, "Normalize", "まとめ方 .記載なし. は")
])
def test_unknown_ways_stop_before_weights(
    tmp_path: Path, setting: dict, extra: str, message: str
) -> None:
    """
    計算できないまとめ方のモデルを, 別の方法でまとめずに, 重みを読む前に止めるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    setting: dict
        まとめ方の設定
    extra: str
        まとめた後に通す部品の名前
    message: str
        エラーに入る文

    Returns
    ----------
    None
    """
    save_reader(tmp_path)
    write_way(tmp_path, setting, extra)
    for path in tmp_path.glob("*.safetensors"):
        path.unlink()
    with pytest.raises(ValueError, match=message):
        TextFeatures(str(tmp_path))


def test_other_models_stop(tmp_path: Path) -> None:
    """
    画像と文を比べるモデル, 画像のモデル, 重みが足りないモデルを断ることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    transformers.CLIPConfig().save_pretrained(tmp_path / "pair")
    with pytest.raises(ValueError, match="画像と文を比べるモデル"):
        TextFeatures(str(tmp_path / "pair"))
    transformers.ViTModel(transformers.ViTConfig(
        image_size=16, patch_size=8, **SIZES
    )).save_pretrained(tmp_path / "eyes")
    with pytest.raises(ValueError, match="文を読むモデルではない"):
        TextFeatures(str(tmp_path / "eyes"))

    # 配布元の重みに, 3 つ目の層が無い
    save_reader(tmp_path / "part")
    config = transformers.BertConfig.from_pretrained(tmp_path / "part")
    config.num_hidden_layers = 3
    config.save_pretrained(tmp_path / "part")
    with pytest.raises(ValueError, match="個の層の値がありません"):
        TextFeatures(str(tmp_path / "part"))


@pytest.mark.parametrize(("change", "message"), [
    (lambda x: x[:, 0], "渡した値は 3 x 6 の int64"),
    (lambda x: x.float(), "渡した値は 3 x 2 x 6 の float32"),
    (lambda x: x + torch.tensor([[[20], [0]]]), "渡した番号は 20 から 41"),
    (lambda x: x - torch.tensor([[[1], [0]]]), "渡した番号は -1 から"),
    (lambda x: x.flip(1), "別のモデルの区切り方"),
    (lambda x: words(17), "16 個の番号までです .渡した文は 17 個")
])
def test_wrong_texts_stop(tmp_path: Path, change: Any, message: str) -> None:
    """
    形, 番号の範囲, 長さが合わない文では, 直し方を伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    change: Any
        正しい文の番号から, 間違えた番号を作る関数
    message: str
        エラーに入る文

    Returns
    ----------
    None
    """
    save_reader(tmp_path)
    model = TextFeatures(str(tmp_path)).eval()
    with pytest.raises(ValueError, match=message):
        model(change(words()))


@pytest.mark.parametrize(("kind", "limit"), [
    ("bert", 16), ("roberta", 16), ("t5", None)
])
def test_kinds_of_models(
    tmp_path: Path, kind: str, limit: Optional[int]
) -> None:
    """
    位置の数え方の違うモデルと, エンコーダーとデコーダーを持つモデルも読めること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        モデルの種類
    limit: Optional[int]
        1 つの文の長さの上限

    Returns
    ----------
    None
    """
    save_reader(tmp_path, kind)
    model = TextFeatures(str(tmp_path)).eval()
    assert (model.words, model.limit) == (WORDS, limit)
    for length in (6, 16):
        assert model(words(length))["summary"].shape == (3, 8)


def test_registry(tmp_path: Path) -> None:
    """
    部品の一覧から引いて設定だけから作れることと, 形の推定と書き出したコードでも
    同じ計算になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_reader(tmp_path, way="max").half().save_pretrained(tmp_path)
    spec = reader_spec(tmp_path)
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["features"]["shape"] == [3, 6, 8]
    assert result["outputs"]["summary"] == {
        **result["outputs"]["summary"], "shape": [3, 8], "dtype": "float32"
    }
    scope: dict = {}
    exec(export_python(spec), scope)
    with torch.no_grad():
        wanted = build_model(spec).eval()(text=words())
        again = scope["Model"]().eval()(words())
    assert torch.equal(again["summary"], wanted["summary"])

    for path in tmp_path.glob("*.safetensors"):
        path.unlink()
    unit = get_unit("hf.TextFeatures")
    assert unit.params[-1].name == "layer"
    assert [port.name for port in unit.inputs] == ["text"]
    assert [port.name for port in unit.outputs] == ["features", "summary"]
    module = unit.builder(model_name=str(tmp_path), **unit.offline).eval()
    assert module(words())["summary"].shape == (3, 8)


def test_settings_from_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    まとめ方の設定が配布元に無いと分かっているモデルは単語の平均にし, あるかを確
    認できないときは, 平均とみなさずに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    root = tmp_path / "models--lab--reader"
    commit = "0123456789abcdef0123456789abcdef01234567"
    save_reader(root / "snapshots" / commit, way=None)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(commit, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE",
                        str(tmp_path))
    options = {"pretrained": False, "local_files_only": True}
    with pytest.raises(ValueError, match="あるかを確認できません"):
        TextFeatures("lab/reader", **options)
    marks = root / ".no_exist" / commit
    marks.mkdir(parents=True)
    (marks / "modules.json").touch()
    module = TextFeatures("lab/reader", **options)
    assert TextFeatures.WAYS[int(module.way)] == "mean"
