# 公開のモデルの設定を定義の隣に写し, 配布元に届かない PC でも組み立てられるか.
# ネットワークは使わず, 重みが乱数の小さなモデルを保存して, 消してから組み立てる
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from ml_modelcontrol import build_model, dump_spec, save_hub_settings
from ml_modelcontrol.hub import kept_files
from ml_modelcontrol.model import NodeBuildError
from test_audio_features import ears_spec, save_ears, sound
from test_image_features import eyes_spec, save_eyes
from test_latent_images import latent_spec, save_vae
from test_text_features import reader_spec, save_reader, words

# 名前とリビジョンの例
NAME, COMMIT = "lab/eyes", "0123456789abcdef0123456789abcdef01234567"


def saved_model(kind: str, folder: Path) -> tuple[dict, dict]:
    """
    小さなモデルを保存し, それを使う定義と, 渡す値の例を返す関数

    Parameters
    ----------
    kind: str
        image, audio, text, latent のどれか
    folder: Path
        モデルを保存するディレクトリ

    Returns
    ----------
    spec: dict
        定義
    values: dict
        入力の名前から値
    """
    if kind == "image":
        save_eyes(folder)
        spec, values = eyes_spec(folder), {"image": torch.rand(2, 3, 28, 28)}
    elif kind == "audio":
        save_ears(folder)
        spec, values = ears_spec(folder), {"audio": sound()}
    elif kind == "text":
        # 既定 (単語の平均) と違うまとめ方も写ることを見る
        save_reader(folder, way="cls")
        spec, values = reader_spec(folder), {"text": words()}
    else:
        save_vae(folder)
        spec, values = latent_spec(folder), {"image": torch.rand(2, 3, 16, 16)}

    return spec, values


def cached_model(place: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    小さな画像のモデルを, 配布元から読んだ後と同じ形で保存場所に置く関数

    Parameters
    ----------
    place: Path
        保存場所のディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    spec: dict
        配布元の名前で書いた定義
    """
    root = place / f"models--{NAME.replace('/', '--')}"
    save_eyes(root / "snapshots" / COMMIT)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(COMMIT, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(place))
    spec = eyes_spec(Path("eyes"))
    spec["nodes"]["eyes"]["params"]["model_name"] = NAME

    return spec


@pytest.mark.parametrize("kind", ["image", "audio", "text", "latent"])
@pytest.mark.parametrize("joined", [False, True])
def test_built_without_origin(tmp_path: Path, kind: str, joined: bool) -> None:
    """
    元のモデルが無くても, 写した設定と学習した重みだけで同じ値になるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        モデルの種類
    joined: bool
        式でつないだモデルの定義にするか

    Returns
    ----------
    None
    """
    origin, moved = tmp_path / "origin", tmp_path / "moved"
    moved.mkdir()
    spec, values = saved_model(kind, origin)
    if joined:
        name, = spec["inputs"]
        output = next(iter(spec["outputs"]))
        spec = {
            "format_version": 4, "inputs": spec["inputs"],
            "formula": f"2 * E({name})[0]",
            "models": {"E": {"spec": spec, "outputs": [output]}}
        }
    model = build_model(spec).eval()
    state = model.state_dict()
    with torch.no_grad():
        expected = model(**values)
    assert save_hub_settings(spec, moved) == []
    dump_spec(spec, moved / "model_spec.yaml")
    shutil.rmtree(origin)
    options: dict[str, Any] = {"load_weights": False}

    # 配布元の重みも要るなら止まり, 全て後から読むなら組み立てられる
    with pytest.raises(NodeBuildError):
        build_model(moved / "model_spec.yaml", **options)
    rebuilt = build_model(moved / "model_spec.yaml", **options,
                          pretrained=False)
    rebuilt.load_state_dict(state)
    with torch.no_grad():
        found = rebuilt.eval()(**values)
    torch.testing.assert_close(found, expected, rtol=0, atol=0)
    assert all(
        getattr(module, "model_name", str(origin)) == str(origin)
        for module in rebuilt.modules()
    )


def test_found_by_name_and_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    定義に書いた名前でも, コミットのハッシュに書き替えた後でも, 写した設定を見つ
    けるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    cache = tmp_path / "cache"
    spec = cached_model(cache, monkeypatch)
    for _ in range(2):
        assert save_hub_settings(spec, tmp_path) == []
    index = json.loads((tmp_path / "hub_settings/index.json").read_text())
    assert index == {"format_version": 1, "models": [{
        "model_name": NAME, "revision": "main", "commit": COMMIT,
        "folder": "1"
    }]}
    shutil.rmtree(cache)
    params = spec["nodes"]["eyes"]["params"]
    options = {"load_weights": False, "pretrained": False}
    for revision in ("main", None, COMMIT):
        params["revision"] = revision
        build_model(spec, base_dir=tmp_path, **options)

    # 写していないリビジョンと, 写した場所の分からない定義は, 配布元を見に行く
    params["revision"] = "other"
    with pytest.raises(NodeBuildError):
        build_model(spec, base_dir=tmp_path, **options)
    params["revision"] = "main"
    with pytest.raises(NodeBuildError):
        build_model(spec, **options)


def test_missing_settings_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定が手元に無いモデルの名前を返し, 何も書かないかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    spec = cached_model(tmp_path / "cache", monkeypatch)
    spec["nodes"]["eyes"]["params"]["model_name"] = "lab/other"
    assert save_hub_settings(spec, tmp_path) == ["lab/other"]
    assert not (tmp_path / "hub_settings").exists()
    assert set(kept_files(NAME, "main")) == {
        "config.json", "preprocessor_config.json"
    }


def test_newer_index_stops(tmp_path: Path) -> None:
    """
    新しい形の一覧を, 間違えて読まずに止めるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec, _ = saved_model("image", tmp_path / "origin")
    save_hub_settings(spec, tmp_path)
    index = tmp_path / "hub_settings/index.json"
    index.write_text(json.dumps({"format_version": 2, "models": []}))
    with pytest.raises(NodeBuildError, match="ML-ModelControl を新しく"):
        build_model(spec, base_dir=tmp_path, load_weights=False,
                    pretrained=False)
