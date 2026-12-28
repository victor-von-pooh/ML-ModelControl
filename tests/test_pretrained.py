import io
import json
import types
import urllib.error
import urllib.request
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import pytest

from ml_modelcontrol import (
    LICENSE_STATUS_NAMES, UNKNOWN_REASON_NAMES, UNKNOWN_REASON_STEPS,
    classify_license, clear_pretrained_cache, describe_units, pretrained_info
)
from ml_modelcontrol import pretrained

# テストで返す Hugging Face のモデルの情報 (保存場所の名前ごと)
HUB = {
    "org/apache": {
        "sha": "a" * 40, "gated": False, "author": "Org",
        "cardData": {"license": "apache-2.0"},
        "safetensors": {"parameters": {"F32": 110}, "total": 110},
        "tags": ["license:apache-2.0"],
        "siblings": [
            {"rfilename": "config.json", "size": 10},
            {"rfilename": "model.safetensors", "size": 440},
            {"rfilename": "pytorch_model.bin", "size": 500},
            {"rfilename": "sub/model.safetensors", "size": 7}
        ]
    },
    "org/sharded": {
        "sha": "6" * 40, "cardData": {"license": "cc-by-4.0"},
        "safetensors": {"total": True},
        "siblings": [
            {"rfilename": "model-00001-of-00002.safetensors", "size": 300},
            {"rfilename": "model-00002-of-00002.safetensors",
             "lfs": {"size": 200}},
            {"rfilename": "model.safetensors.index.json", "size": 5}
        ]
    },
    "org/bad-siblings": {
        "sha": "7" * 40, "cardData": {"license": "mit"},
        "siblings": [
            "model.safetensors", {"rfilename": "model.safetensors"},
            {"rfilename": "pytorch_model.bin", "size": True},
            {"rfilename": 3, "size": 1}
        ]
    },
    "org/noncommercial": {
        "sha": "b" * 40, "gated": False,
        "cardData": {"license": "cc-by-nc-4.0"}
    },
    "org/gated": {
        "sha": "c" * 40, "gated": "manual",
        "cardData": {"license": "llama3.1"}
    },
    "org/tag-only": {"sha": "d" * 40, "tags": ["license:mit"]},
    "org/list": {"sha": "e" * 40, "cardData": {"license": ["bsd-3-clause"]}},
    "org/other": {"sha": "f" * 40, "cardData": {"license": "other"}},
    "org/openrail": {"sha": "1" * 40, "cardData": {"license": "openrail"}},
    "org/empty": {"sha": "2" * 40, "cardData": {}},
    "org/mixed": {
        "sha": "3" * 40,
        "cardData": {"license": ["apache-2.0", "cc-by-nc-4.0"]}
    },
    "org/bad-tags": {"sha": "4" * 40, "tags": 3},
    "org/gated-nc": {
        "sha": "5" * 40, "gated": "auto",
        "cardData": {"license": "cc-by-nc-4.0"}
    }
}


class FakeHub:
    def __init__(self):
        # 呼ばれた保存場所の名前とバージョンを保存
        self.calls: list[tuple[str, str]] = []

    def __call__(self, hub_id: str, revision: str) -> dict:
        """
        保存場所の名前に決めた情報を返し, 無い名前は読めないエラーにする関数

        Parameters
        ----------
        hub_id: str
            保存場所の名前
        revision: str
            バージョン

        Returns
        ----------
        metadata: dict
            モデルの情報
        """
        self.calls.append((hub_id, revision))
        if hub_id not in HUB:
            raise pretrained.HubError("ネットワークのエラー")
        metadata = HUB[hub_id]

        return metadata


class RecordingOpen:
    def __init__(
        self, requests: list, body: bytes = b"{}", error: int = -1
    ):
        # 記録先, 返す中身, エラー (HTTP の番号, 0 はネットワーク) を保存
        self.requests = requests
        self.body = body
        self.error = error

    def __call__(self, request: Any, timeout: float = 0.0) -> Any:
        """
        要求を記録し, 決めた中身かエラーを返す関数

        Parameters
        ----------
        request: Any
            urllib の要求
        timeout: float = 0.0
            待つ秒数

        Returns
        ----------
        response: Any
            中身を読める値
        """
        self.requests.append(request)
        if self.error == 0:
            raise urllib.error.URLError("つながらない")
        if self.error > 0:
            raise urllib.error.HTTPError(
                request.full_url, self.error, "エラー", None, None
            )
        response = io.BytesIO(self.body)

        return response


# 差し替える前の Hugging Face を読む関数
ORIGINAL_FETCH = pretrained.fetch_hub_metadata


def refuse_network(*args: Any, **kwargs: Any) -> Any:
    """
    テストでネットワークを使った場合に失敗させる関数

    Parameters
    ----------
    *args: Any
        urlopen の引数
    **kwargs: Any
        urlopen のキーワード引数

    Returns
    ----------
    None
    """
    raise AssertionError("テストでネットワークを使った")


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    """
    Hugging Face を読む関数を差し替え, ネットワークを使わなくする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    hub: Iterator[FakeHub]
        差し替えた関数 (呼ばれた記録を持つ)
    """
    # 覚えた結果と環境変数を消し, 読む関数を差し替え
    clear_pretrained_cache()
    for name in (
        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "HF_HUB_OFFLINE"
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", refuse_network)
    hub = FakeHub()
    monkeypatch.setattr(pretrained, "fetch_hub_metadata", hub)

    yield hub

    clear_pretrained_cache()


def hf_info(model_name: str, **params: Any) -> dict:
    """
    Hugging Face の部品のライセンスの情報を求める関数

    Parameters
    ----------
    model_name: str
        モデルの名前
    **params: Any
        他の引数の値

    Returns
    ----------
    info: dict
        ライセンスの情報
    """
    info = pretrained_info(
        "hf.AutoModel", {"model_name": model_name, **params}
    )
    assert info is not None

    return info


def test_classify_license() -> None:
    """
    ライセンスの識別子の分け方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 許諾の広いもの, 非商用, 表に無いもの (独自, 制限つき, 空)
    for license_id in ("apache-2.0", "MIT", "bsd-3-clause", "cc-by-4.0",
                       "cc0-1.0"):
        assert classify_license(license_id) == "commercial"
    for license_id in (
        "cc-by-nc-4.0", "cc-by-nc-sa-4.0", "cc-by-nc-1.0",
        "fair-noncommercial-research-license", "x-non-commercial"
    ):
        assert classify_license(license_id) == "noncommercial"
    for license_id in (
        "other", "llama3.1", "openrail", "creativeml-openrail-m", "gpl-3.0",
        "cc-by-nd-4.0", "", None
    ):
        assert classify_license(license_id) == "unknown"


def test_license_status_names() -> None:
    """
    分類の全てに画面に出す名前があり, 余分な名前が無いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(LICENSE_STATUS_NAMES) == set(pretrained.STATUS_ORDER)
    assert all(LICENSE_STATUS_NAMES.values())


def test_huggingface_commercial(fake_hub: FakeHub) -> None:
    """
    商用で使えるライセンスは警告せず, バージョンと再配布を返すことを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数

    Returns
    ----------
    None
    """
    info = hf_info("org/apache", revision="v1")
    assert info["status"] == "commercial"
    assert info["license"] == "apache-2.0"
    assert info["alert"] is False
    assert info["redistributable"] is True
    assert info["pinned_revision"] == "a" * 40
    assert info["revision"] == "v1"
    assert info["hub_id"] == "org/apache"
    assert info["url"] == "https://huggingface.co/org/apache"
    assert "Hugging Face のモデルの説明から読んだ" in info["source"]
    assert info["unit"] == "hf.AutoModel"
    assert fake_hub.calls == [("org/apache", "v1")]
    json.dumps(info)


def test_huggingface_alerts() -> None:
    """
    非商用, 申請制, 独自の条件, 空のライセンスを警告することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 非商用は商用で使えないと警告し, コピーしない
    info = hf_info("org/noncommercial")
    assert info["status"] == "noncommercial"
    assert info["alert"] is True
    assert info["redistributable"] is False
    assert "商用で使えない" in info["message"]

    # 申請制と独自の条件, 制限つき, 空は分からないもの
    gated_nc = hf_info("org/gated-nc")
    assert gated_nc["status"] == "noncommercial" and gated_nc["gated"]
    gated = hf_info("org/gated")
    assert gated["status"] == "unknown" and gated["gated"] is True
    assert "申請制" in gated["message"]
    for name in ("org/other", "org/openrail", "org/empty"):
        info = hf_info(name)
        assert info["status"] == "unknown"
        assert info["alert"] is True
        assert info["redistributable"] is False
    assert hf_info("org/empty")["license"] is None


def test_license_from_tags_and_lists() -> None:
    """
    モデルの説明に無いライセンスをタグから, リストを先頭から読むことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert hf_info("org/tag-only")["license"] == "mit"
    assert hf_info("org/list")["license"] == "bsd-3-clause"

    # 複数のライセンスは最も厳しいもの
    mixed = hf_info("org/mixed")
    assert mixed["licenses"] == ["apache-2.0", "cc-by-nc-4.0"]
    assert mixed["status"] == "noncommercial"
    assert hf_info("org/bad-tags")["status"] == "unknown"


def test_invalid_inputs(fake_hub: FakeHub) -> None:
    """
    保存場所の名前の形でない名前は読まず, 辞書でない引数はエラーにすることを
    確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数

    Returns
    ----------
    None
    """
    for name in ("../../api/whoami-v2", "a/b/c", "org/..", "a b"):
        info = hf_info(name)
        assert info["status"] == "unknown" and info["url"] is None
    assert hf_info("org/apache", revision="..")["status"] == "unknown"
    assert fake_hub.calls == []
    assert pretrained_info(
        "hf.AutoModel", {"model_name": "org/apache", "pretrained": ""}
    ) is None
    with pytest.raises(TypeError):
        pretrained_info("hf.AutoModel", ["org/apache"])  # type: ignore


def test_unreadable_and_cache(
    fake_hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めない場合は分からないものとし, 結果を覚えることを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # 読めない場合は理由を添えて警告
    info = hf_info("org/missing")
    assert info["status"] == "unknown" and info["alert"] is True
    assert info["source"].startswith("Hugging Face から読めなかった")
    assert info["pinned_revision"] is None

    # 読めた結果も読めなかった結果も, 期限の内は読み直さない
    hf_info("org/apache")
    hf_info("org/apache")
    hf_info("org/missing")
    assert fake_hub.calls.count(("org/apache", "main")) == 1
    assert fake_hub.calls.count(("org/missing", "main")) == 1

    # トークンを設定したら読み直す
    monkeypatch.setenv("HF_TOKEN", "token")
    hf_info("org/missing")
    assert fake_hub.calls.count(("org/missing", "main")) == 2
    monkeypatch.delenv("HF_TOKEN")

    # 読めなかった結果は期限が過ぎたら読み直し, 消したら全て読み直す
    monkeypatch.setattr(pretrained, "FAILURE_CACHE_SECONDS", -1)
    hf_info("org/missing")
    assert fake_hub.calls.count(("org/missing", "main")) == 3
    clear_pretrained_cache()
    hf_info("org/apache")
    assert fake_hub.calls.count(("org/apache", "main")) == 2

    # 上限を超えたら古いものから消す
    monkeypatch.setattr(pretrained, "CACHE_LIMIT", 1)
    hf_info("org/list")
    assert [key[1:3] for key in pretrained.CACHE] == [("org/list", "main")]

    # 保存場所の URL を変えたら読み直す
    monkeypatch.setattr(pretrained, "CACHE_LIMIT", 512)
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")
    hf_info("org/list")
    assert fake_hub.calls.count(("org/list", "main")) == 2


def test_offline(fake_hub: FakeHub, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    ネットワークを使わない設定では読まず, 覚えた結果は使うことを確かめる
    関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # 読まない設定では分からないもの
    info = pretrained_info(
        "hf.AutoModel", {"model_name": "org/apache"}, fetch=False
    )
    assert info is not None and info["status"] == "unknown"
    assert "ネットワークを使わない設定" in info["source"]
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert hf_info("org/apache")["status"] == "unknown"
    assert fake_hub.calls == []

    # 覚えた結果があればネットワークを使わずに使う
    monkeypatch.delenv("HF_HUB_OFFLINE")
    hf_info("org/apache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert hf_info("org/apache")["status"] == "commercial"
    assert len(fake_hub.calls) == 1


def test_no_weights_and_local(
    fake_hub: FakeHub, tmp_path: Path
) -> None:
    """
    重みを読まない場合は None, 手元のディレクトリは読まずに分からない
    ものとすることを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert pretrained_info(
        "hf.AutoModel", {"model_name": "org/apache", "pretrained": False}
    ) is None
    assert pretrained_info("nn.Linear", {"in_features": 2}) is None
    info = hf_info(str(tmp_path))
    assert info["status"] == "unknown"
    assert info["source"] == pretrained.LOCAL_SOURCE
    assert hf_info("../no/such/dir")["source"] == pretrained.LOCAL_SOURCE
    assert fake_hub.calls == []
    with pytest.raises(KeyError):
        pretrained_info("nn.NoSuchUnit", {})


def test_weights_params_in_listing() -> None:
    """
    部品の一覧に重みを読む引数が入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    units = {unit["name"]: unit for unit in describe_units()}
    assert units["hf.AutoModel"]["weights_params"] == ["pretrained"]
    assert units["nn.Linear"]["weights_params"] == []


def test_fetch_hub_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Hugging Face の API を読む関数の URL, トークン, エラーを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # 要求を記録する urlopen で, 差し替える前の関数を呼び出し
    requests: list = []
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
    monkeypatch.setattr(
        urllib.request, "urlopen", RecordingOpen(requests, b'{"sha": "x"}')
    )
    metadata = ORIGINAL_FETCH("org/model", "refs/pr/1")
    assert metadata == {"sha": "x"}
    request = requests[0]
    assert request.full_url == (
        "https://mirror.example/api/models/org/model/revision/refs%2Fpr%2F1"
        "?blobs=true"
    )
    assert request.unredirected_hdrs["Authorization"] == (
        "Bearer secret-token"
    )

    # 無いモデルとネットワークのエラーは読めない理由
    monkeypatch.setattr(
        urllib.request, "urlopen", RecordingOpen(requests, error=404)
    )
    with pytest.raises(pretrained.HubError, match="HF_TOKEN"):
        ORIGINAL_FETCH("org/model", "main")
    monkeypatch.setattr(
        urllib.request, "urlopen", RecordingOpen(requests, error=0)
    )
    with pytest.raises(pretrained.HubError, match="ネットワーク"):
        ORIGINAL_FETCH("org/model", "main")


def test_token_not_in_info(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    トークンが情報に入らないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    info = hf_info("org/missing")
    assert "secret-token" not in json.dumps(info, ensure_ascii=False)


def test_torchvision_unknown(fake_hub: FakeHub) -> None:
    """
    torchvision の重みはライセンスを分からないものとし, 大きさ, パラメータの
    数, 文書のページをネットワークを使わずに返すことを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数

    Returns
    ----------
    None
    """
    pytest.importorskip("torchvision")
    info = pretrained_info(
        "tv.Model", {"name": "resnet18", "weights": "DEFAULT"}
    )
    assert info is not None and info["status"] == "unknown"
    assert info["source"].startswith("読めなかった")
    assert info["unknown_reason"] == "no_metadata"
    assert pretrained_info("tv.Model", {"name": "resnet18"}) is None

    # 大きさ (torchvision の重みの情報の MiB から), パラメータの数, 文書の
    # ページ. 型の名前を付けた重みの名前でも同じ
    docs = "https://docs.pytorch.org/vision/stable/models/generated/"
    for weights in ("IMAGENET1K_V1", "ResNet18_Weights.IMAGENET1K_V1"):
        info = pretrained_info(
            "tv.Model", {"name": "resnet18", "weights": weights}
        )
        assert info is not None
        assert info["num_params"] == 11689512
        assert abs(info["size_bytes"] - 46830571) < 1024 * 1024 // 1000
        assert info["url"] == f"{docs}torchvision.models.resnet18.html"
        assert info["credit"] is None

    # 下の階のモデル (detection) と, 一覧の名前と関数の名前が違うモデル
    # (quantized_resnet18 は quantization の resnet18)
    info = pretrained_info(
        "tv.Model",
        {"name": "fasterrcnn_resnet50_fpn", "weights": "DEFAULT"}
    )
    assert info is not None and info["url"] == (
        f"{docs}torchvision.models.detection.fasterrcnn_resnet50_fpn.html"
    )
    info = pretrained_info(
        "tv.Model", {"name": "quantized_resnet18", "weights": "DEFAULT"}
    )
    assert info is not None and info["url"] == (
        f"{docs}torchvision.models.quantization.resnet18.html"
    )

    # 知らない重みの名前は大きさを返さず, 知らないモデルはページも返さない
    info = pretrained_info("tv.Model", {"name": "resnet18", "weights": "x"})
    assert info is not None and info["size_bytes"] is None
    assert info["num_params"] is None and info["url"] is not None
    info = pretrained_info("tv.Model", {"name": "nothing", "weights": "x"})
    assert info is not None and info["url"] is None
    assert fake_hub.calls == []


def test_timm(fake_hub: FakeHub, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    timm の重みを設定の保存場所から読み, 読めなければ設定のライセンスを
    使うことを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    pytest.importorskip("timm")
    assert pretrained_info("timm.Model", {"model_name": "resnet18"}) is None

    # 設定の保存場所が読めない場合は設定のライセンスを見せるが, 配布元で
    # 確かめていないので分からないもの
    info = pretrained_info(
        "timm.Model", {"model_name": "resnet18", "pretrained": True}
    )
    assert info is not None
    hub_id = info["hub_id"]
    assert hub_id and hub_id.startswith("timm/")
    assert fake_hub.calls == [(hub_id, "main")]
    assert info["source"].startswith("timm のモデルの設定から読んだ")
    assert info["license"] and info["status"] == "unknown"
    assert info["unknown_reason"] == "not_read"
    assert info["alert"] is True and info["pinned_revision"] is None

    # 保存場所が読めた場合は Hugging Face のライセンスとバージョン
    clear_pretrained_cache()
    monkeypatch.setitem(HUB, hub_id, HUB["org/noncommercial"])
    info = pretrained_info(
        "timm.Model", {"model_name": "resnet18", "pretrained": True}
    )
    assert info is not None and info["status"] == "noncommercial"
    assert info["pinned_revision"] == "b" * 40

    # 知らないモデルの名前は分からないもの
    info = pretrained_info(
        "timm.Model", {"model_name": "no_such_model", "pretrained": True}
    )
    assert info is not None and info["status"] == "unknown"
    assert info["unknown_reason"] == "not_read"


def test_smp(fake_hub: FakeHub) -> None:
    """
    segmentation_models_pytorch の符号化器の重みを, ライブラリの保存場所と
    バージョンから読むことを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数

    Returns
    ----------
    None
    """
    smp = pytest.importorskip("segmentation_models_pytorch")
    setting = smp.encoders.encoders["resnet34"]["pretrained_settings"][
        "imagenet"
    ]

    # 既定の重み (imagenet) は書かなくても読む
    info = pretrained_info("smp.Unet", {})
    assert info is not None and info["library"] == "smp"
    assert info["hub_id"] == setting["repo_id"]
    assert fake_hub.calls == [(setting["repo_id"], setting["revision"])]
    assert pretrained_info("smp.Unet", {"encoder_weights": None}) is None

    # 符号化器と重みの組み合わせにリポジトリが無いものは読めなかったもの
    info = pretrained_info("smp.Unet", {"encoder_weights": "no_such"})
    assert info is not None and info["status"] == "unknown"
    assert info["unknown_reason"] == "not_read"
    assert info["basis"] == "source"


def test_timm_pretrained_cfg(fake_hub: FakeHub) -> None:
    """
    timm の pretrained_cfg の名前で重みを選び, 辞書と上書きの引数は確認
    られないものにすることを確かめる関数

    Parameters
    ----------
    fake_hub: FakeHub
        差し替えた Hugging Face を読む関数

    Returns
    ----------
    None
    """
    timm_models = pytest.importorskip("timm.models")
    expected = timm_models.get_pretrained_cfg("resnet50.fb_swsl_ig1b_ft_in1k")

    # 名前の pretrained_cfg は, モデルの名前の重みの名前の代わり
    for name in ("resnet50", "resnet50.a1_in1k"):
        info = pretrained_info("timm.Model", {
            "model_name": name, "pretrained": True,
            "pretrained_cfg": "fb_swsl_ig1b_ft_in1k"
        })
        assert info is not None
        assert info["hub_id"] == expected.hf_hub_id
        assert info["license"] == expected.license
        assert info["alert"] is True

    # 辞書の pretrained_cfg と重みの上書きは確かめられない
    info = pretrained_info("timm.Model", {
        "model_name": "resnet50", "pretrained": True,
        "pretrained_cfg": {"hf_hub_id": "org/apache"}
    })
    assert info is not None and info["status"] == "unknown"
    assert "pretrained_cfg" in info["source"]
    assert info["unknown_reason"] == "overridden"
    assert ("org/apache", "main") not in fake_hub.calls

    # 重みの設定の上書きは, 読めたライセンスに依らず確かめていないもの
    info = pretrained_info("timm.Model", {
        "model_name": "resnet50", "pretrained": True,
        "pretrained_cfg_overlay": {"hf_hub_id": "org/apache"}
    })
    assert info is not None and info["confirmed"] is False
    assert "pretrained_cfg_overlay" in info["source"]
    assert info["unknown_reason"] == "overridden"


def test_override_params() -> None:
    """
    読む重みを変える引数があると, 商用で使えるライセンスでも警告すること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    info = pretrained.check_overrides(
        {"confirmed": True, "source": "読んだ"},
        {"pretrained_cfg_overlay": {"hf_hub_id": "x/y"}}
    )
    assert info["confirmed"] is False
    assert "pretrained_cfg_overlay" in info["source"]
    unchanged = pretrained.check_overrides(
        {"confirmed": True, "source": "読んだ"}, {"checkpoint_path": ""}
    )
    assert unchanged["confirmed"] is True


# huggingface_hub の申請制のエラーの代わり (同じ名前のクラスで見分ける)
class GatedRepoError(OSError):
    def __init__(self, message: str, status: int):
        # 親クラスのコンストラクタを呼び出す
        super(GatedRepoError, self).__init__(message)

        # 応答の番号を持つ応答
        self.response = type("Response", (), {"status_code": status})()


# 申請制の保存場所のファイルの URL を含むエラーメッセージ
GATED_TEXT = (
    "Cannot access gated repo for url "
    "https://huggingface.co/org/gated/resolve/main/config.json."
)


@pytest.mark.parametrize(
    ("token", "status", "reason", "words"),
    [
        (None, 401, "no_token", ["トークンが設定されていません", "申請"]),
        ("hf_x", 401, "invalid_token", ["無効", "作り直して"]),
        ("hf_x", 403, "not_granted", ["まだ利用を承認されていません"])
    ]
)
def test_gated_error_reason(
    monkeypatch: pytest.MonkeyPatch, token: Any, status: int, reason: str,
    words: list[str]
) -> None:
    """
    申請制の重みのエラーを, トークンの有無と応答の番号で理由に分け, 保存場所の
    名前と次にすることを添えることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール
    token: Any
        HF_TOKEN の値 (None は無し)
    status: int
        応答の番号
    reason: str
        期待する理由
    words: list[str]
        エラーメッセージに含む語

    Returns
    ----------
    None
    """
    # 環境のトークンを消してから, 決めた値を設定
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    if token is not None:
        monkeypatch.setenv("HF_TOKEN", token)
    gated = pretrained.gated_error(GatedRepoError(GATED_TEXT, status))
    assert gated is not None
    assert gated.reason == reason
    assert gated.hub_id == "org/gated"
    assert gated.url == "https://huggingface.co/org/gated"
    message = str(gated)
    assert "申請制の重み" in message and "HF_TOKEN" in message
    assert "https://huggingface.co/org/gated" in message
    assert all(word in message for word in words)
    assert token is None or token not in message


def test_gated_error_follows_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    transformers のように包み直したエラーでも, 原因をたどって申請制のエラーと
    分かり, 関係の無いエラーは None になることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # 環境のトークンを消し, 原因のエラーに GatedRepoError を持つ OSError
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    try:
        try:
            raise GatedRepoError(GATED_TEXT, 401)
        except GatedRepoError as error:
            raise OSError("読めない") from error
    except OSError as error:
        wrapped = error
    gated = pretrained.gated_error(wrapped)
    assert gated is not None and gated.reason == "no_token"
    assert "名前は合って" in str(gated) and "接続できて" in str(gated)

    # 文だけで申請制と分かるエラー (保存場所の URL が無ければ名前は None)
    gated = pretrained.gated_error(
        OSError("You are trying to access a gated repo.")
    )
    assert gated is not None and gated.hub_id is None
    assert "リポジトリ" not in str(gated)

    # transformers が包み直したエラーは番号を持たないので, 原因の番号から理由
    # を決め, 文の終わりの「.」はページの URL に入れない
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    outer = OSError(
        "You are trying to access a gated repo.\nMake sure to have access to "
        "it at https://huggingface.co/org/gated.\n401 Client Error."
    )
    outer.__cause__ = GatedRepoError(GATED_TEXT, 401)
    gated = pretrained.gated_error(outer)
    assert gated is not None and gated.reason == "invalid_token"
    assert gated.url == "https://huggingface.co/org/gated"
    assert "org/gated) を読めません" in str(gated)
    monkeypatch.delenv("HF_TOKEN")

    # 関係の無いエラー (保存場所が無いか非公開の文も) と, 保存場所でない URL
    assert pretrained.gated_error(ValueError("形が違う")) is None
    assert pretrained.gated_error(OSError(
        "Repository Not Found. If you are trying to access a private or "
        "gated repo, make sure you are authenticated."
    )) is None
    gated = pretrained.gated_error(GatedRepoError(
        "gated repo https://huggingface.co/../x", 401
    ))
    assert gated is not None and gated.hub_id is None


def test_build_model_gated_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    組み立てで申請制の重みを読めなかった場合に, 部品を作る場合も外部の
    重みを取ってくる場合も, 案内を添えた日本語のエラーになることを確かめる
    関数 (ネットワークは使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model, get_unit, state
    from ml_modelcontrol.model import NodeBuildError

    def refuse(*args: Any, **kwargs: Any) -> Any:
        """
        申請制のエラーを出す関数

        Parameters
        ----------
        *args: Any
            引数
        **kwargs: Any
            キーワード引数

        Returns
        ----------
        None
        """
        raise OSError("読めない") from GatedRepoError(GATED_TEXT, 403)

    spec = {
        "format_version": 2,
        "inputs": {"x": {"shape": [2, 4]}},
        "nodes": {
            "fc": {
                "unit": "nn.Linear",
                "params": {"in_features": 4, "out_features": 4},
                "inputs": "x"
            }
        },
        "outputs": {"y": "fc"}
    }

    # 外部の重みを取ってくる場合 (トークンはあるが申請が通っていない)
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setattr(state, "hub_download", refuse)
    hub_spec = json.loads(json.dumps(spec))
    hub_spec["nodes"]["fc"]["weights"] = {
        "hub": "org/gated", "file": "model.bin"
    }
    with pytest.raises(NodeBuildError) as caught:
        build_model(hub_spec, base_dir=tmp_path)
    assert caught.value.gated is not None
    assert caught.value.gated.reason == "not_granted"
    assert "ノード fc の部品を作れません: 申請制の重み" in str(caught.value)
    assert "OSError" not in str(caught.value)

    # 部品を作る場合 (トークンが無い)
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(get_unit("nn.Linear"), "builder", refuse)
    with pytest.raises(NodeBuildError) as caught:
        build_model(spec)
    assert caught.value.gated is not None
    assert caught.value.gated.reason == "no_token"
    assert "HF_TOKEN" in str(caught.value)


def test_attribution_and_size() -> None:
    """
    表示の義務, 出どころの表記の例, 重みの大きさを返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 つのファイル (ライブラリが読む順で safetensors を先. 下の
    # ディレクトリのものは数えない)
    info = hf_info("org/apache")
    assert info["size_bytes"] == 440
    assert info["num_params"] == 110
    assert info["author"] == "Org"
    assert "NOTICE" in info["attribution"]
    assert info["credit"] == (
        f"Org の org/apache (リビジョン {'a' * 12}), "
        "https://huggingface.co/org/apache, ライセンス apache-2.0"
    )

    # 分けたファイルは合計 (LFS の大きさも読む). 作者が無ければ組織の名前
    info = hf_info("org/sharded")
    assert info["size_bytes"] == 500
    assert info["num_params"] is None
    assert "作者の名前" in info["attribution"]
    assert info["credit"].startswith("org の org/sharded")

    # 大きさの無い, 形の違う siblings と, 重みのファイルの無いもの
    assert hf_info("org/bad-siblings")["size_bytes"] is None
    assert hf_info("org/noncommercial")["size_bytes"] is None
    assert "商用には使わない" in hf_info("org/noncommercial")["attribution"]


def test_attribution_unknown() -> None:
    """
    表に無いライセンス, 複数のライセンス, 読めなかった重みの表示の義務を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 表に無いものと, 空のもの
    unknown = pretrained.ATTRIBUTION_UNKNOWN
    assert hf_info("org/other")["attribution"] == unknown
    assert hf_info("org/empty")["attribution"] == unknown

    # 複数はライセンスごと
    text = hf_info("org/mixed")["attribution"]
    assert text.startswith("apache-2.0: ")
    assert "。 cc-by-nc-4.0: " in text

    # 読めなかったもの (保存場所はあるので表記の例は残る)
    info = hf_info("org/missing")
    assert info["attribution"] == unknown
    assert info["size_bytes"] is None
    assert info["credit"] == (
        "org の org/missing (リビジョン main), https://huggingface.co/org/missing, "
        "ライセンス 不明"
    )

    # 保存場所の分からない重み
    info = pretrained_info("tv.Model", {"name": "resnet18", "weights": "x"})
    assert info is not None
    assert info["credit"] is None and info["size_bytes"] is None
    assert info["attribution"] == unknown


def test_hub_weights_size() -> None:
    """
    外部の重み (hub) の大きさは書いたファイルの大きさになることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    info = pretrained.hub_weights_info(
        "org/apache", "main", filename="pytorch_model.bin"
    )
    assert info["size_bytes"] == 500
    # パラメータの数は保存場所の safetensors の全てから数えた値なので返さない
    assert info["num_params"] is None
    info = pretrained.hub_weights_info(
        "org/apache", "main", filename="none.bin"
    )
    assert info["size_bytes"] is None


def test_unknown_reason_tables() -> None:
    """
    理由の印の全てに画面に出す理由と確認の手順があることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    reasons = {
        "not_read", "not_written", "not_in_table", "no_metadata",
        "overridden", "gated", "local_file"
    }
    assert set(UNKNOWN_REASON_NAMES) == reasons
    assert set(UNKNOWN_REASON_STEPS) == reasons
    assert all(UNKNOWN_REASON_NAMES.values())
    assert all(UNKNOWN_REASON_STEPS.values())


def test_unknown_reasons(tmp_path: Path) -> None:
    """
    「商用で使えるか分からない」の理由ごとに印を返し, 説明に理由と確認の
    手順が入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 配布元から読めなかった (ネットワークのエラー, 読まない設定, 名前が空)
    offline = pretrained_info(
        "hf.AutoModel", {"model_name": "org/apache"}, fetch=False
    )
    assert offline is not None
    empty_name = pretrained.huggingface_info({"model_name": ""}, True)
    cases = {
        "not_read": [
            hf_info("org/missing"), offline, pretrained.finish_info(empty_name)
        ],
        "not_written": [hf_info("org/empty"), hf_info("org/bad-tags")],
        "not_in_table": [hf_info("org/other"), hf_info("org/openrail")],
        "no_metadata": [pretrained.finish_info(pretrained.library_info(
            types.SimpleNamespace(source="torchvision", name="tv.Model"),
            {"name": "resnet18", "weights": "DEFAULT"}
        ))],
        "overridden": [
            hf_info("org/apache", pretrained_path="x.bin"),
            hf_info("org/gated", pretrained_path="x.bin")
        ],
        "gated": [hf_info("org/gated")],
        "local_file": [
            hf_info(str(tmp_path)), hf_info("a b"),
            hf_info("org/apache", revision=".."),
            pretrained.hub_weights_info("org/apache", "."),
            pretrained.file_weights_info("base.pt")
        ]
    }

    # 印ごとに分類は分からないもので, 説明は印の理由と手順で終わる
    for reason, infos in cases.items():
        for info in infos:
            assert info["status"] == "unknown", reason
            assert info["unknown_reason"] == reason, info["source"]
            assert info["message"].endswith(
                f"{UNKNOWN_REASON_NAMES[reason]}。"
                f"{UNKNOWN_REASON_STEPS[reason]}"
            )
            json.dumps(info)

    # 分類の元は, 手元のファイルの重みだけ使う人の記載
    for reason, infos in cases.items():
        for info in infos:
            expected = "user" if info["library"] == "file" else "source"
            assert info["basis"] == expected
    local = pretrained.file_weights_info("base.pt")
    assert local["unit"] is None and local["model"] == "base.pt"
    assert local["url"] is None and local["credit"] is None

    # 分からないもの以外は印が無い (申請制で非商用のものも)
    for name in ("org/apache", "org/noncommercial", "org/gated-nc",
                 "org/mixed"):
        info = hf_info(name)
        assert info["status"] != "unknown"
        assert info["unknown_reason"] is None and info["basis"] == "source"
    assert "申請制" in hf_info("org/gated-nc")["message"]


def test_file_weights_written_license() -> None:
    """
    手元のファイルの重みに書いたライセンスを, 使う人の記載として分類する
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 書いたライセンスの分類 (複数は最も厳しいもの), 分からない理由
    cases = {
        "apache-2.0": ("commercial", None),
        "cc-by-nc-4.0": ("noncommercial", None),
        "MIT, cc-by-nc-4.0": ("noncommercial", None),
        "llama2": ("unknown", "not_in_table")
    }
    for written, (status, reason) in cases.items():
        info = pretrained.file_weights_info("base.pt", written)
        assert info["status"] == status, written
        assert info["unknown_reason"] == reason, written
        assert info["license"] == written
        assert info["basis"] == "user"
        assert info["confirmed"] is False
        assert info["redistributable"] is False
        assert info["alert"] is (status != "commercial")
        assert "配布元の記載とは照合していない" in info["source"]
        assert pretrained.USER_BASIS_TEXT in info["message"]
        assert info["unit"] is None and info["credit"] is None
        json.dumps(info)

    # 書いたライセンスの表示の義務と, 分からない理由の手順
    apache = pretrained.file_weights_info("base.pt", "apache-2.0")
    assert apache["attribution"] != pretrained.ATTRIBUTION_UNKNOWN
    assert apache["message"].startswith(
        "ライセンス: apache-2.0 (商用で使える)。"
    )
    llama = pretrained.file_weights_info("base.pt", "llama2")
    assert llama["message"].endswith(UNKNOWN_REASON_STEPS["not_in_table"])

    # 書いていないものと, 識別子が空のものは出どころが分からないもの
    for written in (None, "", " , "):
        info = pretrained.file_weights_info("base.pt", written)
        assert info["status"] == "unknown"
        assert info["unknown_reason"] == "local_file"
        assert info["license"] is None and info["licenses"] == []
        assert info["basis"] == "user"
        assert pretrained.USER_BASIS_TEXT not in info["message"]
        assert info["attribution"] == pretrained.ATTRIBUTION_UNKNOWN
