from functools import partial
from typing import Any

import pytest

from ml_modelcontrol import build_model, describe_units, get_unit
from ml_modelcontrol.model import NodeBuildError
from ml_modelcontrol.pretrained import (
    UNREAD_TEXT, GatedWeightsError, HubReadError, hub_read_error
)

# 定義に書くモデルの名前
NAME = "org/typed-name"

# transformers が, 名前を見つけられないときと, 接続できないときに出す文
MISSING = (
    f"{NAME} is not a local folder and is not a valid model identifier "
    "listed on 'https://huggingface.co/models'"
)
AWAY = (
    "We couldn't connect to 'https://huggingface.co' to load the files, and "
    "couldn't find them in the cached files."
)


# huggingface_hub のエラーの代わり (同じ名前のクラスで見分ける)
class RepositoryNotFoundError(OSError):
    pass


class GatedRepoError(RepositoryNotFoundError):
    pass


class RevisionNotFoundError(OSError):
    pass


class HFValidationError(ValueError):
    pass


class OfflineModeIsEnabled(ConnectionError):
    pass


class LocalEntryNotFoundError(FileNotFoundError):
    pass


# 場合ごとの, 元のエラー, transformers などが包み直した文, 理由の印
CASES = [
    (RepositoryNotFoundError("404 Client Error"), MISSING, "not_found"),
    (HFValidationError("Repo id must be in the form"), "Incorrect path",
     "bad_form"),
    (RevisionNotFoundError("404 Client Error"),
     "v9 is not a valid git identifier", "no_revision"),
    (LocalEntryNotFoundError("Please check your connection"), AWAY,
     "unreachable"),
    (OfflineModeIsEnabled("offline mode is enabled"), AWAY, "offline"),
    (LocalEntryNotFoundError("outgoing traffic has been disabled"), AWAY,
     "offline")
]


def wrapped(origin: Exception, *texts: str) -> Exception:
    """
    元のエラーを, 外部のライブラリと部品のように包み直したエラーを作る関数

    Parameters
    ----------
    origin: Exception
        元のエラー
    *texts: str
        包み直すエラーの文 (内側から順)

    Returns
    ----------
    error: Exception
        一番外側のエラー
    """
    error = origin
    for text in texts:
        outer = OSError(text)
        outer.__cause__ = error
        error = outer

    return error


def fail(problem: Exception, *values: Any, **params: Any) -> None:
    """
    部品を作るか設定を読む代わりに, 決めたエラーを出す関数

    Parameters
    ----------
    problem: Exception
        出すエラー
    *values: Any
        読むモデルの名前など (使わない)
    **params: Any
        部品の引数など (使わない)

    Returns
    ----------
    None
    """
    raise problem


def hub_units() -> list[str]:
    """
    Hugging Face のモデルの名前を受け取る部品の名前を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: list[str]
        部品の名前の並び
    """
    names = [
        unit["name"] for unit in describe_units()
        if unit["source"] in ("transformers", "diffusers")
    ]

    return names


def spec_of(name: str) -> dict:
    """
    部品 1 つに, 全ての入力をつないだ定義を作る関数

    Parameters
    ----------
    name: str
        部品の名前

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    unit = get_unit(name)
    params: dict[str, Any] = {"model_name": NAME}
    if any(item.name == "sampling_rate" for item in unit.params):
        params["sampling_rate"] = 16000
    ports = [port.name for port in unit.inputs]
    spec = {
        "format_version": 1, "name": "model",
        "inputs": {port: {"shape": [2, 4]} for port in ports},
        "nodes": {"part": {
            "unit": name, "params": params,
            "inputs": {port: port for port in ports}
        }},
        "outputs": {"out": f"part:{unit.outputs[0].name}"}
    }

    return spec


@pytest.mark.parametrize(("origin", "text", "reason"), CASES)
def test_reason(
    monkeypatch: pytest.MonkeyPatch, origin: Exception, text: str,
    reason: str
) -> None:
    """
    包み直したエラーから, 読めなかった理由を見分けることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール
    origin: Exception
        元のエラー
    text: str
        包み直した文
    reason: str
        期待する理由

    Returns
    ----------
    None
    """
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    error = wrapped(origin, text, "この部品では使えません。")
    unread = hub_read_error(error, NAME)
    assert unread is not None and unread.reason == reason
    assert NAME in str(unread)

    # 元のエラーが残っていなくても, transformers の文で見分ける
    if text in (MISSING, AWAY) and reason != "offline":
        plain = hub_read_error(OSError(text), "")
        assert plain is not None and plain.reason == reason
        assert "書いたモデル" in str(plain)


def test_offline_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    ネットワークを使わない設定のときは, ネットワークの確認ではなく設定を案内
    することと, 関係の無いエラーは直さないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    unread = hub_read_error(OSError(AWAY), NAME)
    assert unread is not None and unread.reason == "offline"
    assert "HF_HUB_OFFLINE" in str(unread)
    assert hub_read_error(ValueError("形が違います。"), NAME) is None


@pytest.mark.parametrize("name", hub_units())
def test_every_unit(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """
    Hugging Face のモデルの名前を受け取る全ての部品で, 名前の間違い, 通信の
    失敗, 申請制を分けて伝えることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール
    name: str
        部品の名前

    Returns
    ----------
    None
    """
    for key in ("HF_HUB_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    unit = get_unit(name)
    monkeypatch.setattr(unit, "available", True)
    for origin, text, kind, words in (
        (RepositoryNotFoundError("404"), MISSING, HubReadError,
         "打ち間違い"),
        (LocalEntryNotFoundError("away"), AWAY, HubReadError,
         "ネットワークにつながっているか"),
        (GatedRepoError("gated"), MISSING, GatedWeightsError,
         "名前は合っていて")
    ):
        error = wrapped(origin, text, "この部品では使えません。")
        monkeypatch.setattr(unit, "builder", partial(fail, error))
        with pytest.raises(NodeBuildError) as caught:
            build_model(spec_of(name))
        message = str(caught.value)
        assert words in message and message.endswith("。")
        assert "huggingface.co' to" not in message
        assert "この部品では使えません" not in message

        # 学習のコードが見せる原因も, 直した文にし, 元のエラーをその先に残す
        cause = caught.value.__cause__
        assert isinstance(cause, kind) and str(cause) in message
        assert cause.__cause__ is error


def test_audio_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    特徴抽出器の読み込みが接続の失敗を伝えなくても, 音の特徴の部品が, モデル
    の設定から接続の失敗と分かることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    transformers = pytest.importorskip("transformers")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(
        transformers.AutoFeatureExtractor, "from_pretrained",
        partial(fail, OSError(f"Can't load feature extractor for '{NAME}'."))
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        partial(fail, OSError(AWAY)))
    with pytest.raises(NodeBuildError, match="接続できない"):
        build_model(spec_of("hf.AudioFeatures"))


def test_inner_model_keeps_name() -> None:
    """
    部分モデルの中で直したエラーは, 外側でもモデルの名前を持つことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    inner = NodeBuildError("part", OSError(MISSING), NAME)
    inner.__cause__ = inner.origin
    outer = NodeBuildError("whole", inner)
    assert outer.origin is inner.origin
    assert NAME in str(outer) and "ノード whole" in str(outer)

    # 初めから直してあるエラーは, 自分を自分の原因にしない
    gated = GatedWeightsError("no_token", NAME)
    assert NodeBuildError("part", gated).origin is gated
    assert gated.__cause__ is None


def test_texts() -> None:
    """
    画面に出す文が「。」で閉じ, モデルの名前を入れる所を持つことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in UNREAD_TEXT.values():
        assert text.endswith("。") and "{name}" in text
        assert ", " not in text and ". " not in text
