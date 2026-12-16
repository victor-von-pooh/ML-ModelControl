import re

from ml_modelcontrol import pretrained
from ml_modelcontrol.libraries import UNAVAILABLE_CLASSES
from ml_modelcontrol.registry import REGISTRY, get_unit
from ml_modelcontrol.sentence import end_sentence

# 日本語の直後の「, 」「. 」と, 文の連結で出る「。。」「。)」「。 (」
BROKEN = re.compile(r"[ぁ-んァ-ヶ一-龠][,.] |。。|。\)|。 \(")


def assert_screen_sentence(text: str) -> None:
    """
    画面の文が「。」で閉じ, 「、」「。」を使うことを確かめる関数

    Parameters
    ----------
    text: str
        画面に出る文

    Returns
    ----------
    None
    """
    assert text.endswith("。"), text
    assert not BROKEN.search(text), text


def test_end_sentence() -> None:
    """
    外から来た文の終わりを「。」にそろえることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert end_sentence("読めません") == "読めません。"
    assert end_sentence("読めません。") == "読めません。"
    assert end_sentence("read failed.\n") == "read failed。"
    assert end_sentence("ValueError: bad value  ") == "ValueError: bad value。"


def test_license_texts() -> None:
    """
    ライセンスの表示の義務と申請制のエラーの文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 表示の義務は表の全ての行と, 表に無いものの案内
    for _, duty in pretrained.ATTRIBUTION_TABLE:
        assert_screen_sentence(duty)
    assert_screen_sentence(pretrained.ATTRIBUTION_UNKNOWN)

    # 分からない理由ごとの確認の手順と, 理由を入れた説明の文
    for reason, steps in pretrained.UNKNOWN_REASON_STEPS.items():
        assert_screen_sentence(steps)
        info = pretrained.make_info("file", "base.pt")
        info["unknown_reason"] = reason
        assert_screen_sentence(pretrained.finish_info(info)["message"])
    assert all(
        not name.endswith("。")
        for name in pretrained.UNKNOWN_REASON_NAMES.values()
    )

    # 申請制のエラーは理由ごとの説明と, 配布元のページを添えた文
    for reason, text in pretrained.GATED_TEXT.items():
        assert_screen_sentence(text)
        error = pretrained.GatedWeightsError(reason, "org/model")
        assert_screen_sentence(str(error))


def test_unavailable_reasons() -> None:
    """
    部品が使えない理由が「。」で閉じることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 登録済みの部品 (ライブラリが無い部品の理由を含む) と, 手で書いた理由
    get_unit("nn.Linear")
    for spec in REGISTRY.values():
        if not spec.available:
            assert_screen_sentence(spec.reason)
    for reason in UNAVAILABLE_CLASSES.values():
        assert_screen_sentence(reason)


def test_end_sentence_edges() -> None:
    """
    end_sentence の端の場合 (問いと感嘆, 省略, 空の文) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol.sentence import error_text

    # 問いと感嘆はそのまま, 省略の「...」は残し, 「.」は 1 つだけ外す
    assert end_sentence("本当ですか？") == "本当ですか？"
    assert end_sentence("stop!") == "stop!"
    assert end_sentence("wait...") == "wait...。"
    assert end_sentence("done。。") == "done。"

    # 文が空の例外は型の名前だけにする (「ValueError: 。」にならない)
    assert error_text(ValueError()) == "ValueError"
    assert error_text(ValueError("bad")) == "ValueError: bad"
    assert end_sentence(error_text(KeyError())) == "KeyError。"
