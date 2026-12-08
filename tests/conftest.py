import importlib
import re

import pytest

# パッケージの validate 関数に隠れるので, モジュールを名前で読み込む
validate_module = importlib.import_module("ml_modelcontrol.validate")

# 日本語の直後の「, 」「. 」 (画面の文は「、」「。」にする)
LATIN_PUNCTUATION = re.compile(r"[ぁ-んァ-ヶ一-龠][,.] ")

# 文の連結で出る「。。」「。)」「。 (」
BROKEN_JOIN = re.compile(r"。。|。\)|。 \(")

# 書き方の例 ({from: 接頭辞, to: 置き換え後} など) は「, 」のまま
BRACES = re.compile(r"\{[^{}]*\}")


@pytest.fixture(autouse=True)
def screen_text_punctuation(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    確認のエラーと注意の文が, 「。」で閉じて「、」「。」を使うことを,
    全てのテストの中で確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    original = validate_module.Issue.__init__

    def checked(self, *args, **kwargs) -> None:
        original(self, *args, **kwargs)
        message = self.message
        assert message.endswith("。"), message
        assert not BROKEN_JOIN.search(message), message
        assert not LATIN_PUNCTUATION.search(BRACES.sub("", message)), message

    monkeypatch.setattr(validate_module.Issue, "__init__", checked)
