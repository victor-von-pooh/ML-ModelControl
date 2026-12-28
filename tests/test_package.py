import ast
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import ml_modelcontrol


def test_version() -> None:
    """
    パッケージを読み込んでバージョンを取得できることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 導入したパッケージのバージョンは文字列
    assert isinstance(ml_modelcontrol.__version__, str)


def test_public_names() -> None:
    """
    公開の名前の 3 つの一覧 (__all__, SOURCES, 型の検査のための import) が
    同じで, どの名前も読めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 型の検査のための import は動かさないので, コードから名前を読む
    tree = ast.parse(Path(ml_modelcontrol.__file__).read_text("utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If))
    checked = {
        alias.name: node.module
        for node in block.body for alias in node.names
    }
    assert checked == {
        name: f"ml_modelcontrol.{module}"
        for name, module in ml_modelcontrol.SOURCES.items()
    }
    assert {*checked, "__version__"} == set(ml_modelcontrol.__all__)
    for name in ml_modelcontrol.__all__:
        assert not isinstance(getattr(ml_modelcontrol, name), ModuleType)
    assert set(ml_modelcontrol.__all__) <= set(dir(ml_modelcontrol))
    with pytest.raises(AttributeError, match="missing"):
        ml_modelcontrol.missing


@pytest.mark.parametrize("first", [
    "import ml_modelcontrol.validate, ml_modelcontrol.infer",
    "from ml_modelcontrol.infer import example_input",
    "from ml_modelcontrol import build_model",
    "from ml_modelcontrol import ops",
    "import ml_modelcontrol; ml_modelcontrol.templates.ARG_NAMES",
])
def test_same_name_as_module(first: str) -> None:
    """
    モジュールを先に読んでも, 名前の同じ infer と validate が関数のままで
    あることを確かめる関数

    Parameters
    ----------
    first: str
        先に動かす import

    Returns
    ----------
    None
    """
    # import の順で結果が変わらないように, 新しいプロセスで確認
    code = (
        f"{first}; from ml_modelcontrol import infer, validate; "
        "import ml_modelcontrol; "
        "assert callable(infer) and callable(validate); "
        "assert ml_modelcontrol.infer is infer; "
        "assert ml_modelcontrol.validate is validate"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_formula_book_without_torch() -> None:
    """
    途中の量と繰り返しの定義から, 式がたどる名前を調べる部品が, PyTorch を
    読まずに使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # sys.modules に None を置くと, その名前の import は ImportError になる
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from ml_modelcontrol.formula.book import Book; "
        "book = Book({'u': {'inputs': ['x']}}, {'f': 'd(u, x)'}); "
        "assert book.reach('f') == {'f', 'u', 'x'}"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_deleted_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    消した公開の名前を読み直さず, 戻せばまた使えることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        名前を消して, 後で戻す

    Returns
    ----------
    None
    """
    # 使う前に消した名前
    code = (
        "import ml_modelcontrol; del ml_modelcontrol.build_model; "
        "print(hasattr(ml_modelcontrol, 'build_model'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.stdout.strip() == "False", result.stderr

    # 使った後に消して, 戻した名前
    monkeypatch.setattr(
        ml_modelcontrol, "SOURCES", dict(ml_modelcontrol.SOURCES)
    )
    with monkeypatch.context() as patch:
        patch.delattr(ml_modelcontrol, "get_unit")
        assert not hasattr(ml_modelcontrol, "get_unit")
    assert callable(ml_modelcontrol.get_unit)
