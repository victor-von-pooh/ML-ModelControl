import sys
from importlib import import_module, metadata
from importlib.util import find_spec
from types import ModuleType
from typing import TYPE_CHECKING, Any

# 型の検査と IDE が定義に飛べるように, 公開の名前を読む (動かすときは
# 読まない)
if TYPE_CHECKING:
    from ml_modelcontrol.custom import register_units_from
    from ml_modelcontrol.defaults import KIND_NAMES, default_spec
    from ml_modelcontrol.export import export_python
    from ml_modelcontrol.external import LayerError
    from ml_modelcontrol.formula.seen import compare_seen, measure_seen
    from ml_modelcontrol.hub import save_hub_settings
    from ml_modelcontrol.infer import infer
    from ml_modelcontrol.layers import has_layers, layer_features
    from ml_modelcontrol.model import GraphModel, SpecError, build_model
    from ml_modelcontrol.pretrained import (
        LICENSE_STATUS_NAMES, UNKNOWN_REASON_NAMES, UNKNOWN_REASON_STEPS,
        classify_license, clear_pretrained_cache, file_weights_info,
        gated_error, hub_read_error, hub_weights_info, pretrained_info
    )
    from ml_modelcontrol.registry import describe_units, get_unit
    from ml_modelcontrol.spec import (
        dump_spec, embed_subgraph, list_examples, load_example, load_spec
    )
    from ml_modelcontrol.stages import ModelLayers, model_layers
    from ml_modelcontrol.templates import (
        ARG_NAMES, TEMPLATE_ARGS, adapt_example, array_values, example_args
    )
    from ml_modelcontrol.units import register_unit
    from ml_modelcontrol.validate import describe_spec_units, validate

# 公開の名前と, その名前を持つモジュール. 読むのは初めて使うとき (定義を
# 書くだけの画面が, PyTorch を読まずに default_spec を使えるように)
SOURCES = {
    "ARG_NAMES": "templates",
    "GraphModel": "model",
    "KIND_NAMES": "defaults",
    "LICENSE_STATUS_NAMES": "pretrained",
    "LayerError": "external",
    "ModelLayers": "stages",
    "SpecError": "model",
    "TEMPLATE_ARGS": "templates",
    "UNKNOWN_REASON_NAMES": "pretrained",
    "UNKNOWN_REASON_STEPS": "pretrained",
    "adapt_example": "templates",
    "array_values": "templates",
    "build_model": "model",
    "classify_license": "pretrained",
    "clear_pretrained_cache": "pretrained",
    "compare_seen": "formula.seen",
    "default_spec": "defaults",
    "describe_spec_units": "validate",
    "describe_units": "registry",
    "dump_spec": "spec",
    "embed_subgraph": "spec",
    "example_args": "templates",
    "export_python": "export",
    "file_weights_info": "pretrained",
    "gated_error": "pretrained",
    "get_unit": "registry",
    "has_layers": "layers",
    "hub_read_error": "pretrained",
    "hub_weights_info": "pretrained",
    "infer": "infer",
    "layer_features": "layers",
    "list_examples": "spec",
    "load_example": "spec",
    "load_spec": "spec",
    "measure_seen": "formula.seen",
    "model_layers": "stages",
    "pretrained_info": "pretrained",
    "register_unit": "units",
    "register_units_from": "custom",
    "save_hub_settings": "hub",
    "validate": "validate",
}

# バージョンは pyproject.toml の値を使用
try:
    __version__ = metadata.version("ml-modelcontrol")
except metadata.PackageNotFoundError:
    __version__ = "不明"

__all__ = [
    "ARG_NAMES", "GraphModel", "KIND_NAMES", "LICENSE_STATUS_NAMES",
    "LayerError", "ModelLayers", "SpecError", "TEMPLATE_ARGS",
    "UNKNOWN_REASON_NAMES", "UNKNOWN_REASON_STEPS",
    "__version__",
    "adapt_example", "array_values", "build_model",
    "classify_license", "clear_pretrained_cache", "compare_seen",
    "default_spec", "describe_spec_units",
    "describe_units", "dump_spec", "embed_subgraph", "example_args",
    "export_python", "file_weights_info", "gated_error",
    "get_unit", "has_layers", "hub_read_error", "hub_weights_info", "infer",
    "layer_features",
    "list_examples", "load_example",
    "load_spec", "measure_seen", "model_layers",
    "pretrained_info", "register_unit", "register_units_from",
    "save_hub_settings", "validate"
]


class Package(ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        """
        パッケージの属性を書く関数

        infer と validate は, 関数とモジュールの名前が同じ. Python は
        モジュールを読むとパッケージの同じ名前の属性に置くので, 置かせると
        from ml_modelcontrol import validate がモジュールを返してしまう

        Parameters
        ----------
        name: str
            属性の名前
        value: Any
            属性の値

        Returns
        ----------
        None
        """
        # 公開の名前には, 同じ名前のモジュールを置かない
        if name in SOURCES and isinstance(value, ModuleType):
            return
        super(Package, self).__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """
        パッケージの属性を消す関数

        消した公開の名前を __getattr__ が読み直さないように, 一覧からも消す
        (使う側のテストが, 名前の無い古いバージョンを装うのに使う)

        Parameters
        ----------
        name: str
            属性の名前

        Returns
        ----------
        None
        """
        listed = SOURCES.pop(name, None) is not None
        if name in vars(self) or not listed:
            super(Package, self).__delattr__(name)


sys.modules[__name__].__class__ = Package


def __getattr__(name: str) -> Any:
    """
    公開の名前かサブモジュールを, 初めて使うときに読む関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    value: Any
        名前の値

    Raises
    ----------
    AttributeError
        公開の名前でもサブモジュールでもない場合
    """
    if name in SOURCES:
        module = import_module(f"{__name__}.{SOURCES[name]}")
        value = getattr(module, name)
        globals()[name] = value
    elif find_spec(f"{__name__}.{name}") is not None:
        value = import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"{__name__} に {name} という名前はありません。")

    return value


def __dir__() -> list[str]:
    """
    読み込み済みの名前と公開の名前を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: list[str]
        名前の一覧
    """
    names = sorted(set(SOURCES) | set(globals()))

    return names
