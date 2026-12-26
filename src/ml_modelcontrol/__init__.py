from importlib import metadata

from ml_modelcontrol.custom import register_units_from
from ml_modelcontrol.export import export_python
from ml_modelcontrol.infer import infer
from ml_modelcontrol.model import GraphModel, SpecError, build_model
from ml_modelcontrol.pretrained import (
    LICENSE_STATUS_NAMES, UNKNOWN_REASON_NAMES, UNKNOWN_REASON_STEPS,
    classify_license, clear_pretrained_cache, file_weights_info,
    hub_weights_info, pretrained_info
)
from ml_modelcontrol.registry import describe_units, get_unit
from ml_modelcontrol.spec import (
    dump_spec, embed_subgraph, list_examples, load_example, load_spec
)
from ml_modelcontrol.templates import (
    ARG_NAMES, TEMPLATE_ARGS, adapt_example, array_values, example_args
)
from ml_modelcontrol.units import register_unit
from ml_modelcontrol.validate import describe_spec_units, validate

# バージョンは pyproject.toml の値を使用
try:
    __version__ = metadata.version("ml-modelcontrol")
except metadata.PackageNotFoundError:
    __version__ = "不明"

__all__ = [
    "ARG_NAMES", "GraphModel", "LICENSE_STATUS_NAMES", "SpecError",
    "TEMPLATE_ARGS", "UNKNOWN_REASON_NAMES", "UNKNOWN_REASON_STEPS",
    "__version__",
    "adapt_example", "array_values", "build_model",
    "classify_license", "clear_pretrained_cache", "describe_spec_units",
    "describe_units", "dump_spec", "embed_subgraph", "example_args",
    "export_python", "file_weights_info",
    "get_unit", "hub_weights_info", "infer", "list_examples", "load_example",
    "load_spec",
    "pretrained_info", "register_unit", "register_units_from", "validate"
]
