import copy
import json
import keyword
import re
from pathlib import Path
from typing import Any, Optional, Union

import yaml

from ml_modelcontrol.sentence import end_sentence

# このライブラリが読める定義のバージョン
FORMAT_VERSION = 4

# ノードで書いた定義の, 最も新しいバージョン (4 は式でつないだモデルだけ)
NODE_FORMAT_VERSION = 3

# 定義の一番上, 入力, ノードで書ける項目
GRAPH_KEYS = {
    "format_version", "name", "description", "inputs", "nodes", "outputs",
    "subgraphs", "ui"
}
INPUT_KEYS = {"shape", "dtype", "fill", "description", "ui"}
# バージョン 2 で足したノードの項目 (パラメータの状態)
STATE_KEYS = ("train", "eval_mode", "zero_init", "weights", "share")
NODE_KEYS = {
    "unit", "params", "forward_params", "inputs", "description", "ui",
    *STATE_KEYS
}

# 式でつないだモデルの定義 (バージョン 4) の一番上に書ける項目. nodes の代わり
# に formula を書く (項目の意味は formula/check.py)
FORMULA_KEYS = {
    "format_version", "name", "description", "formula", "inputs", "models",
    "fixed", "values", "loops", "needs", "outputs", "ui"
}


# 定義の部分モデルを部品として使う名前の頭 (sub.block など)
SUBGRAPH_PREFIX = "sub."


# YAML 1.2 の書き方の数 (1e-5 など) も数として読む読み込み方
class SpecLoader(yaml.SafeLoader):
    pass


SpecLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^[-+]?(?:[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
        r"|[0-9][0-9_]*[eE][-+]?[0-9]+|\.[0-9_]+(?:[eE][-+]?[0-9]+)?"
        r"|\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+0123456789.")
)


# 入れ子が深すぎて読めない定義のエラーメッセージ
DEEP_MESSAGE = (
    "定義の入れ子が深すぎます (引数の部品は 10 段まで)。"
)


def load_spec(source: Union[str, Path, dict]) -> dict:
    """
    モデルの定義を読み込む関数

    読み込みとバージョンの変換だけをし, 定義のエラーは確かめない (確かめる
    のは validate)

    Parameters
    ----------
    source: Union[str, Path, dict]
        YAML か JSON のファイルのパス, または読み込み済みの辞書

    Returns
    ----------
    spec: dict
        モデルの定義 (バージョンを今のバージョンに直したもの)

    Raises
    ----------
    ValueError
        YAML か JSON として読めない場合, 辞書でない場合, format_version が
        ライブラリより新しい場合など
    OSError
        ファイルが無い場合など, ファイルを読めない場合
    """
    # 辞書はそのまま, ファイルは拡張子で JSON と YAML を読み分け
    # (入れ子が深すぎて写せない辞書と読めないファイルはエラー)
    if isinstance(source, dict):
        try:
            spec = copy.deepcopy(source)
        except RecursionError as error:
            raise ValueError(DEEP_MESSAGE) from error
    else:
        # パスの代わりに YAML の文字を渡した場合の案内
        if isinstance(source, str) and not Path(source).exists() and (
            "\n" in source or ": " in source
        ):
            raise ValueError(
                "ファイルのパスではなく YAML の文字のようです。"
                "yaml.safe_load で辞書にしてから渡してください。"
            )
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        try:
            if path.suffix == ".json":
                spec = json.loads(text)
            else:
                spec = yaml.load(text, Loader=SpecLoader)
        except (yaml.YAMLError, json.JSONDecodeError) as error:
            raise ValueError(
                f"{path} を読めません: "
                + end_sentence(str(error) or type(error).__name__)
            ) from error
        except RecursionError as error:
            raise ValueError(f"{path} を読めません: {DEEP_MESSAGE}") from error
    if not isinstance(spec, dict):
        raise ValueError("モデルの定義は辞書 (YAML のマップ) にしてください。")
    spec = migrate(spec)

    return spec


def migrate(spec: dict) -> dict:
    """
    古いバージョンの定義を今のバージョンに直す関数

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    spec: dict
        今のバージョンの定義 (ノードで書いた定義は 3, 式でつないだ定義は 4)

    Raises
    ----------
    ValueError
        ライブラリより新しいバージョンの場合
    """
    # バージョンの無い定義はバージョン 1 として扱い (バージョンを書く前の形), 新しいバージョンはエラー
    version = spec.get("format_version", 1)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError(f"format_version は整数にしてください: {version!r}。")
    if version < 1:
        raise ValueError(f"format_version は 1 以上にしてください: {version}。")
    if version > FORMAT_VERSION:
        raise ValueError(
            f"format_version {version} の定義は、このライブラリ (format_version "
            f"{FORMAT_VERSION} まで対応) では読めません。ライブラリを更新"
            "してください。"
        )

    # バージョン 1 の定義にバージョン 2 の項目, バージョン 2 までの定義に
    # バージョン 3 の項目 (部品の引数), バージョン 3 までの定義にバージョン 4
    # の項目 (式) があればエラー (バージョンを書かない定義もバージョン 1)
    for needed, places in (
        (2, state_places(spec)), (3, unit_places(spec)),
        (4, ["formula"] if is_formula(spec) else [])
    ):
        if version < needed and places:
            raise ValueError(
                f"format_version {version} の定義に、format_version "
                f"{needed} で加わった項目 ({'、'.join(places[:5])}) が"
                "あります。format_version: "
                f"{max(needed, lowest_version(spec))} にしてください。"
            )
    spec["format_version"] = (
        FORMAT_VERSION if is_formula(spec) else NODE_FORMAT_VERSION
    )

    return spec


def state_places(spec: dict) -> list[str]:
    """
    定義の中のバージョン 2 の項目 (パラメータの状態) の場所を返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義 (部分モデルの中も見る)

    Returns
    ----------
    places: list[str]
        nodes.fc.train や subgraphs.block.nodes.fc.share のような場所
    """
    # 本体と部分モデルのノードごとに, バージョン 2 の項目を集約
    graphs = [("", spec)]
    subgraphs = spec.get("subgraphs")
    if isinstance(subgraphs, dict):
        graphs += [
            (f"subgraphs.{name}.", sub) for name, sub in subgraphs.items()
        ]
    places = []
    for head, graph in graphs:
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if not isinstance(nodes, dict):
            continue
        for name, node in nodes.items():
            if not isinstance(node, dict):
                continue
            places += [
                f"{head}nodes.{name}.{key}" for key in STATE_KEYS
                if key in node
            ]

    return places


def unit_places(spec: dict) -> list[str]:
    """
    定義の中のバージョン 3 の項目 (引数に書いた部品) の場所を返す関数

    ノードの params の値のうち unit を持つ辞書 ({unit: ..., params: ...})
    を集める. バージョン 2 までの引数の値は JSON の値 (数, 文字, 真偽値, null と
    そのリスト) だけで, 辞書は書けない (unit の無い辞書は確認でエラー)

    Parameters
    ----------
    spec: dict
        モデルの定義 (部分モデルの中も見る)

    Returns
    ----------
    places: list[str]
        nodes.enc.params.encoder_layer のような場所
    """
    # 本体と部分モデルのノードごとに, 辞書の引数の値を集約
    graphs = [("", spec)]
    subgraphs = spec.get("subgraphs")
    if isinstance(subgraphs, dict):
        graphs += [
            (f"subgraphs.{name}.", sub) for name, sub in subgraphs.items()
        ]
    places = []
    for head, graph in graphs:
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if not isinstance(nodes, dict):
            continue
        for name, node in nodes.items():
            params = node.get("params") if isinstance(node, dict) else None
            if not isinstance(params, dict):
                continue
            places += [
                f"{head}nodes.{name}.params.{key}"
                for key, value in params.items()
                if isinstance(value, dict) and "unit" in value
            ]

    return places


def is_formula(spec: Any) -> bool:
    """
    式でつないだモデルの定義 (バージョン 4) かを返す関数

    Parameters
    ----------
    spec: Any
        モデルの定義

    Returns
    ----------
    formula: bool
        計算する式 (formula) が書いてあれば True
    """
    formula = isinstance(spec, dict) and "formula" in spec

    return formula


def refuse_formula(spec: dict, action: str) -> None:
    """
    ノードで書いた定義だけを扱う所で, 式でつないだモデルの定義を断る関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    action: str
        できないこと (「書き出せません」など, 文の終わり)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        式でつないだモデルの定義の場合
    """
    if is_formula(spec):
        raise ValueError(f"式でつないだモデルの定義 (formula) は、{action}。")


def lowest_version(spec: dict) -> int:
    """
    定義を書ける最も低いバージョンを返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    version: int
        計算する式を書いていれば 4, バージョン 3 の項目 (引数に書いた部品) を
        使えば 3, バージョン 2 の項目 (パラメータの状態) を使えば 2, どれも
        使わなければ 1
    """
    if is_formula(spec):
        version = 4
    elif unit_places(spec):
        version = 3
    elif state_places(spec):
        version = 2
    else:
        version = 1

    return version


def dump_spec(spec: dict, path: Optional[Union[str, Path]] = None) -> str:
    """
    モデルの定義を YAML か JSON の文字にし, パスがあれば保存する関数

    一番上の項目は決まった順に並べ, ノードは書いた順のまま残す. バージョンは
    書ける最も低いバージョンにする (バージョン 2 とバージョン 3 の項目を使わなければ 1)

    Parameters
    ----------
    spec: dict
        モデルの定義
    path: Optional[Union[str, Path]] = None
        保存先 (.json なら JSON, それ以外は YAML), None なら保存しない

    Returns
    ----------
    text: str
        保存した文字
    """
    # バージョンは書ける最も低いバージョン (バージョン 2 とバージョン 3 の項目を使わなければ, バージョン 1 だけを
    # 読む古いライブラリでも読めるように 1)
    spec = dict(spec)
    spec["format_version"] = lowest_version(spec)

    # 一番上の項目とノードの項目の順をそろえ (部分モデルの中も),
    # 拡張子に合わせて書き出し
    ordered = order_graph(spec)
    if isinstance(ordered.get("subgraphs"), dict):
        ordered["subgraphs"] = {
            name: order_graph(sub) if isinstance(sub, dict) else sub
            for name, sub in ordered["subgraphs"].items()
        }
    is_json = path is not None and Path(path).suffix == ".json"
    if is_json:
        text = json.dumps(ordered, ensure_ascii=False, indent=2) + "\n"
    else:
        text = yaml.safe_dump(
            ordered, allow_unicode=True, sort_keys=False,
            default_flow_style=None
        )
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")

    return text


def order_graph(spec: dict) -> dict:
    """
    定義の一番上の項目とノードの項目を決まった順に並べる関数

    知らない項目は後ろに置き, ノードは書いた順のまま残す

    Parameters
    ----------
    spec: dict
        モデルの定義 (本体か部分モデル)

    Returns
    ----------
    ordered: dict
        並べた定義
    """
    # 一番上の項目の順の整列 (知らない項目は後ろ)
    order = [
        "format_version", "name", "description", "formula", "inputs",
        "models", "fixed", "values", "loops", "nodes", "needs", "outputs",
        "subgraphs", "ui"
    ]
    ordered = {key: spec[key] for key in order if key in spec}
    ordered.update({
        key: value for key, value in spec.items() if key not in ordered
    })

    # ノードの項目の順の整列
    node_order = [
        "unit", "description", "params", "forward_params", "inputs",
        *STATE_KEYS, "ui"
    ]
    if isinstance(ordered.get("nodes"), dict):
        ordered["nodes"] = {
            name: (
                {
                    **{key: node[key] for key in node_order if key in node},
                    **{
                        key: value for key, value in node.items()
                        if key not in node_order
                    }
                } if isinstance(node, dict) else node
            )
            for name, node in ordered["nodes"].items()
        }

    return ordered


def embed_subgraph(
    spec: Union[str, Path, dict], name: str,
    source: Union[str, Path, dict], replace: bool = False
) -> dict:
    """
    別のモデルの定義を, 部分モデルとして定義の中に写す関数

    コピーする定義の部分モデルも同じ名前のまま一緒に写す. 写した後は, ノードの
    unit に sub.<name> と書いて使う. 部分モデルの部品は引数を持たず, 定義の
    入力が全て必須の入力ポートに, 出力が出力ポートになる. 同じ部分モデルを
    何度使っても, 重みはノードごとに別になる

    Parameters
    ----------
    spec: Union[str, Path, dict]
        コピー先のモデルの定義, またはそのファイルのパス
    name: str
        部分モデルの名前
    source: Union[str, Path, dict]
        写すモデルの定義, またはそのファイルのパス
    replace: bool = False
        同じ名前の部分モデルがある場合に置き換えるか (元の定義を直した後の
        コピーし直し). コピーする定義の中の部分モデルも, 同じ名前のものを置き換える

    Returns
    ----------
    spec: dict
        部分モデルを加えた定義 (渡した辞書は変えない)

    Raises
    ----------
    ValueError
        名前が規則に合わない場合, 中身の違う同じ名前の部分モデルが既にある
        場合, どちらかが式でつないだモデルの定義の場合
    """
    # 名前の確認と, コピー先とコピーする定義の読み込み
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) or (
        keyword.iskeyword(name)
    ):
        raise ValueError(
            f"部分モデルの名前 {name!r} は、英字か _ で始まり英数字と _ だけ"
            "からなる名前 (予約語を除く) にしてください。"
        )
    target = load_spec(spec)
    copied = load_spec(source)
    for graph in (target, copied):
        refuse_formula(graph, "部分モデルを持てず、部分モデルにもできません")
    if not isinstance(source, dict):
        absolute_weights(copied, Path(source).parent)
    subgraphs = target.get("subgraphs")
    nested = copied.pop("subgraphs", None)
    subgraphs = {} if subgraphs is None else subgraphs
    nested = {} if nested is None else nested
    if not isinstance(subgraphs, dict) or not isinstance(nested, dict):
        raise ValueError(
            "subgraphs は部分モデルの名前と定義の辞書にしてください。"
        )
    subgraphs = dict(subgraphs)

    # コピーする定義の部分モデル (同じ名前で中身が同じものは 1 つにまとめる) と,
    # バージョンと部分モデルを除いた本体
    copied.pop("format_version", None)
    if name in nested:
        raise ValueError(
            f"コピーする定義の中に同じ名前の部分モデル {name} があるので、別の名前に"
            "してください。"
        )
    for key, value in nested.items():
        if key in subgraphs and subgraphs[key] != value and not replace:
            raise ValueError(
                f"コピーする定義の部分モデル {key} と同じ名前で中身の違う部分モデルが"
                "既にあります。"
            )
        subgraphs[key] = copy.deepcopy(value)
    if name in subgraphs and subgraphs[name] != copied and not replace:
        raise ValueError(
            f"部分モデル {name} は既にあり、中身が違います。別の名前にするか、"
            "replace=True で置き換えてください。"
        )
    subgraphs[name] = copied
    target["subgraphs"] = subgraphs

    return target


def absolute_weights(spec: dict, base_dir: Path) -> None:
    """
    定義の外部の重みの相対のパスを, 元のディレクトリからの絶対のパスに
    直す関数

    別のディレクトリの定義を写すと, 相対のパスの元 (コピー先の定義の
    ディレクトリ) が変わるため

    Parameters
    ----------
    spec: dict
        モデルの定義 (部分モデルの中も直す. その場で書き換える)
    base_dir: Path
        元の定義のファイルのディレクトリ

    Returns
    ----------
    None
    """
    # 本体と部分モデルのノードの weights.path の書き換え
    graphs = [spec]
    subgraphs = spec.get("subgraphs")
    if isinstance(subgraphs, dict):
        graphs += list(subgraphs.values())
    for graph in graphs:
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        for node in (nodes if isinstance(nodes, dict) else {}).values():
            weights = node.get("weights") if isinstance(node, dict) else None
            path = weights.get("path") if isinstance(weights, dict) else None
            if isinstance(path, str) and path and not (
                Path(path).expanduser().is_absolute()
            ):
                weights["path"] = str((base_dir / path).resolve())


def parse_ref(ref: str) -> tuple[str, Optional[str]]:
    """
    入力元の文字を, 名前とポートの名前に分ける関数

    Parameters
    ----------
    ref: str
        「名前」か「名前:ポートの名前」

    Returns
    ----------
    name: str
        入力かノードの名前
    port: Optional[str]
        出力ポートの名前, 書いていない場合は None
    """
    # : で 1 回だけ分割
    name, _, port = ref.partition(":")
    port_name = port if port else None

    return name, port_name


def node_inputs(node: dict) -> Any:
    """
    ノードの inputs を, 書いていない場合は空の辞書にして返す関数

    Parameters
    ----------
    node: dict
        ノードの定義

    Returns
    ----------
    inputs: Any
        ポートの名前と入力元の辞書, 省略形の場合は文字
    """
    inputs = node.get("inputs", {})
    if inputs is None:
        inputs = {}

    return inputs


# 同梱した例のモデルの定義を置く場所
EXAMPLES_DIR = Path(__file__).parent / "examples"


def list_examples() -> list[dict]:
    """
    同梱した例のモデルの定義の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    examples: list[dict]
        名前 (ファイル名から拡張子を除いたもの) と説明
    """
    # 例のファイルごとに名前と説明を取り出し
    examples = []
    for path in sorted(EXAMPLES_DIR.glob("*.yaml")):
        spec = load_spec(path)
        examples.append({
            "name": path.stem, "description": spec.get("description", "")
        })

    return examples


def load_example(name: str) -> dict:
    """
    同梱した例のモデルの定義を読み込む関数

    Parameters
    ----------
    name: str
        例の名前 (list_examples の name)

    Returns
    ----------
    spec: dict
        モデルの定義

    Raises
    ----------
    KeyError
        例が無い場合
    """
    # 一覧にある名前だけを受け付け (パスとして解釈しない)
    names = {path.stem: path for path in EXAMPLES_DIR.glob("*.yaml")}
    if name not in names:
        raise KeyError(f"例 {name} はありません。")
    spec = load_spec(names[name])

    return spec
