import contextvars
import difflib
import keyword
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from torch import nn

from ml_modelcontrol.pretrained import WEIGHT_OVERRIDE_PARAMS, valid_hub_id
from ml_modelcontrol.registry import (
    REGISTRY, ParamSpec, PortSpec, UnitSpec, get_unit, unregistered_message
)
from ml_modelcontrol.sentence import end_sentence
from ml_modelcontrol.spec import (
    GRAPH_KEYS, INPUT_KEYS, NODE_KEYS, SUBGRAPH_PREFIX, is_formula,
    load_spec, node_inputs, parse_ref
)

# 入力, ノード, 出力の名前の形
NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# ノードに使えない名前 (組み立てたモデルの部品の入れ物の属性と重なるもの)
RESERVED_NAMES = set(dir(nn.ModuleDict()))

# 書き出す Python のコードで使う名前 (ノードと入力に付けると書き出せない)
EXPORT_NAMES = {"self", "torch", "nn", "ops", "result", "_pick"}

# 複数の入力をまとめる演算 (入力元が 1 つだけなら注意)
COMBINING_UNITS = {"op.Add", "op.Multiply", "op.Concat", "op.Stack"}

# 統計を持つ正規化の部品の名前の頭 (凍結しても統計は動くので注意)
NORM_STATS_PREFIXES = (
    "nn.BatchNorm", "nn.SyncBatchNorm", "complex.BatchNorm"
)

# ノードのパラメータの状態の項目 (定義のバージョン 2. 名前の一覧は
# spec.STATE_KEYS) の意味
#   train: false で凍結 (部分モデルのノードなら中の全て)
#   eval_mode: true で BatchNorm の統計と Dropout を評価モードのまま固定
#     (凍結とは別に選ぶ)
#   zero_init: true か, パラメータの名前のリストで 0 に初期化 (足した枝の
#     最後の層などに使う)
#   weights: 外部の重みの読み込み (項目は下の WEIGHTS_KEYS)
#   share: ノードの名前ならノード全体, {weight: embed.weight} のような辞書
#     ならパラメータごとの共有
# 別の部品を受け取る引数 (定義のバージョン 3. 部品の一覧での種類は unit)
# には {unit: 部品の名前, params: 引数} を書く. その部品は __init__ で
# 作って渡すだけで, 入力ポートにはならない

# 外部の重みの項目, 出どころの項目, キーの付け替えの書き方の項目
#   出どころは次のどれか 1 つ
#     path: 手元のファイル (定義のディレクトリか, 読んでよいディレクトリの
#       中). license には使う人が書いたライセンス (複数はカンマで区切る)
#     hub と file: Hugging Face の保存場所とファイル. revision でバージョン
#     unit と params: 学習済みの重みを読む部品を作り, その重みを使う
#   state_key: state_dict を包む辞書から取り出すキー
#   remap: キーの付け替えのリスト (上から見て最初に当たった 1 つを使う).
#     {from, to} はキーの先頭の置き換え, {pattern, to, offset} は正規表現
#     の置き換えで, offset は番号をずらす数 (番号をずらす場合だけ使う)
#   strict: 形の違う重みかファイルに無い重みがあれば止めるか (既定は真)
WEIGHTS_KEYS = {
    "path", "hub", "file", "revision", "unit", "params", "state_key",
    "remap", "strict", "license"
}
WEIGHTS_SOURCES = ("path", "hub", "unit")
REMAP_PREFIX_KEYS = {"from", "to"}
REMAP_PATTERN_KEYS = {"pattern", "to", "offset"}

# ノード全体を共有するノードに書けない項目 (元のノードに従うもの)
SHARED_SETTINGS = ("train", "eval_mode", "zero_init", "weights")

# 入力の例に使える型と, 値の作り方
DTYPES = {
    "float32", "float64", "float16", "bfloat16", "int64", "int32", "bool",
    "complex64"
}
FILLS = {"zeros", "ones", "arange"}


@dataclass
class Issue:
    # エラーか注意か, 決まった英字の識別子, 説明, ノードの名前 (定義全体と
    # 部分モデルの中なら None), 場所 (params.out_features など)
    severity: str
    code: str
    message: str
    node: Optional[str] = None
    location: Optional[str] = None

    # 部分モデルの中のエラーの場合の部分モデルの名前 (node は None で,
    # location は subgraphs.<名前>.nodes.<ノード>.<場所> のような全体の場所)
    subgraph: Optional[str] = None


@dataclass
class Analysis:
    # エラーと注意, 計算の順, ノードごとのポートの入力元 (名前とポートの名前の組)
    issues: list[Issue] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    connections: dict[str, dict[str, list[tuple[str, Optional[str]]]]] = (
        field(default_factory=dict)
    )
    units: dict[str, UnitSpec] = field(default_factory=dict)

    # エラーの無い部分モデルの, 名前ごとの定義と解析 (入れ子のものも含む)
    subgraphs: dict[str, tuple[dict, "Analysis"]] = field(
        default_factory=dict
    )

    # 共有するノードの名前ごとの, 共有元のノードの名前
    shares: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """
        エラーが無いかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        ok: bool
            エラー (severity が error のもの) が無ければ True
        """
        ok = not any(issue.severity == "error" for issue in self.issues)

        return ok


def validate(spec: Union[str, Path, dict]) -> list[dict]:
    """
    モデルの定義を確かめ, 全てのエラーと注意を返す関数

    ネットワークは使わない. 最初のエラーで止めず, ノードごとの結果を返す.
    読み込めない定義 (ファイルが無い, YAML のエラー, 新しいバージョンなど)
    も例外にせず, code が invalid_spec の 1 件のエラーとして返す

    Parameters
    ----------
    spec: Union[str, Path, dict]
        モデルの定義, またはその YAML か JSON のファイルのパス

    Returns
    ----------
    issues: list[dict]
        severity, code, message, node, location, subgraph を持つ辞書の
        リスト. severity は error か warning, code は missing_param の
        ような決まった英字の識別子, location は params.out_features の
        ようなエラーの場所. node はエラーのあるノードの名前で, 定義全体の
        エラーでは None. 部分モデルの中のエラーでは, node が None で,
        subgraph に部分モデルの名前が入る
    """
    # 読み込めない定義 (形のエラー, 新しいバージョン) は 1 件のエラー
    try:
        loaded = load_spec(spec)
    except (ValueError, OSError) as error:
        message = end_sentence(str(error) or type(error).__name__)
        issues = [asdict(Issue("error", "invalid_spec", message))]
        return issues
    issues = [asdict(issue) for issue in analyze(loaded).issues]

    return issues


# 確かめている定義の部分モデルの部品を引くもの (analyze の中だけで設定)
LOCAL_UNITS: contextvars.ContextVar[Optional["Subgraphs"]] = (
    contextvars.ContextVar("LOCAL_UNITS", default=None)
)


def analyze(spec: dict) -> Analysis:
    """
    モデルの定義を確かめ, 組み立てに使う計算の順と入力元を求める関数

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    analysis: Analysis
        エラーと注意, 計算の順, 入力元
    """
    # 式でつないだモデルは, 書き方が違うので別に確認 (確認の側がこのモジュール
    # を使うので, 使うときに読む)
    if is_formula(spec):
        from ml_modelcontrol.formula.check import analyze_formula

        return analyze_formula(spec)

    # 部分モデルを先に全て確認 (使われないものも), 本体を確認
    issues: list[Issue] = []
    subgraphs = Subgraphs(spec.get("subgraphs"), issues)
    token = LOCAL_UNITS.set(subgraphs)
    try:
        subgraphs.check_all()
        analysis = analyze_graph(spec, issues, top=True)
        check_unused_subgraphs(spec, analysis, subgraphs)
    finally:
        LOCAL_UNITS.reset(token)
    analysis.subgraphs = subgraphs.done

    return analysis


def analyze_graph(spec: dict, issues: list[Issue], top: bool) -> Analysis:
    """
    1 つの定義 (本体か部分モデル) を確かめる関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    issues: list[Issue]
        エラーと注意を加えるリスト (本体の解析の issues になる)
    top: bool
        本体か (部分モデルは format_version と subgraphs を書けず, 入力の
        shape が無くても注意しない)

    Returns
    ----------
    analysis: Analysis
        エラーと注意, 計算の順, 入力元
    """
    # 一番上の項目, 入力, ノード, 出力の順に確認
    analysis = Analysis(issues=issues)
    keys = GRAPH_KEYS if top else GRAPH_KEYS - {
        "format_version", "subgraphs"
    }
    for key in spec:
        if key not in keys:
            issues.append(Issue(
                "error", "unknown_key", f"不明な項目 {key} があります"
                + ("。" if top else " (部分モデルの中には書けません)。"),
                location=key
            ))
    input_names = check_inputs(spec.get("inputs"), issues, need_shape=top)
    nodes = spec.get("nodes")
    if isinstance(nodes, dict) and not nodes or nodes is None:
        issues.append(Issue(
            "error", "no_nodes", "nodes に 1 つ以上のノードを書いてください。",
            location="nodes"
        ))
        nodes = {}
    elif not isinstance(nodes, dict):
        issues.append(Issue(
            "error", "invalid_nodes",
            "nodes はノードの名前と定義の辞書にしてください (リストではなく)。",
            location="nodes"
        ))
        nodes = {}
    for name, node in nodes.items():
        check_node(str(name), node, input_names, nodes, analysis)
    check_outputs(spec.get("outputs"), input_names, nodes, analysis)

    # 計算の順 (循環があればそのノードはエラー) と, 使われないものの確認
    analysis.order = topological_order(nodes, analysis)
    check_unused(spec, input_names, nodes, analysis)

    return analysis


def check_name(
    name: Any, kind: str, issues: list[Issue], node: bool,
    location: Optional[str] = None
) -> bool:
    """
    入力, ノード, 出力の名前が規則に合うかを確かめる関数

    Parameters
    ----------
    name: Any
        名前
    kind: str
        エラーの説明に使う種類 (入力, ノード, 出力)
    issues: list[Issue]
        エラーを加えるリスト
    node: bool
        ノードの名前か (組み立てたモデルの部品の入れ物の属性と同じ名前を禁止)
    location: Optional[str] = None
        エラーの場所 (inputs.x など)

    Returns
    ----------
    valid: bool
        規則に合う場合は True
    """
    # 識別子の形, 予約語, 組み立てたモデルの属性との重なりの確認
    valid = (
        isinstance(name, str) and bool(NAME_PATTERN.match(name))
        and not keyword.iskeyword(name)
    )
    if not valid:
        issues.append(Issue(
            "error", "invalid_name",
            f"{kind}の名前 {name!r} は、英字か _ で始まり英数字と _ だけからなる"
            "名前 (予約語を除く) にしてください。",
            node=str(name) if node else None, location=location
        ))
    elif node and name in RESERVED_NAMES:
        valid = False
        issues.append(Issue(
            "error", "reserved_name",
            f"ノードの名前 {name} は組み立てたモデルの属性と重なるので使えません。",
            node=name
        ))
    elif name in EXPORT_NAMES:
        issues.append(Issue(
            "warning", "export_name",
            f"{kind}の名前 {name} は書き出す Python のコードで使う名前と重なる"
            "ので、コードを書き出せません (組み立てと形の推定はできます)。",
            node=str(name) if node else None, location=location
        ))

    return valid


def check_inputs(
    inputs: Any, issues: list[Issue], need_shape: bool = True
) -> list[str]:
    """
    モデルの入力の定義を確かめる関数

    Parameters
    ----------
    inputs: Any
        定義の inputs
    issues: list[Issue]
        エラーと注意を加えるリスト
    need_shape: bool = True
        shape が無い場合に注意するか (部分モデルでは形は前のノードから
        決まるので注意しない)

    Returns
    ----------
    names: list[str]
        入力の名前 (書いた順)
    """
    # 1 つ以上の入力の辞書
    if not isinstance(inputs, dict) or not inputs:
        issues.append(Issue(
            "error", "no_inputs", "inputs に 1 つ以上の入力を書いてください。",
            location="inputs"
        ))
        return []

    # 入力ごとに名前, 項目, 形, 型, 値の作り方を確認
    names = []
    for name, value in inputs.items():
        check_name(
            name, "入力", issues, node=False, location=f"inputs.{name}"
        )
        names.append(str(name))
        value = value if value is not None else {}
        if not isinstance(value, dict):
            issues.append(Issue(
                "error", "invalid_input",
                f"入力 {name} は shape などがある辞書にしてください。",
                location=f"inputs.{name}"
            ))
            continue
        for key in value:
            if key not in INPUT_KEYS:
                issues.append(Issue(
                    "error", "unknown_key",
                    f"入力 {name} に不明な項目 {key} があります。",
                    location=f"inputs.{name}.{key}"
                ))
        shape = value.get("shape")
        if shape is None and need_shape:
            issues.append(Issue(
                "warning", "no_shape",
                f"入力 {name} に shape が無いので、形を推定できません。",
                location=f"inputs.{name}.shape"
            ))
        elif shape is not None and (not isinstance(shape, list) or not all(
            isinstance(size, int) and not isinstance(size, bool) and size >= 0
            for size in shape
        )):
            issues.append(Issue(
                "error", "invalid_shape",
                f"入力 {name} の shape は 0 以上の整数のリストにしてください: "
                f"{shape!r}。",
                location=f"inputs.{name}.shape"
            ))
        dtype = value.get("dtype", "float32")
        if not isinstance(dtype, str) or dtype not in DTYPES:
            issues.append(Issue(
                "error", "invalid_dtype",
                f"入力 {name} の dtype は {sorted(DTYPES)} のどれかにしてください。",
                location=f"inputs.{name}.dtype"
            ))
        fill = value.get("fill", "zeros")
        if not isinstance(fill, str) or fill not in FILLS:
            issues.append(Issue(
                "error", "invalid_fill",
                f"入力 {name} の fill は {sorted(FILLS)} のどれかにしてください。",
                location=f"inputs.{name}.fill"
            ))

    return names


def is_json_value(value: Any, depth: int = 0) -> bool:
    """
    値が JSON の値 (数, 文字, 真偽値, None と, それらのリスト) かを返す関数

    Parameters
    ----------
    value: Any
        値
    depth: int = 0
        リストの入れ子の深さ (深すぎるものと, YAML の &a と *a の循環は
        JSON の値でないものとする)

    Returns
    ----------
    plain: bool
        JSON の値なら True
    """
    # リストは中の値も確認, 無限大と非数は JSON に書けないので不可
    if isinstance(value, list):
        plain = depth < 100 and all(
            is_json_value(item, depth + 1) for item in value
        )
    elif isinstance(value, float):
        plain = math.isfinite(value)
    else:
        plain = value is None or isinstance(value, (bool, int, str))

    return plain


# 値の種類の名前 (エラーメッセージに使う)
TYPE_NAMES = {
    "int": "整数", "float": "数", "bool": "真偽値", "str": "文字列",
    "list": "リスト", "null": "null"
}


def matches_types(value: Any, types: list) -> bool:
    """
    値が, 受け取れる種類のどれかに合うかを返す関数

    Parameters
    ----------
    value: Any
        値 (None は呼び出し側で除く)
    types: list
        int, float, bool, str, list, null の並び

    Returns
    ----------
    matched: bool
        どれかに合えば True (整数は数としても可)
    """
    is_bool = isinstance(value, bool)
    checks = {
        "int": isinstance(value, int) and not is_bool,
        "float": isinstance(value, (int, float)) and not is_bool,
        "bool": is_bool,
        "str": isinstance(value, str),
        "list": isinstance(value, list),
        "null": value is None
    }
    matched = any(checks.get(item, True) for item in types)

    return matched


def check_value(param: ParamSpec, value: Any) -> Optional[str]:
    """
    引数の値が種類と範囲に合うかを確かめる関数

    Parameters
    ----------
    param: ParamSpec
        引数の定義
    value: Any
        値

    Returns
    ----------
    message: Optional[str]
        合わない場合の説明, 合う場合は None
    """
    # 種類 (None は省略の意味で常に可) と, 範囲と選択肢の確認
    message = None
    if value is None:
        return message
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if param.kind == "int" and (not isinstance(value, int) or isinstance(
        value, bool
    )):
        message = f"{param.name} は整数にしてください (今は {value!r})。"
    elif param.kind == "float" and not is_number:
        message = f"{param.name} は数にしてください (今は {value!r})。"
    elif param.kind == "bool" and not isinstance(value, bool):
        message = f"{param.name} は true か false にしてください (今は {value!r})。"
    elif param.kind == "str" and not isinstance(value, str):
        message = f"{param.name} は文字列にしてください (今は {value!r})。"
    elif param.kind == "list" and not isinstance(value, list):
        message = f"{param.name} はリストにしてください (今は {value!r})。"
    elif is_number and param.minimum is not None and value < param.minimum:
        message = f"{param.name} は {param.minimum} 以上にしてください (今は {value})。"
    elif is_number and param.maximum is not None and value > param.maximum:
        message = f"{param.name} は {param.maximum} 以下にしてください (今は {value})。"
    elif param.kind == "any" and param.types and not matches_types(
        value, param.types
    ):
        names = " か ".join(TYPE_NAMES[item] for item in param.types)
        message = f"{param.name} は {names}にしてください (今は {value!r})。"
    elif param.choices is not None and value not in param.choices:
        message = f"{param.name} は {param.choices} のどれかにしてください (今は {value!r})。"

    return message


def check_params(
    name: str, unit: UnitSpec, values: Any, field_name: str,
    specs: list[ParamSpec], issues: list[Issue], depth: int = 0,
    seen: tuple = ()
) -> None:
    """
    ノードの params か forward_params を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    unit: UnitSpec
        ノードの部品
    values: Any
        書いた値の辞書
    field_name: str
        params か forward_params
    specs: list[ParamSpec]
        部品の引数の定義
    issues: list[Issue]
        エラーを加えるリスト
    depth: int = 0
        引数に書いた部品の入れ子の深さ (ノードの引数は 0)
    seen: tuple = ()
        たどっている引数の部品の辞書の id (循環を見つけるため)

    Returns
    ----------
    None
    """
    # 辞書であることの確認
    if values is None:
        values = {}
    if not isinstance(values, dict):
        issues.append(Issue(
            "error", "invalid_params", f"{field_name} は辞書にしてください。",
            node=name, location=field_name
        ))
        return

    # 書いた値ごとに, 名前, JSON の値 (部品の引数は部品と引数), 種類と
    # 範囲を確認 (引数に書いた部品の引数の field_name は
    # params.encoder_layer.params のような場所)
    by_name = {param.name: param for param in specs}
    extra = unit.extra_params and field_name != "forward_params"
    for key, value in values.items():
        location = f"{field_name}.{key}"
        if key not in by_name and not extra:
            issues.append(Issue(
                "error", "unknown_param",
                f"{unit.name} に引数 {key} はありません"
                f"{suggest(str(key), list(by_name))} (引数: "
                f"{'、'.join(list(by_name)[:12]) or 'なし'}"
                f"{'、…' if len(by_name) > 12 else ''})。", node=name,
                location=location
            ))
            continue
        # 一覧に無い引数は, Python のキーワード引数として書ける名前だけ
        # (書き出すコードの呼び出しで使うため)
        if key not in by_name and (
            not isinstance(key, str) or not key.isidentifier()
            or keyword.iskeyword(key)
        ):
            issues.append(Issue(
                "error", "invalid_param_name",
                f"引数の名前 {key!r} は、英字か _ で始まる英数字と _ で、"
                "Python の予約語 (class など) 以外にしてください。",
                node=name, location=location
            ))
            continue
        if key in by_name and by_name[key].kind == "unit":
            check_unit_value(
                name, by_name[key], value, location, issues, depth + 1, seen
            )
            continue
        if not is_json_value(value):
            issues.append(Issue(
                "error", "invalid_value",
                f"{key} は数、文字列、真偽値、null か、それらのリストで書いてください。",
                node=name, location=location
            ))
            continue
        message = check_value(by_name[key], value) if key in by_name else None
        if message is not None:
            issues.append(Issue(
                "error", "invalid_value", message, node=name,
                location=location
            ))

    # 必須の引数の不足 (null も不足)
    for param in specs:
        if param.required and values.get(param.name) is None:
            issues.append(Issue(
                "error", "missing_param",
                f"{unit.name} の必須の引数 {param.name} がありません。",
                node=name, location=f"{field_name}.{param.name}"
            ))


# 引数に書く部品の項目と, 入れ子の深さの上限
UNIT_VALUE_KEYS = {"unit", "params"}
MAX_UNIT_DEPTH = 10


def check_unit_value(
    name: str, param: ParamSpec, value: Any, location: str,
    issues: list[Issue], depth: int = 1, seen: tuple = ()
) -> None:
    """
    部品の引数 (種類 unit) に書いた部品と引数を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    param: ParamSpec
        引数の定義
    value: Any
        書いた値 ({unit: 部品の名前, params: 引数} か null)
    location: str
        書いた場所 (params.encoder_layer など)
    issues: list[Issue]
        エラーを加えるリスト
    depth: int = 1
        入れ子の深さ (ノードの引数に書いた部品は 1)
    seen: tuple = ()
        たどっている外側の引数の部品の辞書の id

    Returns
    ----------
    None
    """
    # null は省略 (必須の不足は呼び出し側)
    if value is None:
        return

    # 他の確かめより前に, 深すぎる入れ子と循環 (YAML の &a と *a) をエラーに
    # (中をたどると限りなく続くため)
    if depth > MAX_UNIT_DEPTH or id(value) in seen:
        reason = (
            "が自分自身を含んでいます (循環)" if id(value) in seen
            else f"の入れ子が深すぎます ({MAX_UNIT_DEPTH} 段まで)"
        )
        issues.append(Issue(
            "error", "invalid_value", f"引数の部品{reason}。", node=name,
            location=location
        ))
        return
    seen = (*seen, id(value))

    # 形は unit と params の辞書
    example = (param.suggestions or ["nn.LayerNorm"])[0]
    if not isinstance(value, dict) or not isinstance(
        value.get("unit"), str
    ) or set(value) - UNIT_VALUE_KEYS:
        issues.append(Issue(
            "error", "invalid_value",
            f"{param.name} は部品と引数の辞書 ({{unit: {example}, params: "
            "{...}}) で書いてください。", node=name, location=location
        ))
        return

    # 部品は登録簿の使える部品 (部分モデルと, 学習済みの重みを読む部品は
    # 不可)
    unit_name = value["unit"]
    if unit_name.startswith(SUBGRAPH_PREFIX):
        issues.append(Issue(
            "error", "invalid_value",
            f"{param.name} に部分モデル ({unit_name}) は書けません。引数の"
            "部品は受け取るクラスが決まった形で呼び出すので、登録済みの部品にして"
            "ください。", node=name, location=f"{location}.unit"
        ))
        return
    try:
        unit = get_unit(unit_name)
    except KeyError:
        issues.append(Issue(
            "error", "unknown_unit",
            unregistered_message(
                unit_name, suggest(unit_name, unit_names())
            ), node=name, location=f"{location}.unit"
        ))
        return
    if not unit.available:
        issues.append(Issue(
            "error", "unavailable_unit",
            f"部品 {unit.name} は使えません: {unit.reason}", node=name,
            location=f"{location}.unit"
        ))
        return
    if unit.offline:
        issues.append(Issue(
            "error", "invalid_value",
            f"学習済みの重みを読む部品 {unit.name} は、引数の部品にできません "
            "(ノードにしてください)。", node=name, location=f"{location}.unit"
        ))
        return

    # 部品の引数 (中の部品の引数も同じく) と, 重みを読む引数
    check_params(
        name, unit, value.get("params"), f"{location}.params", unit.params,
        issues, depth, seen
    )
    issues += [
        Issue("error", "unsafe_param", message, node=name,
              location=f"{location}.params.{key}")
        for key, message in override_errors(value.get("params"))
    ]


def inner_units(
    params: Any, depth: int = 0
) -> list[tuple[str, UnitSpec]]:
    """
    ノードの引数に書いた部品を, 中の部品も含めて集める関数

    Parameters
    ----------
    params: Any
        ノードの params (確認済みのもの)
    depth: int = 0
        入れ子の深さ (ノードの引数は 0)

    Returns
    ----------
    units: list[tuple[str, UnitSpec]]
        引数の場所 (encoder_layer, encoder_layer.norm など) と部品の組.
        中の部品を先に並べる
    """
    # 確認済みの引数で辞書の値は, 部品の引数だけ (深さは確認で上限
    # の内だが, 確かめていない定義で限りなくたどらないように止める)
    units: list[tuple[str, UnitSpec]] = []
    if depth >= MAX_UNIT_DEPTH:
        raise ValueError(
            f"引数の部品の入れ子が深すぎます ({MAX_UNIT_DEPTH} 段まで)。"
        )
    if not isinstance(params, dict):
        return units
    for key, value in params.items():
        if isinstance(value, dict) and "unit" in value:
            units += [
                (f"{key}.{place}", unit)
                for place, unit in inner_units(
                    value.get("params"), depth + 1
                )
            ]
            units.append((str(key), get_unit(str(value["unit"]))))

    return units


def check_node(
    name: str, node: Any, input_names: list[str], nodes: dict,
    analysis: Analysis
) -> None:
    """
    1 つのノードの名前, 部品, 引数, 入力元を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    node: Any
        ノードの定義
    input_names: list[str]
        モデルの入力の名前
    nodes: dict
        全てのノードの定義
    analysis: Analysis
        エラーと入力元を加える解析の結果

    Returns
    ----------
    None
    """
    # 名前, 入力との重なり, ノードの形の確認
    issues = analysis.issues
    check_name(name, "ノード", issues, node=True)
    if name in input_names:
        issues.append(Issue(
            "error", "duplicate_name",
            f"ノード {name} は入力と同じ名前です。", node=name
        ))
    if not isinstance(node, dict):
        issues.append(Issue(
            "error", "invalid_node", f"ノード {name} は辞書にしてください。",
            node=name
        ))
        return
    for key in node:
        if key not in NODE_KEYS:
            issues.append(Issue(
                "error", "unknown_key", f"ノードに不明な項目 {key} があります。",
                node=name, location=key
            ))

    # 部品が登録簿にあり, 使えることの確認
    if "unit" not in node:
        issues.append(Issue(
            "error", "missing_unit", f"ノード {name} に unit がありません。",
            node=name, location="unit"
        ))
        return
    unit_name = str(node.get("unit"))
    if unit_name.startswith(SUBGRAPH_PREFIX) and not has_subgraph(unit_name):
        issues.append(Issue(
            "error", "unknown_subgraph",
            f"部分モデル {unit_name[len(SUBGRAPH_PREFIX):]} は定義の "
            f"subgraphs にありません{suggest(unit_name, unit_names())}。",
            node=name, location="unit"
        ))
        return
    try:
        unit = lookup_unit(unit_name)
    except KeyError:
        issues.append(Issue(
            "error", "unknown_unit",
            unregistered_message(
                unit_name, suggest(unit_name, unit_names())
            ), node=name, location="unit"
        ))
        return
    if not unit.available:
        issues.append(Issue(
            "error", "unavailable_unit",
            f"部品 {unit.name} は使えません: {unit.reason}", node=name,
            location="unit"
        ))
        return
    analysis.units[name] = unit

    # Hugging Face のモデルの名前は, ネットワークを使わないので確かめない
    if unit.source == "transformers":
        issues.append(Issue(
            "warning", "unchecked_model",
            "Hugging Face のモデルの名前と設定は、組み立てと形の推定のときに"
            "読み込むまで確認できません。", node=name,
            location="params.model_name"
        ))

    # 引数, 呼び出すときの設定の値, 入力元の確認
    check_params(
        name, unit, node.get("params"), "params", unit.params, issues
    )
    check_params(
        name, unit, node.get("forward_params"), "forward_params",
        unit.forward_params, issues
    )
    check_combination(name, unit, node.get("params"), issues)
    issues += [
        Issue("error", "unsafe_param", message, node=name,
              location=f"params.{key}")
        for key, message in override_errors(node.get("params"))
    ]
    analysis.connections[name] = check_connections(
        name, unit, node_inputs(node), input_names, nodes, issues
    )
    check_state(name, node, unit, nodes, issues)
    analysis.shares[name] = share_sources(node.get("share"))

    # 複数の入力をまとめる演算に 1 つしかつないでいない場合 (つなぎ忘れ)
    if unit.name in COMBINING_UNITS:
        count = sum(
            len(targets)
            for port, targets in analysis.connections[name].items()
            if any(item.name == port and item.variadic for item in unit.inputs)
        )
        if count == 1:
            issues.append(Issue(
                "warning", "single_input",
                f"{unit.name} は複数の入力をまとめる演算ですが、入力元が "
                "1 つだけです (つなぎ忘れでなければ、このノードは不要です)。",
                node=name, location="inputs"
            ))


def check_state(
    name: str, node: dict, unit: UnitSpec, nodes: dict, issues: list[Issue]
) -> None:
    """
    ノードのパラメータの状態 (バージョン 2 の項目) を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    node: dict
        ノードの定義
    unit: UnitSpec
        ノードの部品
    nodes: dict
        同じ定義の全てのノードの定義 (共有の元を引くため)
    issues: list[Issue]
        エラーと注意を加えるリスト

    Returns
    ----------
    None
    """
    # 凍結と評価の形は真偽値
    for key in ("train", "eval_mode"):
        if key in node and not isinstance(node[key], bool):
            issues.append(Issue(
                "error", "invalid_state",
                f"{key} は true か false にしてください。", node=name,
                location=key
            ))

    # 凍結した統計を持つ正規化 (評価の形を書いていないもの) は注意
    if node.get("train") is False and "eval_mode" not in node and (
        unit.name.startswith(NORM_STATS_PREFIXES)
    ):
        issues.append(Issue(
            "warning", "frozen_norm_stats",
            f"{unit.name} を凍結しても、学習モードでは平均と分散の統計は更新"
            "されます。統計も止める場合は eval_mode: true を書いてください "
            "(更新してよい場合は eval_mode: false)。", node=name,
            location="eval_mode"
        ))

    # 零初期化, 外部の重み, 共有の確認
    check_zero_init(name, node, issues)
    if "weights" in node:
        check_weights(name, node["weights"], issues)
    if "share" in node:
        check_share(name, node, nodes, issues)


def share_sources(share: Any) -> list[str]:
    """
    共有 (share) の元のノードの名前を返す関数

    Parameters
    ----------
    share: Any
        ノードの名前か, パラメータの名前と <ノード>.<名前> の辞書

    Returns
    ----------
    sources: list[str]
        元のノードの名前 (共有しない場合と書き方のエラーは空)
    """
    # 名前はそのまま, 辞書は値の最初の . の前
    if isinstance(share, str):
        sources = [share]
    elif isinstance(share, dict):
        sources = [
            value.partition(".")[0] for value in share.values()
            if isinstance(value, str)
        ]
    else:
        sources = []

    return sources


def override_errors(params: Any) -> list[tuple[str, str]]:
    """
    学習済みの重みを名前とバージョン以外の所から読む引数のエラーを返す関数

    それらの引数はライブラリの読み込み (weights_only の確認の外になり
    得るもの) を通るので, 定義では外部の重み (weights.path) で読む

    Parameters
    ----------
    params: Any
        ノードか外部の重みの部品の引数

    Returns
    ----------
    errors: list[tuple[str, str]]
        引数の名前とエラーメッセージの組
    """
    # 空でない上書きの引数ごとのエラー
    if not isinstance(params, dict):
        errors: list[tuple[str, str]] = []
        return errors
    errors = [
        (key, f"引数 {key} で重みを読み込むことはできません。重みのファイルは"
              " weights の path に書いてください (任意のコードを実行しない"
              "方法で読み込みます)。")
        for key in WEIGHT_OVERRIDE_PARAMS
        if params.get(key) not in (None, False, "", {}, [])
    ]

    return errors


def check_zero_init(name: str, node: dict, issues: list[Issue]) -> None:
    """
    零初期化 (zero_init) の書き方を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    node: dict
        ノードの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    # 真偽値か, 空でない名前の文字のリスト
    if "zero_init" not in node:
        return
    value = node["zero_init"]
    names_ok = isinstance(value, list) and value and all(
        isinstance(item, str) and item for item in value
    )
    if not isinstance(value, bool) and not names_ok:
        issues.append(Issue(
            "error", "invalid_state",
            "zero_init は true か、パラメータの名前のリスト (例: [weight, "
            "bias]) にしてください。", node=name, location="zero_init"
        ))


def check_weights(name: str, weights: Any, issues: list[Issue]) -> None:
    """
    外部の重み (weights) の書き方を確かめる関数

    ファイルとネットワークは使わず, 出どころが 1 つか, 値の型, キーの
    付け替えの形と正規表現だけを見る

    Parameters
    ----------
    name: str
        ノードの名前
    weights: Any
        外部の重みの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    # 辞書と, 知らない項目の確認
    if not isinstance(weights, dict):
        issues.append(Issue(
            "error", "invalid_weights",
            "weights は path、hub、unit のどれか 1 つを書いた辞書にして"
            "ください。", node=name, location="weights"
        ))
        return
    errors = [
        (f"weights.{key}", f"weights に不明な項目 {key} があります。")
        for key in weights if key not in WEIGHTS_KEYS
    ]

    # 出どころは 1 つだけ, 項目ごとの値の型
    sources = [key for key in WEIGHTS_SOURCES if key in weights]
    if len(sources) != 1:
        errors.append((
            "weights", "weights の読み込み元は path (ファイル)、hub (Hugging "
            "Face のリポジトリ)、unit (学習済みの部品) のどれか 1 つにして"
            "ください。"
        ))
    state_key = weights.get("state_key")
    if isinstance(state_key, list) and state_key and all(
        isinstance(item, str) and item for item in state_key
    ):
        weights = {key: value for key, value in weights.items()
                   if key != "state_key"}
    for key in ("path", "hub", "file", "revision", "unit", "state_key",
                "license"):
        if key in weights and not (
            isinstance(weights[key], str) and weights[key]
        ):
            errors.append((f"weights.{key}", f"{key} は空でない文字列にして"
                           "ください。"))
    if isinstance(weights.get("hub"), str) and weights["hub"] and (
        not valid_hub_id(weights["hub"])
    ):
        errors.append((
            "weights.hub", "hub は Hugging Face のリポジトリの名前 "
            "(組織/名前) にしてください。"
        ))
    if "hub" in weights and "file" not in weights:
        errors.append((
            "weights.file", "hub にはリポジトリの中のファイルの名前を file に"
            "書いてください (例: model.safetensors)。"
        ))
    for key, source in (("file", "hub"), ("revision", "hub"),
                        ("params", "unit"), ("license", "path")):
        if key in weights and source not in weights:
            errors.append((
                f"weights.{key}", f"{key} は {source} と一緒に書いてください。"
            ))
    if "unit" in weights and isinstance(weights["unit"], str):
        try:
            get_unit(weights["unit"])
        except KeyError:
            errors.append((
                "weights.unit", f"部品 {weights['unit']!r} は登録されて"
                "いません。"
            ))
    if "params" in weights and not isinstance(weights["params"], dict):
        errors.append(("weights.params", "params は辞書にしてください。"))
    errors += [
        (f"weights.params.{key}", message)
        for key, message in override_errors(weights.get("params"))
    ]
    # 外部の重みの部品の引数には, 部品 (バージョン 3 の部品の引数) を書けない
    if isinstance(weights.get("params"), dict):
        errors += [
            (f"weights.params.{key}", f"weights の params の {key} に部品は"
             "書けません。")
            for key, value in weights["params"].items()
            if isinstance(value, dict)
        ]
    license_text = weights.get("license")
    if isinstance(license_text, str) and license_text and not (
        license_text.replace(",", "").strip()
    ):
        errors.append((
            "weights.license", "license にはライセンスの識別子を書いて"
            "ください (例: apache-2.0)。"
        ))
    if "strict" in weights and not isinstance(weights["strict"], bool):
        errors.append(("weights.strict", "strict は true か false にして"
                       "ください。"))
    errors += remap_errors(weights.get("remap", []))
    issues += [
        Issue("error", "invalid_weights", message, node=name,
              location=location)
        for location, message in errors
    ]


def remap_errors(remap: Any) -> list[tuple[str, str]]:
    """
    キーの付け替え (remap) の書き方のエラーを返す関数

    Parameters
    ----------
    remap: Any
        付け替えのリスト

    Returns
    ----------
    errors: list[tuple[str, str]]
        場所とエラーメッセージの組
    """
    # リストで, 要素は前置きの置き換えか正規表現の置き換え
    if not isinstance(remap, list):
        errors = [(
            "weights.remap", "remap は付け替えのリストにしてください。"
        )]
        return errors
    errors = []
    for index, item in enumerate(remap):
        location = f"weights.remap.{index}"
        keys = set(item) if isinstance(item, dict) else set()
        if keys == REMAP_PREFIX_KEYS:
            if not all(isinstance(item[key], str) for key in keys):
                errors.append((location, "from と to は文字列にしてください。"))
            continue
        if not keys or not keys <= REMAP_PATTERN_KEYS or (
            not keys >= {"pattern", "to"}
        ):
            errors.append((
                location, "付け替えは {from: 接頭辞, to: 置き換え後} か、番号を"
                "付け替える場合の {pattern: 正規表現, to: 置き換え, offset: "
                "整数 (省略可)} にしてください。"
            ))
            continue
        if not isinstance(item["pattern"], str) or (
            not isinstance(item["to"], str)
        ):
            errors.append((location, "pattern と to は文字列にしてください。"))
            continue
        try:
            compiled = re.compile(item["pattern"])
        except re.error as error:
            errors.append((
                f"{location}.pattern", f"正規表現として読めません: {error}。"
            ))
            continue
        errors += pattern_errors(location, item, compiled)

    return errors


def pattern_errors(
    location: str, item: dict, compiled: re.Pattern
) -> list[tuple[str, str]]:
    """
    正規表現の付け替えの置き換えの参照と offset のエラーを返す関数

    Parameters
    ----------
    location: str
        付け替えの場所 (weights.remap.0 など)
    item: dict
        {pattern, to, offset} の付け替え
    compiled: re.Pattern
        読んだ正規表現

    Returns
    ----------
    errors: list[tuple[str, str]]
        場所とエラーメッセージの組
    """
    # 置き換えの参照 (\1 と \g<名前か番号>) が正規表現のグループにあること
    errors = []
    numbers = [int(item) for item in re.findall(r"\\(\d+)", item["to"])]
    named = re.findall(r"\\g<([^>]*)>", item["to"])
    numbers += [int(item) for item in named if item.isdigit()]
    missing = [str(number) for number in numbers if number > compiled.groups]
    missing += [
        item for item in named
        if not item.isdigit() and item not in compiled.groupindex
    ]
    if missing:
        errors.append((
            f"{location}.to", f"置き換えの参照 ({'、'.join(missing)}) に"
            "当たるグループが正規表現にありません。"
        ))

    # offset は整数で, 番号のグループがちょうど 1 つ (名前を付けない) で,
    # 置き換えに \1 か \g<1> があること
    if "offset" not in item:
        return errors
    offset = item["offset"]
    if not isinstance(offset, int) or isinstance(offset, bool):
        errors.append((f"{location}.offset", "offset は整数にしてください。"))
    elif compiled.groups != 1 or compiled.groupindex:
        errors.append((
            f"{location}.offset", "offset を使う正規表現は、名前の無い番号の"
            "グループ (\\d+) をちょうど 1 つ持つものにしてください。"
        ))
    elif "\\1" not in item["to"] and "\\g<1>" not in item["to"]:
        errors.append((
            f"{location}.offset", "offset を使う場合は、置き換えに番号の"
            "参照 \\1 を書いてください。"
        ))

    return errors


def check_share(
    name: str, node: dict, nodes: dict, issues: list[Issue]
) -> None:
    """
    重みの共有 (share) の書き方と, 共有の元を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    node: dict
        ノードの定義
    nodes: dict
        同じ定義の全てのノードの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    # ノード全体の共有 (名前) とパラメータごとの共有 (辞書) に分け,
    # 元のノードの名前を集約
    share = node["share"]
    errors: list[tuple[str, str, str]] = []
    if isinstance(share, str):
        targets = [("share", share)]
    elif isinstance(share, dict) and share and all(
        isinstance(key, str) and key and isinstance(value, str)
        and "." in value for key, value in share.items()
    ):
        targets = [
            (f"share.{key}", value.partition(".")[0])
            for key, value in share.items()
        ]
    else:
        issues.append(Issue(
            "error", "invalid_share",
            "share はノードの名前か、パラメータの名前と <ノード>.<パラメータ"
            "の名前> の辞書 (例: {weight: embed.weight}) にしてください。",
            node=name, location="share"
        ))
        return

    # 元のノードがあり, 自分でなく, 元のノード自体は共有していないこと
    for location, target in targets:
        if target == name:
            errors.append(("invalid_share", location, "自分自身とは共有でき"
                           "ません。"))
        elif target not in nodes or not isinstance(nodes[target], dict):
            errors.append((
                "invalid_share", location, f"共有元のノード {target} は"
                f"同じ定義にありません{suggest(target, list(nodes))}。"
            ))
        elif "share" in nodes[target]:
            errors.append((
                "invalid_share", location, f"共有元のノード {target} も"
                "共有しています。大元のノードを書いてください。"
            ))

    # ノード全体の共有の, 同じ部品と同じ引数と, 状態の項目が無いことの確認
    if isinstance(share, str) and not errors:
        source = nodes[share]
        if source.get("unit") != node.get("unit"):
            errors.append((
                "share_mismatch", "share", f"ノード全体を共有できるのは同じ部品"
                f"どうしだけです ({node.get('unit')} と "
                f"{source.get('unit')})。違う部品のパラメータは "
                "{weight: <ノード>.weight} のように名前ごとに共有して"
                "ください。"
            ))
        elif (node.get("params") or {}) != (source.get("params") or {}):
            errors.append((
                "share_mismatch", "params", f"共有元のノード {share} と"
                "引数が違います (共有するノードにも同じ引数を書いてください)。"
            ))
    if isinstance(share, str):
        errors += [
            ("shared_setting", key, f"ノード全体を共有するノードに {key} は"
             f"書けません (共有元のノード {share} の設定に従います)。")
            for key in SHARED_SETTINGS if key in node
        ]

    # パラメータごとの共有で, 学習するかが共有の元と違えば注意 (共有した
    # パラメータは元のノードの設定に従うため)
    if isinstance(share, dict) and not errors:
        frozen = node.get("train") is False
        for source in sorted({value.partition(".")[0]
                              for value in share.values()}):
            if (nodes[source].get("train") is False) != frozen:
                issues.append(Issue(
                    "warning", "share_train_mismatch",
                    f"共有するパラメータは共有元のノード {source} の設定 "
                    f"(学習{'しない' if not frozen else 'する'}) に従います。"
                    "このノードの train はそれ以外のパラメータだけに効きます。",
                    node=name, location="train"
                ))

    # パラメータごとの共有の名前を零初期化に書くのはエラー
    zero = node.get("zero_init")
    if isinstance(share, dict) and isinstance(zero, list):
        errors += [
            ("shared_setting", "zero_init", f"共有するパラメータ {key} は "
             "zero_init に書けません (共有元のノードの設定に従います)。")
            for key in zero if key in share
        ]
    issues += [
        Issue("error", code, message, node=name, location=location)
        for code, location, message in errors
    ]


def check_combination(
    name: str, unit: UnitSpec, params: Any, issues: list[Issue]
) -> None:
    """
    部品ごとの引数の組み合わせのエラーを確かめる関数

    学習済みの重みとクラスの数のように, 形の推定 (重みを読まない) では
    分からず, 組み立てで失敗する組み合わせを前もってエラーにする

    Parameters
    ----------
    name: str
        ノードの名前
    unit: UnitSpec
        ノードの部品
    params: Any
        定義の params
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    None
    """
    # 確かめる関数が無い部品と, 引数が辞書でない場合 (別のエラー) は対象外
    if unit.checker is None or not isinstance(params, dict):
        return
    try:
        found = unit.checker(params)
    except Exception:
        return
    for location, message in found:
        issues.append(Issue(
            "error", "invalid_combination", message, node=name,
            location=location
        ))


def check_connections(
    name: str, unit: UnitSpec, inputs: Any, input_names: list[str],
    nodes: dict, issues: list[Issue]
) -> dict[str, list[tuple[str, Optional[str]]]]:
    """
    ノードの入力ポートと入力元を確かめる関数

    Parameters
    ----------
    name: str
        ノードの名前
    unit: UnitSpec
        ノードの部品
    inputs: Any
        定義の inputs (ポートの名前と入力元の辞書, または省略形の文字)
    input_names: list[str]
        モデルの入力の名前
    nodes: dict
        全てのノードの定義
    issues: list[Issue]
        エラーを加えるリスト

    Returns
    ----------
    connections: dict[str, list[tuple[str, Optional[str]]]]
        ポートの名前ごとの入力元 (名前と出力ポートの名前の組のリスト)
    """
    # 省略形は, 必須のポートがちょうど 1 つの部品だけで, そのポートにつなぐ
    ports = {port.name: port for port in unit.inputs}
    required = [
        port for port in unit.inputs if not port.optional and not port.variadic
    ]
    # 必須のポートが無く, 可変の数のポートが 1 つの部品 (op.Add など) は, そのポートに
    # 1 つだけつなぐ
    variadic = [port for port in unit.inputs if port.variadic]
    if isinstance(inputs, str) and not required and len(variadic) == 1:
        inputs = {variadic[0].name: [inputs]}
    if isinstance(inputs, str):
        if len(required) != 1:
            issues.append(Issue(
                "error", "ambiguous_inputs",
                f"{unit.name} は必須のポートが {len(required)} 個なので、inputs は"
                "ポートの名前と入力元の辞書にしてください。", node=name,
                location="inputs"
            ))
            return {}
        inputs = {required[0].name: inputs}
    if not isinstance(inputs, dict):
        issues.append(Issue(
            "error", "invalid_inputs",
            "inputs はポートの名前と入力元の辞書にしてください (必須のポートが 1 つの"
            "部品は、入力元の文字 1 つでも書ける)。", node=name,
            location="inputs"
        ))
        return {}

    # ポートごとに, ポートがあること, 入力元の形 (可変のポートはリスト) と存在を確認
    connections: dict[str, list[tuple[str, Optional[str]]]] = {}
    for port_name, value in inputs.items():
        location = f"inputs.{port_name}"
        port = ports.get(port_name)
        if port is None:
            issues.append(Issue(
                "error", "unknown_port",
                f"{unit.name} に入力ポート {port_name} はありません "
                f"(ポート: {list(ports)})。", node=name, location=location
            ))
            continue
        refs = value if port.variadic else [value]
        if port.variadic and not isinstance(value, list):
            issues.append(Issue(
                "error", "invalid_inputs",
                f"ポート {port_name} は複数の入力元を受け取るので、リストで書いて"
                "ください。", node=name, location=location
            ))
            continue
        if port.variadic and not value:
            issues.append(Issue(
                "error", "missing_input",
                f"ポート {port_name} に 1 つ以上の入力元を書いてください。",
                node=name, location=location
            ))
            continue
        parsed = []
        for ref in refs:
            target = check_ref(ref, input_names, nodes, issues, name, location)
            if target is not None:
                parsed.append(target)
        if len(parsed) == len(refs):
            connections[port_name] = parsed

    # 必須のポートに入力元が無い場合はエラー
    for port in unit.inputs:
        if not port.optional and port.name not in inputs:
            issues.append(Issue(
                "error", "missing_input",
                f"{unit.name} のポート {port.name} に入力元がありません。",
                node=name, location=f"inputs.{port.name}"
            ))

    return connections


def check_ref(
    ref: Any, input_names: list[str], nodes: dict, issues: list[Issue],
    node: Optional[str], location: str
) -> Optional[tuple[str, Optional[str]]]:
    """
    入力元 (入力の名前, ノードの名前, ノードの名前:ポートの名前) を確かめる関数

    Parameters
    ----------
    ref: Any
        入力元の文字
    input_names: list[str]
        モデルの入力の名前
    nodes: dict
        全てのノードの定義
    issues: list[Issue]
        エラーを加えるリスト
    node: Optional[str]
        エラーを付けるノードの名前 (出力の場合は None)
    location: str
        エラーの場所

    Returns
    ----------
    target: Optional[tuple[str, Optional[str]]]
        名前と出力ポートの名前の組, エラーの場合は None
    """
    # 文字であることと, 名前が入力かノードにあることの確認
    if not isinstance(ref, str):
        issues.append(Issue(
            "error", "invalid_ref", f"入力元 {ref!r} は文字列で書いてください。",
            node=node, location=location
        ))
        return None
    name, port = parse_ref(ref)
    if name in input_names:
        if port is not None:
            issues.append(Issue(
                "error", "invalid_ref",
                f"入力 {name} にはポートの名前を付けられません。", node=node,
                location=location
            ))
            return None
        target = (name, None)
        return target
    if name not in nodes:
        issues.append(Issue(
            "error", "unknown_ref",
            f"入力元 {name} は入力にもノードにもありません"
            f"{suggest(name, [*input_names, *map(str, nodes)])}。", node=node,
            location=location
        ))
        return None

    # ノードの出力ポートの確認 (出力が複数の部品はポートの名前が必須)
    target_node = nodes[name]
    try:
        unit = lookup_unit(str(target_node.get("unit"))) if isinstance(
            target_node, dict
        ) else None
    except KeyError:
        unit = None
    if unit is not None:
        outputs = [output.name for output in unit.outputs]
        if port is None and len(outputs) > 1:
            issues.append(Issue(
                "error", "ambiguous_ref",
                f"{name} ({unit.name}) は出力が複数あるので、「{name}:ポートの名前」"
                f"で選んでください (ポート: {outputs})。", node=node,
                location=location
            ))
            return None
        if port is not None and port not in outputs:
            issues.append(Issue(
                "error", "unknown_port",
                f"{name} ({unit.name}) に出力ポート {port} はありません "
                f"(ポート: {outputs})。", node=node, location=location
            ))
            return None
    target = (name, port)

    return target


def check_outputs(
    outputs: Any, input_names: list[str], nodes: dict, analysis: Analysis
) -> None:
    """
    モデルの出力の定義を確かめる関数

    Parameters
    ----------
    outputs: Any
        定義の outputs
    input_names: list[str]
        モデルの入力の名前
    nodes: dict
        全てのノードの定義
    analysis: Analysis
        エラーと入力元を加える解析の結果

    Returns
    ----------
    None
    """
    # 1 つ以上の出力の辞書で, 名前と入力元を確認
    issues = analysis.issues
    if not isinstance(outputs, dict) or not outputs:
        issues.append(Issue(
            "error", "no_outputs", "outputs に 1 つ以上の出力を書いてください。",
            location="outputs"
        ))
        return
    for name, ref in outputs.items():
        # 出力の名前は書き出すコードでは辞書のキーなので, 書き出す変数の
        # 名前との重なりは注意しない
        found: list[Issue] = []
        check_name(
            name, "出力", found, node=False, location=f"outputs.{name}"
        )
        issues.extend(
            issue for issue in found if issue.code != "export_name"
        )
        check_ref(ref, input_names, nodes, issues, None, f"outputs.{name}")


def dependencies(analysis: Analysis, name: str) -> list[str]:
    """
    ノードが入力に使うノードの名前を返す関数

    Parameters
    ----------
    analysis: Analysis
        解析の結果
    name: str
        ノードの名前

    Returns
    ----------
    names: list[str]
        入力元のノードの名前 (重なりなし, モデルの入力は除く)
    """
    names = []
    for targets in analysis.connections.get(name, {}).values():
        for target, _ in targets:
            if target in analysis.connections and target not in names:
                names.append(target)

    return names


def topological_order(nodes: dict, analysis: Analysis) -> list[str]:
    """
    ノードの計算の順を求め, 循環をエラーにする関数

    同じ順位のノードは定義に書いた順に並べる

    Parameters
    ----------
    nodes: dict
        全てのノードの定義
    analysis: Analysis
        解析の結果, 循環のエラーを加える

    Returns
    ----------
    order: list[str]
        計算の順のノードの名前 (循環に入るノードは含まない)
    """
    # 前のノードを全て計算し終えたノードを, 書いた順に繰り返し選択
    names = [str(name) for name in nodes if str(name) in analysis.connections]
    order: list[str] = []
    done: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name in names:
            if name in done:
                continue
            if all(dep in done for dep in dependencies(analysis, name)):
                order.append(name)
                done.add(name)
                changed = True
                break

    # 残ったノードのうち, 自分に戻ってくるものは循環 (エラー), それ以外は
    # 循環の先 (計算できないので注意)
    left = [name for name in names if name not in done]
    for name in left:
        if in_cycle(analysis, name, set(left)):
            analysis.issues.append(Issue(
                "error", "cycle", f"ノード {name} のつなぎ方が循環しています。",
                node=name, location="inputs"
            ))
        else:
            analysis.issues.append(Issue(
                "warning", "after_cycle",
                f"ノード {name} は循環の先にあるので計算できません。",
                node=name, location="inputs"
            ))

    return order


def in_cycle(analysis: Analysis, name: str, left: set[str]) -> bool:
    """
    ノードが, 前のノードをたどって自分に戻ってくる (循環に入る) かを返す関数

    Parameters
    ----------
    analysis: Analysis
        解析の結果 (入力元)
    name: str
        ノードの名前
    left: set[str]
        計算の順に入らなかったノードの名前 (この中だけをたどる)

    Returns
    ----------
    cyclic: bool
        自分に戻ってくれば True
    """
    # 前のノードを深さ優先でたどり, 自分に着くかを確認
    stack = [dep for dep in dependencies(analysis, name) if dep in left]
    seen: set[str] = set()
    cyclic = False
    while stack:
        current = stack.pop()
        if current == name:
            cyclic = True
            break
        if current in seen:
            continue
        seen.add(current)
        stack.extend(
            dep for dep in dependencies(analysis, current) if dep in left
        )

    return cyclic


def suggest(name: str, candidates: list[str]) -> str:
    """
    書き間違いの近い候補を, エラーメッセージに付ける文字にする関数

    Parameters
    ----------
    name: str
        書いた名前
    candidates: list[str]
        正しい名前の候補

    Returns
    ----------
    hint: str
        「 (もしかして: nn.Linear)」のような文字, 近い候補が無ければ空
    """
    # 大文字と小文字を区別せずに比べ, 元の綴りで返す
    lowered = {candidate.lower(): candidate for candidate in candidates}
    close = difflib.get_close_matches(
        name.lower(), list(lowered), n=3, cutoff=0.7
    )
    hint = (
        f" (もしかして: {'、'.join(lowered[item] for item in close)})"
        if close else ""
    )

    return hint


def check_unused(
    spec: dict, input_names: list[str], nodes: dict, analysis: Analysis
) -> None:
    """
    出力に届かないノードと, 使われない入力を注意にする関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    input_names: list[str]
        モデルの入力の名前
    nodes: dict
        全てのノードの定義
    analysis: Analysis
        注意を加える解析の結果

    Returns
    ----------
    None
    """
    # 出力から逆にたどって, 使われる名前の収集
    outputs = spec.get("outputs")
    if not isinstance(outputs, dict):
        outputs = {}
    # エラーのあるノード (入力元を読めないことがある) からもたどり, その
    # 前のノードに出力に届かない注意を重ねない
    stack = [
        parse_ref(ref)[0] for ref in outputs.values() if isinstance(ref, str)
    ] + [
        str(issue.node) for issue in analysis.issues
        if issue.severity == "error" and issue.node is not None
    ]
    used: set[str] = set()
    while stack:
        name = stack.pop()
        if name in used:
            continue
        used.add(name)
        if name in analysis.connections:
            for targets in analysis.connections[name].values():
                stack.extend(target for target, _ in targets)
        elif isinstance(nodes.get(name), dict):
            # 部品を確かめられなかったノードは, 書いた入力元の文字からの
            # 追跡
            stack.extend(raw_refs(node_inputs(nodes[name])))

    # 届かないノードと入力を注意として追加
    for name in nodes:
        if str(name) not in used:
            analysis.issues.append(Issue(
                "warning", "unused_node",
                f"ノード {name} は出力に届きません。", node=str(name)
            ))
    # 入力は, どこかのノードにつないでいれば出力に届かないことを伝える
    referenced = {
        target
        for targets in analysis.connections.values()
        for port_targets in targets.values()
        for target, _ in port_targets
    }
    for name in input_names:
        if name not in used:
            message = (
                f"入力 {name} からつないだノードが、出力に届きません。"
                if name in referenced else f"入力 {name} は使われていません。"
            )
            analysis.issues.append(Issue(
                "warning", "unused_input", message,
                location=f"inputs.{name}"
            ))


def raw_refs(inputs: Any) -> list[str]:
    """
    ノードの inputs に書いた入力元の名前を, ポートを確かめずに集める関数

    Parameters
    ----------
    inputs: Any
        定義の inputs (辞書か省略形の文字)

    Returns
    ----------
    names: list[str]
        入力かノードの名前
    """
    values = [inputs] if isinstance(inputs, str) else (
        list(inputs.values()) if isinstance(inputs, dict) else []
    )
    refs = [
        item for value in values
        for item in (value if isinstance(value, list) else [value])
        if isinstance(item, str)
    ]
    names = [parse_ref(ref)[0] for ref in refs]

    return names


def has_subgraph(name: str) -> bool:
    """
    sub. で始まる部品の名前の部分モデルが, 確かめている定義にあるかを返す
    関数

    Parameters
    ----------
    name: str
        部品の名前 (sub.block など)

    Returns
    ----------
    found: bool
        定義の subgraphs にある場合は True
    """
    subgraphs = LOCAL_UNITS.get()
    found = subgraphs is not None and (
        name[len(SUBGRAPH_PREFIX):] in subgraphs.specs
    )

    return found


def lookup_unit(name: str) -> UnitSpec:
    """
    名前から部品を取り出す関数 (確かめている定義の部分モデルも含む)

    Parameters
    ----------
    name: str
        部品の名前 (nn.Linear, sub.block など)

    Returns
    ----------
    unit: UnitSpec
        部品

    Raises
    ----------
    KeyError
        登録されていない名前と, 定義に無い部分モデルの場合
    """
    # sub. で始まる名前は定義の部分モデル, それ以外は登録簿
    subgraphs = LOCAL_UNITS.get()
    if name.startswith(SUBGRAPH_PREFIX):
        if subgraphs is None:
            raise KeyError(f"部分モデル {name} はありません。")
        unit = subgraphs.unit(name[len(SUBGRAPH_PREFIX):])
        return unit
    unit = get_unit(name)

    return unit


def unit_names() -> list[str]:
    """
    書き間違いの候補に使う, 部品の名前の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: list[str]
        登録簿の部品と, 確かめている定義の部分モデルの名前
    """
    subgraphs = LOCAL_UNITS.get()
    names = list(REGISTRY)
    if subgraphs is not None:
        names += [SUBGRAPH_PREFIX + name for name in subgraphs.names]

    return names


def class_name_of(name: str) -> str:
    """
    部分モデルの名前から, 書き出すコードのクラスの名前を作る関数

    Parameters
    ----------
    name: str
        部分モデルの名前 (res_block など)

    Returns
    ----------
    class_name: str
        ResBlock のような名前
    """
    # 識別子にならない名前 (数字で始まるもの) と予約語 (None など) は頭を
    # 付けた名前
    parts = [part for part in name.split("_") if part]
    class_name = "".join(part[:1].upper() + part[1:] for part in parts)
    if not class_name.isidentifier() or keyword.iskeyword(class_name):
        class_name = f"Subgraph{class_name}"

    return class_name


# 定義の部分モデルを, 必要になったときに確かめて部品にするもの
class Subgraphs:
    def __init__(self, subgraphs: Any, issues: list[Issue]):
        # 部分モデルの定義と, 本体のエラーと注意を加えるリストを保存
        self.issues = issues
        self.specs: dict[str, Any] = {}
        if subgraphs is not None and not isinstance(subgraphs, dict):
            issues.append(Issue(
                "error", "invalid_subgraphs",
                "subgraphs は部分モデルの名前と定義の辞書にしてください。",
                location="subgraphs"
            ))
        elif isinstance(subgraphs, dict):
            self.specs = {str(key): value for key, value in subgraphs.items()}
        self.names = list(self.specs)

        # 作った部品, 確かめた定義と解析, 確かめている途中の名前 (循環の検出)
        self.units: dict[str, UnitSpec] = {}
        self.done: dict[str, tuple[dict, Analysis]] = {}
        self.stack: list[str] = []

    def check_all(self) -> None:
        """
        全ての部分モデルを確かめる関数 (使われないもののエラーも返すため)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 名前の順に部分モデルを確認
        for name in self.names:
            try:
                self.unit(name)
            except KeyError:
                pass

    def unit(self, name: str) -> UnitSpec:
        """
        部分モデルを確かめ, 部品にして返す関数

        Parameters
        ----------
        name: str
            部分モデルの名前 (sub. を除いたもの)

        Returns
        ----------
        unit: UnitSpec
            部品 (エラーのある部分モデルは使えない部品)

        Raises
        ----------
        KeyError
            定義に無い部分モデルの場合
        """
        # 確認済みのものと, 確かめている途中のもの (循環) の扱い
        if name in self.units:
            return self.units[name]
        if name not in self.specs:
            raise KeyError(f"部分モデル {name} はありません。")
        unit_name = SUBGRAPH_PREFIX + name
        if name in self.stack:
            cycle = " → ".join([*self.stack[self.stack.index(name):], name])
            unit = UnitSpec(
                name=unit_name, category="sub", source="subgraph",
                available=False,
                reason=f"部分モデルが互いに使い合っています ({cycle})。"
            )
            return unit

        # 部分モデルの定義を確かめ, エラーと注意を場所を付けて本体に追加
        spec = self.specs[name]
        location = f"subgraphs.{name}"
        inner: list[Issue] = []
        self.stack.append(name)
        try:
            # 部分モデルの名前は書き出すコードではクラスの名前になるので,
            # 書き出す変数の名前との重なりは注意しない
            check_name(name, "部分モデル", inner, node=False)
            inner[:] = [
                issue for issue in inner if issue.code != "export_name"
            ]
            if not isinstance(spec, dict):
                inner.append(Issue(
                    "error", "invalid_subgraph",
                    "部分モデルは定義の辞書にしてください。"
                ))
                analysis = Analysis(issues=inner)
            else:
                analysis = analyze_graph(spec, inner, top=False)
        finally:
            self.stack.pop()
        for issue in inner:
            where = ".".join(
                part for part in (
                    location,
                    f"nodes.{issue.node}" if issue.node else None,
                    issue.location
                ) if part
            )
            self.issues.append(Issue(
                issue.severity, issue.code,
                f"部分モデル {name}: {issue.message}", location=where,
                subgraph=name
            ))

        # 入力は全て必須のポート, 出力は出力ポート (2 つ以上なら辞書のキー)
        errors = [issue for issue in inner if issue.severity == "error"]
        inputs = spec.get("inputs") if isinstance(spec, dict) else None
        outputs = spec.get("outputs") if isinstance(spec, dict) else None
        # 入力ポートは定義の入力の順に位置で渡す (self などの名前でも渡せる)
        input_ports = [
            PortSpec(name=str(key), positional=True, description=str(
                (value or {}).get("description", "")
                if isinstance(value, dict) or value is None else ""
            ))
            for key, value in (
                inputs.items() if isinstance(inputs, dict) else []
            )
        ]
        output_names = [
            str(key) for key in (outputs if isinstance(outputs, dict) else {})
        ]
        output_ports = [
            PortSpec(
                name=key, path=[] if len(output_names) == 1 else [key]
            )
            for key in output_names
        ]
        unit = UnitSpec(
            name=unit_name, category="sub", source="subgraph",
            description=str(
                spec.get("description", "") if isinstance(spec, dict) else ""
            ),
            inputs=input_ports, outputs=output_ports,
            available=not errors,
            reason=(
                f"部分モデル {name} の中にエラーがあります。先に部分モデルの"
                "中のエラーを直してください。" if errors else ""
            ),
            code_name=class_name_of(name)
        )
        if not errors:
            self.done[name] = (spec, analysis)
            unit.builder = subgraph_builder(spec, analysis)
        self.units[name] = unit

        return unit


def subgraph_builder(
    spec: dict, analysis: Analysis
) -> Callable[[], nn.Module]:
    """
    部分モデルの GraphModel を作る関数を返す関数

    Parameters
    ----------
    spec: dict
        部分モデルの定義
    analysis: Analysis
        部分モデルの解析

    Returns
    ----------
    builder: Callable[[], nn.Module]
        引数なしで部分モデルを作る関数
    """
    def build() -> nn.Module:
        """
        部分モデルの GraphModel を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        model: nn.Module
            部分モデル
        """
        # 循環 import を避けるため, ここで読み込み
        from ml_modelcontrol.model import GraphModel

        model = GraphModel(spec, analysis)

        return model

    return build


def units_of(graph: Any) -> list[str]:
    """
    定義 (本体か部分モデル) のノードの部品の名前を返す関数

    Parameters
    ----------
    graph: Any
        定義 (辞書でない場合は空として扱う)

    Returns
    ----------
    names: list[str]
        ノードの部品の名前
    """
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    names = [
        str(node.get("unit"))
        for node in (nodes if isinstance(nodes, dict) else {}).values()
        if isinstance(node, dict)
    ]

    return names


def check_unused_subgraphs(
    spec: dict, analysis: Analysis, subgraphs: Subgraphs
) -> None:
    """
    本体からも他の部分モデルからも使われない部分モデルを注意にする関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    analysis: Analysis
        注意を加える本体の解析
    subgraphs: Subgraphs
        定義の部分モデル

    Returns
    ----------
    None
    """
    # 本体のノードから, 使う部分モデルの中のノードへたどる
    stack = units_of(spec)
    used: set[str] = set()
    while stack:
        unit_name = stack.pop()
        if unit_name in used:
            continue
        used.add(unit_name)
        if unit_name.startswith(SUBGRAPH_PREFIX):
            stack += units_of(
                subgraphs.specs.get(unit_name[len(SUBGRAPH_PREFIX):])
            )
    for name in subgraphs.names:
        if SUBGRAPH_PREFIX + name not in used:
            analysis.issues.append(Issue(
                "warning", "unused_subgraph",
                f"部分モデル {name} はどのノードにも使われていません。",
                location=f"subgraphs.{name}", subgraph=name
            ))


def describe_spec_units(spec: Union[str, Path, dict]) -> list[dict]:
    """
    定義の部分モデルの部品の一覧を, describe_units と同じ形で返す関数

    GUI の部品の一覧と, ノードのポートの表示に使う

    Parameters
    ----------
    spec: Union[str, Path, dict]
        モデルの定義, またはその YAML か JSON のファイルのパス

    Returns
    ----------
    units: list[dict]
        定義に書いた順の部分モデルの部品ごとの辞書 (エラーのあるものは
        使えない部品)
    """
    # 部分モデルを確かめて部品にし, 作る関数を除いて辞書に変換
    loaded = load_spec(spec)
    subgraphs = Subgraphs(loaded.get("subgraphs"), [])
    token = LOCAL_UNITS.set(subgraphs)
    try:
        subgraphs.check_all()
    finally:
        LOCAL_UNITS.reset(token)
    units = []
    for name in subgraphs.names:
        if name not in subgraphs.units:
            continue
        data = asdict(subgraphs.units[name])
        for key in (
            "builder", "checker", "code_name", "code_import", "code_args",
            "offline"
        ):
            data.pop(key)
        units.append(data)

    return units
