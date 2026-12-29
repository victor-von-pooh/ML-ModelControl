import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional, Union

import torch
from torch import nn

from ml_modelcontrol.hub import HUB_READING, PLACE, HubReading, build_unit
from ml_modelcontrol.ops import Standardize
from ml_modelcontrol.pretrained import (
    gated_error, hub_read_error, linked_errors
)
from ml_modelcontrol.registry import get_unit
from ml_modelcontrol.sentence import end_sentence, error_text
from ml_modelcontrol.spec import is_formula, load_spec, parse_ref
from ml_modelcontrol.state import (
    LOAD_CONTEXT, load_node_weights, make_context, share_targets,
    tie_parameter, zero_parameters
)
from ml_modelcontrol.validate import MAX_UNIT_DEPTH, Analysis, analyze

if TYPE_CHECKING:
    from ml_modelcontrol.formula.model import FormulaModel


class SpecError(ValueError):
    def __init__(self, issues: list[dict]):
        # エラーの一覧の説明の文への変換
        errors = [issue for issue in issues if issue["severity"] == "error"]
        lines = [
            f"{issue['node'] or '定義'}: {issue['message']}" for issue in errors
        ]

        # 親クラスのコンストラクタを呼び出す
        super(SpecError, self).__init__(
            "モデルの定義にエラーがあります:\n" + "\n".join(lines)
        )

        # エラーと注意の一覧を保存
        self.issues = issues


class NodeBuildError(ValueError):
    def __init__(self, node: str, error: Exception, model: str = ""):
        # 公開のモデルの読み込みの失敗 (申請制, 名前の間違い, 通信の失敗) は,
        # 外部のライブラリの文の代わりに, 理由と次にすることの文
        gated = gated_error(error)
        reading = gated or hub_read_error(error, model)
        detail = error_text(error) if reading is None else str(reading)

        # 親クラスのコンストラクタを呼び出す
        super(NodeBuildError, self).__init__(
            f"ノード {node} の部品を作れません: {end_sentence(detail)}"
        )

        # 作れなかったノードの名前, 元のエラー, 申請制の重みのエラーを保存
        self.node = node
        self.error = error
        self.gated = gated

        # 原因としてつなぐエラー (学習のコードは原因の文を見せるので, 直した文
        # があればそれを先に置き, 新しく直したときは元のエラーをその原因にする)
        self.origin: Exception = reading or error
        if reading is not None and all(
            reading is not one for one in linked_errors(error)
        ):
            reading.__cause__ = error


def written_model(item: dict) -> str:
    """
    定義に書いた, 公開のモデルの名前を取り出す関数

    Parameters
    ----------
    item: dict
        定義のノードか, ノードの外部の重み (weights)

    Returns
    ----------
    model: str
        Hugging Face のリポジトリか引数 model_name の値. 無ければ空
    """
    params = item.get("params") or {}
    model = str(item.get("hub") or params.get("model_name") or "")

    return model


def to_arg(value: Any, depth: int = 0) -> Any:
    """
    定義の引数の値 (JSON の値) を, 部品に渡す値に直す関数

    Parameters
    ----------
    value: Any
        定義に書いた値
    depth: int = 0
        引数の部品の入れ子の深さ (確かめていない値で限りなくたどらない
        ように, 上限を超えたら止める)

    Returns
    ----------
    arg: Any
        リストはタプルに (kernel_size などの組), 部品の引数 (unit と
        params の辞書) は作った部品に, それ以外はそのまま
    """
    # 確認済みの定義で辞書の値は, 部品の引数だけ
    if depth > MAX_UNIT_DEPTH:
        raise ValueError(
            f"引数の部品の入れ子が深すぎます ({MAX_UNIT_DEPTH} 段まで)。"
        )
    if isinstance(value, list):
        arg = tuple(to_arg(item, depth) for item in value)
    elif isinstance(value, dict):
        params = {
            key: to_arg(item, depth + 1)
            for key, item in (value.get("params") or {}).items()
        }
        arg = get_unit(str(value["unit"])).builder(**params)
    else:
        arg = value

    return arg


def follow_path(value: Any, path: list, lenient: bool = False) -> Any:
    """
    出力の値から, ポートの取り出し方 (番号か名前の並び) で値を取り出す関数

    Parameters
    ----------
    value: Any
        部品の戻り値
    path: list
        番号 (タプルの要素) か名前 (属性かキー) の並び
    lenient: bool = False
        辞書に無いキーを None にするか (Hugging Face の出力はモデルによって
        pooler_output などを持たないため). False なら KeyError

    Returns
    ----------
    item: Any
        取り出した値
    """
    # 番号は要素, 名前は辞書ならキー (無いキーは None. Hugging Face の出力は
    # モデルによって pooler_output などを持たない), それ以外は属性
    item = value
    for step in path:
        if isinstance(step, int):
            item = item[step]
        elif isinstance(item, dict):
            # 辞書に無いキーでも同じ名前の属性があれば属性 (Hugging Face の
            # ModelOutput は値が None の項目をキーに持たない)
            if step in item:
                item = item[step]
            elif hasattr(item, step):
                item = getattr(item, step)
            elif lenient:
                item = None
            else:
                raise KeyError(f"戻り値の辞書にキー {step!r} がありません。")
        else:
            item = getattr(item, step)

    return item


def last_uses(
    order: list[str], connections: dict[str, dict], refs: Iterable[Any]
) -> dict[str, list[str]]:
    """
    ノードごとに, そのノードを計算したら要らなくなる値を調べる関数

    Parameters
    ----------
    order: list[str]
        計算の順に並べたノードの名前
    connections: dict[str, dict]
        ノードの名前から, ポートごとの入力元
    refs: Iterable[Any]
        モデルの出力の入力元 (「ノード」か「ノード:ポート」)

    Returns
    ----------
    finished: dict[str, list[str]]
        ノードの名前から, 値を最後に使うのがそのノードになるノードの名前
        (どこでも使わない値は, 計算したノード自身に入る). モデルの出力になる
        ノードは, どこにも入らない
    """
    last = {name: name for name in order}
    for name in order:
        for targets in connections.get(name, {}).values():
            last.update({source: name for source, _ in targets
                         if source in last})
    kept = {parse_ref(str(ref))[0] for ref in refs}
    finished: dict[str, list[str]] = {name: [] for name in order}
    for source, name in last.items():
        if source not in kept:
            finished[name].append(source)

    return finished


# 定義の部品を計算の順につないだモデル
class GraphModel(nn.Module):
    def __init__(self, spec: dict, analysis: Analysis):
        # 親クラスのコンストラクタを呼び出す
        super(GraphModel, self).__init__()

        # 学習した後に, 重みと一緒に書き出せるように定義を保存
        self.spec = spec

        # ノードの部品を作成 (名前は定義のノードの名前)
        self.nodes = nn.ModuleDict()
        for name in analysis.order:
            node = spec["nodes"][name]
            # 引数の部品も同じノードのエラーにする
            try:
                params = {
                    key: to_arg(value)
                    for key, value in (node.get("params") or {}).items()
                }
                self.nodes[name] = build_unit(analysis.units[name], params)
            except Exception as error:
                failed = NodeBuildError(name, error, written_model(node))
                raise failed from failed.origin

        # 計算の順, 入力と出力の名前, 入力元, ポートの順, 設定の値を保存
        self.order = list(analysis.order)
        self.input_names = [str(name) for name in spec["inputs"]]
        # 入力の 1 件の形 (定義の形から件数の軸を除いたもの. 式の計算は, 1 つの
        # 数をこの形に広げて渡す)
        self.input_shapes = {
            str(name): tuple((item or {}).get("shape") or ())[1:]
            for name, item in spec["inputs"].items()
        }
        # 定義の形の, 件数の軸の大きさ (形の無い入力は None)
        self.input_counts = {
            str(name): next(iter((item or {}).get("shape") or ()), None)
            for name, item in spec["inputs"].items()
        }
        self.outputs = {
            str(name): ref for name, ref in spec["outputs"].items()
        }
        self.connections = analysis.connections
        self.finished = last_uses(
            self.order, self.connections, self.outputs.values()
        )
        self.ports = {
            name: list(analysis.units[name].inputs) for name in self.order
        }
        # 無いキーを None にするノード (Hugging Face の出力)
        self.lenient = {
            name for name in self.order
            if analysis.units[name].source == "transformers"
        }
        # エラーメッセージに添える部品の名前
        self.unit_names = {
            name: analysis.units[name].name for name in self.order
        }
        self.paths = {
            name: {
                port.name: list(port.path)
                for port in analysis.units[name].outputs
            }
            for name in self.order
        }
        self.forward_params = {
            name: {
                key: to_arg(value) for key, value in (
                    spec["nodes"][name].get("forward_params") or {}
                ).items()
            }
            for name in self.order
        }

        # パラメータの状態 (バージョン 2. 外部の重み, 零初期化, 凍結, 共有, 評価の
        # 形) の適用
        self.eval_nodes: list[str] = []
        self.weights_report: list[dict] = []
        self.apply_state(spec["nodes"])

    def apply_state(self, nodes: dict) -> None:
        """
        ノードのパラメータの状態 (バージョン 2 の項目) を適用する関数

        外部の重み, 零初期化, 凍結, 共有, 評価の形の順に行う

        Parameters
        ----------
        nodes: dict
            定義のノード

        Returns
        ----------
        None

        Raises
        ----------
        NodeBuildError
            外部の重みを読めない場合, パラメータの名前が無い場合, 共有の
            形が違う場合
        """
        # ノードごとの外部の重み (build_model の中だけ), 零初期化, 凍結
        context = LOAD_CONTEXT.get()
        for name in self.order:
            node = nodes[name]
            module = self.nodes[name]
            try:
                if context is not None and "weights" in node:
                    share = node.get("share")
                    self.weights_report.append(load_node_weights(
                        name, module, node["weights"], context,
                        set(share) if isinstance(share, dict) else set()
                    ))
                if node.get("zero_init"):
                    zero_parameters(module, node["zero_init"])
                if node.get("train") is False:
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)
            except Exception as error:
                failed = NodeBuildError(
                    name, error, written_model(node.get("weights") or {})
                )
                raise failed from failed.origin

            # 部分モデルの中で読んだ重みの報告 (ノードの名前を . でつなぐ)
            if isinstance(module, GraphModel) and "share" not in node:
                self.weights_report += [
                    {**item, "node": f"{name}.{item['node']}"}
                    for item in module.weights_report
                ]

        # 共有 (ノード全体は同じ部品, パラメータごとは同じパラメータ)
        for name in self.order:
            share = nodes[name].get("share")
            if share is None:
                continue
            try:
                self.share_node(name, share)
            except Exception as error:
                raise NodeBuildError(name, error) from error

        # 評価の形に保つノード
        self.eval_nodes = [
            name for name in self.order
            if nodes[name].get("eval_mode") is True
        ]
        self.train(self.training)

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any
    ) -> None:
        """
        保存した重みをこのモデルに読む関数 (load_state_dict が呼ぶ)

        op.Standardize の無いモデルで学習した重みには, 平均と幅が無い. 値をそのま
        ま渡して学習した重みなので, 平均 0 と幅 1 に戻して使い, そのことを伝える.
        このモデルの重みが 1 つも無ければ (ほかのモデルの重みだけを読むときは),
        今の値を変えない

        Parameters
        ----------
        state_dict: dict
            名前から, 重み (足りない平均と幅を足す)
        prefix: str
            このモデルの重みの名前の前に付く文字
        *args: Any
            残りの引数 (そのまま渡す)

        Returns
        ----------
        None
        """
        given = any(key.startswith(prefix) for key in state_dict)
        lost = []
        for name, node in self.nodes.items():
            keys = [f"{prefix}nodes.{name}.{key}" for key in ("mean", "scale")]
            if not given or not isinstance(node, Standardize) or any(
                key in state_dict for key in keys
            ):
                continue
            state_dict.update(zip(keys, (
                torch.zeros_like(node.mean), torch.ones_like(node.scale)
            )))
            lost.append(name)
        if lost:
            warnings.warn(
                f"読んだ重みに、ノード {'、'.join(lost)} の平均と幅がありません。値の"
                "大きさをそろえずに学習した重みなので、そろえずに使います。",
                stacklevel=2
            )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def share_node(self, name: str, share: Any) -> None:
        """
        ノードの部品かパラメータを, 共有の元のノードのものにする関数

        Parameters
        ----------
        name: str
            共有するノードの名前
        share: Any
            元のノードの名前 (ノード全体) か, パラメータの名前と
            <ノード>.<パラメータの名前> の辞書

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            元のノードを作れなかった場合 (形の推定でエラーのあるノード) と,
            パラメータが無いか形が違う場合
        """
        # ノード全体は部品の入れ替え, パラメータごとは属性の入れ替え
        if isinstance(share, str):
            if share not in self.nodes:
                raise ValueError(
                    f"共有元のノード {share} は作られていません (その"
                    "ノードのエラーを先に直してください)。"
                )
            self.nodes[name] = self.nodes[share]
            return
        for own, source, source_name in share_targets(share):
            if source not in self.nodes:
                raise ValueError(
                    f"共有元のノード {source} は作られていません (その"
                    "ノードのエラーを先に直してください)。"
                )
            tie_parameter(
                self.nodes[name], own, self.nodes[source], source_name
            )

    def train(self, mode: bool = True) -> "GraphModel":
        """
        学習の形か評価の形にする関数

        eval_mode のノードは, 学習の形にしても評価の形のままにする

        Parameters
        ----------
        mode: bool = True
            学習の形にするか

        Returns
        ----------
        model: GraphModel
            このモデル
        """
        # 全体の切り替えと, 評価の形に保つノードの戻し
        super(GraphModel, self).train(mode)
        for name in self.eval_nodes:
            self.nodes[name].train(False)
        model = self

        return model

    def bind_inputs(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """
        forward の引数を, 入力の名前ごとの値に対応させる関数

        Parameters
        ----------
        args: tuple
            定義の順の入力の値
        kwargs: dict
            名前を付けた入力の値

        Returns
        ----------
        values: dict[str, Any]
            入力の名前ごとの値
        """
        # 位置で渡した値の対応付けと, 名前で渡した値の追加
        if len(args) > len(self.input_names):
            raise TypeError(
                f"入力は {len(self.input_names)} 個ですが、{len(args)} 個の値が"
                "渡されました。"
            )
        values = dict(zip(self.input_names, args))
        for key, value in kwargs.items():
            if key not in self.input_names:
                raise TypeError(f"入力 {key} はありません。")
            if key in values:
                raise TypeError(f"入力 {key} が 2 回渡されました。")
            values[key] = value
        missing = [name for name in self.input_names if name not in values]
        if missing:
            raise TypeError(f"入力 {missing} が渡されていません。")

        return values

    def resolve(self, values: dict[str, Any], target: tuple) -> Any:
        """
        入力元 (名前と出力ポートの名前) の値を取り出す関数

        Parameters
        ----------
        values: dict[str, Any]
            入力とノードの戻り値 (compute では, 渡したポートの値も
            「ノード:ポート」のキーで持つ)
        target: tuple
            名前と出力ポートの名前 (ポートの名前が無い場合は None)

        Returns
        ----------
        value: Any
            入力元の値
        """
        # 入力はそのまま, ノードはポートの取り出し方で取り出し
        # (compute でポートの値を渡した場合はその値)
        name, port = target
        paths = self.paths.get(name)
        port_name = None
        if paths is not None:
            port_name = port if port is not None else next(iter(paths))
        if paths is None:
            value = values[name]
        elif f"{name}:{port_name}" in values:
            value = values[f"{name}:{port_name}"]
        else:
            # 取り出せない場合は, どのノードのどのポートかを添える
            try:
                value = follow_path(
                    values[name], paths[port_name], name in self.lenient
                )
            except (KeyError, IndexError, AttributeError) as error:
                raise ValueError(
                    f"ノード {name} ({self.unit_names.get(name, '?')}) のポート "
                    f"{port_name} を取り出せません: "
                    + end_sentence(str(error) or type(error).__name__)
                ) from error

        return value

    def node_inputs(
        self, name: str, values: dict[str, Any]
    ) -> tuple[list, dict[str, Any]]:
        """
        1 つのノードの部品に渡す値を集める関数

        *args より前のポートと位置だけのポートは位置で, 可変の数のポートは位置で並べ,
        それ以外のポートと呼び出すときの設定の値はキーワードで渡す

        Parameters
        ----------
        name: str
            ノードの名前
        values: dict[str, Any]
            入力と, 前に計算したノードの戻り値

        Returns
        ----------
        given: tuple[list, dict[str, Any]]
            位置で渡す値と, 名前を付けて渡す値
        """
        # ポートごとの入力元の値を集めて呼び出し
        # 位置で渡すポート (*args より前) は省略しても None を置き, 可変の数のポートは
        # 位置で並べ, それ以外はキーワードで受け渡し
        connections = self.connections[name]
        args: list[Any] = []
        kwargs: dict[str, Any] = dict(self.forward_params[name])
        for port in self.ports[name]:
            items = [
                self.resolve(values, target)
                for target in connections.get(port.name, [])
            ]
            if port.variadic:
                args.extend(items)
            elif port.positional:
                args.append(items[0] if items else None)
            elif items:
                kwargs[port.name] = items[0]

        return args, kwargs

    def call_node(self, name: str, args: list, kwargs: dict) -> Any:
        """
        1 つのノードの部品を, 集めた値で計算する関数

        Parameters
        ----------
        name: str
            ノードの名前
        args: list
            位置で渡す値
        kwargs: dict
            名前を付けて渡す値

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        # 部品の中のエラーへの, 起きたノードの名前の付加
        try:
            output = self.nodes[name](*args, **kwargs)
        except Exception as error:
            self.note_error(name, error)
            raise

        return output

    def note_error(self, name: str, error: Exception) -> None:
        """
        部品の中のエラーに, 起きたノードの名前を付ける関数

        Parameters
        ----------
        name: str
            ノードの名前
        error: Exception
            エラー

        Returns
        ----------
        None
        """
        if hasattr(error, "add_note"):
            error.add_note(
                f"ノード {name} ({self.unit_names.get(name, '?')}) で起きた"
                "エラー"
            )

    def run_node(self, name: str, values: dict[str, Any]) -> Any:
        """
        1 つのノードを計算する関数

        Parameters
        ----------
        name: str
            ノードの名前
        values: dict[str, Any]
            入力と, 前に計算したノードの戻り値

        Returns
        ----------
        output: Any
            部品の戻り値
        """
        args, kwargs = self.node_inputs(name, values)
        output = self.call_node(name, args, kwargs)

        return output

    def run_order(self, names: list[str], values: dict[str, Any]) -> None:
        """
        ノードを順に計算し, 使い終わったノードの値をその場で捨てる関数

        全ての層の値を最後まで持つと, 層の数に比例したメモリが要る. 逆伝播に
        要る値は autograd が別に持つので, 学習の間に捨てても勾配は変わらない

        Parameters
        ----------
        names: list[str]
            計算するノードの名前 (計算の順)
        values: dict[str, Any]
            入力の値. 計算したノードの戻り値を, その場で書き加える (残るのは,
            モデルの出力になるノードと, 後で使うノードの戻り値だけ)

        Returns
        ----------
        None
        """
        for name in names:
            values[name] = self.run_node(name, values)
            for used in self.finished[name]:
                values.pop(used, None)

    def forward(self, *args: Any, **kwargs: Any) -> Union[Any, dict[str, Any]]:
        """
        入力から全てのノードを計算の順に計算し, 出力を返す関数

        Parameters
        ----------
        *args: Any
            定義の順の入力の値
        **kwargs: Any
            名前を付けた入力の値

        Returns
        ----------
        result: Union[Any, dict[str, Any]]
            出力が 1 つならその値, 2 つ以上なら出力の名前ごとの値の辞書
        """
        # 入力を対応させ, ノードを順に計算
        values = self.bind_inputs(args, kwargs)
        self.run_order(self.order, values)
        result = self.pick_outputs(values)

        return result

    def pick_outputs(
        self, values: dict[str, Any]
    ) -> Union[Any, dict[str, Any]]:
        """
        計算した値から, モデルの出力を取り出す関数

        Parameters
        ----------
        values: dict[str, Any]
            入力と, 計算したノードの戻り値

        Returns
        ----------
        result: Union[Any, dict[str, Any]]
            出力が 1 つならその値, 2 つ以上なら出力の名前ごとの値の辞書
        """
        result = {
            name: self.resolve(values, parse_ref(ref))
            for name, ref in self.outputs.items()
        }
        if len(result) == 1:
            result = next(iter(result.values()))

        return result

    def port_key(self, ref: str) -> str:
        """
        compute に渡した値の名前を, 入力の名前か「ノード:ポート」に直す関数

        Parameters
        ----------
        ref: str
            「入力の名前」「ノードの名前」(最初の出力ポート) か
            「ノードの名前:ポートの名前」

        Returns
        ----------
        key: str
            入力の名前か「ノードの名前:ポートの名前」

        Raises
        ----------
        ValueError
            入力にもノードにも無い名前と, ノードに無いポートの場合
        """
        # 入力はそのまま, ノードはポートの名前を補ったもの
        name, port = parse_ref(str(ref))
        if port is None and name in self.input_names:
            return name
        if name not in self.paths:
            raise ValueError(
                f"入力にもノードにも {ref} はありません。"
            )
        ports = list(self.paths[name])
        port_name = port if port is not None else ports[0]
        if port_name not in ports:
            raise ValueError(
                f"ノード {name} に出力ポート {port_name} はありません "
                f"(ポートは {'、'.join(ports)})。"
            )
        key = f"{name}:{port_name}"

        return key

    def needed_nodes(self, outputs: list[str], given: set[str]) -> list[str]:
        """
        求める出力に要るノードを, 計算の順に返す関数

        出力の入力元から前へたどり, 値を渡した入力とポートの所で止める

        Parameters
        ----------
        outputs: list[str]
            求める出力の名前 (定義の出力にあるもの)
        given: set[str]
            値を渡した入力の名前と「ノード:ポート」(port_key で直したもの)

        Returns
        ----------
        needed: list[str]
            計算するノードの名前 (計算の順)

        Raises
        ----------
        ValueError
            要る入力の値が渡されていない場合
        """
        # 出力ごとに前へたどり, 要るノードと渡されていない入力を集約
        needed_set: set[str] = set()
        missing: dict[str, list[str]] = {}
        for output in outputs:
            visited: set[str] = set()
            stack = [parse_ref(self.outputs[output])]
            while stack:
                name, port = stack.pop()
                if name in self.input_names:
                    if name not in given and name not in visited:
                        missing.setdefault(output, []).append(name)
                    visited.add(name)
                    continue
                port_name = port if port is not None else next(
                    iter(self.paths[name])
                )
                if f"{name}:{port_name}" in given or name in visited:
                    continue
                visited.add(name)
                needed_set.add(name)
                for targets in self.connections[name].values():
                    stack.extend(targets)

        # 渡されていない入力の, 出力ごとの案内
        if missing:
            lines = [
                f"出力 {output} の計算に必要な入力 "
                f"{'、'.join(sorted(names))} が渡されていません。"
                for output, names in missing.items()
            ]
            raise ValueError(
                "\n".join(lines) + "\n(途中のノードの値を渡す場合は、その"
                "ノードの名前か「ノード:ポート」をキーにし、不要な出力は "
                "outputs から除いてください)。"
            )

        # 要るノードの計算の順への並べ替え
        needed = [name for name in self.order if name in needed_set]

        return needed

    def compute(
        self, values: dict[str, Any],
        outputs: Optional[Union[str, list[str]]] = None
    ) -> dict[str, Any]:
        """
        渡した値から, 求める出力に要るノードだけを計算する関数

        値は入力だけでなく途中のノードの出力ポートにも渡せ (定義の入力元と
        同じく「ノード」か「ノード:ポート」), その値だけから求まるノードは
        計算しない. 重みはこのモデルのものをそのまま使う (復号器だけを
        呼ぶ, 品物の塔だけを呼ぶなど)

        Parameters
        ----------
        values: dict[str, Any]
            入力の名前, ノードの名前 (最初の出力ポート) か「ノード:ポート」ごとの
            値
        outputs: Optional[Union[str, list[str]]] = None
            求める出力の名前 (1 つなら文字, 複数ならリスト), None なら
            全ての出力

        Returns
        ----------
        result: dict[str, Any]
            求めた出力の名前ごとの値 (出力が 1 つでも辞書)

        Raises
        ----------
        TypeError
            values が辞書でない場合
        ValueError
            出力か値の名前が無い場合と, 要る入力の値が渡されていない場合
        """
        # 求める出力と, 渡した値の名前の確認
        if not isinstance(values, dict):
            raise TypeError(
                "values は名前ごとの値の辞書で渡してください "
                "(例: {\"z\": z})。"
            )
        if outputs is None:
            names = list(self.outputs)
        elif isinstance(outputs, str):
            names = [outputs]
        else:
            names = list(dict.fromkeys(outputs))
        unknown = [name for name in names if name not in self.outputs]
        if unknown:
            raise ValueError(
                f"出力 {'、'.join(map(str, unknown))} はありません (出力は "
                f"{'、'.join(self.outputs)})。"
            )
        given = {self.port_key(key): value for key, value in values.items()}

        # 要るノードだけを計算の順に計算
        computed = dict(given)
        self.run_order(self.needed_nodes(names, set(given)), computed)

        # 求めた出力の取り出し
        result = {
            name: self.resolve(computed, parse_ref(self.outputs[name]))
            for name in names
        }

        return result


def build_model(
    spec: Union[str, Path, dict], seed: Optional[int] = None,
    load_weights: bool = True, base_dir: Optional[Union[str, Path]] = None,
    fetch: bool = True, weights_dirs: Optional[list] = None,
    pretrained: bool = True
) -> Union[GraphModel, "FormulaModel"]:
    """
    モデルの定義から nn.Module を組み立てる関数

    外部の重み (ノードの weights) を読んだ場合の報告は, 組み立てたモデルの
    weights_report に入る. 報告はノードごとの辞書のリストで, 読めた重み
    (loaded), 形の違う重み (mismatched), ファイルに無い重み (new),
    使わなかった重み (unused) の数と, ライセンスの情報 (license.
    pretrained_info と同じ形) を持つ

    Parameters
    ----------
    spec: Union[str, Path, dict]
        モデルの定義, またはその YAML か JSON のファイルのパス
    seed: Optional[int] = None
        重みの初期値の乱数の種, None の場合は今の乱数の状態のまま
    load_weights: bool = True
        外部の重みを読むか (学習した重みを後から load_state_dict で読む
        場合は False). 部品の引数で読む学習済みの重み (pretrained: true
        など) は, False でも組み立てのときに読む (読まないなら pretrained も
        False にする)
    base_dir: Optional[Union[str, Path]] = None
        外部の重みの相対のパスの元のディレクトリ, None の場合は定義の
        ファイルのディレクトリ (辞書で渡した場合は今のディレクトリ)
    fetch: bool = True
        外部の重みのライセンスを読むのにネットワークを使うか
    weights_dirs: Optional[list] = None
        外部の重みを読んでよいディレクトリ (base_dir と, 環境変数
        ML_MODELCONTROL_WEIGHTS_DIRS のものに加える)
    pretrained: bool = True
        部品の引数 (pretrained: true など) で頼まれた, 配布元の学習済みの重
        みを読むか. 全ての重みを後から load_state_dict で読む場合は, False
        にすると読まずに形だけを組み立てる (重みの有る無しで計算が変わるこ
        とのある torchvision の部品は, False でも読む). 重みを読まない公開
        のモデルの設定は, base_dir の hub_settings (save_hub_settings で写
        したもの) を先に見る

    Returns
    ----------
    model: Union[GraphModel, "FormulaModel"]
        組み立てたモデル. 式でつないだモデルの定義 (formula があるもの) なら
        FormulaModel

    Raises
    ----------
    SpecError
        定義にエラーがある場合 (issues に, validate と同じ形のエラーと注意
        の一覧が入る)
    NodeBuildError
        部品を作れない場合, 外部の重みを読めない場合, パラメータの名前が
        無い場合, 共有の形が違う場合. 外部の重みは, 読んでよいディレクトリ
        の外にあるもの, テンソル以外の値を含むもの, 大きさが上限を超える
        ものを読まない. 上限は既定で 4 GiB で, 環境変数
        ML_MODELCONTROL_WEIGHTS_MAX_BYTES で変えられる
    ValueError
        定義のファイルを読めない場合 (load_spec と同じ) と, load_weights が
        True で環境変数 ML_MODELCONTROL_WEIGHTS_MAX_BYTES が整数でない場合
    OSError
        定義のファイルが無い場合など
    """
    # 定義を読み込んで確かめ, エラーがあれば組み立てずにエラー
    source = spec
    spec = load_spec(spec)
    analysis = analyze(spec)
    if not analysis.ok:
        raise SpecError([vars(issue) for issue in analysis.issues])
    if base_dir is None and isinstance(source, (str, Path)):
        base_dir = Path(source).parent
    if is_formula(spec):
        # 式の計算は, 式でつないだモデルを使うときだけ読む
        from ml_modelcontrol.formula.model import FormulaModel

        # 同じ形のモデルが同じ重みで始まらないように, 種を 1 つずつずらす
        return FormulaModel(spec, {
            name: build_model(
                item["spec"], None if seed is None else seed + index,
                load_weights, base_dir, fetch, weights_dirs, pretrained
            ) for index, (name, item) in enumerate(
                (spec.get("models") or {}).items()
            )
        })

    # 外部の重みを読む設定 (相対のパスの元は定義のファイルのディレクトリ) と, 公
    # 開のモデルの配布元から何を読むか
    context = None
    if load_weights:
        context = make_context(Path(base_dir or "."), fetch, weights_dirs)
    place = None if base_dir is None else Path(base_dir) / PLACE

    # 種を決めた場合は, 外の乱数の状態を変えずに初期値を決めて組み立て
    token = LOAD_CONTEXT.set(context)
    reading = HUB_READING.set(HubReading(place, pretrained))
    try:
        if seed is None:
            model = GraphModel(spec, analysis)
            return model
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = GraphModel(spec, analysis)
    finally:
        LOAD_CONTEXT.reset(token)
        HUB_READING.reset(reading)

    return model
