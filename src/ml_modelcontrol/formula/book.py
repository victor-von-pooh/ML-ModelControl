# 途中の量と繰り返しの式, それぞれの式が使う名前. 計算はしないので PyTorch を
# 読まない (問題の設定の画面が, 書いた式をその場で確かめるため)
import ast
from typing import Iterable, Mapping, Optional

from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, formula_names, parse_formula
)

# 途中の量が自分自身に戻るときに, 文に添える直し方
LOOP_ADVICE = "前の値を使って進めたいときは、繰り返しとして書いてください。"

# 繰り返しの中で使う, 今の回数 (0 から) の名前
STEP = "step"

# 学習の進み具合の名前. 学習の間に 0 から 1 に進み, 検証とテストでは 1
PROGRESS = "progress"


class Loop:
    def __init__(self, name: str, settings: Mapping, models: Iterable[str]):
        # 名前と, 進める回数を保存
        self.name = name
        self.steps = int(settings["steps"])

        # 状態ごとの, 始めの値と次の値の式を保存
        self.starts, self.nexts = {}, {}
        for state, item in settings["state"].items():
            self.starts[state], self.nexts[state] = (
                parse_formula(str(item[key]), models, mixed=True)
                for key in ("start", "next")
            )


class Book:
    def __init__(
        self, models: Optional[Mapping[str, Optional[Mapping]]] = None,
        rows: Optional[Mapping[str, str]] = None,
        loops: Optional[Mapping[str, Mapping]] = None,
        trees: Iterable[ast.expr] = (), advice: str = LOOP_ADVICE
    ):
        # モデルを括弧なしで書いたときに渡す名前と, 名前を付けて渡すときの
        # モデルの引数の名前を保存 (別の行のモデルを呼ぶ行は, 書かなければ
        # 元の行と同じ)
        given = {name: (item or {}).get("inputs") or (
            (models or {}).get((item or {}).get("of")) or {}
        ).get("inputs") or () for name, item in (models or {}).items()}
        self.models = {
            name: tuple(item.values() if isinstance(item, Mapping) else item)
            for name, item in given.items()
        }
        self.takes = {name: tuple(item) for name, item in given.items()
                      if isinstance(item, Mapping)}

        # モデルの出力に付けた名前を保存
        self.outputs = {
            output: name for name, item in (models or {}).items()
            for output in (item or {}).get("outputs") or ()
        }

        # 途中の量と繰り返しの式を保存
        self.rows = {name: parse_formula(str(text), self.models, mixed=True)
                     for name, text in (rows or {}).items()}
        self.loops = {name: Loop(name, item, self.models)
                      for name, item in (loops or {}).items()}
        self.owners = {state: loop for loop in self.loops.values()
                       for state in loop.starts}

        # 自分自身に戻る式の直し方 (1 歩前の値の残し方が, 使う側で違うため)
        self.advice = advice

        # d で微分する名前 (値を作るときに, 微分できるようにする) と, 乱数を
        # 引く式があるかを保存
        every = [
            *self.rows.values(), *trees,
            *(item for loop in self.loops.values()
              for item in (*loop.starts.values(), *loop.nexts.values()))
        ]
        self.slopes = slope_names(every)
        self.random = draws_any(every)

        # 名前ごとに, 計算に要る名前を調べた結果の入れ物を用意
        self.found: dict = {}

    def __contains__(self, name: str) -> bool:
        """
        計算して求める名前かを返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        derived: bool
            モデル, その出力, 途中の量, 繰り返しの状態のどれかなら True
        """
        derived = any(name in part for part in (
            self.models, self.outputs, self.rows, self.owners
        ))

        return derived

    def reach(
        self, name: str, held: frozenset = frozenset(), path: tuple = ()
    ) -> frozenset:
        """
        名前の値を計算するのに要る全ての名前を, たどって返す関数

        Parameters
        ----------
        name: str
            名前
        held: frozenset = frozenset()
            値が決まっているので, その先をたどらない名前
        path: tuple = ()
            ここまでにたどった名前と, そのときに値が決まっていた名前

        Returns
        ----------
        names: frozenset
            要る名前 (自分も含む)

        Raises
        ----------
        FormulaError
            途中の量が自分自身を使う場合
        """
        if name in held or name not in self:
            return frozenset([name])
        if (name, held) in self.found:
            return self.found[name, held]
        loop = self.owners.get(name)
        # 繰り返しの中では状態の値が決まっているので, 同じ途中の量に戻って
        # も, 決まっている名前が違えば自分自身には戻っていない
        key = (name if loop is None else loop, held)
        if key in path:
            raise FormulaError(
                f"{name} の式をたどると、{name} 自身に戻ります。"
                f"{self.advice}"
            )
        path = (*path, key)

        # 直に使う名前を, 順にたどる
        names = {name}
        if loop is not None:
            states = frozenset([*loop.starts, STEP])
            for tree in loop.starts.values():
                for child in formula_names(tree):
                    names |= self.reach(child, held, path)
            for tree in loop.nexts.values():
                for child in formula_names(tree):
                    names |= self.reach(child, held | states, path) - states
        else:
            children = (
                formula_names(self.rows[name]) if name in self.rows
                else [self.outputs[name]] if name in self.outputs
                else self.models[name]
            )
            for child in children:
                names |= self.reach(child, held, path)
        self.found[name, held] = frozenset(names)

        return self.found[name, held]

    def step_uses(self, name: str, tree: ast.expr) -> tuple[list, list]:
        """
        式が繰り返しの状態を使う所を, 歩の番号を選ぶ所と, 選ばない所に分ける
        関数

        繰り返しの中で計算する途中の量は, いつも 1 歩分の値を使うので, その式
        の中の添字は歩の番号とみなさない

        Parameters
        ----------
        name: str
            状態の名前
        tree: ast.expr
            at の中の式

        Returns
        ----------
        uses: tuple[list, list]
            歩の番号を選ぶ所と, 選ばない所のリスト. 要素は (w[-1] のような番号
            を選ぶ式か, 番号を選ばずに使う名前, それを使う tree の中の書き方)
            の組
        """
        loop = self.owners[name]
        states = frozenset([*loop.starts, STEP])
        inside = {found for part in loop.nexts.values()
                  for child in formula_names(part)
                  for found in self.reach(child, states)}
        every = frozenset([*self.owners, STEP])

        # 式と, それを囲む歩の番号の式 (無ければ空) と, たどり始めた tree の
        # 中の書き方 (tree の中なら空) を, 順にたどる
        picked, plain, seen = [], [], set()
        waiting = [(tree, "", "")]
        while waiting:
            node, pick, start = waiting.pop()
            if isinstance(node, ast.Subscript):
                if not pick and self.picks_step(name, node):
                    pick = ast.unparse(node)
                waiting += [(node.value, pick, start), (node.slice, "", start)]
            elif isinstance(node, ast.Call):
                # 中の at が替える名前は, その at の中では使わない
                inner = {item.arg for item in node.keywords}
                if node.func.id != "at" or name not in inner:
                    waiting += [(item, pick, start) for item in node.args]
                waiting += [(item.value, "", start) for item in node.keywords]
            elif not isinstance(node, ast.Name):
                waiting += [(item, pick, start)
                            for item in ast.iter_child_nodes(node)]
            elif node.id == name or node.id in inside:
                if name in self.reach(node.id, every):
                    text = pick or node.id
                    (picked if pick else plain).append((text, start or text))
            elif (node.id, bool(pick)) not in seen:
                seen.add((node.id, bool(pick)))
                waiting += [(*part, start or pick or node.id)
                            for part in self.parts(node.id, loop, pick)]

        return picked, plain

    def parts(self, name: str, loop: Loop, pick: str) -> list[tuple]:
        """
        名前の値を計算する式を, 1 段だけたどって返す関数

        Parameters
        ----------
        name: str
            名前
        loop: Loop
            たどらない繰り返し
        pick: str
            名前を囲む, 歩の番号の式 (無ければ空)

        Returns
        ----------
        parts: list[tuple]
            式と, それを囲む歩の番号の式. 別の繰り返しの状態に付けた番号は, そ
            の繰り返しの歩を選ぶので, 囲む式から除く
        """
        if name in self.rows:
            parts = [(self.rows[name], pick)]
        elif name in self.outputs or name in self.models:
            names = [self.outputs[name]] if name in self.outputs else (
                self.models[name]
            )
            parts = [(ast.Name(id=item), pick) for item in names]
        elif name in self.owners and self.owners[name] is not loop:
            other = self.owners[name]
            parts = [(item, "") for part in (other.starts, other.nexts)
                     for item in part.values()]
        else:
            parts = []

        return parts

    def picks_step(self, name: str, tree: ast.Subscript) -> bool:
        """
        繰り返しの外の添字が, 状態の歩の番号を選ぶかを返す関数

        繰り返しの外では, 状態を使う値にも 1 つ目の軸に歩が並ぶ. 状態の名前に
        付けた w[-1] のほか, (2 * w)[-1] や, w から計算した z に付けた z[-1]
        も, 歩の番号を選ぶ

        Parameters
        ----------
        name: str
            状態の名前
        tree: ast.Subscript
            添字の付いた式

        Returns
        ----------
        picks: bool
            歩の番号を選ぶなら True
        """
        if isinstance(tree.value, ast.Name) and tree.value.id == name:
            return True

        # z[:, 0] のように 1 つ目の軸を全て残す添字は, 歩を選ばない
        first = tree.slice
        if isinstance(first, ast.Tuple) and first.elts:
            first = first.elts[0]
        if isinstance(first, ast.Slice) and not any(
            (first.lower, first.upper, first.step)
        ):
            return False

        # 別の繰り返しの状態に付けた添字は, その繰り返しの歩の番号なので, 状
        # 態の先はたどらない
        states = frozenset([*self.owners, STEP])
        picks = any(name in self.reach(child, states)
                    for child in formula_names(tree.value))

        return picks


def draws_any(trees: Iterable[ast.expr]) -> bool:
    """
    乱数を引く関数を使う式があるかを返す関数

    Parameters
    ----------
    trees: Iterable[ast.expr]
        全ての式の構文木

    Returns
    ----------
    found: bool
        1 つでもあれば True
    """
    found = any(
        isinstance(node, ast.Call) and node.func.id in DRAWS
        for tree in trees for node in ast.walk(tree)
    )

    return found


def slope_names(trees: Iterable[ast.expr]) -> frozenset:
    """
    d の 2 つ目からに書いた名前を集める関数

    Parameters
    ----------
    trees: Iterable[ast.expr]
        全ての式の構文木

    Returns
    ----------
    names: frozenset
        微分する名前
    """
    names = frozenset(
        item.id for tree in trees for node in ast.walk(tree)
        if isinstance(node, ast.Call) and node.func.id == "d"
        for item in node.args[1:] if isinstance(item, ast.Name)
    )

    return names
