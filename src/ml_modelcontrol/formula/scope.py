# 式が名前を引く所. 渡した値, モデル, 途中の量, 繰り返しを 1 つの名前の表で
# 扱う. 途中の量は使うときに 1 回だけ計算し, at と繰り返しで値を替えたとき
# は, 替えた名前に依る量だけを計算し直す
import ast
import inspect
import math
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
from torch import nn

from ml_modelcontrol.formula.book import PROGRESS, STEP, Book, Loop
from ml_modelcontrol.formula.compute import (
    ShapeError, all_hold, check_count, check_order, compute, is_whole,
    numbers_of, shape_text, tensor_of
)
from ml_modelcontrol.formula.syntax import FormulaError, normal_name
from ml_modelcontrol.places import in_portions

# 重みに使うと, 学習の小さな更新が丸めで消える型
HALVES = (torch.float16, torch.bfloat16)


class RowError(FormulaError):
    def __init__(self, row: str, reason: str):
        # 起きた行と理由をつなげて, エラーの文を作成
        super(RowError, self).__init__(f"{row}: {reason}")

        # 使う側の行の名前を付けずに伝えられるように, 行と理由を保存
        self.row = row
        self.reason = reason


class ShapeChange(RowError):
    def __init__(self, name: str, before: torch.Tensor, following: Mapping):
        # 形が変わった状態の行と, 前と後の形をエラーの文に入れる
        super(ShapeChange, self).__init__(
            f"「{name}」の次の値",
            "進める前と後で形が変わります "
            f"({shape_text(before)} から {shape_text(following[name])})。"
        )

        # 始めの値を広げて進め直せるように, 状態の名前と, 進めた後の全ての状
        # 態の形を保存
        self.name = name
        self.shapes = {key: value.shape for key, value in following.items()}


class Outputs(tuple):
    # モデルの 2 つ以上の出力 (番号でも, モデルが付けた名前でも選べる)
    names: tuple

    def __new__(
        cls, values: Iterable[Any], names: Iterable[str] = ()
    ) -> "Outputs":
        """
        出力を並べた組を作る関数

        Parameters
        ----------
        values: Iterable[Any]
            出力
        names: Iterable[str] = ()
            モデルが付けた出力の名前

        Returns
        ----------
        outputs: Outputs
            組
        """
        outputs = super().__new__(cls, values)
        outputs.names = tuple(names)

        return outputs


class Scope:
    def __init__(
        self, values: Mapping[str, Any], book: Optional[Book] = None,
        networks: Optional[Mapping[str, nn.Module]] = None,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        parent: Optional["Scope"] = None, changed: Iterable[str] = (),
        skips: bool = False
    ):
        # 途中の量などの定義と, 名前ごとのモデルを保存
        self.book = Book() if book is None else book
        self.networks = dict(networks or {})

        # 乱数生成器 (None なら学習の乱数) と, 作る値を置くデバイスを保存
        self.generator = generator
        self.device = device_of(values.values()) if device is None else device

        # 解けない方程式の答えを, エラーにせず NaN にするかを保存 (いくつもの候
        # 補を試す所では, 方程式が解けない候補だけを避ける)
        self.skips = skips

        # 渡した値 (座標, 変数, データ, 決まっている値) を保存
        # (名前の字は, 式を読んだときと同じ形にそろえる)
        self.values = {}
        for name, value in values.items():
            name = normal_name(name)
            self.values[name] = self.marked(name, value)

        # 値を替える前の Scope と, 替えた名前を保存
        self.parent = parent
        self.changed = frozenset(changed)

        # 計算した途中の量の入れ物と, 計算できないときに添える案内 (at が点の
        # 数を替えたときだけ) を用意
        self.kept: dict = {}
        self.note = ""

        # 途中の量を計算したときに, 勾配を計算する状態だったかを保存
        self.tracked: dict = {}

    def marked(self, name: str, value: Any) -> Any:
        """
        d で微分する名前の値を, 微分できるようにする関数

        Parameters
        ----------
        name: str
            名前
        value: Any
            値

        Returns
        ----------
        value: Any
            勾配を求められる値 (微分しない名前なら元の値)
        """
        if name in self.book.slopes and isinstance(value, torch.Tensor) and (
            value.is_floating_point() and not value.requires_grad
        ):
            value = value.detach().requires_grad_()

        return value

    def __getitem__(self, name: str) -> Any:
        """
        名前の値を返す関数 (途中の量は, 初めて使うときに計算)

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        value: Any
            値

        Raises
        ----------
        FormulaError
            無い名前の場合と, 途中の量か繰り返しを計算できない場合 (起きた行の
            名前を持つ RowError)
        """
        if name in self.values:
            return self.values[name]
        if name not in self.book:
            if name == "pi":
                return math.pi
            if name == PROGRESS:
                raise FormulaError(
                    f"{name} (学習の進み具合) は、決まっている値や始めの値のよ"
                    "うに、学習の前に 1 回だけ計算する式では使えません。小さく"
                    "する式、測る式、そこで使う途中の量で使ってください。"
                )
            if name == STEP and self.book.loops:
                raise FormulaError(
                    f"{name} は、繰り返しの中だけで使う歩の番号 (0 から) で"
                    f"す。繰り返しの外では、at(…, {name}=0) のように番号を渡し"
                    "てください。"
                )
            named = [item for item in self.values if item != PROGRESS]
            always = [f"{PROGRESS} (学習の進み具合)"] if (
                PROGRESS in self.values
            ) else []
            known = "、".join([
                *named, *self.book.models, *self.book.outputs,
                *self.book.rows, *self.book.owners, *always
            ])
            raise FormulaError(
                f"{name} という名前がありません。使える名前: {known}。"
            )

        # 替えた名前に依らない量は, 替える前の値をそのまま使う
        if self.parent is not None and not (
            self.book.reach(name, self.changed) & self.changed
        ):
            return self.parent[name]
        # 勾配を計算しない状態で求めた値は, 微分できないので使い回さない
        tracked = torch.is_grad_enabled()
        if name not in self.kept or (tracked and not self.tracked[name]):
            self.book.reach(name)
            self.tracked[name] = tracked
            if name in self.book.owners:
                states = self.repeated(self.book.owners[name])
                self.kept.update(states)
                self.tracked.update(dict.fromkeys(states, tracked))
            elif name in self.book.rows:
                self.kept[name] = self.marked(name, row_value(
                    f"「{name}」の式", self.book.rows[name], self
                ))
            elif name in self.book.outputs:
                self.kept[name] = self.named(name)
            else:
                self.kept[name] = self.output(name)

        return self.kept[name]

    def output(self, name: str) -> Any:
        """
        括弧なしで書いたモデルの出力を計算する関数

        Parameters
        ----------
        name: str
            モデルの名前

        Returns
        ----------
        value: Any
            決めた入力を渡した出力

        Raises
        ----------
        FormulaError
            渡す値を決めていないモデルの場合
        """
        inputs = self.book.models[name]
        if not inputs:
            raise FormulaError(
                f"{name} はモデルです。{name}(…) のように、渡す値を括弧の中に"
                "書いてください。"
            )
        value = self.called(name, [self[item] for item in inputs])

        return value

    def named(self, name: str) -> Any:
        """
        名前を付けたモデルの出力を取り出す関数

        定義の出力と同じ名前ならその出力を, 定義に付けられない日本語などの名前
        なら, 名前を並べた順の出力を選ぶ. 2 つの名前が同じ出力になるときは断る

        Parameters
        ----------
        name: str
            出力の名前

        Returns
        ----------
        value: Any
            出力

        Raises
        ----------
        FormulaError
            モデルにその出力が無い場合
        """
        model = self.book.outputs[name]
        written = [output for output, owner in self.book.outputs.items()
                   if owner == model]
        order = written.index(name)
        value = self[model]
        if not isinstance(value, Outputs):
            value = (value,)
        elif name in value.names:
            order = value.names.index(name)
        elif value.names and name.isascii():
            # 定義の名前には英数字しか使えないので, 日本語の名前は必ず定義と違う.
            # それは書いた順で選び, 英数字の書き間違いだけを断る
            raise FormulaError(
                f"モデル {model} に {name} という出力がありません。使える"
                f"名前: {'、'.join(value.names)}。"
            )
        elif set(value.names[order:order + 1]) & set(written):
            # 同じ順番の出力を, 定義と同じ名前でも選んでいる. このまま選ぶと, 2 つ
            # の名前が同じ出力になり, 使わない出力が残る
            raise FormulaError(
                f"モデル {model} の {name} がどの出力か決められません。"
                f"{order + 1} 番目の出力は、名前の {value.names[order]} で選ん"
                f"でいます。使える名前: {'、'.join(value.names)}。"
            )
        if order >= len(value):
            raise FormulaError(
                f"モデル {model} の出力は {len(value)} つなので、{name} に"
                "当たるものがありません。"
            )

        return value[order]

    def called(self, name: str, inputs: list) -> Any:
        """
        モデルに値を渡して計算する関数

        Parameters
        ----------
        name: str
            モデルの名前
        inputs: list
            渡す値 (数は, ほかの値と同じ件数に広げる. 数だけなら, 1 件の
            1 列の値にする)

        Returns
        ----------
        value: Any
            出力 (2 つ以上なら, 添字で選べる組)

        Raises
        ----------
        FormulaError
            モデルが無い場合
        """
        if name not in self.networks:
            raise FormulaError(f"{name} というモデルが渡されていません。")
        likes = self.likes(name, len(inputs))
        inputs = [fitted(item, like) for item, like in zip(inputs, likes)]
        place = next((
            place for place, item in enumerate(inputs)
            if isinstance(item, torch.Tensor) and item.ndim
        ), None)
        sizes = self.spread_sizes(name, inputs, place)
        inputs = [
            item if isinstance(item, torch.Tensor) and item.ndim
            else lone(item, self.device) if place is None
            else spread(item, inputs[place], size)
            for item, size in zip(inputs, sizes)
        ]
        if len(inputs) != 1 or not is_listed(inputs[0], likes[0]):
            return self.passed(name, inputs)

        # 並べた点は 1 点を 1 行にして計算し, 出力も同じ並びに戻す
        # (u(観測点) = 観測値 のように, 並べた値とそのまま比べられるように)
        value = self.passed(name, [inputs[0][:, None]])
        value = (
            Outputs(map(listed, value), value.names)
            if isinstance(value, Outputs) else listed(value)
        )

        return value

    def spread_sizes(
        self, name: str, inputs: list, place: Optional[int]
    ) -> list[Sequence[int]]:
        """
        1 つの数を広げる形を, 渡す値の順に返す関数

        画像と一緒に渡した時刻のように, ほかの値と軸の数が違うことがあるので,
        モデルの定義に書いた形を使う

        Parameters
        ----------
        name: str
            モデルの名前
        inputs: list
            渡す値
        place: Optional[int]
            形を合わせる値の番号 (数だけなら None)

        Returns
        ----------
        sizes: list[Sequence[int]]
            広げる形 (定義から決まらなければ, 合わせる値の最後の軸を 1 にした
            形)
        """
        if place is None:
            return [()] * len(inputs)
        sample = inputs[place]
        usual = (*sample.shape[:-1], 1) if sample.ndim > 1 else sample.shape
        shapes = getattr(self.networks[name], "input_shapes", None) or {}
        names = list(self.book.takes.get(name) or shapes)
        wanted = [shapes.get(item) or () for item in names]
        if len(names) != len(inputs) or not wanted[place]:
            return [usual] * len(inputs)

        # 1 件の形の前に残る軸が, 件数の軸. 2 つ以上の値を受け取る所を 1 つの数
        # で埋めて渡すことはしない (書き間違いに気付けなくなるため)
        rows = sample.shape[:max(sample.ndim - len(wanted[place]), 0)]
        sizes = [
            (*rows, *size) if rows and set(size) == {1} else usual
            for size in wanted
        ]

        return sizes

    def likes(self, name: str, count: int) -> list[Optional[torch.Tensor]]:
        """
        モデルの行に書いた, 受け取る値を順に返す関数

        Parameters
        ----------
        name: str
            モデルの名前
        count: int
            渡す値の数

        Returns
        ----------
        likes: list[Optional[torch.Tensor]]
            受け取る値の例 (座標かデータでない所と, 数が合わないモデルでは
            None)
        """
        names = self.book.models.get(name, ())
        likes = [self.values.get(item) for item in names] if (
            len(names) == count
        ) else [None] * count

        return likes

    def passed(self, name: str, inputs: list[torch.Tensor]) -> Any:
        """
        形をそろえた値をモデルに渡して計算する関数

        Parameters
        ----------
        name: str
            モデルの名前
        inputs: list[torch.Tensor]
            渡す値

        Returns
        ----------
        value: Any
            出力 (2 つ以上なら, 添字で選べる組)

        Raises
        ----------
        FormulaError
            渡す値の数が合わない場合
        ShapeError
            数, 並び, 整数をそのまま渡して, モデルが受け取る値と合わない場合
        """
        # 引数の名前を書いたモデルと, ML-ModelControl のモデル (定義の入力の
        # 名前で受け取る) には, 名前を付けて渡す
        network = self.networks[name]
        names = self.book.takes.get(name) or (
            getattr(network, "input_names", None)
        )
        named = isinstance(names, (Mapping, list, tuple))
        if named and len(names) != len(inputs):
            raise count_error(name, list(names), len(inputs))
        try:
            value = in_portions(network, lambda parts: (
                network(**dict(zip(names, parts))) if named
                else network(*parts)
            ), inputs)
        except TypeError as error:
            names = refused_names(network, inputs)
            if not names:
                raise
            raise count_error(name, names, len(inputs)) from error
        except RuntimeError as error:
            advice = input_advice(name, inputs, str(error))
            if not advice:
                raise
            raise ShapeError(advice) from error
        if isinstance(value, Mapping):
            # 学習済みのモデルは, 式で使えないもの (生成のために残した途中の
            # 計算など) も一緒に返すので除く
            value = {key: widened(item) for key, item in value.items()
                     if isinstance(item, torch.Tensor)}
            value = Outputs(value.values(), value)
        elif isinstance(value, (tuple, list)):
            value = Outputs(map(widened, value))
        value = widened(value)
        if isinstance(value, Outputs) and len(value) == 1:
            value = value[0]

        return value

    def draw(self, name: str, inputs: list) -> torch.Tensor:
        """
        乱数を引く関数

        どの機器でも同じ値になるように, CPU で引いてから移す

        Parameters
        ----------
        name: str
            normal, uniform, randint, noise, uniform_noise, pick のどれか
        inputs: list
            noise と uniform_noise なら形をまねる値, pick なら logits, ほかは
            並べる数 (randint は始めに上限)

        Returns
        ----------
        value: torch.Tensor
            引いた値

        Raises
        ----------
        FormulaError
            並べる数が正の整数でないか, 多すぎる場合と, pick の logits から
            確率を計算できない場合
        """
        if name == "pick":
            return self.picked(tensor_of(inputs[0]))
        if name in ("noise", "uniform_noise"):
            like = tensor_of(inputs[0])
            function = torch.randn if name == "noise" else torch.rand
            value = function(like.shape, generator=self.generator,
                             dtype=like.dtype)
            # log を取っても無限大にならないように, 0 だけを除外
            if name == "uniform_noise" and not value.is_complex():
                value = value.clamp(min=torch.finfo(value.dtype).tiny)
            value = value.to(like.device)
            return value
        sizes = [
            int(item) if isinstance(item, (int, float)) and (
                float(item).is_integer() and item > 0
            ) else None for item in inputs
        ]
        if None in sizes:
            alike = {"normal": "noise", "uniform": "uniform_noise"}.get(name)
            raise FormulaError(
                f"{name} の括弧の中には、正の整数を書いてください。例: "
                f"{name}(256, 2)。" + (
                    f"ほかの値と同じ形にするときは、{alike}(x) と書きます。"
                    if alike else ""
                )
            )
        # randint の 1 つ目は値の上限なので, 作る数に数えない
        check_count(name, *sizes[name == "randint":])
        if name == "randint":
            value = torch.randint(sizes[0], sizes[1:] or [1],
                                  generator=self.generator)
        elif name == "normal":
            value = torch.randn(sizes, generator=self.generator)
        else:
            value = torch.rand(sizes, generator=self.generator)
        value = value.to(self.device)

        return value

    def picked(self, logits: torch.Tensor) -> torch.Tensor:
        """
        最後の軸の確率に従って, 番号を 1 つずつ引く関数

        Parameters
        ----------
        logits: torch.Tensor
            softmax に通す前の値 (確率の log でもよい)

        Returns
        ----------
        value: torch.Tensor
            引いた番号 (最後の軸を除いた形の整数. 勾配は流れない)

        Raises
        ----------
        FormulaError
            軸が無いか, 複素数か, NaN か無限大がある場合
        """
        chances = chances_of(logits)
        value = torch.multinomial(
            chances.reshape(-1, chances.shape[-1]), 1,
            generator=self.generator
        )
        value = value.reshape(logits.shape[:-1]).to(logits.device)

        return value

    def moved(self, places: Mapping[str, Any], tree: ast.expr) -> "Scope":
        """
        座標などの値を替えた, 新しい Scope を返す関数

        Parameters
        ----------
        places: Mapping[str, Any]
            名前から, 替える値
        tree: ast.expr
            値を替えてから計算する式

        Returns
        ----------
        scope: Scope
            替えた名前に依る量を計算し直す Scope

        Raises
        ----------
        FormulaError
            モデルの名前の場合と, 繰り返しの状態を 1 歩分の値と全ての歩の値の
            どちらに替えるのかを決められない場合
        """
        changed, single = {}, set()
        for name, value in places.items():
            if name in self.book.models:
                raise FormulaError(
                    f"at でモデル {name} は替えられません。渡す値を替えるときは"
                    f" {name}(…) と書いてください。"
                )
            if name == STEP and STEP not in self.values and self.book.loops:
                changed[name] = step_number(value)
                single.add(name)
                continue
            old = self[name]
            if name in self.book.owners and name not in self.values and (
                self.takes_step(name, value, tree)
            ):
                single.add(name)
            if isinstance(old, torch.Tensor):
                value = placed(name, value, old, name in single)
                if old.requires_grad and not value.requires_grad:
                    value.requires_grad_()
            changed[name] = value
        self.check_steps({
            name for name in single
            if name == STEP or changed[name].ndim < self[name].ndim
        }, tree)

        # ほかの値から計算した場所を渡したときは, 動かす値を全てつなぎ直す.
        # at(d(u, x), t=x) が, t を通さない x だけの微分になるように
        if any(isinstance(value, torch.Tensor) and value.grad_fn is not None
               for value in changed.values()):
            for name, value in {**self.counted(), **self.values}.items():
                moving = isinstance(value, torch.Tensor) and (
                    value.requires_grad
                    and (name in self.values or name in self.book.slopes)
                )
                if moving and name not in changed:
                    changed[name] = value.clone()
        scope = self.child(changed)
        if any(isinstance(changed[name], torch.Tensor) and changed[name].ndim
               and len(changed[name]) != len(self[name])
               for name in places if name not in single):
            scope.note = (
                "at で点の並びを渡すときは、他の座標にも同じ数の点を渡して"
                "ください。"
            )

        return scope

    def takes_step(self, name: str, value: Any, tree: ast.expr) -> bool:
        """
        at の中の式が, 繰り返しの状態を 1 歩分の値として使うかを返す関数

        w[-1] のように歩の番号を選ぶ式なら, 全ての歩が並んだ値を使うとみなす

        Parameters
        ----------
        name: str
            状態の名前
        value: Any
            at で渡した値
        tree: ast.expr
            at の中の式

        Returns
        ----------
        single: bool
            1 歩分の値として使うなら True

        Raises
        ----------
        FormulaError
            1 歩分の値か全ての歩の値かを決められない場合 (どちらかに決めると,
            歩の数だけ倍になった合計などが, 止まらずに答えになるため)
        """
        picked, plain = self.book.step_uses(name, tree)
        given, row = tensor_of(value), self[name].shape[1:]
        if plain and given.numel() != 1 and given.shape == (1, *row):
            raise FormulaError(
                f"at の {name}= に渡した値は、1 歩だけの並び "
                f"({shape_text(given)}) です。1 歩分の値は、{name}[-1:] でなく"
                f" {name}[-1] のように、番号を 1 つ書いて選んでください。"
            )
        if picked and plain and (given.numel() == 1 or given.shape == row):
            # 式に書いた名前で伝える (同じ途中の量の中に両方があれば, その中の
            # 名前)
            pick, use = next(
                ((left[1], right[1]) for left in picked for right in plain
                 if left[1] != right[1]), (picked[0][0], plain[0][0])
            )
            raise FormulaError(
                f"at で {name} を 1 歩分の値に替える式に、歩の番号を選ぶ "
                f"{pick} と、番号を選ばない {use} の両方があります。別の at に"
                f"分けて書いてください。例: at({use}, {name}=…) と "
                f"at({pick}, {name}=…)。"
            )

        return not picked

    def check_steps(self, single: set, tree: ast.expr) -> None:
        """
        1 歩分の値に替えた状態か, 番号を決めた step と一緒に使う状態が, 全て
        の歩の値のまま残っていないかを確かめる関数

        データの件数と歩の数が同じだと, 件と歩を取り違えた計算が止まらない

        Parameters
        ----------
        single: set
            1 歩分の値に替えた状態の名前 (番号を決めたなら step も)
        tree: ast.expr
            at の中の式

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            全ての歩の値のまま使う状態がある場合
        """
        for name in sorted(single):
            if name == STEP:
                states, change = self.book.owners, " の番号を決めた"
            elif self.book.step_uses(name, tree)[1]:
                states = self.book.owners[name].starts
                change = " を 1 歩分の値に替えた"
            else:
                continue
            for other in states:
                if other in single or other in self.values or (
                    not self.book.step_uses(other, tree)[1]
                ):
                    continue
                raise FormulaError(
                    f"at で {name}{change}式の中で、{other} は全ての歩の値の"
                    f"ままです。{other}={other}[-1] のように "
                    f"1 歩分の値も渡すか、{other} を使う所を at の外に書いてく"
                    "ださい。"
                )

    def counted(self) -> dict:
        """
        計算した途中の量を, 替える前の Scope で計算したものも含めて返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        counted: dict
            名前から値 (替えた名前に依る量は, 替えた後に計算したものだけ)
        """
        above = {} if self.parent is None else self.parent.counted()
        counted = {
            name: value for name, value in above.items()
            if not self.book.reach(name, self.changed) & self.changed
        }
        counted.update(self.kept)

        return counted

    def child(self, changed: Mapping[str, Any]) -> "Scope":
        """
        一部の値だけを替えた Scope を作る関数

        Parameters
        ----------
        changed: Mapping[str, Any]
            替える名前と値

        Returns
        ----------
        scope: Scope
            残りの値は今の Scope から引くもの
        """
        # 乱数の引き方を替えた Scope でも, 同じ引き方のまま値を替えられるように,
        # 自分と同じクラスで作る
        scope = type(self)(
            {**self.values, **changed}, self.book, self.networks,
            self.generator, self.device, self, changed, self.skips
        )

        return scope

    def repeated(self, loop: Loop) -> dict:
        """
        繰り返しを決めた回数だけ進め, 全ての時刻の状態を並べる関数

        Parameters
        ----------
        loop: Loop
            繰り返し

        Returns
        ----------
        history: dict
            状態の名前から (回数 + 1, …) の値

        Raises
        ----------
        RowError
            計算できないか, 状態の形が変わり続ける場合
        """
        # 数だけの式の値は CPU にできるので, 計算する機器に統一
        starts = {
            name: tensor_of(
                row_value(f"「{name}」の始めの値", tree, self)
            ).to(self.device) for name, tree in loop.starts.items()
        }

        # 1 つの数で始めた状態の形は, 一緒に進む状態を通して 2 回目から後にも
        # 変わる. 変わったら, 始めの値をその形に広げて初めから進める. 形は 1
        # 回進めるごとに隣の状態に伝わるので, 状態の数だけやり直しても決まら
        # なければ, 進むたびに形が変わる式とみなす
        current, first = starts, None
        for retry in range(len(starts) + 1):
            try:
                history = self.advanced(loop, current, retry == 0)
                break
            except ShapeChange as change:
                first = change if first is None else first
                if retry == len(starts) or starts[change.name].numel() != 1:
                    raise first from None
                current = {
                    name: value if value.numel() != 1 else value.reshape(
                        (1,) * len(change.shapes[name])
                    ).expand(change.shapes[name])
                    for name, value in starts.items()
                }
        stacked = {}
        for name, values in history.items():
            kind = values[-1].dtype
            stacked[name] = self.marked(
                name, torch.stack([value.to(kind) for value in values])
            )

        return stacked

    def advanced(self, loop: Loop, current: dict, widens: bool) -> dict:
        """
        始めの値から, 状態を決めた回数だけ進める関数

        Parameters
        ----------
        loop: Loop
            繰り返し
        current: dict
            状態の名前から始めの値
        widens: bool
            1 つの数で始めた状態の形が 1 回目で変わったときに, 始めの値だけを
            後から広げるか (広げなければ, 形が変わったとみなす)

        Returns
        ----------
        history: dict
            状態の名前から, 時刻ごとの値を並べた list

        Raises
        ----------
        ShapeChange
            状態の形が途中で変わる場合
        """
        history = {name: [value] for name, value in current.items()}
        for index in range(loop.steps):
            inner = self.child({**current, STEP: index})
            following = {
                name: tensor_of(
                    row_value(f"「{name}」の次の値", tree, inner)
                ).to(self.device) for name, tree in loop.nexts.items()
            }
            for name, value in following.items():
                before = history[name][-1]
                # 1 つの数で始めた状態は, 1 回進めた後の形に広げる
                if widens and index == 0 and before.numel() == 1:
                    history[name][0] = before.reshape(
                        (1,) * value.ndim
                    ).expand_as(value)
                elif value.shape != before.shape:
                    raise ShapeChange(name, before, following)
                history[name].append(value)
            current = following

        return history


def chances_of(logits: torch.Tensor) -> torch.Tensor:
    """
    pick に渡した値から, 番号ごとの確率を計算する関数

    Parameters
    ----------
    logits: torch.Tensor
        softmax に通す前の値 (最後の軸が選ぶ番号)

    Returns
    ----------
    chances: torch.Tensor
        確率 (CPU の倍精度. 勾配は流れない)

    Raises
    ----------
    FormulaError
        軸が無いか, 複素数か, NaN か無限大がある場合
    """
    check_order(logits)
    if not logits.ndim:
        raise FormulaError(
            "pick には、最後の軸が選ぶ番号の値を渡してください。"
        )
    chances = logits.detach().cpu().double().softmax(-1)
    if not all_hold(chances.isfinite()):
        raise FormulaError(
            "pick に渡した値に NaN か無限大があり、確率を計算できません。"
        )

    return chances


def row_value(row: str, tree: ast.AST, scope: Scope) -> Any:
    """
    途中の量か繰り返しの行を計算し, エラーに起きた行の名前を付ける関数

    Parameters
    ----------
    row: str
        行を画面に出すときの呼び方
    tree: ast.AST
        行の式
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        値

    Raises
    ----------
    RowError
        計算できない場合 (式が使うほかの行で起きたなら, その行の名前)
    """
    try:
        value = compute(tree, scope)
    except RowError:
        raise
    except FormulaError as error:
        raise RowError(row, str(error)) from error

    return value


def widened(value: Any) -> Any:
    """
    モデルが半精度で出した値を, float32 に直す関数

    半精度のまま長い文の対数尤度を合計すると, 丸めで数が 2 や 4 おきに飛び, 2
    つの合計の差を使う式 (好みの学習など) が動かなくなるため

    Parameters
    ----------
    value: Any
        モデルの出力 (tensor でなければそのまま)

    Returns
    ----------
    value: Any
        半精度の tensor だけを float32 にしたもの
    """
    if isinstance(value, torch.Tensor) and value.dtype in HALVES:
        value = value.float()

    return value


def device_of(values: Iterable[Any]) -> torch.device:
    """
    値があるデバイスを返す関数

    Parameters
    ----------
    values: Iterable[Any]
        値

    Returns
    ----------
    device: torch.device
        GPU の値があればそのデバイス, 無ければ CPU
    """
    devices = [value.device for value in values
               if isinstance(value, torch.Tensor)
               and value.device.type != "cpu"]
    device = devices[0] if devices else torch.device("cpu")

    return device


def count_error(name: str, names: list[str], count: int) -> FormulaError:
    """
    モデルに渡す値の数が合わないときのエラーを返す関数

    Parameters
    ----------
    name: str
        モデルの名前
    names: list[str]
        モデルが受け取る値の名前
    count: int
        渡した値の数

    Returns
    ----------
    error: FormulaError
        画面に出す文のエラー
    """
    error = FormulaError(
        f"モデル {name} に渡す値の数が合いません ({count} つ)。{len(names)} "
        f"つ ({'、'.join(names)}) にしてください。"
    )

    return error


def refused_names(
    network: nn.Module, inputs: Sequence[torch.Tensor]
) -> list[str]:
    """
    渡した値の数が合わないモデルの, 必ず受け取る値の名前を返す関数

    Parameters
    ----------
    network: nn.Module
        モデル
    inputs: Sequence[torch.Tensor]
        渡した値

    Returns
    ----------
    names: list[str]
        forward の引数の名前 (数が合っていれば空)
    """
    form = inspect.signature(network.forward)
    try:
        form.bind(*inputs)
        names = []
    except TypeError:
        names = [name for name, item in form.parameters.items()
                 if item.default is item.empty]

    return names


def input_advice(
    name: str, inputs: Sequence[torch.Tensor], detail: str
) -> str:
    """
    数, 並び, 整数をそのまま渡してモデルと合わないときに, 書き方を伝える関数

    Parameters
    ----------
    name: str
        モデルの名前
    inputs: Sequence[torch.Tensor]
        渡した値
    detail: str
        PyTorch のエラーの文

    Returns
    ----------
    text: str
        直し方の文 (ほかの理由のエラーなら空)
    """
    if not all(map(is_measured, inputs)) and (
        re.search("dtype|at least 1D|zero-dim", detail)
    ):
        return (
            f"整数だけの値は番号として渡すので、モデル {name} が受け取る種類と"
            "合いません。量として渡すときは、1.0 * 値 のように小数にして"
            "ください。"
        )
    if not re.search("shape|size|dimension", detail):
        return ""
    row = next((item for item in inputs if item.ndim == 1), None)
    if row is not None:
        return (
            f"並び (形は {len(row)}) は 1 件分の数として渡すので、モデル "
            f"{name} が受け取る形と合いません。点を並べるときは、1 点を 1 行"
            "にしてください。1 点が 1 つの数なら、[[0.5], [1.0]] か "
            "reshape(並び, -1, 1) と書きます。"
        )
    text = (
        f"数は 1 つずつ 1 × 1 の形で渡すので、モデル {name} が受け取る形と"
        "合いません。p: [[0.5, 1.0]] のように 1 件分の数を並べた値を作り、"
        f"{name}(p) と書いてください。"
    ) if all(item.shape == (1, 1) for item in inputs) else ""

    return text


def fitted(value: Any, like: Optional[torch.Tensor]) -> Any:
    """
    整数だけで書いた値を, モデルが受け取る値と同じ種類にそろえる関数

    Parameters
    ----------
    value: Any
        渡す値
    like: Optional[torch.Tensor]
        モデルが受け取る値の例 (分からなければ None)

    Returns
    ----------
    value: Any
        小数か複素数を受け取るモデルに渡す整数の tensor なら, 種類を替えた値
    """
    if isinstance(value, torch.Tensor) and isinstance(like, torch.Tensor) and (
        is_measured(like) and not is_measured(value)
    ):
        value = value.to(like.dtype)

    return value


def is_measured(value: torch.Tensor) -> bool:
    """
    番号でなく量を表す値 (小数か複素数) かを返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    found: bool
        小数か複素数なら True
    """
    found = value.is_floating_point() or value.is_complex()

    return found


def is_listed(value: torch.Tensor, like: Optional[torch.Tensor]) -> bool:
    """
    1 列の値だけを受け取るモデルに, 点の並びを渡したかを返す関数

    1 件に 2 つ以上の数を受け取るモデルでは, 並びが 1 件分の数を表すので, 受け
    取る値が 1 列だと分かるモデルだけを対象にする

    Parameters
    ----------
    value: torch.Tensor
        渡す値
    like: Optional[torch.Tensor]
        モデルが受け取る値の例 (分からなければ None)

    Returns
    ----------
    found: bool
        2 つ以上の点の並びなら True
    """
    found = (
        value.ndim == 1 and len(value) > 1 and is_measured(value)
        and isinstance(like, torch.Tensor) and like.ndim == 2
        and like.shape[1] == 1
    )

    return found


def listed(value: Any) -> Any:
    """
    点ごとに 1 つの値が縦に並んだ出力を, 軸が 1 つの並びにする関数

    Parameters
    ----------
    value: Any
        モデルの出力

    Returns
    ----------
    row: Any
        (点の数,) の並び. 1 列でない出力なら元の値
    """
    row = (
        value[:, 0] if isinstance(value, torch.Tensor)
        and value.ndim == 2 and value.shape[1] == 1 else value
    )

    return row


def lone(value: Any, device: torch.device) -> torch.Tensor:
    """
    ほかに並ぶ入力の無い 1 つの数を, 1 件の 1 列の値にする関数

    Parameters
    ----------
    value: Any
        数か, 軸の無い tensor
    device: torch.device
        モデルがあるデバイス

    Returns
    ----------
    column: torch.Tensor
        (1, 1) の値. 整数の tensor は, 埋め込みに渡す番号なので形を変えない
    """
    if isinstance(value, torch.Tensor) and not is_measured(value):
        return value
    column = tensor_of(value).to(device).reshape(1, 1)

    return column


def spread(
    value: Any, sample: torch.Tensor, size: Sequence[int]
) -> torch.Tensor:
    """
    1 つの数を, ほかの入力と同じ件数に広げる関数

    Parameters
    ----------
    value: Any
        数か, 軸の無い tensor
    sample: torch.Tensor
        ほかの入力 (値の種類と機器を合わせる)
    size: Sequence[int]
        広げる形

    Returns
    ----------
    column: torch.Tensor
        広げた値
    """
    kind = sample.dtype if sample.is_floating_point() else (
        torch.get_default_dtype()
    )
    column = torch.as_tensor(value, device=sample.device)
    if not column.is_complex():
        column = column.to(kind)
    column = column.expand(size)

    return column


def step_number(value: Any) -> Any:
    """
    at で渡した歩の番号を確かめる関数

    Parameters
    ----------
    value: Any
        渡した値

    Returns
    ----------
    number: Any
        0 以上の整数か, 1 つの整数の tensor

    Raises
    ----------
    FormulaError
        0 以上の整数 1 つでない場合
    """
    given = tensor_of(value)
    number = given if is_whole(given) else numbers_of(given)
    if number is None or number.numel() != 1 or not all_hold(number >= 0):
        raise FormulaError(
            f"at の {STEP}= には、歩の番号を 0 以上の整数 1 つで書いてくださ"
            "い。"
        )
    number = number.reshape(()) if isinstance(value, torch.Tensor) else (
        int(value)
    )

    return number


def placed(
    name: str, value: Any, old: torch.Tensor, single: bool = False
) -> torch.Tensor:
    """
    at で渡した値を, 座標の形にする関数

    Parameters
    ----------
    name: str
        座標の名前
    value: Any
        渡した値. 1 つの数か 1 点の位置なら, 全ての点に使う. 点の並びなら,
        元の座標と点の数が違ってもよい (観測した場所での値を求めるため)
    old: torch.Tensor
        元の座標 (繰り返しの状態なら, 全ての歩の値)
    single: bool = False
        繰り返しの状態を, 1 歩分の値として使う式か (True なら, 1 歩分の値を全
        ての歩の数だけ並べない)

    Returns
    ----------
    place: torch.Tensor
        座標の新しい値

    Raises
    ----------
    FormulaError
        形が合わない場合と, 実数の座標に複素数を渡した場合
    """
    given = tensor_of(value)
    if given.is_complex() and not old.is_complex():
        raise FormulaError(f"at の {name}= には実数を渡してください。")
    place = torch.as_tensor(value, dtype=old.dtype, device=old.device)
    row = old.shape[1:]
    if place.numel() == 1:
        shape = row if single else old.shape
        place = place.reshape((1,) * len(shape)).expand(shape)
    elif place.shape in (row, (1, *row)):
        if not single or place.ndim == old.ndim:
            place = place.reshape(1, *row).expand_as(old)
    elif place.ndim != old.ndim or place.shape[1:] != row:
        lead = [] if single and row else ["点の数"]
        wanted = " × ".join([*lead, *map(str, row)])
        raise FormulaError(
            f"at の {name}= に渡した値の形 ({shape_text(place)}) が合いません。"
            f"1 つの数か、{wanted} の形の値を渡してください。"
        )
    place = place.clone()

    return place
