# 式でつないだモデル (定義のバージョン 4) の計算
from typing import Any, Mapping, Optional

import torch
from torch import nn

from ml_modelcontrol.formula.book import PROGRESS
from ml_modelcontrol.formula.check import COUNT, needs_of, read_formula
from ml_modelcontrol.formula.compute import compute, tensor_of
from ml_modelcontrol.formula.scope import Scope


class Fixed(nn.Module):
    # 決まっている値と, 学習で求めた値
    def __init__(self, items: Mapping[str, Mapping]):
        # 親クラスのコンストラクタを呼び出す
        super(Fixed, self).__init__()

        # 定義に書いた 1 つの数を保存
        self.numbers = {name: item["value"] for name, item in items.items()
                        if "value" in item}

        # 重みのファイルから読む値の入れ物を用意 (train や type のような, 部品
        # の属性と重なる名前も使えるように, register_buffer を通さない)
        for name, item in items.items():
            if name not in self.numbers:
                self._buffers[name] = torch.zeros(
                    item["shape"], dtype=dtype_of(item)
                )

    def values(self) -> dict[str, Any]:
        """
        名前ごとの値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: dict[str, Any]
            名前から値
        """
        values = {**self.numbers, **self._buffers}

        return values


class FormulaModel(nn.Module):
    def __init__(self, spec: dict, models: Mapping[str, nn.Module]):
        # 親クラスのコンストラクタを呼び出す
        super(FormulaModel, self).__init__()

        # 定義と, 名前ごとのモデル, 決まった値を保存. state_dict の名前は,
        # models.<モデルの名前>.… と fixed.<値の名前> になる
        self.spec = spec
        self.models = nn.ModuleDict(models)
        self.fixed = Fixed(spec.get("fixed") or {})

        # 複素数を受け取るモデルには, 実数を複素数に直して渡す
        for model in self.models.values():
            complexes = {
                name for name, item in model.spec["inputs"].items()
                if dtype_of(item or {}).is_complex
            }
            if complexes:
                model.register_forward_pre_hook(
                    Complexes(complexes), with_kwargs=True
                )

        # 入力の名前と型, 計算する式, 呼ぶときに渡すものを保存
        inputs = spec.get("inputs") or {}
        self.input_names = list(inputs)
        self.dtypes = {name: dtype_of(item) for name, item in inputs.items()}
        self.book, self.tree = read_formula(spec)
        self.needs = needs_of(spec, self.book, self.tree)

    def bind_inputs(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """
        渡した値を, 定義の入力の名前に対応させる関数

        Parameters
        ----------
        args: tuple
            定義の順の入力の値
        kwargs: dict
            名前を付けた入力の値

        Returns
        ----------
        values: dict[str, Any]
            入力の名前から, 定義の型に直した値

        Raises
        ----------
        TypeError
            入力の数か名前が合わない場合と, 定義の型に直せない値の場合
        """
        values = {**dict(zip(self.input_names, args)), **kwargs}
        if len(args) + len(kwargs) != len(self.input_names) or (
            set(values) != set(self.input_names)
        ):
            raise TypeError(
                "渡す値は、"
                f"{'、'.join(self.input_names) or '無し'} にしてください "
                f"(今は {'、'.join([*values]) or '無し'} の "
                f"{len(args) + len(kwargs)} つ)。"
            )
        for name, value in values.items():
            value, dtype = torch.as_tensor(value), self.dtypes[name]
            if not torch.can_cast(value.dtype, dtype):
                raise TypeError(
                    f"{name} には {str(dtype)[6:]} の値を渡してください (今は "
                    f"{str(value.dtype)[6:]})。"
                )
            values[name] = value.to(dtype)

        return values

    def forward(
        self, *args: Any, generator: Optional[torch.Generator] = None,
        count: Optional[int] = None, **kwargs: Any
    ) -> torch.Tensor:
        """
        式の値を計算する関数

        Parameters
        ----------
        *args: Any
            定義の順の入力の値
        generator: Optional[torch.Generator] = None
            式の中の乱数の生成器 (cpu. None なら今の乱数の状態から引く)
        count: Optional[int] = None
            並べる件の数 (式が「件数」を使うときは必ず渡す)
        **kwargs: Any
            名前を付けた入力の値

        Returns
        ----------
        value: torch.Tensor
            式の値

        Raises
        ----------
        TypeError
            入力の数か名前が合わない場合と, 件数を渡していない場合
        """
        # 入力の名前が generator か count なら, 渡した値を入力として使う
        for name, value in (("generator", generator), ("count", count)):
            if name in self.input_names and value is not None:
                kwargs[name] = value
        values = self.bind_inputs(args, kwargs)
        if "count" in self.needs:
            if count is None:
                raise TypeError(f"この式は {COUNT} を使うので、count に作る"
                                "件の数を渡してください。")
            values[COUNT] = int(count)

        # 件数だけを受け取る式では, モデルの重みのあるデバイスに値を作る
        sample = next((value for value in [
            *values.values(), *self.parameters(), *self.buffers()
        ] if isinstance(value, torch.Tensor)), None)

        # 式の中の微分は, 外で勾配を切っていても計算 (外で切っていれば, 式の値
        # の勾配は残さない)
        tracked = torch.is_grad_enabled()
        sloped = bool(self.book.slopes)
        with torch.inference_mode(False), torch.set_grad_enabled(
            sloped or tracked
        ):
            if sloped:
                values = {
                    name: value.clone() if isinstance(value, torch.Tensor)
                    else value for name, value in values.items()
                }
            value = tensor_of(compute(self.tree, Scope(
                {**self.fixed.values(), **values, PROGRESS: 1.0}, self.book,
                dict(self.models.items()),
                None if "generator" in self.input_names else generator,
                None if sample is None else sample.device
            )))
        value = value if tracked else value.detach()

        return value


class Complexes:
    # 名前の付いた入力のうち, 複素数を受け取るものを複素数に直す部分
    def __init__(self, names: set):
        # 複素数を受け取る入力の名前を保存
        self.names = names

    def __call__(
        self, model: nn.Module, args: tuple, kwargs: dict
    ) -> tuple[tuple, dict]:
        """
        モデルに渡す値を直す関数

        Parameters
        ----------
        model: nn.Module
            モデル
        args: tuple
            定義の順の入力の値 (式からは名前を付けて渡すので空)
        kwargs: dict
            名前を付けた入力の値

        Returns
        ----------
        args: tuple
            そのままの値
        kwargs: dict
            実数を複素数に直した値
        """
        kwargs = {
            name: value.to(value.dtype.to_complex())
            if name in self.names and not value.is_complex() else value
            for name, value in kwargs.items()
        }

        return args, kwargs


def dtype_of(item: Mapping) -> torch.dtype:
    """
    定義に書いた型を返す関数

    Parameters
    ----------
    item: Mapping
        入力か決まった値の行

    Returns
    ----------
    dtype: torch.dtype
        型 (書いていなければ float32)
    """
    dtype = getattr(torch, item.get("dtype", "float32"))

    return dtype
