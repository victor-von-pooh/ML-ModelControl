# 連続の値の符号を番号の列にする部品 (Finite Scalar Quantization, Mentzer
# ら 2023, arXiv:2309.15505). 丸め方と番号の付け方は, 論文の付録 A.1 と
# 公開コードと同じ. 書き出すコード (export_python) は, 使う部品のクラスだけを
# 書き写すので, クラスの中からこのファイルの関数と他のクラスを使わない
from typing import Any

import torch
from torch import nn

from ml_modelcontrol.registry import (
    PortSpec, UnitSpec, apply_notes, params_from_init, ports_from_forward,
    register
)


class FSQ(nn.Module):
    def __init__(self, levels: list, dim: int = 1, eps: float = 1e-3):
        # 親クラスのコンストラクタを呼び出す
        super(FSQ, self).__init__()

        # レベル数の確認 (1 では値が 1 つだけになり, 何も伝えられない)
        self.levels = [int(level) for level in levels]
        if not self.levels or min(self.levels) < 2:
            raise ValueError(
                "levels は 2 以上の整数を 1 つ以上並べてください "
                f"(今は {self.levels})。"
            )

        # 丸めるチャンネルの次元と, 端の値を境目から離す小さな数を保存
        self.dim = dim
        self.eps = eps

        # レベルの番号に掛ける数 (前のチャンネルのレベル数の積) を保存
        self.basis = [1]
        for level in self.levels[:-1]:
            self.basis.append(self.basis[-1] * level)

    def forward(
        self, input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        チャンネルごとの値を levels の数の値に丸め, 符号と番号を返す関数

        丸めの勾配は 1 とみなして手前の層に流す (straight-through). 入力が
        bfloat16 のときは, レベル数が 256 を超えると値の刻みが足りず, 番号が
        ずれたり範囲の外になったりする (float32 で渡す)

        Parameters
        ----------
        input: torch.Tensor
            縮める側の出力 (dim の次元の大きさは levels の個数)

        Returns
        ----------
        codes: torch.Tensor
            丸めた符号 (入力と同じ形. 値は -1 以上 1 以下)
        tokens: torch.Tensor
            符号の番号 (入力から dim の次元を除いた形の int64. 0 以上で,
            levels の積より小さい)

        Raises
        ----------
        ValueError
            dim の次元の大きさが levels の個数と違う場合
        """
        # チャンネルの数の確認と, チャンネルを最後の次元に移す準備
        size = input.shape[self.dim]
        if size != len(self.levels):
            raise ValueError(
                f"入力のチャンネルの数 {size} が levels の個数 "
                f"{len(self.levels)} と違います。前の層の出力のチャンネルの数を "
                f"{len(self.levels)} にするか、levels を {size} 個にしてください。"
            )
        value = input.movedim(self.dim, -1)
        levels = value.new_tensor(self.levels)
        width = torch.div(levels, 2, rounding_mode="floor")

        # tanh でレベル数の範囲に収める計算 (偶数なら 0.5 ずらす)
        half = (levels - 1) * (1 - self.eps) / 2
        offset = 0.5 * (1 - levels % 2)
        shift = torch.tan(offset / half)
        bounded = torch.tanh(value + shift) * half - offset

        # 丸めと, 勾配の素通し. 値を丸めた値そのものにするため, 0 になる差に
        # 勾配を持たせて足す. 符号は -1 から 1 の値にそろえる
        rounded = torch.round(bounded).detach() + (
            bounded - bounded.detach()
        )
        codes = (rounded / width).movedim(-1, self.dim)
        tokens = self.codes_to_tokens(codes)

        return codes, tokens

    def codes_to_tokens(self, codes: torch.Tensor) -> torch.Tensor:
        """
        符号を番号にする関数

        Parameters
        ----------
        codes: torch.Tensor
            丸めた符号 (forward の codes)

        Returns
        ----------
        tokens: torch.Tensor
            符号の番号 (dim の次元を除いた形の int64)
        """
        # チャンネルごとのレベルの番号 (0 から) に basis を掛けた和
        value = codes.detach().movedim(self.dim, -1)
        width = value.new_tensor([level // 2 for level in self.levels])
        digits = torch.round(value * width + width).long()
        tokens = (digits * digits.new_tensor(self.basis)).sum(dim=-1)

        return tokens

    def tokens_to_codes(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        番号を符号に戻す関数 (codes_to_tokens の逆)

        Parameters
        ----------
        tokens: torch.Tensor
            符号の番号 (整数)

        Returns
        ----------
        codes: torch.Tensor
            符号 (dim の次元を足した形の float32)
        """
        # 番号をチャンネルごとのレベルの番号に分け, -1 から 1 に直す計算
        levels = torch.tensor(self.levels, device=tokens.device)
        basis = torch.tensor(self.basis, device=tokens.device)
        digits = torch.div(
            tokens.long().unsqueeze(-1), basis, rounding_mode="floor"
        ) % levels
        width = torch.div(levels, 2, rounding_mode="floor")
        codes = ((digits - width).float() / width).movedim(-1, self.dim)

        return codes


class FSQCodes(nn.Module):
    def __init__(self, levels: list, dim: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(FSQCodes, self).__init__()

        # レベル数, チャンネルを置く次元, レベルの番号に掛ける数を保存
        self.levels = [int(level) for level in levels]
        self.dim = dim
        self.basis = [1]
        for level in self.levels[:-1]:
            self.basis.append(self.basis[-1] * level)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        番号を符号に戻す関数 (計算は FSQ の tokens_to_codes と同じ)

        範囲の外の番号 (負の数と, levels の積以上の数) を渡してもエラーに
        ならず, 積で割った余りの番号の符号になる

        Parameters
        ----------
        tokens: torch.Tensor
            FSQ の番号 (整数)

        Returns
        ----------
        codes: torch.Tensor
            符号 (dim の次元を足した形の float32)
        """
        # 番号をチャンネルごとのレベルの番号に分け, -1 から 1 に直す計算
        levels = torch.tensor(self.levels, device=tokens.device)
        basis = torch.tensor(self.basis, device=tokens.device)
        digits = torch.div(
            tokens.long().unsqueeze(-1), basis, rounding_mode="floor"
        ) % levels
        width = torch.div(levels, 2, rounding_mode="floor")
        codes = ((digits - width).float() / width).movedim(-1, self.dim)

        return codes


# 番号の数 (レベル数の積) の上限. 番号は後のモデルで語彙やクラスに使う
MAX_CODES = 2 ** 31 - 1


def check_levels(params: dict) -> list[tuple[str, str]]:
    """
    レベル数の並び levels の値を確かめる関数

    Parameters
    ----------
    params: dict
        定義の params

    Returns
    ----------
    found: list[tuple[str, str]]
        エラーの場所と説明の組
    """
    # 並びでない値と, 書いていない場合は, 引数の種類の確認がエラーにする
    levels = params.get("levels")
    if not isinstance(levels, list):
        return []

    # 1 つずつの値と, 番号の数の確認
    found = []
    if not levels or any(
        isinstance(level, bool) or not isinstance(level, int) or level < 2
        for level in levels
    ):
        found.append((
            "params.levels",
            f"levels は 2 以上の整数を 1 つ以上並べてください (今は {levels})。"
        ))
    else:
        count = 1
        for level in levels:
            count *= level
        if count > MAX_CODES:
            found.append((
                "params.levels",
                f"番号の数 (levels の積) が {count} です。{MAX_CODES} 以下に"
                "なるように、levels の値か個数を減らしてください。"
            ))

    return found


# 部品のクラスごとの, 説明, 出力ポート, 引数の説明
LEVELS_NOTE = {
    "description": (
        "チャンネルごとのレベル数の並び。番号の種類の数はこの積になる (例: "
        "[8, 5, 5, 5] で 1000、[8, 8, 8, 6, 5] で 15360。どれも 5 以上を勧める)"
    )
}
QUANTIZE_UNITS: list[tuple[type, str, list[PortSpec], dict[str, Any]]] = [
    (
        FSQ,
        "連続の値の符号を丸めて、番号の列にする (Finite Scalar Quantization。"
        "丸めの勾配は、そのまま手前の層に流す)",
        [
            PortSpec("codes", "丸めた符号 (入力と同じ形)", path=[0]),
            PortSpec("tokens", "符号の番号 (dim の次元を除いた形の整数)",
                     path=[1])
        ],
        {
            "levels": LEVELS_NOTE,
            "dim": {"description": "チャンネルの次元 (バッチも含む。画像と音は "
                                   "1、系列は -1)"},
            "eps": {"description": "端の値を丸めの境目から離す小さな数",
                    "minimum": 0.0}
        }
    ),
    (
        FSQCodes,
        "op.FSQ の番号を、元の符号に戻す (levels は番号にしたときと同じ値に"
        "する)",
        [PortSpec("out")],
        {
            "levels": LEVELS_NOTE,
            "dim": {"description": "チャンネルを置く次元 (バッチも含む。画像と"
                                   "音は 1、系列は -1)"}
        }
    )
]

# 入力ポートの説明 (部品の名前, ポートの名前)
PORT_NOTES = {
    ("FSQ", "input"): "縮める側の出力 (チャンネルの数は levels の個数)",
    ("FSQCodes", "tokens"): "op.FSQ の番号 (整数)"
}


def load_quantize_units() -> None:
    """
    符号を番号の列にする部品と, 番号を符号に戻す部品を登録簿に読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 引数と入力ポートはシグネチャから取り出して登録
    for cls, description, outputs, notes in QUANTIZE_UNITS:
        name = cls.__name__
        params, _ = params_from_init(cls)
        inputs, _ = ports_from_forward(cls)
        for port in inputs:
            port.description = PORT_NOTES[(name, port.name)]
        spec = UnitSpec(
            name=f"op.{name}", category="op", source="ml_modelcontrol",
            description=description, params=params, inputs=inputs,
            outputs=outputs, builder=cls, checker=check_levels,
            code_name=name,
            code_import=f"from ml_modelcontrol.quantize import {name}"
        )
        apply_notes(spec, {"params": notes})
        register(spec)
