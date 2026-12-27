from typing import Optional, Union

import torch
from torch import nn

from ml_modelcontrol.registry import (
    PortSpec, UnitSpec, apply_notes, describe_params, params_from_init,
    ports_from_forward, register
)

# 複素数の部品. 値も重みも PyTorch の complex64 のまま計算する. 重みの最初の値と
# バッチ正規化は Deep Complex Networks (Trabelsi et al., 2018) の決め方


def require_complex(
    value: torch.Tensor, unit: str, dtype: Optional[torch.dtype] = None
) -> None:
    """
    部品に入力された値が複素数かを確かめ, 違えば直し方を書いたエラーにする関数

    Parameters
    ----------
    value: torch.Tensor
        部品に入力された値
    unit: str
        部品の名前 (complex.Linear など)
    dtype: Optional[torch.dtype] = None
        重みの型 (値の型も同じかを確かめる), 重みの無い部品は None

    Returns
    ----------
    None

    Raises
    ----------
    TypeError
        値が複素数でない場合と, 重みと型が違う場合
    """
    # 実数の値は, 複素数にする 3 つの方法を案内
    given = str(value.dtype).removeprefix("torch.")
    if not value.is_complex():
        raise TypeError(
            f"{unit} は複素数だけを受け取りますが、{given} (実数) が入力され"
            "ました。元のデータが複素数なら、入力の dtype を complex64 にして"
            "ください。実部と虚部が別々のチャンネルに並んでいるなら "
            "complex.FromChannels を、実数しか無いなら complex.FromRealImag を"
            "前に置くと、複素数にできます。"
        )

    # 精度の違う複素数は, 重みの型に変換する方法を案内
    if dtype is not None and value.dtype != dtype:
        wanted = str(dtype).removeprefix("torch.")
        raise TypeError(
            f"{unit} の重みは {wanted} ですが、{given} が入力されました。"
            f"入力を {wanted} に変換してください。"
        )


def require_real(value: torch.Tensor, unit: str, port: str) -> None:
    """
    部品に入力された値が実数かを確かめ, 違えば直し方を書いたエラーにする関数

    Parameters
    ----------
    value: torch.Tensor
        部品に入力された値
    unit: str
        部品の名前 (complex.FromRealImag など)
    port: str
        入力ポートの名前

    Returns
    ----------
    None

    Raises
    ----------
    TypeError
        値が複素数か整数の場合
    """
    # 複素数は既に組なので部品が不要, 整数は小数に変換
    given = str(value.dtype).removeprefix("torch.")
    if value.is_complex():
        raise TypeError(
            f"{unit} の {port} は実数を受け取りますが、{given} (複素数) が入力"
            "されました。入力が既に複素数なら、この部品は要りません。"
        )
    if not value.is_floating_point():
        raise TypeError(
            f"{unit} の {port} は小数 (float32) を受け取りますが、{given} が"
            "入力されました。入力の dtype を float32 にしてください。"
        )


def init_complex(layer: nn.Module, criterion: str) -> None:
    """
    複素数の重みを, 大きさはレイリー分布, 位相は一様な乱数で作り直す関数

    重みの分散 E[|W|^2] を, he なら 2 / fan_in, glorot なら
    2 / (fan_in + fan_out) にする (レイリー分布の最頻値はその半分の平方根).
    バイアスは 0 にする

    Parameters
    ----------
    layer: nn.Module
        weight と bias を持つ層, その場で書き換える
    criterion: str
        he か glorot

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        criterion が he でも glorot でもない場合
    """
    # 1 つの出力が受け取る入力の数と, 1 つの入力が渡る出力の数
    if criterion not in ("he", "glorot"):
        raise ValueError(
            f"init_criterion は he か glorot にしてください ({criterion})。"
        )
    weight = layer.weight
    fan_in = weight[0].numel()
    fan_out = weight[:, 0].numel() // getattr(layer, "groups", 1)
    total = fan_in if criterion == "he" else fan_in + fan_out

    # 一様な乱数から, レイリー分布の大きさと -π から π の位相を作って書き込み
    with torch.no_grad():
        uniform = torch.rand(weight.shape, device=weight.device)
        size = torch.sqrt(-2.0 * torch.log1p(-uniform) / total)
        turn = torch.rand(weight.shape, device=weight.device)
        phase = (2.0 * turn - 1.0) * torch.pi
        weight.copy_(torch.polar(size, phase))
        if layer.bias is not None:
            layer.bias.zero_()


def fill_zeros(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ちょうど 0 の値を 1 に替えた複素数と, 0 だった所を返す関数

    大きさと位相は, 値が 0 の所では微分が決まらない. 0 のまま計算すると, 出力
    を 2 回微分する式を学ぶときに, 重みの勾配が nan か無限大になる. 1 に替えて
    計算し, 0 だった所の結果を定数に戻せば, そこからは勾配が流れない

    Parameters
    ----------
    value: torch.Tensor
        複素数の値

    Returns
    ----------
    filled: torch.Tensor
        0 の値だけを 1 に替えた複素数
    zero: torch.Tensor
        値がちょうど 0 の所が True のテンソル
    """
    zero = value == 0
    filled = torch.where(zero, torch.ones_like(value), value)

    return filled, zero


class ComplexLinear(nn.Linear):
    def __init__(
        self, in_features: int, out_features: int, bias: bool = True,
        init_criterion: str = "glorot"
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexLinear, self).__init__(
            in_features, out_features, bias=bias, dtype=torch.complex64
        )

        # 複素数の重みの最初の値
        init_complex(self, init_criterion)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        複素数の重みを掛けて, 最後の次元を out_features に変える関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (..., in_features)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (..., out_features)
        """
        # nn.Linear の計算は, Apple の GPU (mps) では複素数の勾配がエラーを
        # 出さずに間違うので, 行列の積で計算
        require_complex(input, "complex.Linear", self.weight.dtype)
        output = torch.matmul(input, self.weight.transpose(0, 1))
        if self.bias is not None:
            output = output + self.bias

        return output


class ComplexConv1d(nn.Conv1d):
    def __init__(
        self, in_channels: int, out_channels: int,
        kernel_size: Union[int, tuple[int]],
        stride: Union[int, tuple[int]] = 1,
        padding: Union[str, int, tuple[int]] = 0,
        dilation: Union[int, tuple[int]] = 1, groups: int = 1,
        bias: bool = True, padding_mode: str = "zeros",
        init_criterion: str = "glorot"
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexConv1d, self).__init__(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=groups, bias=bias,
            padding_mode=padding_mode, dtype=torch.complex64
        )

        # 複素数の重みの最初の値
        init_complex(self, init_criterion)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        複素数のカーネルで, 1 次元の並びを畳み込む関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 長さ)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (バッチ, 出力のチャンネル, 長さ)
        """
        require_complex(input, "complex.Conv1d", self.weight.dtype)
        output = super(ComplexConv1d, self).forward(input)

        return output


class ComplexConv2d(nn.Conv2d):
    def __init__(
        self, in_channels: int, out_channels: int,
        kernel_size: Union[int, tuple[int, int]],
        stride: Union[int, tuple[int, int]] = 1,
        padding: Union[str, int, tuple[int, int]] = 0,
        dilation: Union[int, tuple[int, int]] = 1, groups: int = 1,
        bias: bool = True, padding_mode: str = "zeros",
        init_criterion: str = "glorot"
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=groups, bias=bias,
            padding_mode=padding_mode, dtype=torch.complex64
        )

        # 複素数の重みの最初の値
        init_complex(self, init_criterion)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        複素数のカーネルで, 2 次元の配列を畳み込む関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 高さ, 幅)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (バッチ, 出力のチャンネル, 高さ, 幅)
        """
        require_complex(input, "complex.Conv2d", self.weight.dtype)
        output = super(ComplexConv2d, self).forward(input)

        return output


class ComplexConv3d(nn.Conv3d):
    def __init__(
        self, in_channels: int, out_channels: int,
        kernel_size: Union[int, tuple[int, int, int]],
        stride: Union[int, tuple[int, int, int]] = 1,
        padding: Union[str, int, tuple[int, int, int]] = 0,
        dilation: Union[int, tuple[int, int, int]] = 1, groups: int = 1,
        bias: bool = True, padding_mode: str = "zeros",
        init_criterion: str = "glorot"
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexConv3d, self).__init__(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=groups, bias=bias,
            padding_mode=padding_mode, dtype=torch.complex64
        )

        # 複素数の重みの最初の値
        init_complex(self, init_criterion)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        複素数のカーネルで, 3 次元の配列を畳み込む関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 奥行き, 高さ, 幅)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (バッチ, 出力のチャンネル, 奥行き, 高さ, 幅)
        """
        require_complex(input, "complex.Conv3d", self.weight.dtype)
        output = super(ComplexConv3d, self).forward(input)

        return output


class ComplexBatchNorm(nn.Module):
    def __init__(
        self, num_features: int, eps: float = 1e-5, momentum: float = 0.1,
        affine: bool = True
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexBatchNorm, self).__init__()

        # 共分散に足す小さな数と, 移動平均の割合を保存
        self.eps = eps
        self.momentum = momentum

        # 学習する倍率 (実部, 虚部, 2 つの間. 最初は大きさの 2 乗の平均が 1 に
        # なる 1/√2 と 0) と, 足す値
        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        start = torch.tensor([0.5, 0.5, 0.0]).sqrt()
        if affine:
            self.weight = nn.Parameter(start.repeat(num_features, 1))
            self.bias = nn.Parameter(
                torch.zeros(num_features, dtype=torch.complex64)
            )

        # 推論に使う平均と, 実部と虚部の共分散 (論文と同じく 1/√2 と 0 から)
        self.register_buffer(
            "running_mean", torch.zeros(num_features, dtype=torch.complex64)
        )
        self.register_buffer("running_cov", start.repeat(num_features, 1))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        チャンネルごとに, 実部と虚部の相関を無くして分散をそろえる関数

        実部と虚部を別々に割るのではなく, 2 つの値の共分散の行列の逆行列の
        平方根を掛ける (実部と虚部のばらつきの違いと相関が, 層を重ねるごとに
        広がるのを防ぐ). 位相は変わる

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 空間...)

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力

        Raises
        ----------
        ValueError
            学習のときに, チャンネルごとの値が 1 個しか無い場合
        """
        # チャンネルごとの平均と, 実部と虚部の共分散
        require_complex(input, "complex.BatchNorm", torch.complex64)
        axes = [axis for axis in range(input.dim()) if axis != 1]
        shape = [1, -1] + [1] * (input.dim() - 2)
        if self.training:
            count = input[:, 0].numel()
            if count < 2:
                raise ValueError(
                    "complex.BatchNorm は、学習のときにチャンネルごとの値が "
                    "2 個以上要ります。バッチを大きくするか、"
                    "complex.MagnitudeNorm に替えてください。"
                )
            mean = input.mean(dim=axes)
            centered = input - mean.view(shape)
            cov = torch.stack([
                centered.real.square().mean(dim=axes),
                centered.imag.square().mean(dim=axes),
                (centered.real * centered.imag).mean(dim=axes)
            ], dim=1)
            with torch.no_grad():
                fixed = cov * count / (count - 1)
                self.running_mean.lerp_(mean, self.momentum)
                self.running_cov.lerp_(fixed, self.momentum)
        else:
            cov = self.running_cov
            centered = input - self.running_mean.view(shape)

        # 2 行 2 列の共分散の, 逆行列の平方根 (式で直接求める)
        real_var = cov[:, 0] + self.eps
        imag_var = cov[:, 1] + self.eps
        cross = cov[:, 2]
        # 行列式の平方根. 実部と虚部が比例する大きい値では, 行列式が 32 bit の
        # 丸めで負になり平方根が nan になるので, 分散の積の百万分の一を下限に
        product = real_var * imag_var
        root = torch.maximum(
            product - cross.square(), 1e-6 * product
        ).sqrt()
        scale = 1.0 / (root * (real_var + imag_var + 2.0 * root).sqrt())
        to_real = ((imag_var + root) * scale).view(shape)
        to_imag = ((real_var + root) * scale).view(shape)
        between = (-cross * scale).view(shape)
        real = to_real * centered.real + between * centered.imag
        imag = between * centered.real + to_imag * centered.imag

        # 学習する 2 行 2 列の倍率と, 足す値
        if self.weight is not None:
            gain = [self.weight[:, index].view(shape) for index in range(3)]
            output = torch.complex(
                gain[0] * real + gain[2] * imag,
                gain[2] * real + gain[1] * imag
            ) + self.bias.view(shape)
        else:
            output = torch.complex(real, imag)

        return output


class ComplexMagnitudeNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-6):
        # 親クラスのコンストラクタを呼び出す
        super(ComplexMagnitudeNorm, self).__init__()

        # 割り算を安定させる小さな数を保存し, チャンネルごとの倍率を定義
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        位相を変えずに, 1 件ごとの大きさだけをそろえる関数

        1 件の全ての値の |z| の二乗平均平方根で割り, チャンネルごとの実数の
        倍率を掛ける. 平均は引かない (引くと位相が変わるため)

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 空間...)

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力
        """
        require_complex(input, "complex.MagnitudeNorm")
        axes = list(range(1, input.dim()))
        shape = [1, -1] + [1] * (input.dim() - 2)
        power = (input.real.square() + input.imag.square()).mean(
            dim=axes, keepdim=True
        )
        output = input * (self.weight.view(shape) / (power + self.eps).sqrt())

        return output


class ModReLU(nn.Module):
    def __init__(
        self, num_features: int, init: float = 0.0, eps: float = 1e-6
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ModReLU, self).__init__()

        # 割り算を安定させる小さな数を保存し, 大きさに足す値を定義
        self.eps = eps
        self.bias = nn.Parameter(torch.full((num_features,), float(init)))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        大きさに学習する値を足して ReLU を通し, 位相はそのまま残す関数

        足す値が負のチャンネルでは, 大きさがその絶対値より小さい値が 0 になる.
        値がちょうど 0 の所は, 位相が決まらないので 0 のまま返す

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, チャンネル, 空間...)

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力
        """
        require_complex(input, "complex.ModReLU")
        shape = [1, -1] + [1] * (input.dim() - 2)
        filled, zero = fill_zeros(input)
        size = filled.abs()
        kept = (size + self.bias.view(shape)).clamp_min(0.0)
        ratio = (kept / (size + self.eps)).masked_fill(zero, 0.0)
        output = input * ratio

        return output


class CReLU(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(CReLU, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        実部と虚部に別々に ReLU を通す関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力 (位相は 0 から π/2 になる)
        """
        require_complex(input, "complex.CReLU")
        output = torch.complex(
            input.real.clamp_min(0.0), input.imag.clamp_min(0.0)
        )

        return output


class ZReLU(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ZReLU, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        位相が 0 から π/2 の値だけをそのまま通し, ほかを 0 にする関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力
        """
        require_complex(input, "complex.ZReLU")
        passed = (input.real >= 0) & (input.imag >= 0)
        output = input * passed

        return output


class Cardioid(nn.Module):
    def __init__(self, eps: float = 1e-6):
        # 親クラスのコンストラクタを呼び出す
        super(Cardioid, self).__init__()

        # 割り算を安定させる小さな数を保存
        self.eps = eps

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        位相に応じて大きさを (1 + cos(位相)) / 2 倍にし, 位相は残す関数

        正の実数はそのまま通り, 負の実数は 0 になる (実数だけなら ReLU と同じ)

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力

        Returns
        ----------
        output: torch.Tensor
            同じ形の複素数の出力
        """
        require_complex(input, "complex.Cardioid")

        # 値が 0 の所は位相が決まらないので, cos は 0 とする
        filled, zero = fill_zeros(input)
        cosine = input.real / (filled.abs() + self.eps)
        cosine = cosine.masked_fill(zero, 0.0)
        output = input * (0.5 * (1.0 + cosine))

        return output


class ToRealImag(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ToRealImag, self).__init__()

    def forward(
        self, input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        複素数を, 実部と虚部の 2 つの実数に分ける関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力

        Returns
        ----------
        real: torch.Tensor
            実部 (入力と同じ形)
        imag: torch.Tensor
            虚部 (入力と同じ形)
        """
        require_complex(input, "complex.ToRealImag")
        real, imag = input.real, input.imag

        return real, imag


class FromRealImag(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(FromRealImag, self).__init__()

    def forward(
        self, real: torch.Tensor, imag: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        実部と虚部から複素数を作る関数

        Parameters
        ----------
        real: torch.Tensor
            実部
        imag: Optional[torch.Tensor] = None
            虚部 (実部と同じ形), None の場合は 0

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (実部と同じ形)
        """
        # 虚部をつながない場合は, 実数だけのデータとして虚部を 0 に
        require_real(real, "complex.FromRealImag", "real")
        if imag is None:
            imag = torch.zeros_like(real)
        require_real(imag, "complex.FromRealImag", "imag")
        output = torch.complex(real, imag)

        return output


class ToPolar(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ToPolar, self).__init__()

    def forward(
        self, input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        複素数を, 大きさと位相の 2 つの実数に分ける関数

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力

        Returns
        ----------
        magnitude: torch.Tensor
            大きさ (入力と同じ形)
        phase: torch.Tensor
            位相 (-π から π. 入力と同じ形. 値が 0 の所は 0)
        """
        require_complex(input, "complex.ToPolar")
        filled, zero = fill_zeros(input)
        magnitude = filled.abs().masked_fill(zero, 0.0)
        phase = filled.angle()

        return magnitude, phase


class FromPolar(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(FromPolar, self).__init__()

    def forward(
        self, magnitude: torch.Tensor, phase: torch.Tensor
    ) -> torch.Tensor:
        """
        大きさと位相から複素数を作る関数

        Parameters
        ----------
        magnitude: torch.Tensor
            大きさ
        phase: torch.Tensor
            位相 (ラジアン. 大きさと同じ形)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (大きさと同じ形)
        """
        require_real(magnitude, "complex.FromPolar", "magnitude")
        require_real(phase, "complex.FromPolar", "phase")
        output = torch.polar(magnitude, phase)

        return output


class ToChannels(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ToChannels, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        複素数の C チャンネルを, 実数の 2C チャンネルに並べる関数

        前の半分に実部, 後ろの半分に虚部を並べる. 複素数を受け取らない層
        (補間やプーリングなど) に渡すときに使う

        Parameters
        ----------
        input: torch.Tensor
            複素数の入力 (バッチ, C, 空間...)

        Returns
        ----------
        output: torch.Tensor
            実数の出力 (バッチ, 2C, 空間...)
        """
        require_complex(input, "complex.ToChannels")
        output = torch.cat([input.real, input.imag], dim=1)

        return output


class FromChannels(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(FromChannels, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        実数の 2C チャンネルを, 複素数の C チャンネルにまとめる関数

        前の半分を実部, 後ろの半分を虚部にする (ToChannels の逆)

        Parameters
        ----------
        input: torch.Tensor
            実数の入力 (バッチ, 2C, 空間...)

        Returns
        ----------
        output: torch.Tensor
            複素数の出力 (バッチ, C, 空間...)

        Raises
        ----------
        ValueError
            チャンネルの数が奇数の場合
        """
        # 実部と虚部の数がそろう場合だけ, 半分ずつを組に
        require_real(input, "complex.FromChannels", "input")
        if input.shape[1] % 2 != 0:
            raise ValueError(
                "complex.FromChannels は、前の半分のチャンネルを実部、後ろの"
                "半分を虚部にするので、チャンネルの数を偶数にしてください "
                f"(今は {input.shape[1]})。実数しか無いなら "
                "complex.FromRealImag に替えてください。"
            )
        real, imag = input.chunk(2, dim=1)
        output = torch.complex(real, imag)

        return output


# 畳み込みに共通の引数の説明と選択肢
CONV_NOTES = {
    "in_channels": {"description": "入力のチャンネル数", "minimum": 1},
    "out_channels": {"description": "出力のチャンネル数", "minimum": 1},
    "groups": {"minimum": 1},
    "padding_mode": {
        "choices": ["zeros", "reflect", "replicate", "circular"]
    }
}

# 重みの最初の値の引数の説明と選択肢
INIT_NOTES = {
    "init_criterion": {
        "description": "重みの最初の大きさの決め方 (he は glorot より大きく、"
                       "残差の足し算の無い層を深く重ねるとき向け)",
        "choices": ["glorot", "he"]
    }
}

# 複素数の部品 (名前, クラス, 説明, 出力ポートの名前と説明, 引数の説明)
COMPLEX_UNITS: list[tuple[str, type, str, dict[str, str], dict]] = [
    ("Linear", ComplexLinear,
     "複素数の全結合層。複素数の重みを掛けて、入力の最後の次元を out_features "
     "に変換する (重み 1 個は実数 2 個分)", {},
     {"in_features": {"minimum": 1}, "out_features": {"minimum": 1},
      **INIT_NOTES}),
    ("Conv1d", ComplexConv1d,
     "複素数の 1 次元の畳み込み層。入力は (バッチ, チャンネル, 長さ)。例: "
     "電波や音の波形", {}, {**CONV_NOTES, **INIT_NOTES}),
    ("Conv2d", ComplexConv2d,
     "複素数の 2 次元の畳み込み層。入力は (バッチ, チャンネル, 高さ, 幅)。例: "
     "光の波面、ホログラム、レーダーの画像", {},
     {**CONV_NOTES, **INIT_NOTES}),
    ("Conv3d", ComplexConv3d,
     "複素数の 3 次元の畳み込み層。入力は (バッチ, チャンネル, 奥行き, 高さ, "
     "幅)", {}, {**CONV_NOTES, **INIT_NOTES}),
    ("BatchNorm", ComplexBatchNorm,
     "複素数のバッチ正規化。チャンネルごとに実部と虚部の相関を無くし、分散を"
     "そろえる (位相は変わる)", {}, {"num_features": {"minimum": 1}}),
    ("MagnitudeNorm", ComplexMagnitudeNorm,
     "1 件ごとに大きさだけをそろえる正規化。位相は変えない", {},
     {"num_features": {"minimum": 1}}),
    ("ModReLU", ModReLU,
     "大きさだけを変え、位相を残す活性化関数 (大きさに学習する値を足して ReLU "
     "を通す)", {},
     {"num_features": {"minimum": 1},
      "init": {"description": "大きさに足す値の最初の値 (負にすると、大きさが"
                              "その絶対値より小さい値を 0 にする)"}}),
    ("CReLU", CReLU, "実部と虚部に別々に ReLU を通す活性化関数", {}, {}),
    ("ZReLU", ZReLU,
     "位相が 0 から π/2 の値だけを通し、ほかを 0 にする活性化関数", {}, {}),
    ("Cardioid", Cardioid,
     "位相に応じて大きさを (1 + cos(位相)) / 2 倍にする活性化関数。位相は残し、"
     "実数なら ReLU と同じ", {}, {}),
    ("ToRealImag", ToRealImag, "複素数を、実部と虚部の 2 つの実数に分ける",
     {"real": "実部", "imag": "虚部"}, {}),
    ("FromRealImag", FromRealImag,
     "実部と虚部から複素数を作る (虚部をつながなければ 0)", {}, {}),
    ("ToPolar", ToPolar, "複素数を、大きさと位相の 2 つの実数に分ける",
     {"magnitude": "大きさ", "phase": "位相 (-π から π)"}, {}),
    ("FromPolar", FromPolar, "大きさと位相から複素数を作る", {}, {}),
    ("ToChannels", ToChannels,
     "複素数の C チャンネルを、実部、虚部の順に実数の 2C チャンネルに並べる "
     "(補間やプーリングなど、実数だけの層に渡すとき)", {}, {}),
    ("FromChannels", FromChannels,
     "実数の 2C チャンネルを、前の半分を実部、後ろの半分を虚部として複素数の "
     "C チャンネルにまとめる", {}, {})
]

# 入力ポートの説明 (ポートが input だけの部品は省略)
PORT_NOTES = {
    "real": "実部 (小数)", "imag": "虚部 (実部と同じ形)",
    "magnitude": "大きさ (小数)", "phase": "位相 (ラジアン。大きさと同じ形)"
}


def load_complex_units() -> None:
    """
    複素数の部品を登録簿に読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name, cls, description, outputs, notes in COMPLEX_UNITS:
        register_complex_unit(name, cls, description, outputs, notes)


def register_complex_unit(
    name: str, cls: type, description: str, outputs: dict[str, str],
    notes: dict
) -> UnitSpec:
    """
    複素数の部品のクラスを登録する関数

    Parameters
    ----------
    name: str
        complex. を除いた部品の名前 (Linear など)
    cls: type
        このモジュールのクラス
    description: str
        説明
    outputs: dict[str, str]
        出力ポートの名前と説明 (戻り値のタプルの順), 空なら out の 1 つ
    notes: dict
        引数の名前ごとの説明, 範囲と選択肢

    Returns
    ----------
    spec: UnitSpec
        登録した部品
    """
    # 引数は __init__ の, 入力ポートは forward のシグネチャから取り出し
    params, _ = params_from_init(cls)
    inputs, _ = ports_from_forward(cls)
    for port in inputs:
        port.description = PORT_NOTES.get(port.name, "")
    ports = [
        PortSpec(port, text, path=[index])
        for index, (port, text) in enumerate(outputs.items())
    ] or [PortSpec("out")]
    spec = UnitSpec(
        name=f"complex.{name}", category="complex", source="ml_modelcontrol",
        description=description, params=params, inputs=inputs, outputs=ports,
        builder=cls, code_name=f"complex_units.{cls.__name__}",
        code_import="from ml_modelcontrol import complex_units"
    )
    apply_notes(spec, {"description": description, "params": notes})
    describe_params(spec)
    register(spec)

    return spec
