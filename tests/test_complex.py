import copy
import math
import re

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    adapt_example, array_values, build_model, complex_units, describe_units,
    export_python, get_unit, infer, load_example, validate
)
from ml_modelcontrol.templates import COMPLEX_ARRAYS
from test_screen_text import assert_screen_sentence

# 複素数の部品だけを通す定義 (正規化, 分ける部品と戻す部品, 出力が 2 つの部品)
CHAIN = {
    "format_version": 1,
    "name": "complex_chain",
    "inputs": {"x": {"shape": [4, 2, 16], "dtype": "complex64"}},
    "nodes": {
        "conv": {
            "unit": "complex.Conv1d",
            "params": {
                "in_channels": 2, "out_channels": 4, "kernel_size": 3,
                "padding": 1
            },
            "inputs": "x"
        },
        "norm": {
            "unit": "complex.BatchNorm", "params": {"num_features": 4},
            "inputs": "conv"
        },
        "act": {"unit": "complex.CReLU", "inputs": "norm"},
        "polar": {"unit": "complex.ToPolar", "inputs": "act"},
        "back": {
            "unit": "complex.FromPolar",
            "inputs": {
                "magnitude": "polar:magnitude", "phase": "polar:phase"
            }
        }
    },
    "outputs": {"y": "back", "size": "polar:magnitude", "act": "act"}
}

# 位相を変えない部品と, 位相によって働きの変わる部品
PHASE_KEEPING = [
    complex_units.ModReLU(3, init=-0.4), complex_units.ComplexMagnitudeNorm(3)
]
PHASE_DEPENDENT = [
    complex_units.CReLU(), complex_units.ZReLU(), complex_units.Cardioid()
]


def random_complex(*shape: int, seed: int = 0) -> torch.Tensor:
    """
    実部と虚部が正規分布の複素数を作る関数

    Parameters
    ----------
    *shape: int
        形
    seed: int = 0
        乱数の種

    Returns
    ----------
    value: torch.Tensor
        complex64 の値
    """
    generator = torch.Generator().manual_seed(seed)
    value = torch.randn(shape, dtype=torch.complex64, generator=generator)

    return value


def complex_mse(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    複素数の出力と正解を, 実部と虚部に分けて MSE を計算する関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力
    target: torch.Tensor
        正解

    Returns
    ----------
    loss: torch.Tensor
        実数の loss
    """
    loss = nn.MSELoss()(
        torch.view_as_real(output), torch.view_as_real(target)
    )

    return loss


@pytest.mark.parametrize("criterion", ["glorot", "he"])
def test_initial_weights(criterion: str) -> None:
    """
    重みの最初の値が, 大きさはレイリー分布, 位相は一様で, 分散が criterion の
    決め方どおりになることを確かめる関数

    Parameters
    ----------
    criterion: str
        重みの最初の大きさの決め方

    Returns
    ----------
    None
    """
    # 全結合, 畳み込み, グループに分けた畳み込みの (層, 入力の数, 出力の数)
    torch.manual_seed(0)
    layers = [
        (complex_units.ComplexLinear(
            200, 300, init_criterion=criterion), 200, 300),
        (complex_units.ComplexConv1d(
            40, 60, 9, init_criterion=criterion), 40 * 9, 60 * 9),
        (complex_units.ComplexConv2d(
            32, 64, 5, groups=2, init_criterion=criterion),
         16 * 25, 32 * 25),
        (complex_units.ComplexConv3d(
            16, 32, 3, init_criterion=criterion), 16 * 27, 32 * 27)
    ]
    for layer, fan_in, fan_out in layers:
        weight = layer.weight.detach()
        total = fan_in if criterion == "he" else fan_in + fan_out
        wanted = 2.0 / total
        assert weight.dtype == torch.complex64
        assert weight.abs().square().mean().item() == pytest.approx(
            wanted, rel=0.03
        )

        # レイリー分布の平均は, 最頻値 σ の √(π/2) 倍 (σ^2 は分散の半分)
        assert weight.abs().mean().item() == pytest.approx(
            math.sqrt(wanted / 2.0 * math.pi / 2.0), rel=0.02
        )

        # 位相は 4 つの象限に等しく分かれ, 平均の向きが残らない
        angle = weight.angle().flatten()
        counts = torch.histc(angle, bins=4, min=-math.pi, max=math.pi)
        assert (counts / angle.numel() - 0.25).abs().max() < 0.02
        assert layer.bias.abs().max() == 0


def test_layers_follow_complex_arithmetic() -> None:
    """
    線形層と畳み込みが, 実部と虚部に分けて計算した複素数の積と同じ値を返し,
    バイアスを足すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # (A + iB)(x + iy) = (Ax - By) + i(Bx + Ay)
    torch.manual_seed(0)
    pairs = [
        (complex_units.ComplexLinear(5, 3, bias=False),
         nn.Linear(5, 3, bias=False), random_complex(4, 5)),
        (complex_units.ComplexConv1d(2, 3, 3, padding=1, bias=False),
         nn.Conv1d(2, 3, 3, padding=1, bias=False), random_complex(4, 2, 9)),
        (complex_units.ComplexConv2d(
            2, 3, 3, padding=2, dilation=2, padding_mode="replicate",
            bias=False),
         nn.Conv2d(
            2, 3, 3, padding=2, dilation=2, padding_mode="replicate",
            bias=False), random_complex(4, 2, 7, 8)),
        (complex_units.ComplexConv3d(2, 3, 3, stride=2, bias=False),
         nn.Conv3d(2, 3, 3, stride=2, bias=False),
         random_complex(2, 2, 7, 7, 7))
    ]
    for layer, plain, value in pairs:
        parts = []
        for part in (layer.weight.real, layer.weight.imag):
            with torch.no_grad():
                plain.weight.copy_(part)
                parts.append((plain(value.real), plain(value.imag)))
        (ax, ay), (bx, by) = parts
        wanted = torch.complex(ax - by, bx + ay)
        assert torch.allclose(layer(value), wanted, atol=1e-5)

    # バイアスは複素数のまま出力に足される
    layer = complex_units.ComplexLinear(5, 3)
    before = layer(value := random_complex(4, 5))
    with torch.no_grad():
        layer.bias.fill_(2.0 - 3.0j)
    assert torch.allclose(layer(value), before + (2.0 - 3.0j), atol=1e-5)


def complex_gradients(
    unit: nn.Module, inputs: list[torch.Tensor], device: str
) -> list[torch.Tensor]:
    """
    部品の出力と, 入力と重みの勾配を計算する関数

    Parameters
    ----------
    unit: nn.Module
        部品 (コピーして使う)
    inputs: list[torch.Tensor]
        入力
    device: str
        計算する場所 (cpu か mps)

    Returns
    ----------
    values: list[torch.Tensor]
        出力, 入力の勾配, 重みの勾配 (cpu に移した値)
    """
    # 出力の値ごとに違う複素数を掛けた和の実部 (正規化で打ち消されない loss)
    unit = copy.deepcopy(unit).to(device)
    given = [value.detach().to(device).requires_grad_() for value in inputs]
    outputs = unit(*given)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    loss = sum(
        (output * random_complex(*output.shape, seed=3).to(device)).real.sum()
        for output in outputs
    )
    loss.backward()
    values = [output.detach().cpu() for output in outputs]
    values += [value.grad.cpu() for value in given]
    values += [parameter.grad.cpu() for parameter in unit.parameters()]

    return values


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple の GPU がありません"
)
def test_units_on_mps() -> None:
    """
    全ての複素数の部品が, Apple の GPU でも CPU と同じ値と勾配を返すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    value = random_complex(4, 3, 16)
    cases = [
        (complex_units.ComplexLinear(16, 5), [value]),
        (complex_units.ComplexConv1d(3, 4, 3, padding=1), [value]),
        (complex_units.ComplexConv2d(
            3, 4, 3, padding=2, dilation=2, padding_mode="replicate"
        ), [random_complex(4, 3, 8, 8)]),
        (complex_units.ComplexConv3d(3, 4, 3),
         [random_complex(2, 3, 6, 6, 6)]),
        (complex_units.ComplexBatchNorm(3), [value]),
        *[(unit, [value]) for unit in [*PHASE_KEEPING, *PHASE_DEPENDENT]],
        (complex_units.ToRealImag(), [value]),
        (complex_units.FromRealImag(), [value.real, value.imag]),
        (complex_units.ToPolar(), [value]),
        (complex_units.FromPolar(), [value.abs(), value.angle()]),
        (complex_units.ToChannels(), [value]),
        (complex_units.FromChannels(),
         [torch.cat([value.real, value.imag], dim=1)])
    ]
    classes = {cls for _, cls, _, _, _ in complex_units.COMPLEX_UNITS}
    assert {type(unit) for unit, _ in cases} == classes
    for unit, inputs in cases:
        pairs = zip(
            complex_gradients(unit, inputs, "cpu"),
            complex_gradients(unit, inputs, "mps"), strict=True
        )
        for wanted, found in pairs:
            assert (wanted - found).abs().max() < 1e-4 * wanted.abs().max(), (
                type(unit).__name__
            )


def test_batch_norm_whitens() -> None:
    """
    バッチ正規化が, 実部と虚部のばらつきの違いと相関を無くし, 評価のときは
    記録した統計を使うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 虚部が実部と相関し, ばらつきも平均も違う値
    base = random_complex(64, 3, 20)
    value = torch.complex(
        3.0 * base.real + 5.0, 0.8 * base.real + 0.4 * base.imag - 2.0
    )
    norm = complex_units.ComplexBatchNorm(3, affine=False)
    assert norm.weight is None and norm.bias is None
    output = norm(value)
    flat = torch.view_as_real(output.transpose(0, 1).flatten(1))
    assert flat.mean(dim=1).abs().max() < 1e-4
    for channel in flat:
        cov = channel.T @ channel / len(channel)
        assert torch.allclose(cov, torch.eye(2), atol=1e-3)

    # 固有値分解で求めた逆行列の平方根と同じ値
    points = torch.view_as_real(value[:, 0].flatten())
    points = points - points.mean(dim=0)
    values, vectors = torch.linalg.eigh(points.T @ points / len(points))
    inverse = vectors @ torch.diag(values.rsqrt()) @ vectors.T
    assert torch.allclose(flat[0].reshape(64, 20, 2).flatten(0, 1),
                          points @ inverse, atol=1e-3)

    # 論文の最初の値 (倍率と記録は 1/√2) と, 大きさの 2 乗の平均が 1 の出力
    norm = complex_units.ComplexBatchNorm(3)
    half = torch.tensor([0.5 ** 0.5, 0.5 ** 0.5, 0.0]).expand(3, 3)
    assert torch.allclose(norm.weight, half)
    assert torch.allclose(norm.running_cov, half)
    assert torch.equal(norm.running_mean, torch.zeros(3, dtype=torch.cfloat))
    first = norm(value)
    assert first.abs().square().mean().item() == pytest.approx(1.0, rel=1e-3)

    # 同じ値で記録が落ち着けば, 評価のときも学習のときと同じ出力
    with torch.no_grad():
        for _ in range(200):
            norm(value)
        saved = norm.running_cov.clone()
        norm.eval()
        assert torch.allclose(norm(value), first, atol=5e-3)
        assert torch.equal(norm.running_cov, saved)

    # 学習のときにチャンネルごとの値が 1 個だけなら, 直し方の分かるエラー
    norm.train()
    with pytest.raises(ValueError, match="complex.MagnitudeNorm") as error:
        norm(value[:1, :, 0])
    assert_screen_sentence(str(error.value))


def test_batch_norm_proportional_parts() -> None:
    """
    実部と虚部が比例する大きい値でも, バッチ正規化の出力, 勾配, 記録に nan が
    出ないことを, 組み立てたモデルと書き出したコードの両方で確かめる関数

    実数だけのデータに複素数の倍率を掛けると, 実部と虚部は必ず比例する

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 幅 1000 の実数から, チャンネルごとに位相だけが違う波を作るモデル
    spec = {
        "format_version": 1,
        "name": "proportional",
        "inputs": {"x": {"shape": [8, 1, 64]}},
        "nodes": {
            "start": {
                "unit": "complex.FromRealImag", "inputs": {"real": "x"}
            },
            "conv": {
                "unit": "complex.Conv1d",
                "params": {
                    "in_channels": 1, "out_channels": 16, "kernel_size": 1
                },
                "inputs": "start"
            },
            "norm": {
                "unit": "complex.BatchNorm", "params": {"num_features": 16},
                "inputs": "conv"
            }
        },
        "outputs": {"y": "norm"}
    }
    space: dict = {}
    exec(compile(export_python(spec), "exported.py", "exec"), space)
    model = build_model(spec, seed=0)
    exported = space["Model"]()
    exported.load_state_dict(model.state_dict())
    value = 1000.0 * random_complex(8, 1, 64).real

    # 学習のときの出力, 勾配と記録. 比例する値は 1 つの向きにしか広がらない
    # ので, 大きさの 2 乗の平均は, 2 つの向きに広がる値の 1 の半分
    for module in (model, exported):
        output = module(value)
        assert torch.isfinite(torch.view_as_real(output)).all()
        power = output.abs().square().mean().item()
        assert power == pytest.approx(0.5, rel=0.01)
        output.abs().square().mean().backward()
        for part in (*module.parameters(), *module.buffers()):
            for tensor in (part, part.grad):
                assert tensor is None or torch.isfinite(tensor).all()

    # 評価のときの出力 (学習のときの記録を使う)
    model.eval()
    exported.eval()
    output = model(value)
    assert torch.isfinite(torch.view_as_real(output)).all()
    assert torch.allclose(exported(value), output)


def test_activations() -> None:
    """
    活性化関数の計算を, 手で計算した値と比べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 大きさ 5 の 4 つの象限の値と, 小さい値
    value = torch.tensor([[3 + 4j, -3 + 4j, -3 - 4j, 3 - 4j, 0.3 + 0.4j]])
    wanted = torch.tensor([[3 + 4j, 4j, 0, 3, 0.3 + 0.4j]])
    assert torch.allclose(complex_units.CReLU()(value), wanted)
    wanted = torch.tensor([[3 + 4j, 0, 0, 0, 0.3 + 0.4j]])
    assert torch.allclose(complex_units.ZReLU()(value), wanted)

    # 大きさに -1 を足す modReLU (大きさ 5 は 4 に, 0.5 は 0 に. 位相は同じ)
    unit = complex_units.ModReLU(5, init=-1.0)
    wanted = value * torch.tensor([[0.8, 0.8, 0.8, 0.8, 0.0]])
    assert torch.allclose(unit(value), wanted, atol=1e-5)

    # cardioid は (1 + cos(位相)) / 2 倍. 実数だけなら ReLU と同じ
    wanted = value * torch.tensor([[0.8, 0.2, 0.2, 0.8, 0.8]])
    assert torch.allclose(complex_units.Cardioid()(value), wanted, atol=1e-5)
    line = torch.linspace(-2.0, 2.0, 9)
    output = complex_units.Cardioid()(torch.complex(line, 0.0 * line))
    assert torch.allclose(output.real, nn.ReLU()(line), atol=1e-5)

    # 0 を入力しても勾配が非数にならない
    for unit in [*PHASE_KEEPING, *PHASE_DEPENDENT]:
        zero = torch.zeros(2, 3, 4, dtype=torch.cfloat, requires_grad=True)
        unit(zero).abs().square().sum().backward()
        assert torch.view_as_real(zero.grad).isfinite().all()


@pytest.mark.parametrize("unit", [
    *PHASE_KEEPING, *PHASE_DEPENDENT, complex_units.ModReLU(3, init=0.5),
    complex_units.ToPolar()
], ids=lambda unit: type(unit).__name__)
def test_second_derivative_at_zero(unit: nn.Module) -> None:
    """
    値がちょうど 0 の件があっても, 出力を 2 回微分する式の重みの勾配が, nan
    や無限大にならないことを確かめる関数

    Parameters
    ----------
    unit: nn.Module
        複素数を受け取る部品

    Returns
    ----------
    None
    """
    # 時刻が 0 の件では, 部品に入る値がちょうど 0 になる
    time = torch.tensor([[0.0], [0.5], [-0.8]], requires_grad=True)
    weight = random_complex(2, 3).requires_grad_()
    value = torch.cat([time, time.square()], dim=1).to(weight.dtype) @ weight
    assert (value[0] == 0).all() and (value[1:] != 0).all()
    outputs = unit(value)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    parts = [
        part for output in outputs for part in (
            [output.real, output.imag] if output.is_complex() else [output]
        )
    ]
    for part in parts:
        assert (part[0] == 0).all()
        slope, = torch.autograd.grad(part.sum(), time, create_graph=True)
        curve, = torch.autograd.grad(slope.sum(), time, create_graph=True)
        loss = slope.square().sum() + curve.square().sum()
        found, = torch.autograd.grad(loss, weight, retain_graph=True)
        assert loss.isfinite() and found.abs().isfinite().all()

        # 0 の件だけ微分が何桁も大きいと, loss がその件だけで決まってしまう
        assert max(slope[0].abs(), curve[0].abs()) < 1e4


def test_flat_gain_at_zero() -> None:
    """
    値がちょうど 0 の所では, 活性化関数の倍率を定数とみなし, 2 回微分に余分な
    値が足されないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 足す値が負の modReLU は, 0 の近くの値と同じ 0 倍. cardioid は半分
    weight = random_complex(3)
    for unit, gain in ((complex_units.ModReLU(3, init=-0.4), 0.0),
                       (complex_units.Cardioid(), 0.5)):
        time = torch.zeros(1, 1, requires_grad=True)
        output = unit(time * weight).real.sum()
        slope, = torch.autograd.grad(output, time, create_graph=True)
        curve, = torch.autograd.grad(slope.sum(), time)
        assert torch.allclose(slope, gain * weight.real.sum())
        assert curve == 0


def test_phase_rotation() -> None:
    """
    入力の位相を回したとき, 位相を変えない部品では出力も同じだけ回り, 位相に
    よって働きの変わる部品ではそうならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = random_complex(4, 3, 8)
    turn = torch.polar(torch.tensor(1.0), torch.tensor(2.1))
    for unit in PHASE_KEEPING:
        assert torch.allclose(unit(value * turn), unit(value) * turn,
                              atol=1e-5)
    for unit in PHASE_DEPENDENT:
        gap = (unit(value * turn) - unit(value) * turn).abs().max()
        assert gap > 0.5

    # 大きさをそろえる正規化は, 1 件ごとに入力の倍率を打ち消す
    norm = PHASE_KEEPING[1]
    scale = torch.tensor([1.0, 10.0, 0.1, 3.0]).view(4, 1, 1)
    assert torch.allclose(norm(value * scale), norm(value), atol=1e-3)
    assert norm(value).abs().square().mean(dim=(1, 2)).allclose(
        torch.ones(4), atol=1e-3
    )


def test_split_and_join() -> None:
    """
    実部と虚部, 大きさと位相, 実数のチャンネルに分けて戻すと, 元の値に戻る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = random_complex(4, 3, 8)
    real, imag = complex_units.ToRealImag()(value)
    assert torch.equal(real, value.real) and torch.equal(imag, value.imag)
    assert torch.equal(complex_units.FromRealImag()(real, imag), value)
    magnitude, phase = complex_units.ToPolar()(value)
    assert torch.equal(magnitude, value.abs())
    assert torch.equal(phase, value.angle())
    joined = complex_units.FromPolar()(magnitude, phase)
    assert torch.allclose(joined, value, atol=1e-5)

    # 前の半分が実部, 後ろの半分が虚部
    channels = complex_units.ToChannels()(value)
    assert torch.equal(channels, torch.cat([value.real, value.imag], dim=1))
    assert torch.equal(complex_units.FromChannels()(channels), value)

    # 虚部をつながなければ 0
    alone = complex_units.FromRealImag()(real)
    assert torch.equal(alone.real, real) and alone.imag.abs().max() == 0


def test_wrong_input_types() -> None:
    """
    入力の型が違うとき, 全ての複素数の部品が, 直し方の分かる画面の文で止まる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 複素数を受け取る部品に実数を入力
    real = torch.randn(4, 3, 8)
    units = [
        complex_units.ComplexLinear(8, 2),
        complex_units.ComplexConv1d(3, 2, 3),
        complex_units.ComplexConv2d(3, 2, 3),
        complex_units.ComplexConv3d(3, 2, 3),
        complex_units.ComplexBatchNorm(3),
        *PHASE_KEEPING, *PHASE_DEPENDENT, complex_units.ToRealImag(),
        complex_units.ToPolar(), complex_units.ToChannels()
    ]
    joins = [
        complex_units.FromRealImag(), complex_units.FromPolar(),
        complex_units.FromChannels()
    ]
    classes = {cls for _, cls, _, _, _ in complex_units.COMPLEX_UNITS}
    assert {type(unit) for unit in [*units, *joins]} == classes
    for unit in units:
        with pytest.raises(TypeError, match="complex.FromChannels") as error:
            unit(real)
        assert "dtype を complex64" in str(error.value)
        assert "complex.FromRealImag" in str(error.value)
        assert_screen_sentence(str(error.value))

    # 重みと精度の違う複素数
    with pytest.raises(TypeError, match="complex64 に変換") as error:
        units[0](real.to(torch.complex128))
    assert_screen_sentence(str(error.value))

    # 実数から複素数を作る部品に, 複素数と整数を入力
    value = random_complex(4, 4, 8)
    for given, text in ((value, "この部品は要りません"),
                        (value.real.long(), "dtype を float32")):
        for call in (
            lambda bad: complex_units.FromRealImag()(bad),
            lambda bad: complex_units.FromRealImag()(value.real, bad),
            lambda bad: complex_units.FromPolar()(bad, value.real),
            lambda bad: complex_units.FromPolar()(value.real, bad),
            lambda bad: complex_units.FromChannels()(bad)
        ):
            with pytest.raises(TypeError, match=text) as error:
                call(given)
            assert_screen_sentence(str(error.value))

    # 実部と虚部の数がそろわないチャンネル
    with pytest.raises(ValueError, match="偶数") as error:
        complex_units.FromChannels()(real)
    assert_screen_sentence(str(error.value))

    # 知らない最初の値の決め方
    with pytest.raises(ValueError, match="he か glorot") as error:
        complex_units.ComplexLinear(2, 2, init_criterion="xavier")
    assert_screen_sentence(str(error.value))


def test_infer_errors() -> None:
    """
    定義の形の推定で, 実数と複素数の食い違いの直し方が分かることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入力の dtype を書き忘れた定義
    spec = copy.deepcopy(CHAIN)
    del spec["inputs"]["x"]["dtype"]
    error = infer(spec)["nodes"]["conv"]["error"]
    assert "入力の dtype を complex64 にしてください" in error

    # 実数の層に複素数をつないだ定義 (重みのある層と, 重みの無い層)
    for node, unit in (("conv", "nn.Conv1d"), ("act", "nn.ReLU")):
        spec = copy.deepcopy(CHAIN)
        spec["nodes"][node]["unit"] = unit
        error = infer(spec)["nodes"][node]["error"]
        assert f"{unit} は実数だけを受け取る" in error
        assert "complex.ToChannels" in error
        assert_screen_sentence(error.partition(" → ")[2])

    # 複素数を受け取る部品の形の食い違いでは, 型の案内を出さない
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["conv"]["params"]["in_channels"] = 3
    error = infer(spec)["nodes"]["conv"]["error"]
    assert "in_channels を 2 にする" in error and "実数だけ" not in error
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["act"] = {
        "unit": "op.Reshape", "params": {"shape": [5, 5]}, "inputs": "norm"
    }
    assert "実数だけ" not in infer(spec)["nodes"]["act"]["error"]

    # 複素数も通す層の形の食い違いと, 複素数の部分モデルの中の形の食い違い
    # でも, 型の案内を出さない
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["act"] = {
        "unit": "nn.Unflatten",
        "params": {"dim": 1, "unflattened_size": [3, 2]}, "inputs": "norm"
    }
    assert "実数だけ" not in infer(spec)["nodes"]["act"]["error"]
    spec = copy.deepcopy(CHAIN)
    spec["format_version"] = 2
    spec["subgraphs"] = {"block": {
        "inputs": {"x": {"shape": [4, 3, 16], "dtype": "complex64"}},
        "nodes": {"conv": {**CHAIN["nodes"]["conv"], "params": {
            "in_channels": 3, "out_channels": 4, "kernel_size": 3
        }}},
        "outputs": {"out": "conv"}
    }}
    spec["nodes"]["act"] = {"unit": "sub.block", "inputs": "norm"}
    assert "実数だけ" not in infer(spec)["nodes"]["act"]["error"]

    # 大小の無い複素数の最大値は, 大きさに直す案内
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["act"] = {
        "unit": "op.Max", "params": {"dim": 1}, "inputs": "norm"
    }
    error = infer(spec)["nodes"]["act"]["error"]
    assert "complex.ToPolar" in error and "実数だけ" not in error
    assert_screen_sentence(error.partition(" → ")[2])

    # 選択肢に無い値と, 使えない dtype は計算の前に確認
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["conv"]["params"]["init_criterion"] = "xavier"
    assert any(issue["severity"] == "error" for issue in validate(spec))
    spec = copy.deepcopy(CHAIN)
    spec["inputs"]["x"]["dtype"] = "complex128"
    assert [issue["code"] for issue in validate(spec)] == ["invalid_dtype"]


@pytest.mark.parametrize("unit", [
    "nn.Tanh", "nn.Sigmoid", "nn.SiLU", "nn.Tanhshrink"
])
def test_complex_activation_warning(unit: str) -> None:
    """
    複素数では出力がとても大きくなり得る活性化関数に, 複素数を入力したとき
    だけ注意が出ることを確かめる関数

    Parameters
    ----------
    unit: str
        活性化関数の部品の名前

    Returns
    ----------
    None
    """
    # 入力の大きさが 5 未満でも, 出力が 100 を超える値がある
    layer = getattr(nn, unit.removeprefix("nn."))()
    points = torch.polar(torch.tensor(1.0), torch.tensor(math.pi / 2)) * (
        torch.tensor([math.pi / 2, math.pi]) - 0.005
    )
    assert layer(points).abs().max() > 100

    # 計算はでき, 直し方の分かる注意が 1 つだけ出る
    spec = copy.deepcopy(CHAIN)
    spec["nodes"]["act"]["unit"] = unit
    result = infer(spec)
    assert result["ok"]
    [issue] = result["issues"]
    assert (issue["severity"], issue["code"], issue["node"]) == (
        "warning", "complex_activation", "act"
    )
    assert "complex.Cardioid" in issue["message"]
    assert "complex.ToChannels" in issue["message"]
    assert_screen_sentence(issue["message"])

    # 注意の案内どおりに実部と虚部を分けて通すと, 注意は出ない
    spec["nodes"]["split"] = {"unit": "complex.ToChannels", "inputs": "norm"}
    spec["nodes"]["bound"] = {"unit": unit, "inputs": "split"}
    spec["nodes"]["act"] = {"unit": "complex.FromChannels", "inputs": "bound"}
    result = infer(spec)
    assert result["ok"] and result["issues"] == []


def test_frozen_batch_norm_warning() -> None:
    """
    凍結した複素数のバッチ正規化でも, 統計が更新される注意が出ることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = copy.deepcopy(CHAIN)
    spec["format_version"] = 2
    spec["nodes"]["norm"]["train"] = False
    assert [issue["code"] for issue in validate(spec)] == [
        "frozen_norm_stats"
    ]


def test_registered_units() -> None:
    """
    複素数の部品が, 日本語の説明を持って一覧に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全ての部品と引数に日本語の説明
    units = [
        unit for unit in describe_units()
        if unit["name"].startswith("complex.")
    ]
    assert len(units) == len(complex_units.COMPLEX_UNITS)
    for unit in units:
        assert unit["available"], unit
        texts = [
            unit["description"],
            *[param["description"] for param in unit["params"]]
        ]
        assert all(re.search(r"[ぁ-ん]", text) for text in texts), unit

    # 出力が 2 つの部品と, 省略できる入力
    outputs = [port.name for port in get_unit("complex.ToPolar").outputs]
    assert outputs == ["magnitude", "phase"]
    ports = get_unit("complex.FromRealImag").inputs
    assert [(port.name, port.optional) for port in ports] == [
        ("real", False), ("imag", True)
    ]


def test_export_complex_model() -> None:
    """
    書き出した Python のコードが, このライブラリが無くても動き, 組み立てた
    モデルと同じ値を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 複素数のまま形を推定し, 組み立てたモデルの重みを書き出したモデルに移す
    assert validate(CHAIN) == []
    result = infer(CHAIN)
    assert result["ok"]
    assert result["outputs"]["y"]["dtype"] == "complex64"
    assert result["outputs"]["size"]["dtype"] == "float32"
    code = export_python(CHAIN)
    assert "ml_modelcontrol" not in code
    assert code.count("def require_complex(") == 1
    assert code.count("def require_real(") == 1
    space: dict = {}
    exec(compile(code, "exported.py", "exec"), space)
    model = build_model(CHAIN, seed=0)
    exported = space["Model"]()
    exported.load_state_dict(model.state_dict())
    value = random_complex(4, 2, 16)
    outputs = model(value)
    for name, wanted in outputs.items():
        assert torch.allclose(exported(value)[name], wanted)

    # 大きさと位相の 2 つのポートから戻した値は, 分ける前と同じ
    assert torch.allclose(outputs["y"], outputs["act"], atol=1e-5)
    assert torch.allclose(outputs["size"], outputs["act"].abs())

    # 書き写した関数の中の確認も働く
    with pytest.raises(TypeError, match="complex.Conv1d は複素数だけ"):
        exported(value.real)

    # 読み込む形のコードと, 書き写す関数と名前の重なるクラス
    code = export_python(CHAIN, standalone=False)
    assert "from ml_modelcontrol import complex_units" in code
    with pytest.raises(ValueError, match="require_complex"):
        export_python(CHAIN, class_name="require_complex")


def received_waveform(count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    通信で受け取った波形と, 送った波形の組を作る関数

    増幅器のひずみ (大きいほど縮み, 位相も回る), 遅れて届く反射の重なり,
    全体の位相の回転と雑音を加える

    Parameters
    ----------
    count: int
        件数

    Returns
    ----------
    received: torch.Tensor
        受け取った波形 (件数, 1, 64)
    sent: torch.Tensor
        送った波形 (件数, 1, 64)
    """
    # 帯域を絞った乱数の波形 (大きさの 2 乗の平均は 1)
    band = torch.fft.fftfreq(64).abs() < 0.2
    sent = torch.fft.ifft(random_complex(count, 1, 64) * band)
    sent = sent / sent.abs().square().mean().sqrt()

    # 増幅器のひずみ, 1 点先から 2 点後までの重なり, 位相の回転
    power = sent.abs().square()
    bent = sent * torch.polar(1.0 / (1.0 + 0.15 * power), 0.35 * power)
    taps = torch.tensor([0.15 + 0.1j, 1.0, -0.19 + 0.41j, -0.2j])
    received = sum(
        tap * bent.roll(shift - 1, dims=-1) for shift, tap in enumerate(taps)
    )
    turn = torch.polar(torch.tensor(1.0), torch.tensor(1.1))
    received = received * turn + 0.02 * random_complex(count, 1, 64, seed=1)

    return received, sent


def spread_wavefront(count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    離れた面で測った光の波面と, 物体の面の波の組を作る関数

    物体の面の波を, 角スペクトル法で離れた面まで進め, 全体の位相の回転と雑音を
    加える

    Parameters
    ----------
    count: int
        件数

    Returns
    ----------
    measured: torch.Tensor
        測った波面 (件数, 1, 16, 16)
    source: torch.Tensor
        物体の面の波 (件数, 1, 16, 16)
    """
    # 大きさも位相もなめらかに変わる波
    line = torch.fft.fftfreq(16)
    square = line[:, None].square() + line.square()
    noise = random_complex(count, 1, 16, 16) * torch.exp(-square / 0.015)
    smooth = torch.fft.ifft2(noise)
    smooth = smooth / smooth.real.std()
    source = torch.polar((1.0 + 0.3 * smooth.imag).clamp_min(0.1),
                         smooth.real)

    # 空間の周波数ごとの位相のずれ, 全体の位相の回転と雑音
    turn = torch.polar(torch.ones_like(square), 1.1 - 40.0 * square)
    measured = torch.fft.ifft2(torch.fft.fft2(source) * turn)
    measured = measured + 0.02 * random_complex(count, 1, 16, 16, seed=1)

    return measured, source


def restore(
    name: str, inputs: torch.Tensor, targets: torch.Tensor, epochs: int
) -> torch.Tensor:
    """
    例のモデルを学習し, 学習に使わない 32 件の出力を返す関数

    Parameters
    ----------
    name: str
        例の名前
    inputs: torch.Tensor
        入力 (後ろの 32 件は学習に使わない)
    targets: torch.Tensor
        正解
    epochs: int
        繰り返す回数

    Returns
    ----------
    outputs: torch.Tensor
        学習に使わない 32 件の出力
    """
    shape = tuple(inputs.shape[1:])
    spec = adapt_example(name, array_values(name, shape, shape))
    model = build_model(spec, seed=0)
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(epochs):
        for index in torch.randperm(len(inputs) - 32).split(16):
            optimizer.zero_grad()
            complex_mse(model(inputs[index]), targets[index]).backward()
            optimizer.step()
    with torch.no_grad():
        outputs = model(inputs[-32:])

    return outputs


@pytest.mark.parametrize("name, make, count, epochs", [
    ("wave_to_wave_1d", received_waveform, 224, 14),
    ("wave_to_wave_2d", spread_wavefront, 160, 14),
])
def test_restore_with_phase(
    name: str, make, count: int, epochs: int
) -> None:
    """
    例のモデルが, 位相の回転を含むひずみから元の波を位相まで復元し, 入力の位相
    を消すと復元できないことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    make: Callable[[int], tuple[torch.Tensor, torch.Tensor]]
        入力と正解の組を作る関数
    count: int
        件数
    epochs: int
        繰り返す回数

    Returns
    ----------
    None
    """
    # 学習に使わない件の, 正解の大きさに対する誤差の割合
    inputs, targets = make(count)
    wanted = targets[-32:]
    power = wanted.abs().square().mean()
    outputs = restore(name, inputs, targets, epochs)
    error = (outputs - wanted).abs().square().mean() / power
    assert error < 0.05

    # 全体の大きさと位相を 1 つの複素数で直すだけでは, 3 倍以上の誤差が残る
    given = inputs[-32:]
    gain = (given.conj() * wanted).sum() / given.abs().square().sum()
    single = (given * gain - wanted).abs().square().mean() / power
    assert error < single / 3

    # 位相の平均のずれが残らない (入力では 1.1 ラジアンの回転が入っている)
    assert (outputs.conj() * wanted).sum().angle().abs() < 0.03
    assert (given.conj() * wanted).sum().angle().abs() > 0.5

    # 入力の位相を消すと, 同じ学習でも誤差が大きく残る
    flat = torch.complex(inputs.abs(), torch.zeros_like(inputs.real))
    blind = restore(name, flat, targets, 4)
    assert (blind - wanted).abs().square().mean() / power > 0.25


@pytest.mark.parametrize("name, reach, small", [
    ("wave_to_wave_2d", 17, (8, 8)), ("wave_to_wave_1d", 33, (16,)),
])
def test_wave_example_description(
    name: str, reach: int, small: tuple
) -> None:
    """
    例の説明に書いた, 1 か所の値に使う範囲と, circular を使える大きさが正しい
    ことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    reach: int
        説明に書いた範囲 (前後か, まわりの点の数)
    small: tuple
        説明に書いた, circular を使える一番小さい大きさ

    Returns
    ----------
    None
    """
    # 真ん中の出力の勾配が届く入力の範囲
    description = load_example(name)["description"]
    assert f"約 {reach} " in description
    assert f"{small[0]} 以上のとき" in description
    size = 2 * reach + 9
    shape = (1, *[size] * len(small))
    spec = adapt_example(name, array_values(name, shape, shape))
    model = build_model(spec, seed=0)
    value = random_complex(1, *shape).requires_grad_()
    center = size // 2
    model(value)[(0, 0, *[center] * len(small))].abs().backward()
    used = value.grad[0, 0].abs().flatten(1) if len(small) == 2 else (
        value.grad[0, 0].abs()[:, None]
    )
    rows = used.amax(dim=1).nonzero().flatten()
    assert rows[0] == center - reach and rows[-1] == center + reach

    # circular に替えたモデルは, 書いた大きさから動き, 小さいと動かない
    for space, works in ((small, True), (tuple(s - 1 for s in small), False)):
        shape = (1, *space)
        spec = adapt_example(name, array_values(name, shape, shape))
        for node in spec["nodes"].values():
            if "padding_mode" in node.get("params", {}):
                node["params"]["padding_mode"] = "circular"
        model = build_model(spec, seed=0)
        value = random_complex(1, *shape)
        if works:
            assert model(value).shape == (1, *shape)
            continue
        with pytest.raises(RuntimeError, match="wrapping"):
            model(value)


def test_wave_example_with_real_input() -> None:
    """
    例の説明どおりに, 実数だけの入力から複素数の波を出すモデルに替えられること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name in COMPLEX_ARRAYS:
        spec = load_example(name)
        spec["inputs"]["x"]["dtype"] = "float32"
        spec["nodes"]["start"] = {
            "unit": "complex.FromRealImag", "inputs": {"real": "x"}
        }
        spec["nodes"]["lift"]["inputs"] = "start"
        spec["nodes"]["x_split"]["inputs"] = "start"
        assert validate(spec) == []
        result = infer(spec)
        assert result["ok"], result
        assert result["outputs"]["y"]["dtype"] == "complex64"


def test_wave_example_with_channel_pairs() -> None:
    """
    例の説明どおりに, 実部と虚部を別々のチャンネルに並べたデータを受け取り,
    同じ並べ方で出すモデルに替えられることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name, space in (("wave_to_wave_2d", (16, 20)),
                        ("wave_to_wave_1d", (40,))):
        assert "complex.FromChannels、後ろに complex.ToChannels" in (
            load_example(name)["description"]
        )

        # 複素数で 2 チャンネルのデータを, 実数の 4 チャンネルに並べた入力
        shape = (2, *space)
        plain = adapt_example(name, array_values(name, shape, shape))
        spec = copy.deepcopy(plain)
        spec["inputs"]["x"] = {"shape": [4, 4, *space], "dtype": "float32"}
        spec["nodes"]["start"] = {
            "unit": "complex.FromChannels", "inputs": "x"
        }
        spec["nodes"]["lift"]["inputs"] = "start"
        spec["nodes"]["x_split"]["inputs"] = "start"
        spec["nodes"]["end"] = {
            "unit": "complex.ToChannels", "inputs": spec["outputs"]["y"]
        }
        spec["outputs"]["y"] = "end"
        assert validate(spec) == []
        assert infer(spec)["ok"]

        # 複素数のまま計算したモデルの出力を並べた値と同じ
        value = random_complex(3, *shape)
        output = build_model(spec, seed=0)(
            torch.cat([value.real, value.imag], dim=1)
        )
        wanted = build_model(plain, seed=0)(value)
        assert torch.allclose(
            output, torch.cat([wanted.real, wanted.imag], dim=1)
        )


def test_real_example_between_channels() -> None:
    """
    例の説明どおりに, 実数のテンプレートの前後に実部と虚部を分ける部品と戻す部品を足す
    と, 複素数を受け取り複素数を出すモデルになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cases = [
        ("wave_to_wave_2d", "field_to_field_2d", (1, 16, 20)),
        ("wave_to_wave_1d", "field_to_field_1d", (1, 40))
    ]
    for name, real, shape in cases:
        assert f"{real} とも比べる" in load_example(name)["description"]
        double = (2 * shape[0], *shape[1:])
        spec = adapt_example(real, array_values(real, double, double))
        spec["inputs"]["x"] = {"shape": [4, *shape], "dtype": "complex64"}
        for node in spec["nodes"].values():
            if node["inputs"] == "x":
                node["inputs"] = "split"
        spec["nodes"]["split"] = {"unit": "complex.ToChannels", "inputs": "x"}
        spec["nodes"]["join"] = {
            "unit": "complex.FromChannels", "inputs": spec["outputs"]["y"]
        }
        spec["outputs"]["y"] = "join"
        assert validate(spec) == []
        output = build_model(spec, seed=0)(random_complex(2, *shape))
        assert output.shape == (2, *shape) and output.is_complex()


def test_wave_array_values() -> None:
    """
    入力と正解の形から求めた値で例を書き換えると, 正解の形の複素数を出すこと
    と, 合わない形の案内に実数のテンプレートを出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 大きさとチャンネルの数が違う形と, とても小さい形
    cases = [
        ("wave_to_wave_2d", (2, 9, 12), (3, 18, 24)),
        ("wave_to_wave_2d", (1, 1, 3), (1, 1, 3)),
        ("wave_to_wave_1d", (4, 50), (1, 75))
    ]
    for name, given, wanted in cases:
        spec = adapt_example(name, array_values(name, given, wanted))
        assert validate(spec) == []
        output = build_model(spec, seed=0)(random_complex(2, *given))
        assert output.shape == (2, *wanted) and output.is_complex()

    # 軸の数が違うときは複素数のテンプレートだけ, 正解が無いときはテンプレートを案内しない
    with pytest.raises(
        ValueError, match="テンプレートを wave_to_wave_1d に替えて"
    ) as error:
        array_values("wave_to_wave_2d", (1, 64), (1, 64))
    assert_screen_sentence(str(error.value))
    with pytest.raises(
        ValueError, match="テンプレートを field_to_field_1d に替えて"
    ):
        array_values("field_to_field_2d", (1, 64), (1, 64))
    with pytest.raises(ValueError, match="正解の配列も選んで") as error:
        array_values("wave_to_wave_2d", (1, 8, 8))
    assert "field_to_value" not in str(error.value)
    assert_screen_sentence(str(error.value))
