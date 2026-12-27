import math

import pytest
import torch
import yaml

from ml_modelcontrol import (
    build_model, describe_units, export_python, get_unit, infer, ops,
    validate
)

# VAE の符号化と再パラメータ化, 拡散の時刻の埋め込み, 対照学習の類似度を
# 演算の部品だけで組んだ定義
GENERATIVE = """
format_version: 1
name: generative_ops
inputs:
  x: {shape: [4, 6]}
  t: {shape: [4], dtype: int64}
nodes:
  enc:
    unit: nn.Linear
    params: {in_features: 6, out_features: 8}
    inputs: x
  mu: {unit: op.Chunk, params: {chunks: 2, index: 0, dim: 1}, inputs: enc}
  logvar: {unit: op.Chunk, params: {chunks: 2, index: -1}, inputs: enc}
  z:
    unit: op.Reparameterize
    inputs: {mu: mu, logvar: logvar}
  halved: {unit: op.Scale, params: {factor: 0.5}, inputs: logvar}
  std: {unit: op.Exp, inputs: halved}
  time:
    unit: op.SinusoidalEmbedding
    params: {embedding_dim: 5}
    inputs: t
  unit_z: {unit: op.L2Normalize, inputs: z}
  target: {unit: op.Detach, inputs: unit_z}
  target_t: {unit: op.Transpose, params: {dim0: 0, dim1: 1}, inputs: target}
  sim:
    unit: op.MatMul
    inputs: {input: unit_z, other: target_t}
outputs:
  z: z
  std: std
  time: time
  sim: sim
"""


def test_generative_ops_compute() -> None:
    """
    生成と表現の学習で使う演算の計算を, 手で計算した値と比べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 指数, 定数倍, 勾配の切り離し
    x = torch.randn(3, 4, requires_grad=True)
    assert torch.allclose(ops.Exp()(x), torch.exp(x))
    assert torch.allclose(ops.Scale(0.5)(x), x * 0.5)
    detached = ops.Detach()(x)
    assert torch.equal(detached, x) and not detached.requires_grad

    # 等分した何番目か (負の番号は後ろから, 割り切れない場合はエラー)
    value = torch.arange(24.0).reshape(2, 12)
    first, second, third = value.chunk(3, dim=1)
    assert torch.equal(ops.Chunk(3, 0)(value), first)
    assert torch.equal(ops.Chunk(3, 1, dim=-1)(value), second)
    assert torch.equal(ops.Chunk(3, -1)(value), third)
    with pytest.raises(ValueError, match="割り切れません"):
        ops.Chunk(5, 0)(value)
    with pytest.raises(ValueError, match="index 3"):
        ops.Chunk(3, 3)(value)

    # L2 正規化 (ノルムが 1, 0 のベクトルは 0 のまま) と行列の積
    normed = ops.L2Normalize()(torch.tensor([[3.0, 4.0], [0.0, 0.0]]))
    assert torch.allclose(normed, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))
    left, right = torch.randn(2, 3, 4), torch.randn(4, 5)
    assert torch.allclose(ops.MatMul()(left, right), left @ right)

    # 正弦波の埋め込み (前半が cos, 後半が sin, 時刻 0 は cos が 1)
    embedding = ops.SinusoidalEmbedding(4, max_period=100.0)(
        torch.tensor([0, 2])
    )
    angles = torch.tensor([2.0, 2.0 / 10.0])
    assert embedding.shape == (2, 4)
    assert torch.allclose(embedding[0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(
        embedding[1], torch.cat([torch.cos(angles), torch.sin(angles)])
    )
    odd = ops.SinusoidalEmbedding(5)(torch.tensor([[1.0], [2.0]]))
    assert odd.shape == (2, 1, 5) and torch.all(odd[..., -1] == 0)


def test_reparameterize() -> None:
    """
    再パラメータ化が, 学習の形では乱数を引き勾配を流し, 評価の形では
    平均を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 学習の形: 同じ種なら mu + exp(logvar / 2) * eps
    mu = torch.zeros(2000, 3, requires_grad=True)
    logvar = torch.full((2000, 3), math.log(4.0), requires_grad=True)
    unit = ops.Reparameterize()
    torch.manual_seed(0)
    z = unit(mu, logvar)
    torch.manual_seed(0)
    eps = torch.randn(2000, 3)
    assert torch.allclose(z, mu + eps * 2.0)
    assert abs(z.std().item() - 2.0) < 0.1

    # 勾配は mu と logvar の両方に流れる
    z.sum().backward()
    assert mu.grad is not None and logvar.grad is not None

    # 評価の形は平均, sample_in_eval なら乱数
    assert torch.equal(unit.eval()(mu, logvar), mu)
    sampled = ops.Reparameterize(sample_in_eval=True).eval()(mu, logvar)
    assert not torch.equal(sampled, mu)


def test_generative_ops_registry() -> None:
    """
    演算の部品の登録 (ポート, 引数の説明と範囲, 組み合わせの確認) を確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全ての部品が説明を持ち, 一覧にも出る
    names = [
        "op.Exp", "op.Scale", "op.Chunk", "op.L2Normalize", "op.MatMul",
        "op.Detach", "op.SinusoidalEmbedding", "op.Reparameterize",
        "op.CheckSize"
    ]
    listed = {unit["name"]: unit for unit in describe_units()}
    for name in names:
        unit = get_unit(name)
        assert unit.category == "op" and unit.description
        assert [port.name for port in unit.outputs] == ["out"]
        assert all(param.description for param in unit.params)
        assert listed[name]["description"] == unit.description

    # 2 つの入力ポートは名前と説明を持つ
    matmul = get_unit("op.MatMul").inputs
    assert [(port.name, port.description) for port in matmul] == [
        ("input", "左の行列"), ("other", "右の行列")
    ]
    reparam = get_unit("op.Reparameterize").inputs
    assert [port.name for port in reparam] == ["mu", "logvar"]
    assert not any(port.optional for port in [*matmul, *reparam])
    assert [port.name for port in get_unit("op.Exp").inputs] == ["input"]

    # 引数の種類と範囲
    chunk = {param.name: param for param in get_unit("op.Chunk").params}
    assert chunk["chunks"].kind == "int" and chunk["chunks"].minimum == 1
    sinusoidal = {
        param.name: param
        for param in get_unit("op.SinusoidalEmbedding").params
    }
    assert sinusoidal["embedding_dim"].required
    assert sinusoidal["max_period"].default == 10000.0


def test_generative_ops_graph() -> None:
    """
    演算の部品だけで組んだ定義の確認, 形の推定, 組み立て, 書き出しを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確認はエラーなし, 形の推定は出力ごとの形
    spec = yaml.safe_load(GENERATIVE)
    assert validate(spec) == []
    result = infer(spec)
    outputs = result["outputs"]
    assert outputs["z"]["shape"] == [4, 4]
    assert outputs["std"]["shape"] == [4, 4]
    assert outputs["time"]["shape"] == [4, 5]
    assert outputs["sim"]["shape"] == [4, 4]

    # 組み立てたモデルは手で計算した値と一致 (評価の形の z は平均)
    model = build_model(spec, seed=0).eval()
    x, t = torch.randn(4, 6), torch.arange(4)
    with torch.no_grad():
        out = model(x, t)
        hidden = model.nodes["enc"](x)
    mu, logvar = hidden[:, :4], hidden[:, 4:]
    unit_mu = mu / mu.norm(dim=-1, keepdim=True)
    assert torch.allclose(out["z"], mu)
    assert torch.allclose(out["std"], torch.exp(0.5 * logvar))
    assert torch.allclose(out["sim"], unit_mu @ unit_mu.T, atol=1e-6)

    # 書き出したコード (単独で動く) も同じ値
    code = export_python(spec)
    assert "class Reparameterize(nn.Module)" in code
    namespace: dict = {}
    exec(compile(code, "<exported>", "exec"), namespace)
    exported = namespace["Model"]()
    exported.load_state_dict(model.state_dict())
    with torch.no_grad():
        again = exported.eval()(x, t)
    for name in ("z", "std", "time", "sim"):
        assert torch.allclose(again[name], out[name])


def test_chunk_index_check() -> None:
    """
    op.Chunk の番号が分ける数の範囲の外の場合に, 確認がエラーを返すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 範囲の外の番号は組み合わせのエラー, 範囲の中ならエラーなし
    spec = yaml.safe_load(GENERATIVE)
    spec["nodes"]["mu"]["params"]["index"] = 2
    issues = validate(spec)
    found = [
        (issue["code"], issue["node"], issue["location"]) for issue in issues
    ]
    assert found == [("invalid_combination", "mu", "params.index")]
    spec["nodes"]["mu"]["params"]["index"] = -2
    assert validate(spec) == []


def test_rescale() -> None:
    """
    op.Rescale が範囲の両端を -1 と 1 に直し, 下の端が上の端以上の範囲を
    断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 範囲の外の値も, 同じ割合で直す
    unit = ops.Rescale(low=-5, high=15)
    value = unit(torch.tensor([-5.0, 5.0, 15.0, 25.0]))
    assert torch.allclose(value, torch.tensor([-1.0, 0.0, 1.0, 2.0]))

    # 部品の一覧の説明
    listed = get_unit("op.Rescale")
    assert listed.description
    assert [param.name for param in listed.params] == ["low", "high"]
    assert all(
        param.required and param.description for param in listed.params
    )

    # 組み立てる前の定義の確認と, 部品を直接作ったとき
    spec = {
        "inputs": {"x": {"shape": [2, 1]}}, "outputs": {"y": "fit"},
        "nodes": {"fit": {
            "unit": "op.Rescale", "params": {"low": 0, "high": 2},
            "inputs": "x"
        }}
    }
    assert validate(spec) == []
    spec["nodes"]["fit"]["params"]["high"] = 0
    found = [(issue["code"], issue["location"]) for issue in validate(spec)]
    assert found == [("invalid_combination", "params.low")]
    with pytest.raises(ValueError, match="より小さく"):
        ops.Rescale(low=3, high=1)


def test_sine() -> None:
    """
    op.Sine が入力を frequency 倍してから sin を取り, 引数の説明を持つことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x = torch.linspace(-3, 3, 13)
    assert torch.allclose(ops.Sine()(x), torch.sin(x))
    assert torch.allclose(ops.Sine(frequency=30.0)(x), torch.sin(30 * x))
    listed = get_unit("op.Sine")
    assert listed.category == "op" and listed.description
    assert [param.name for param in listed.params] == ["frequency"]
    assert listed.params[0].default == 1.0 and listed.params[0].description


def test_variadic_port_notes() -> None:
    """
    可変のポートの説明が, 順に意味がある演算と無い演算で違うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 足し算と掛け算は順に関係しない, つなぐと重ねるは書いた順
    notes = {name: get_unit(f"op.{name}").inputs[0].description
             for name in ("Add", "Multiply", "Concat", "Stack")}
    assert "関係しない" in notes["Add"] and "関係しない" in notes["Multiply"]
    assert "書いた順" in notes["Concat"] and "書いた順" in notes["Stack"]


def test_max() -> None:
    """
    op.Max が決めた次元の最大値を取り, 点の並びに依らないことと, 一覧に
    説明付きで出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 最大値と, 次元を残す場合の形
    value = torch.tensor([[[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]]])
    assert torch.equal(ops.Max()(value), torch.tensor([[3.0, 4.0]]))
    assert ops.Max(dim=1, keepdim=True)(value).shape == (1, 1, 2)
    assert torch.equal(ops.Max(dim=-1)(value), torch.tensor([[1.0, 3.0, 4.0]]))

    # 点の並びを入れ替えても同じ値で, 勾配は最大の所だけに流れる
    points = torch.randn(2, 10, 4, requires_grad=True)
    order = torch.randperm(10)
    assert torch.equal(ops.Max()(points), ops.Max()(points[:, order]))
    ops.Max()(points).sum().backward()
    assert points.grad is not None
    assert int(points.grad.sum().item()) == 2 * 4

    # 登録簿の説明と引数の説明
    unit = get_unit("op.Max")
    assert unit.category == "op" and unit.description
    assert [port.name for port in unit.outputs] == ["out"]
    assert all(param.description for param in unit.params)


def test_cumsum() -> None:
    """
    op.CumSum が決めた次元で前から順に足していき, 負でない値を足すと下が
    らない並びになることと, 一覧に説明付きで出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 既定の次元 (1) と後ろからの次元での累積和
    value = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]])
    assert torch.equal(
        ops.CumSum()(value), torch.tensor([[1.0, 3.0, 6.0], [0.5, -0.5, 3.5]])
    )
    assert torch.equal(ops.CumSum(dim=-1)(value), ops.CumSum()(value))
    assert torch.equal(
        ops.CumSum(dim=0)(value), torch.tensor([[1.0, 2.0, 3.0],
                                                [1.5, 1.0, 7.0]])
    )

    # 負でない値を足すと下がらず, 勾配は前の全ての要素に流れる
    steps = torch.rand(4, 6, requires_grad=True)
    total = ops.CumSum()(steps)
    assert bool((total[:, 1:] >= total[:, :-1]).all())
    total[:, -1].sum().backward()
    assert torch.equal(steps.grad, torch.ones(4, 6))

    # 登録簿の説明と引数の説明
    unit = get_unit("op.CumSum")
    assert unit.category == "op" and unit.description
    assert [port.name for port in unit.outputs] == ["out"]
    assert all(param.description for param in unit.params)


def test_feature_mean() -> None:
    """
    op.FeatureMean が, 3 次元 (系列) と 4 次元 (高さと幅) のどちらの特徴も
    1 件ごとに 1 本のベクトルになるように平均し, 他の次元の数と値の無い出力
    では止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 系列の平均 (隠れ層を残す) と, 高さと幅の平均 (チャンネルを残す. 系列の
    # 次元だけの平均なら形は (2, 3, 5))
    tokens = torch.randn(2, 7, 4)
    assert torch.equal(ops.FeatureMean()(tokens), tokens.mean(dim=1))
    maps = torch.randn(2, 4, 3, 5)
    pooled = ops.FeatureMean()(maps)
    assert pooled.shape == (2, 4)
    assert torch.allclose(pooled, maps.flatten(2).mean(dim=2))

    # どの次元が特徴かを決められない形と, 値の無い出力のエラー
    for shape in [(2, 4), (2, 4, 3, 5, 6)]:
        with pytest.raises(ValueError, match=f"今は {len(shape)} 次元"):
            ops.FeatureMean()(torch.zeros(shape))
    with pytest.raises(ValueError, match="last_hidden_state を出さない"):
        ops.FeatureMean()(None)

    # 登録簿の説明 (引数は無し)
    unit = get_unit("op.FeatureMean")
    assert unit.category == "op" and unit.description
    assert [port.name for port in unit.inputs] == ["input"]
    assert [port.name for port in unit.outputs] == ["out"]
    assert unit.params == []
