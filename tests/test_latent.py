import sys

import pytest
import torch
from torch import nn, optim

from ml_modelcontrol import (
    adapt_example, build_model, describe_units, export_python, get_unit,
    infer, list_examples, load_example, validate
)
from ml_modelcontrol.quantize import FSQ, FSQCodes
from test_screen_text import assert_screen_sentence

# 画像を縮めて戻す例
EXAMPLES = ["image_vae", "image_tokenizer"]


def shape_images(count: int, size: int, seed: int) -> torch.Tensor:
    """
    1 色の背景に, 色の違う丸か四角を 2 つ置いた画像を作る関数

    Parameters
    ----------
    count: int
        画像の数
    size: int
        画像の高さと幅
    seed: int
        乱数の種

    Returns
    ----------
    images: torch.Tensor
        (count, 3, size, size) の -1 以上 1 以下の画像
    """
    # 背景の色と, 画素の位置
    generator = torch.Generator().manual_seed(seed)
    line = torch.linspace(-1, 1, size)
    rows, columns = torch.meshgrid(line, line, indexing="ij")
    images = torch.rand(count, 3, 1, 1, generator=generator) * 2 - 1
    images = images.repeat(1, 1, size, size)

    # 中心, 大きさ, 種類, 色を乱数で決めた形の重ね塗り
    for _ in range(2):
        place = torch.rand(4, count, 1, 1, generator=generator)
        across = columns - (place[0] - 0.5)
        down = rows - (place[1] - 0.5)
        circle = (across ** 2 + down ** 2).sqrt()
        square = torch.maximum(across.abs(), down.abs())
        far = torch.where(place[3] < 0.5, circle, square)
        inside = (far < place[2] * 0.3 + 0.3).unsqueeze(1)
        color = torch.rand(count, 3, 1, 1, generator=generator) * 2 - 1
        images = torch.where(inside, color, images)

    return images


def with_factor(name: str, factor: int) -> dict:
    """
    例の定義を, 縮める倍率だけ変えて返す関数

    Parameters
    ----------
    name: str
        例の名前
    factor: int
        縮める倍率 (4 か 8)

    Returns
    ----------
    spec: dict
        定義
    """
    spec = adapt_example(name, {"last_stride": factor // 4})

    return spec


def test_fsq_matches_reference() -> None:
    """
    FSQ の丸めと番号が, 公開コードの式で 1 つずつ計算した値と同じことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 公開コードの使い方の例. [0.25, 0.6, -7] を [3, 5, 4] で丸めた値
    unit = FSQ([3, 5, 4], dim=-1)
    codes, tokens = unit(torch.tensor([[0.25, 0.6, -7.0]]))
    assert torch.allclose(codes, torch.tensor([[0.0, 0.5, -1.0]]))
    assert tokens.tolist() == [1 + 3 * 3 + 0 * 15]

    # 大きな値でも, レベル数の種類の値だけになる (偶数は 0 の下が 1 つ多い)
    line = torch.linspace(-20, 20, 4001).unsqueeze(-1)
    for level in (2, 3, 4, 5, 8):
        codes, tokens = FSQ([level], dim=-1)(line)
        width = level // 2
        expected = torch.arange(level) / width - 1
        assert torch.allclose(codes.unique(), expected), level
        assert tokens.unique().tolist() == list(range(level))


@pytest.mark.parametrize("levels", [[8, 5, 5, 5], [2, 3], [7, 5, 5, 5, 5]])
def test_fsq_round_trip(levels: list) -> None:
    """
    全ての番号を符号に戻し, もう一度番号にすると元に戻ることを確かめる関数

    Parameters
    ----------
    levels: list
        レベル数の並び

    Returns
    ----------
    None
    """
    # 番号の全ての種類で, 符号は全て違い, 番号に戻る
    count = int(torch.tensor(levels).prod())
    tokens = torch.arange(count)
    unit = FSQ(levels, dim=1)
    codes = unit.tokens_to_codes(tokens)
    assert codes.shape == (count, len(levels))
    assert len(codes.unique(dim=0)) == count
    assert torch.equal(unit.codes_to_tokens(codes), tokens)

    # 画像の形 (バッチ, チャンネル, 高さ, 幅) と系列の形で, 丸めた符号に戻る
    generator = torch.Generator().manual_seed(0)
    for dim, shape in [(1, (2, len(levels), 6, 4)), (-1, (2, 9, len(levels)))]:
        unit = FSQ(levels, dim=dim)
        codes, tokens = unit(torch.randn(shape, generator=generator) * 2)
        assert codes.shape == shape and tokens.dtype == torch.int64
        assert tokens.shape == ((2, 6, 4) if dim == 1 else (2, 9))
        assert torch.equal(unit.tokens_to_codes(tokens), codes)
        assert torch.equal(FSQCodes(levels, dim=dim)(tokens), codes)


def test_fsq_gradient() -> None:
    """
    丸めの勾配が, 丸める前の値の勾配のまま手前に流れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 奇数のレベル数 5 では, 丸める前の値は tanh(z) * 2 * (1 - eps)
    value = torch.tensor([[0.1, -0.4, 1.2]], requires_grad=True)
    codes, _ = FSQ([5, 5, 5], dim=-1)(value)
    codes.sum().backward()
    slope = (1 - torch.tanh(value.detach()) ** 2) * (1 - 1e-3)
    assert torch.allclose(value.grad, slope)


def test_fsq_checks() -> None:
    """
    使えない levels と, チャンネルの数の食い違いを, 直し方の分かる文で
    止めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 定義の確認. 1 以下, 小数, 真偽値, 空, 番号が多すぎる並び
    for levels in ([8, 1], [8, 5.0], [True, 5], [], [1000] * 4):
        spec = load_example("image_tokenizer")
        spec["nodes"]["latent"]["params"]["levels"] = levels
        found = [
            (issue["node"], issue["location"]) for issue in validate(spec)
        ]
        assert found == [("latent", "params.levels")], levels
    with pytest.raises(ValueError, match="2 以上の整数"):
        FSQ([8, 1])

    # 個数だけを変えて, 前後の層を直していない定義の形の推定
    spec = load_example("image_tokenizer")
    spec["nodes"]["latent"]["params"]["levels"] = [8, 8, 8, 6, 5]
    result = infer(spec)
    assert not result["ok"]
    assert "チャンネルの数を 5 にするか" in result["nodes"]["latent"]["error"]
    with pytest.raises(ValueError) as error:
        FSQ([5, 5])(torch.zeros(2, 3, 4, 4))
    assert_screen_sentence(str(error.value))


def test_quantize_units_registry() -> None:
    """
    番号の列にする部品と戻す部品が, 説明とポートを付けて部品の一覧に出る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 説明, 引数の説明, 入力と出力のポート
    listed = {unit["name"]: unit for unit in describe_units()}
    ports = {"op.FSQ": ["codes", "tokens"], "op.FSQCodes": ["out"]}
    for name, outputs in ports.items():
        unit = get_unit(name)
        assert unit.category == "op" and unit.description
        assert listed[name]["description"] == unit.description
        assert [port.name for port in unit.outputs] == outputs
        assert all(param.description for param in unit.params)
        assert all(port.description for port in unit.inputs)
        assert unit.params[0].name == "levels" and unit.params[0].required


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("factor", [4, 8])
def test_factor(name: str, factor: int) -> None:
    """
    定義の値だけで縮める倍率を変えられ, 戻した画像が元の大きさになることを
    確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    factor: int
        縮める倍率

    Returns
    ----------
    None
    """
    # 画面の例の一覧に出る. 形の推定では 64 × 64 を倍率で割った大きさ
    assert name in {example["name"] for example in list_examples()}
    spec = with_factor(name, factor)
    assert validate(spec) == []
    side = 64 // factor
    shapes = {
        key: value["shape"] for key, value in infer(spec)["outputs"].items()
    }
    assert shapes["recon"] == [4, 3, 64, 64]
    assert shapes["latent"] == [4, 4, side, side]
    if name == "image_tokenizer":
        assert shapes["tokens"] == [4, side, side]

    # 縦と横の違う 1 チャンネルの画像
    spec = adapt_example(name, {"channels": 1, "last_stride": factor // 4})
    model = build_model(spec, seed=0)
    with torch.no_grad():
        result = model(torch.randn(2, 1, 32, 48))
    assert result["recon"].shape == (2, 1, 32, 48)
    assert result["latent"].shape == (2, 4, 32 // factor, 48 // factor)


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("factor, size, fitted", [
    (8, (28, 28), (32, 32)), (8, (64, 90), (64, 96)), (4, (30, 5), (32, 8))
])
def test_size_not_divisible(
    name: str, factor: int, size: tuple[int, int], fitted: tuple[int, int]
) -> None:
    """
    縮める倍率で割り切れない画像を, 使える大きさを書いた文で止めることを
    確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    factor: int
        縮める倍率
    size: tuple[int, int]
        使えない高さと幅
    fitted: tuple[int, int]
        文で勧める高さと幅

    Returns
    ----------
    None
    """
    # 画像を渡したとき
    spec = with_factor(name, factor)
    model = build_model(spec, seed=0)
    given, wanted = (f"{high} × {wide}" for high, wide in (size, fitted))
    advice = (
        f"{factor} で割り切れる大きさにしてください。"
        f"{given} なら {wanted} にすると使えます。"
    )
    with pytest.raises(ValueError, match=advice) as error:
        model(torch.zeros(1, 3, *size))
    assert_screen_sentence(str(error.value))

    # 定義に書いた形の検査と, 書き出したコード
    space: dict = {}
    exec(export_python(spec), space)
    with pytest.raises(ValueError, match=advice):
        space["Model"]()(torch.zeros(1, 3, *size))
    spec["inputs"]["x"]["shape"][2:] = list(size)
    result = infer(spec)
    assert not result["ok"]
    assert advice in result["nodes"]["enc_size"]["error"]

    # 勧めた大きさなら, 同じ大きさの画像に戻る
    with torch.no_grad():
        recon = model(torch.zeros(1, 3, *fitted))["recon"]
    assert recon.shape == (1, 3, *fitted)


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("stride", [0, 3, 4])
def test_last_stride_choices(name: str, stride: int) -> None:
    """
    3 回目に縮める倍率は, 元の大きさに戻る 1 と 2 だけを受け付けることを
    確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    stride: int
        使えない倍率

    Returns
    ----------
    None
    """
    message = "1 以上の整数" if stride < 1 else "last_stride は 1 か 2 に"
    with pytest.raises(ValueError, match=message) as error:
        adapt_example(name, {"last_stride": stride})
    assert_screen_sentence(str(error.value))


def test_change_channels_and_levels() -> None:
    """
    潜在のチャンネル数と番号の種類の数を, 定義の値だけで変えられることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # VAE の潜在のチャンネル数
    spec = adapt_example("image_vae", {"latent_channels": 16})
    outputs = infer(spec)["outputs"]
    for key in ("mu", "logvar", "latent"):
        assert outputs[key]["shape"] == [4, 16, 8, 8]

    # 同じ個数の levels は latent の値だけ, 個数を変えるときは前後の層も
    spec = load_example("image_tokenizer")
    nodes = spec["nodes"]
    nodes["latent"]["params"]["levels"] = [3, 3, 3, 3]
    x = shape_images(8, 64, 0)
    with torch.no_grad():
        tokens = build_model(spec, seed=0)(x)["tokens"]
    assert 0 <= int(tokens.min()) and int(tokens.max()) < 81
    nodes["latent"]["params"]["levels"] = [8, 8, 8, 6, 5]
    nodes["enc_out"]["params"]["out_channels"] = 5
    nodes["dec_in"]["params"]["in_channels"] = 5
    assert validate(spec) == []
    assert infer(spec)["outputs"]["latent"]["shape"] == [4, 5, 8, 8]


@pytest.mark.parametrize("name", EXAMPLES)
def test_encoder_and_decoder_only(name: str) -> None:
    """
    どちらの例も同じ名前 (x, latent, recon) で, 縮める側だけと戻す側だけを
    計算でき, 続けると全体の計算と同じことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前

    Returns
    ----------
    None
    """
    # 縮める側だけの計算では戻す側を, 戻す側だけでは縮める側を計算しない
    model = build_model(load_example(name), seed=0).eval()
    x = shape_images(2, 64, 0)
    called: list[str] = []
    for node, module in model.nodes.items():
        module.register_forward_hook(
            lambda *_, node=node: called.append(node)
        )
    with torch.no_grad():
        full = model(x)
        called.clear()
        latent = model.compute({"x": x}, "latent")["latent"]
        assert called and not any(node[:4] == "dec_" for node in called)
        called.clear()
        recon = model.compute({"latent": latent}, "recon")["recon"]
        assert called and all(node[:4] == "dec_" for node in called)
    assert torch.allclose(latent, full["latent"])
    assert torch.allclose(recon, full["recon"], atol=1e-5)


def test_tokens_to_image() -> None:
    """
    番号の列だけから, 符号と画像に戻せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画像から 1 列の番号へ, 番号から符号と画像へ
    model = build_model(load_example("image_tokenizer"), seed=0).eval()
    x = shape_images(2, 64, 0)
    with torch.no_grad():
        full = model(x)
        line = model.compute({"x": x}, "tokens")["tokens"].flatten(1)
        assert line.shape == (2, 64) and line.dtype == torch.int64
        codes = model.nodes["latent"].tokens_to_codes(line.view(2, 8, 8))
        recon = model.compute({"latent": codes}, "recon")["recon"]
    assert torch.equal(codes, full["latent"])
    assert torch.allclose(recon, full["recon"], atol=1e-5)


def test_codes_unit_in_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    番号を入力にする定義で op.FSQCodes を使え, 書き出したコードも同じ計算を
    することを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        読み込めないライブラリを作るための差し替え

    Returns
    ----------
    None
    """
    # 番号 → 符号 → 畳み込みの定義
    spec = {
        "inputs": {"tokens": {"shape": [2, 8, 8], "dtype": "int64"}},
        "nodes": {
            "codes": {
                "unit": "op.FSQCodes", "params": {"levels": [8, 5, 5, 5]},
                "inputs": "tokens"
            },
            "conv": {
                "unit": "nn.Conv2d", "inputs": "codes",
                "params": {
                    "in_channels": 4, "out_channels": 3, "kernel_size": 1
                }
            }
        },
        "outputs": {"y": "conv"}
    }
    assert validate(spec) == []
    model = build_model(spec, seed=0)
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 1000, (2, 8, 8), generator=generator)

    # このライブラリを読み込めない状態で書き出したコードを実行
    code = export_python(spec)
    namespace: dict = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "ml_modelcontrol", None)
        exec(code, namespace)
    exported = namespace["Model"]()
    exported.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(exported(tokens), model(tokens))


@pytest.mark.parametrize("name", EXAMPLES)
def test_training_lowers_error(name: str) -> None:
    """
    作り物の画像で数十歩学習すると, 学習に使わない画像を戻した誤差が, 色の
    平均だけを答える場合よりはっきり下がることを確かめる関数

    Parameters
    ----------
    name: str
        例の名前

    Returns
    ----------
    None
    """
    # 学習の画像と確認の画像, 小さい学習率の Adam
    torch.manual_seed(0)
    model = build_model(load_example(name), seed=0)
    train, held = shape_images(256, 32, 0), shape_images(64, 32, 1)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.MSELoss()

    # 戻した誤差に, 潜在に平均と分散がある例では KL を小さな重みで加算
    for step in range(60):
        x = train[torch.randint(0, len(train), (16,))]
        result = model(x)
        loss = criterion(result["recon"], x)
        if "mu" in result:
            mu, logvar = result["mu"], result["logvar"]
            kl = (mu ** 2 + logvar.exp() - 1 - logvar).mean() / 2
            loss = loss + 1e-4 * kl
        optimizer.zero_grad()
        loss.backward()

        # 縮める側の最初の層まで勾配が届く
        if step == 0:
            assert model.nodes["enc_in"].weight.grad.abs().sum() > 0
        optimizer.step()

    # 色の平均だけを答える場合との比較
    model.eval()
    with torch.no_grad():
        result = model(held)
        error = criterion(result["recon"], held).item()
    mean = train.mean(dim=(0, 2, 3), keepdim=True)
    plain = criterion(mean.expand_as(held), held).item()
    assert error < plain * 0.8

    # 番号の列にする例では, 番号が 1 つの値につぶれない
    if "tokens" in result:
        assert len(result["tokens"].unique()) > 20
