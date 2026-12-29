# 公開の VAE で, 画像と潜在表現 (画像を縮めた小さな表現) の間を行き来する部品. 潜
# 在表現の中で生成などを学ぶときに, 縮める側と戻す側を別々の場所で使えるように,
# 2 つの部品に分ける
import importlib
from typing import Any

import torch
from torch import nn

from ml_modelcontrol.external import HUGGINGFACE_PARAMS
from ml_modelcontrol.libraries import has_module
from ml_modelcontrol.registry import ParamSpec, PortSpec, UnitSpec, register


def read_autoencoder(
    model_name: str, pretrained: bool, revision: str, local_files_only: bool
) -> Any:
    """
    公開の VAE の全体を読む関数

    Parameters
    ----------
    model_name: str
        モデルの名前かディレクトリ
    pretrained: bool
        学習済みの重みを読むか
    revision: str
        モデルのリビジョン
    local_files_only: bool
        手元のファイルだけを使うか

    Returns
    ----------
    model: Any
        diffusers の AutoencoderKL か AutoencoderTiny

    Raises
    ----------
    ValueError
        設定を読めない場合, 使える種類の VAE でない場合と, 配布元の重みに無い層
        がある場合
    """
    diffusers = importlib.import_module("diffusers")
    options = {"revision": revision, "local_files_only": local_files_only}
    try:
        config = diffusers.AutoencoderKL.load_config(model_name, **options)
    except OSError as error:
        raise ValueError(
            f"{model_name} の VAE の設定 (config.json) を読めません。名前が正し"
            "いかと、ネットワークにつながるかを確認してください。画像を生成する"
            "モデルの全体の名前では読めません。stabilityai/sd-vae-ft-mse のよう"
            "に、VAE だけを配っている名前を書いてください。"
        ) from error

    # 潜在表現が画像と同じ縦横の並びで, 係数の決まりも分かっている種類だけを使う
    kind = config.get("_class_name")
    colors = {config.get(name, 3) for name in ("in_channels", "out_channels")}
    if kind not in ("AutoencoderKL", "AutoencoderTiny") or colors != {3}:
        raise ValueError(
            f"{model_name} は、この部品で使える VAE ではありません。使えるのは、"
            "RGB の画像を読む AutoencoderKL と AutoencoderTiny だけです。"
            "stabilityai/sd-vae-ft-mse か madebyollin/taesd のような VAE を選ん"
            "でください。"
        )
    model_cls = getattr(diffusers, kind)
    if not pretrained:
        return model_cls.from_config(config)
    model, report = model_cls.from_pretrained(
        model_name, output_loading_info=True, low_cpu_mem_usage=False,
        **options
    )
    lost = sorted(report["missing_keys"])
    if lost:
        raise ValueError(
            f"{model_name} の配布元の重みに、{len(lost)} 個の層の値がありません "
            f"({lost[0]} など)。乱数のままの層があると画像を戻せないので、別の "
            "VAE を選んでください。"
        )

    return model


def latent_scale(config: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """
    潜在表現の大きさを 1 くらいにそろえる, 引く値と掛ける値を返す関数

    そろえ方は VAE ごとに違い, そろえずに生成を学ぶと, 足す雑音との比が狂うため

    Parameters
    ----------
    config: Any
        VAE の設定

    Returns
    ----------
    center: torch.Tensor
        引く値 (チャンネル, 1, 1)
    factor: torch.Tensor
        引いた後に掛ける値 (チャンネル, 1, 1)
    """
    # チャンネルごとの平均と標準偏差を持つ VAE と, 1 つの値だけを持つ VAE がある
    center = config.get("latents_mean") or config.get("shift_factor") or 0.0
    spread = config.get("latents_std") or 1.0
    size = (config["latent_channels"], 1, 1)
    center, spread = [
        torch.as_tensor(value, dtype=torch.float32).reshape(-1, 1, 1)
        .expand(size).clone() for value in (center, spread)
    ]
    factor = (config.get("scaling_factor") or 1.0) / spread

    return center, factor


def in_groups(
    function: Any, values: torch.Tensor, pixels: int, learned: bool,
    most: int = 16 * 64 * 64
) -> torch.Tensor:
    """
    勾配の要らない計算なら, 何件かずつに分けて計算し, つないで返す関数

    VAE の画像に近い層は, 画像と同じ縦横のまま 64 から 128 の特徴を持つので, 使う
    メモリは画素の数に比例する. VAE の層は 1 件ごとに計算するので, 分けても値は変
    わらない. 勾配の要る計算では, 途中の値を全て覚えておくので, 分けてもメモリは
    減らない

    Parameters
    ----------
    function: Any
        値を受け取り, 同じ件数の値を返す計算
    values: torch.Tensor
        渡す値 (件数, …)
    pixels: int
        画像にしたときの 1 件の画素の数
    learned: bool
        計算する層の重みを学習するか
    most: int = 16 * 64 * 64
        1 回に渡す画像の画素の数の合計. 縦横 64 画素なら 16 枚, 256 画素なら 1 枚.
        これより増やしても, GPU でも CPU でも速くならない

    Returns
    ----------
    made: torch.Tensor
        計算した値 (件数, …)
    """
    size = max(most // max(pixels, 1), 1)
    tracked = torch.is_grad_enabled() and (learned or values.requires_grad)
    if tracked or len(values) <= size:
        made = function(values)
    else:
        made = torch.cat([function(part) for part in values.split(size)])

    return made


def is_learned(module: nn.Module) -> bool:
    """
    重みを学習する部品かを返す関数

    Parameters
    ----------
    module: nn.Module
        部品

    Returns
    ----------
    learned: bool
        勾配を求める重みがあれば True
    """
    learned = any(value.requires_grad for value in module.parameters())

    return learned


# 0 から 1 の画像を, 公開の VAE の潜在表現に縮める部品
class LatentEncoder(nn.Module):
    def __init__(
        self, model_name: str, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False
    ):
        # 親クラスのコンストラクタを呼び出す
        super(LatentEncoder, self).__init__()

        # 縮める側の層だけを残す. 半分の精度で配られた重みもあるので, 後ろの層の
        # 精度にそろえる
        model = read_autoencoder(
            model_name, pretrained, revision, local_files_only
        ).float()
        self.body = model.encoder
        self.last = getattr(model, "quant_conv", None) or nn.Identity()
        self.model_name = model_name

        # そろえる値は, 推論のときも同じになるように, 重みと一緒に保存する
        center, factor = latent_scale(model.config)
        self.register_buffer("center", center)
        self.register_buffer("factor", factor)

        # 平均の後ろに揺らす幅も並べて出す VAE があるので, 平均の数を決めておく
        self.channels = len(center)

        # 段ごとに縦横を半分にするので, 高さと幅はこの数で割れる必要がある
        blocks = model.config.get(
            "encoder_block_out_channels"
        ) or model.config["block_out_channels"]
        self.step = 2 ** (len(blocks) - 1)

    def check_image(self, image: torch.Tensor) -> None:
        """
        画像の形, 値の範囲, 大きさが, VAE に渡せるものかを確認する関数

        間違えて渡しても, VAE は止まらずに違う潜在表現を返すため

        Parameters
        ----------
        image: torch.Tensor
            画像

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            VAE に渡せない画像の場合
        """
        shape = " x ".join(str(side) for side in image.shape)
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "画像は (件数, 3, 高さ, 幅) の形で渡してください (渡した値は "
                f"{shape})。色が 1 つの画像は、データの分析の「RGB への変換」で "
                "3 つにそろえます。"
            )

        # 数でない値 (nan) も止める. 補間などの丸めの分だけは見逃す
        low, high = (float(side) for side in image.detach().aminmax())
        if not image.is_floating_point() or not (
            low >= -0.001 and high <= 1.001
        ):
            raise ValueError(
                "画像の値は 0 から 1 の小数で渡してください (渡した値は "
                f"{low:.4g} から {high:.4g})。VAE が学習したときの範囲にはこの部"
                "品の中で合わせるので、データの分析の「画素の正規化」は使いませ"
                "ん。"
            )
        height, width = image.shape[2:]
        if height % self.step or width % self.step:
            nearest = " x ".join(
                str(max(round(side / self.step), 1) * self.step)
                for side in (height, width)
            )
            raise ValueError(
                f"{self.model_name} には、高さと幅が {self.step} の倍数の画像を"
                f"渡してください (渡した画像は {height} x {width})。戻した画像の"
                "大きさが元と変わってしまいます。データの分析の「画像のリサイズ"
                f"」で {nearest} などにそろえてください。"
            )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        0 から 1 の RGB の画像を, 潜在表現に縮める関数

        VAE は平均のまわりで乱数で揺らした値を返す使い方もあるが, 同じ画像がい
        つも同じ値になるように, 平均だけを返す

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅). 値は 0 から 1

        Returns
        ----------
        latent: torch.Tensor
            大きさをそろえた潜在表現 (件数, チャンネル, 縮めた高さ, 縮めた幅)

        Raises
        ----------
        ValueError
            VAE に渡せない画像の場合
        """
        self.check_image(image)
        latent = in_groups(self.shrunk, image, image.shape[2] * image.shape[3],
                           is_learned(self))

        return latent

    def shrunk(self, image: torch.Tensor) -> torch.Tensor:
        """
        確認の済んだ画像を, 潜在表現に縮める関数

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅). 値は 0 から 1

        Returns
        ----------
        latent: torch.Tensor
            大きさをそろえた潜在表現 (件数, チャンネル, 縮めた高さ, 縮めた幅)
        """
        # VAE は -1 から 1 の画像で学習している
        values = self.last(self.body(image * 2 - 1))[:, :self.channels]
        latent = (values - self.center) * self.factor

        return latent


# 公開の VAE の潜在表現を, 0 から 1 の画像に戻す部品
class LatentDecoder(nn.Module):
    def __init__(
        self, model_name: str, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False
    ):
        # 親クラスのコンストラクタを呼び出す
        super(LatentDecoder, self).__init__()

        # 戻す側の層だけを残す. 半分の精度で配られた重みもあるので, 後ろの層の精
        # 度にそろえる
        model = read_autoencoder(
            model_name, pretrained, revision, local_files_only
        ).float()
        self.first = getattr(model, "post_quant_conv", None) or nn.Identity()
        self.body = model.decoder
        self.model_name = model_name

        # 縮める側がそろえた大きさを, 元に戻す値
        center, factor = latent_scale(model.config)
        self.register_buffer("center", center)
        self.register_buffer("factor", factor)

        # 潜在表現の 1 マスが, 画像の何画素四方になるか
        blocks = model.config.get(
            "decoder_block_out_channels"
        ) or model.config["block_out_channels"]
        self.step = 2 ** (len(blocks) - 1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        潜在表現を, 0 から 1 の RGB の画像に戻す関数

        Parameters
        ----------
        latent: torch.Tensor
            LatentEncoder と同じ大きさの潜在表現 (件数, チャンネル, 高さ, 幅)

        Returns
        ----------
        image: torch.Tensor
            画像 (件数, 3, 元の高さ, 元の幅). 値は 0 から 1

        Raises
        ----------
        ValueError
            潜在表現のチャンネルの数が VAE と違う場合
        """
        channels = len(self.center)
        if latent.ndim != 4 or latent.shape[1] != channels:
            shape = " x ".join(str(side) for side in latent.shape)
            raise ValueError(
                f"{self.model_name} の潜在表現は (件数, {channels}, 高さ, 幅) の"
                f"形で渡してください (渡した値は {shape})。潜在表現を作った VAE "
                "と、画像に戻す VAE は、同じものにします。"
            )
        height, width = [side * self.step for side in latent.shape[2:]]
        image = in_groups(self.widened, latent, height * width,
                          is_learned(self))

        return image

    def widened(self, latent: torch.Tensor) -> torch.Tensor:
        """
        形の確認の済んだ潜在表現を, 画像に戻す関数

        Parameters
        ----------
        latent: torch.Tensor
            潜在表現 (件数, チャンネル, 高さ, 幅)

        Returns
        ----------
        image: torch.Tensor
            画像 (件数, 3, 元の高さ, 元の幅). 値は 0 から 1
        """
        values = self.body(self.first(latent / self.factor + self.center))
        image = (values + 1) / 2

        # 0 から 1 に収める. 収めた画素にも微分が届くように, 微分は収める前の値
        # で計算する (画像に戻した後の値で潜在表現を学ぶため)
        image = image + (image.clamp(0, 1) - image).detach()

        return image


def load_latent_units() -> None:
    """
    公開の VAE の部品を登録簿に読み込む関数

    ライブラリが無い場合は, 使えないものとして登録する

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    available = has_module("diffusers")
    reason = "" if available else (
        "Hugging Face の diffusers がインストールされていません (pip install -e "
        "\".[diffusers]\")。"
    )
    image = "画像 (件数, 3, 高さ, 幅)。値は 0 から 1"
    latent = "潜在表現 (件数, チャンネル, 縮めた高さ, 縮めた幅)"
    for name, builder, given, made, description in (
        (
            "LatentEncoder", LatentEncoder, ("image", image),
            ("latent", latent),
            "公開の VAE (Stable Diffusion の VAE、TAESD など) で、画像を潜在表"
            "現に縮める部品。0 から 1 の RGB の画像を受け取り、大きさを 1 くら"
            "いにそろえた値を返す"
        ),
        (
            "LatentDecoder", LatentDecoder, ("latent", latent),
            ("image", image),
            "公開の VAE の潜在表現を、0 から 1 の RGB の画像に戻す部品。"
            "LatentEncoder と同じ model_name を書く"
        )
    ):
        register(UnitSpec(
            name=f"hf.{name}", category="huggingface", source="diffusers",
            description=description, params=[
                ParamSpec(**vars(param)) for param in HUGGINGFACE_PARAMS
            ],
            inputs=[PortSpec(*given)], outputs=[PortSpec(*made)],
            available=available, reason=reason, builder=builder,
            code_name=name, code_import=(
                f"from ml_modelcontrol.latents import {name}"
            ),
            offline={"pretrained": False}
        ))
