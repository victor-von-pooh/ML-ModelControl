from typing import Any, Optional, Union

import torch
from torch import nn


class Add(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Add, self).__init__()

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """
        全ての入力を足し合わせる関数

        Parameters
        ----------
        *inputs: torch.Tensor
            足し合わせるテンソル (ブロードキャストできる形)

        Returns
        ----------
        total: torch.Tensor
            入力の和
        """
        # 順に足し合わせ
        total = inputs[0]
        for value in inputs[1:]:
            total = total + value

        return total


class Multiply(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Multiply, self).__init__()

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """
        全ての入力を要素ごとに掛け合わせる関数

        Parameters
        ----------
        *inputs: torch.Tensor
            掛け合わせるテンソル (ブロードキャストできる形)

        Returns
        ----------
        product: torch.Tensor
            入力の積
        """
        # 順に掛け合わせ
        product = inputs[0]
        for value in inputs[1:]:
            product = product * value

        return product


class Concat(nn.Module):
    def __init__(self, dim: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Concat, self).__init__()

        # つなぐ次元を保存
        self.dim = dim

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """
        全ての入力を決めた次元でつなぐ関数

        Parameters
        ----------
        *inputs: torch.Tensor
            つなぐテンソル (つなぐ次元以外は同じ形)

        Returns
        ----------
        joined: torch.Tensor
            つないだテンソル
        """
        joined = torch.cat(inputs, dim=self.dim)

        return joined


class Stack(nn.Module):
    def __init__(self, dim: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Stack, self).__init__()

        # 重ねる次元を保存
        self.dim = dim

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """
        全ての入力を新しい次元で重ねる関数

        Parameters
        ----------
        *inputs: torch.Tensor
            重ねるテンソル (全て同じ形)

        Returns
        ----------
        stacked: torch.Tensor
            重ねたテンソル
        """
        stacked = torch.stack(inputs, dim=self.dim)

        return stacked


class Reshape(nn.Module):
    def __init__(self, shape: list):
        # 親クラスのコンストラクタを呼び出す
        super(Reshape, self).__init__()

        # バッチの次元を除いた形を保存
        self.shape = [int(size) for size in shape]

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        バッチの次元を残して形を変える関数

        Parameters
        ----------
        input: torch.Tensor
            形を変えるテンソル

        Returns
        ----------
        reshaped: torch.Tensor
            (バッチ, *shape) の形のテンソル. shape の -1 は残りの大きさ
        """
        reshaped = input.reshape(input.shape[0], *self.shape)

        return reshaped


class Permute(nn.Module):
    def __init__(self, dims: list):
        # 親クラスのコンストラクタを呼び出す
        super(Permute, self).__init__()

        # 並べ替えた後の次元の順 (バッチの次元も含む) を保存
        self.dims = [int(dim) for dim in dims]

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        次元の順を並べ替える関数

        Parameters
        ----------
        input: torch.Tensor
            並べ替えるテンソル

        Returns
        ----------
        permuted: torch.Tensor
            並べ替えたテンソル
        """
        permuted = input.permute(*self.dims)

        return permuted


class Transpose(nn.Module):
    def __init__(self, dim0: int = 1, dim1: int = 2):
        # 親クラスのコンストラクタを呼び出す
        super(Transpose, self).__init__()

        # 入れ替える 2 つの次元を保存
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        2 つの次元を入れ替える関数

        Parameters
        ----------
        input: torch.Tensor
            入れ替えるテンソル

        Returns
        ----------
        swapped: torch.Tensor
            入れ替えたテンソル
        """
        swapped = input.transpose(self.dim0, self.dim1)

        return swapped


class Mean(nn.Module):
    def __init__(self, dim: int = 1, keepdim: bool = False):
        # 親クラスのコンストラクタを呼び出す
        super(Mean, self).__init__()

        # 平均を取る次元と, その次元を残すかを保存
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元で平均を取る関数

        Parameters
        ----------
        input: torch.Tensor
            平均を取るテンソル

        Returns
        ----------
        mean: torch.Tensor
            平均
        """
        mean = input.mean(dim=self.dim, keepdim=self.keepdim)

        return mean


class FeatureMean(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(FeatureMean, self).__init__()

    def forward(self, input: Optional[torch.Tensor]) -> torch.Tensor:
        """
        学習済みのモデルの本体が出す特徴を平均し, 1 件ごとに 1 本のベクトルに
        する関数

        モデルを替えても同じ定義で読めるように, 平均を取る次元を入力の次元の
        数から決める. ViT などの 3 次元 (バッチ, 系列, 隠れ層) は系列で,
        ResNet などの 4 次元 (バッチ, チャンネル, 高さ, 幅) は高さと幅で
        平均を取る

        Parameters
        ----------
        input: Optional[torch.Tensor]
            本体の出力 (3 次元か 4 次元. None は, モデルがその出力を持たない)

        Returns
        ----------
        mean: torch.Tensor
            1 件ごとの特徴 (バッチ, 隠れ層かチャンネル)

        Raises
        ----------
        ValueError
            入力が None の場合と, 3 次元でも 4 次元でもない場合 (どの次元が
            特徴かを決められない)
        """
        # 特徴を出さないモデル (MaskFormer など) の案内
        if input is None:
            raise ValueError(
                "つないだ出力に値がありません。last_hidden_state をつないだ"
                "場合、そのモデルは last_hidden_state を出さないので使えま"
                "せん。別のモデルを選んでください。"
            )

        # 特徴の次元だけを残す平均
        if input.ndim not in (3, 4):
            raise ValueError(
                "入力は (バッチ, 系列, 隠れ層) か (バッチ, チャンネル, 高さ, "
                f"幅) にしてください (今は {input.ndim} 次元です)。"
            )
        dims = (1,) if input.ndim == 3 else (2, 3)
        mean = input.mean(dim=dims)

        return mean


class Max(nn.Module):
    def __init__(self, dim: int = 1, keepdim: bool = False):
        # 親クラスのコンストラクタを呼び出す
        super(Max, self).__init__()

        # 最大値を取る次元と, その次元を残すかを保存
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元で最大値を取る関数

        Parameters
        ----------
        input: torch.Tensor
            最大値を取るテンソル

        Returns
        ----------
        largest: torch.Tensor
            最大値 (どの位置かの番号は返さない)
        """
        largest = input.amax(dim=self.dim, keepdim=self.keepdim)

        return largest


class CumSum(nn.Module):
    def __init__(self, dim: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(CumSum, self).__init__()

        # 足していく次元を保存
        self.dim = dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元で前から順に足していく関数 (累積和)

        負にならない差を足していき, 下がらない並びを作るときなどに使う
        (分位点が交わらない出し方)

        Parameters
        ----------
        input: torch.Tensor
            足していくテンソル

        Returns
        ----------
        total: torch.Tensor
            同じ形の累積和
        """
        total = torch.cumsum(input, dim=self.dim)

        return total


class Select(nn.Module):
    def __init__(self, index: int = 0):
        # 親クラスのコンストラクタを呼び出す
        super(Select, self).__init__()

        # 取り出す要素の番号を保存
        self.index = index

    def forward(self, input: Any) -> Any:
        """
        タプルやリストの出力から, 決めた番号の要素を取り出す関数

        Parameters
        ----------
        input: Any
            タプルかリスト (nn.LSTM の出力など)

        Returns
        ----------
        item: Any
            取り出した要素
        """
        item = input[self.index]

        return item


class GetAttr(nn.Module):
    def __init__(self, name: str = "last_hidden_state"):
        # 親クラスのコンストラクタを呼び出す
        super(GetAttr, self).__init__()

        # 取り出す属性かキーの名前を保存
        self.name = name

    def forward(self, input: Any) -> Any:
        """
        出力から, 決めた名前の属性かキーの値を取り出す関数

        Hugging Face のモデルの出力 (last_hidden_state など) や辞書に使う

        Parameters
        ----------
        input: Any
            属性を持つ値か辞書

        Returns
        ----------
        value: Any
            取り出した値
        """
        # 辞書はキーで, それ以外は属性で取り出し
        if isinstance(input, dict):
            value = input[self.name]
        else:
            value = getattr(input, self.name)

        return value


class Index(nn.Module):
    def __init__(self, dim: int = 1, index: int = 0):
        # 親クラスのコンストラクタを呼び出す
        super(Index, self).__init__()

        # 取り出す次元と番号を保存
        self.dim = dim
        self.index = index

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元の決めた番号を取り出す関数 (その次元は無くなる)

        文の先頭のトークン ([CLS]) の表現 (dim 1, index 0) などに使う

        Parameters
        ----------
        input: torch.Tensor
            取り出すテンソル

        Returns
        ----------
        item: torch.Tensor
            取り出したテンソル
        """
        item = input.select(self.dim, self.index)

        return item


class Positions(nn.Module):
    def __init__(self, start: int = 0):
        # 親クラスのコンストラクタを呼び出す
        super(Positions, self).__init__()

        # 最初の位置の番号を保存
        self.start = start

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        (バッチ, 長さ, ...) の入力から, 位置の番号 (start, start + 1, ...)
        を (バッチ, 長さ) の整数で作る関数

        位置の埋め込み (nn.Embedding) の入力に使う

        Parameters
        ----------
        input: torch.Tensor
            2 次元以上のテンソル (値は使わず, 形と保存場所だけを使う)

        Returns
        ----------
        positions: torch.Tensor
            (バッチ, 長さ) の int64

        Raises
        ----------
        ValueError
            入力が 1 次元以下の場合
        """
        # 位置の番号をバッチの数だけ並べたテンソル (後の層が書き換えても
        # よいように連続したメモリ)
        if input.dim() < 2:
            raise ValueError(
                "2 次元以上 (バッチ, 長さ, ...) の入力を入れてください。"
            )
        length = input.shape[1]
        line = torch.arange(
            self.start, self.start + length, device=input.device
        )
        positions = line.unsqueeze(0).repeat(input.shape[0], 1)

        return positions


class Equal(nn.Module):
    def __init__(self, value: float = 0.0):
        # 親クラスのコンストラクタを呼び出す
        super(Equal, self).__init__()

        # 比べる値を保存
        self.value = value

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        値が決めた値に等しい所を True にする関数

        詰め物の番号 (0) から, 注意で見ない位置の目印 (nn.MultiheadAttention
        の key_padding_mask) を作るのに使う

        Parameters
        ----------
        input: torch.Tensor
            比べるテンソル

        Returns
        ----------
        mask: torch.Tensor
            同じ形の bool のテンソル
        """
        mask = input == self.value

        return mask


class Exp(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Exp, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        要素ごとに指数を取る関数

        対数分散から分散を作るときなどに使う

        Parameters
        ----------
        input: torch.Tensor
            指数を取るテンソル

        Returns
        ----------
        output: torch.Tensor
            同じ形の指数のテンソル
        """
        output = torch.exp(input)

        return output


class Sine(nn.Module):
    def __init__(self, frequency: float = 1.0):
        # 親クラスのコンストラクタを呼び出す
        super(Sine, self).__init__()

        # sin の中で掛ける定数を保存
        self.frequency = frequency

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        入力を frequency 倍してから, 要素ごとに sin を取る関数

        座標を受け取る全結合の層の活性化関数に使うと, 値が細かく上下する波や
        模様も学べる. 何回微分しても滑らかなので, 微分方程式の課題にも使える

        Parameters
        ----------
        input: torch.Tensor
            sin を取るテンソル

        Returns
        ----------
        output: torch.Tensor
            同じ形の, -1 から 1 のテンソル
        """
        output = torch.sin(self.frequency * input)

        return output


class Scale(nn.Module):
    def __init__(self, factor: float = 1.0):
        # 親クラスのコンストラクタを呼び出す
        super(Scale, self).__init__()

        # 掛ける定数を保存
        self.factor = factor

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        入力に決めた定数を掛ける関数

        対数分散を半分にする (0.5) ときや, 類似度を温度で割る (1 / 温度)
        ときに使う

        Parameters
        ----------
        input: torch.Tensor
            掛けるテンソル

        Returns
        ----------
        output: torch.Tensor
            定数を掛けたテンソル
        """
        output = input * self.factor

        return output


class Rescale(nn.Module):
    def __init__(self, low: float, high: float):
        # 親クラスのコンストラクタを呼び出す
        super(Rescale, self).__init__()

        # 範囲の確認と保存
        if not low < high:
            raise ValueError(
                f"low {low} は high {high} より小さくしてください。"
            )
        self.low = low
        self.high = high

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        low から high の値を, -1 から 1 の値に直す関数

        範囲の外の値も, 切らずに同じ割合で直す. 座標や時刻を受け取るモデルの
        先頭に置くと, 出力を元の座標で微分できるまま, 学びやすい範囲で計算
        できる

        Parameters
        ----------
        input: torch.Tensor
            直すテンソル

        Returns
        ----------
        output: torch.Tensor
            low が -1, high が 1 になるテンソル
        """
        output = (input - self.low) * (2 / (self.high - self.low)) - 1

        return output


class Standardize(nn.Module):
    def __init__(
        self, size: Optional[int] = None, trailing: int = 0,
        inverse: bool = False
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Standardize, self).__init__()

        # 逆に, 幅を掛けて平均を足すかを保存 (モデルの出口で, 答えを元の単位に戻
        # すときに使う)
        self.inverse = inverse

        # 列かチャンネルごとの平均と幅を, 値をそのまま返す 0 と 1 で用意. 学習はし
        # ないが, 重みのファイルに残す. 推論でも途中からの再開でも, 学習のときと
        # 同じ値で計算できる
        shape = [] if size is None else [size, *[1] * trailing]
        self.trailing = trailing
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("scale", torch.ones(shape))

        # 平均と幅を決めたか (fill で入れたか, 保存した重みから読んだか). 学習の前
        # に測って入れる側は, 決めてあれば測り直さない. 学習した重みは, そのときの
        # 平均と幅でしか正しい値を出さない
        self.settled = False

    @torch.no_grad()
    def fill(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        """
        平均と幅を入れる関数

        学習の前に, 学習に使う値から計算して入れる. 重みを学習した後に入れると,
        同じ重みでも出す値が変わる

        Parameters
        ----------
        mean: torch.Tensor
            引く平均 (列かチャンネルの数だけ並べる. 1 つの数にそろえる部品では数
            1 つ). 複素数を受け取るときは, 向きが変わらないように 0
        scale: torch.Tensor
            割る幅 (mean と同じ形)

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            有限でない値か, 0 以下の幅がある場合
        """
        mean, scale = mean.float(), scale.float()
        if not (mean.isfinite() & scale.isfinite() & (scale > 0)).all():
            raise ValueError(
                "平均と幅には有限の数を渡し、幅は 0 より大きくしてください。"
            )
        self.mean.copy_(mean.reshape(self.mean.shape))
        self.scale.copy_(scale.reshape(self.scale.shape))
        self.settled = True

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any
    ) -> None:
        """
        保存した平均と幅を読み, 決めたことを残す関数 (load_state_dict が呼ぶ)

        Parameters
        ----------
        state_dict: dict
            名前から, 重み
        prefix: str
            この部品の重みの名前の前に付く文字
        *args: Any
            残りの引数 (そのまま渡す)

        Returns
        ----------
        None
        """
        super()._load_from_state_dict(state_dict, prefix, *args)
        self.settled = self.settled or f"{prefix}mean" in state_dict

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        列かチャンネルごとに, 平均を引いて幅で割る関数

        平均 0, 幅 1 のままなら, 値は 1 つも変わらない. 複素数は, 平均が 0 なら
        大きさだけが変わり, 向きは変わらない. inverse なら, 幅を掛けて平均を足す

        Parameters
        ----------
        input: torch.Tensor
            そろえるテンソル

        Returns
        ----------
        output: torch.Tensor
            同じ形のテンソル

        Raises
        ----------
        ValueError
            列かチャンネルの数が, 決めた数と違う場合
        """
        if self.mean.dim():
            place = -1 - self.trailing
            size = input.shape[place] if input.dim() >= -place else "なし"
            if size != len(self.mean):
                raise ValueError(
                    f"値をそろえる列かチャンネルの数 {len(self.mean)} が、入力の"
                    f"大きさ {size} と違います (入力の形は "
                    f"{list(input.shape)})。"
                )
        if self.inverse:
            # 層が半精度で計算した値も, 平均と幅の精度で返す. 半精度では 300 の近
            # くの刻みが 0.25 (bfloat16 では 2) で, 近い答えが同じ値になるため. 平
            # 均が 1 つの数だと, 掛けて足すだけでは半精度のままになる
            kind = torch.promote_types(input.dtype, self.scale.dtype)
            return input.to(kind) * self.scale + self.mean
        output = (input - self.mean) / self.scale

        # 半精度の値は, 半精度のまま返す
        if input.is_floating_point():
            output = output.to(input.dtype)

        return output


class ToRange(nn.Module):
    def __init__(
        self, low: Union[float, list[Optional[float]]],
        high: Union[float, list[Optional[float]]]
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ToRange, self).__init__()

        # 要素ごとの両端 (片方でも端が無い要素は, 値が変わらない -1 と 1)
        listed = isinstance(low, (list, tuple))
        ends = torch.tensor([
            (-1, 1) if None in pair else pair
            for pair in (zip(low, high) if listed else [(low, high)])
        ], dtype=torch.float64)
        bottom, top = ends.unbind(1)
        if listed and len(low) != len(high) or not (bottom < top).all():
            raise ValueError(
                "low と high には同じ数の値を書き、low を high より小さくして"
                "ください。"
            )

        # 真ん中の値と, 半分の幅を保存. 学習はしないが, 重みのファイルに残す.
        # 範囲を広げずに学習した重みや, 別の範囲で学習した重みは, 重みの名前と
        # 形が同じなので, 残さないと黙って読めてしまい, 出力だけが何倍にも
        # なる. ML-Found は方策の標準偏差に action_scale を掛ける
        center, scale = (bottom + top) / 2, (top - bottom) / 2
        if not listed:
            center, scale = center[0], scale[0]
        self.register_buffer("action_center", center.float())
        self.register_buffer("action_scale", scale.float())

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        -1 から 1 の値を, low から high の値に広げる関数

        -1 から 1 の外の値も, 切らずに同じ割合で広げる. モデルの最後に置くと,
        出力の範囲が要素ごとに何桁も違っていても, 手前の層は -1 から 1 ほどの
        値を出すだけで済む (例: 力と角度を一緒に出す方策). 片方でも端の無
        い要素はそのまま返す (もう片方の端も使わない)

        Parameters
        ----------
        input: torch.Tensor
            広げるテンソル. low と high に並びを書いたときは, 最後の次元が
            その要素

        Returns
        ----------
        output: torch.Tensor
            -1 が low, 1 が high になるテンソル

        Raises
        ----------
        ValueError
            最後の次元の大きさが, low と high に並べた数と違う場合
        """
        sizes = self.action_scale.shape
        if sizes and input.shape[-1:] != sizes:
            last = input.shape[-1] if input.dim() else "なし"
            raise ValueError(
                f"low と high に並べた数 {sizes[0]} が、入力の最後の次元の大き"
                f"さ {last} と違います (入力の形は "
                f"{list(input.shape)})。"
            )
        output = self.action_center + self.action_scale * input

        return output


class Chunk(nn.Module):
    def __init__(self, chunks: int = 2, index: int = 0, dim: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Chunk, self).__init__()

        # 分ける数, 取り出す番号, 分ける次元を保存
        self.chunks = chunks
        self.index = index
        self.dim = dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元を chunks 個に等分し, index 番目を取り出す関数

        出力ポートは部品ごとに決まっているので, 分けた全てを返さず 1 つだけを
        返す. VAE の符号化器の出力から平均 (index 0) と対数分散 (index 1)
        を取り出すときなどに使う

        Parameters
        ----------
        input: torch.Tensor
            分けるテンソル (分ける次元の大きさは chunks で割り切れる)

        Returns
        ----------
        piece: torch.Tensor
            取り出したテンソル (分ける次元の大きさは元の 1 / chunks)

        Raises
        ----------
        ValueError
            分ける数か番号が範囲の外の場合と, 割り切れない場合
        """
        # 分ける数と番号の確認
        if self.chunks < 1:
            raise ValueError(
                f"分ける数 chunks は 1 以上にしてください ({self.chunks})。"
            )
        if not -self.chunks <= self.index < self.chunks:
            raise ValueError(
                f"番号 index {self.index} は -{self.chunks} 以上 "
                f"{self.chunks - 1} 以下にしてください。"
            )

        # 割り切れる場合だけ, 等分した index 番目の取り出し
        size = input.shape[self.dim]
        if size % self.chunks != 0:
            raise ValueError(
                f"次元 {self.dim} の大きさ {size} は chunks {self.chunks} "
                "で割り切れません。"
            )
        width = size // self.chunks
        start = (self.index % self.chunks) * width
        piece = input.narrow(self.dim, start, width)

        return piece


class CheckSize(nn.Module):
    def __init__(self, multiple: int = 8):
        # 親クラスのコンストラクタを呼び出す
        super(CheckSize, self).__init__()

        # 高さ, 幅, 長さを割り切る数を保存
        self.multiple = multiple

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        高さ, 幅, 長さが multiple で割り切れるかを確かめ, 値はそのまま返す
        関数

        縮めてから元の大きさに戻すモデルの先頭に置く. 割り切れないと, 戻した
        値の大きさが入力と違ってしまう

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, チャンネル, 高さ, 幅) か (バッチ, チャンネル, 長さ) の値

        Returns
        ----------
        input: torch.Tensor
            渡した値のまま

        Raises
        ----------
        ValueError
            割り切れない大きさがある場合
        """
        sizes = list(input.shape[2:])
        if any(size % self.multiple for size in sizes):
            fitted = [size + -size % self.multiple for size in sizes]
            given, wanted = (
                " × ".join(str(size) for size in shown)
                for shown in (sizes, fitted)
            )
            raise ValueError(
                f"入力の大きさ {given} は使えません。{self.multiple} で"
                f"割り切れる大きさにしてください。{given} なら {wanted} に"
                "すると使えます。"
            )

        return input


class L2Normalize(nn.Module):
    def __init__(self, dim: int = -1, eps: float = 1e-12):
        # 親クラスのコンストラクタを呼び出す
        super(L2Normalize, self).__init__()

        # 正規化する次元と, 割り算を安定させる小さな数を保存
        self.dim = dim
        self.eps = eps

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        決めた次元の L2 ノルムが 1 になるように割る関数

        対照学習の埋め込みや, コサイン類似度の前処理に使う

        Parameters
        ----------
        input: torch.Tensor
            正規化するテンソル

        Returns
        ----------
        output: torch.Tensor
            同じ形の正規化したテンソル (割るノルムの下限は eps)
        """
        norm = input.norm(p=2, dim=self.dim, keepdim=True).clamp_min(self.eps)
        output = input / norm

        return output


class MatMul(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(MatMul, self).__init__()

    def forward(
        self, input: torch.Tensor, other: torch.Tensor
    ) -> torch.Tensor:
        """
        2 つの入力の行列の積を取る関数 (torch.matmul と同じ規則)

        2 つの埋め込みの類似度の表 ((N, D) と (D, M) から (N, M)) などに
        使う. 右の入力の転置は op.Transpose で行う

        Parameters
        ----------
        input: torch.Tensor
            左の行列
        other: torch.Tensor
            右の行列

        Returns
        ----------
        product: torch.Tensor
            行列の積
        """
        product = torch.matmul(input, other)

        return product


class Detach(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Detach, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        値はそのままに, 手前の層に勾配を流さないようにする関数

        目標の側の枝 (BYOL や SimSiam) や, 量子化の勾配の素通しなどに使う

        Parameters
        ----------
        input: torch.Tensor
            切り離すテンソル

        Returns
        ----------
        output: torch.Tensor
            同じ値で勾配を持たないテンソル
        """
        output = input.detach()

        return output


class SinusoidalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, max_period: float = 10000.0):
        # 親クラスのコンストラクタを呼び出す
        super(SinusoidalEmbedding, self).__init__()

        # 埋め込みの大きさと, 最も長い周期を保存
        self.embedding_dim = embedding_dim
        self.max_period = max_period

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        時刻 (位置) の値を, 周期の違う cos と sin を並べた埋め込みにする関数

        拡散モデルの時刻の埋め込みに使う. 前半が cos, 後半が sin で,
        周波数は 1 から 1 / max_period に向けて等比で並べる (1 / max_period
        は含まない). 出力は入力の型に依らず float32 (embedding_dim が奇数の
        場合は最後に 0 を 1 列足す)

        Parameters
        ----------
        input: torch.Tensor
            時刻のテンソル (例: (バッチ,) の整数か小数)

        Returns
        ----------
        embedding: torch.Tensor
            (*入力の形, embedding_dim) の float32 のテンソル
        """
        # 周波数の作成 (half 個. 1 から 1 / max_period に向けて等比)
        half = self.embedding_dim // 2
        exponents = torch.arange(
            half, dtype=torch.float32, device=input.device
        ) / max(half, 1)
        frequencies = float(self.max_period) ** (-exponents)

        # 時刻と周波数の積の cos と sin を並べ, 奇数なら 0 の列を追加
        angles = input.float().unsqueeze(-1) * frequencies
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.embedding_dim % 2 == 1:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[..., :1])], dim=-1
            )

        return embedding


class Reparameterize(nn.Module):
    def __init__(self, sample_in_eval: bool = False):
        # 親クラスのコンストラクタを呼び出す
        super(Reparameterize, self).__init__()

        # 評価の形でも乱数を引くかを保存
        self.sample_in_eval = sample_in_eval

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        平均と対数分散から, 再パラメータ化で潜在変数を引く関数 (VAE)

        z = mu + exp(logvar / 2) * eps (eps は標準正規分布の乱数) で,
        勾配は mu と logvar に流れる. 評価の形 (eval()) では,
        sample_in_eval が False なら乱数を引かずに mu を返す

        Parameters
        ----------
        mu: torch.Tensor
            平均
        logvar: torch.Tensor
            対数分散 (mu と同じ形)

        Returns
        ----------
        z: torch.Tensor
            潜在変数 (mu と同じ形)
        """
        # 評価の形で乱数を引かない場合は平均のまま
        if not self.training and not self.sample_in_eval:
            z = mu
        else:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std

        return z


class PeriodicResize(nn.Module):
    def __init__(self, size: list[int]):
        # 親クラスのコンストラクタを呼び出す
        super(PeriodicResize, self).__init__()

        # 直した後の空間の大きさ (軸ごと)
        if not size or any(length < 1 for length in size):
            raise ValueError(
                f"size には、空間の軸ごとの大きさを 1 以上で並べてください: {size}。"
            )
        self.size = list(size)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        端がつながる格子の値を, 別の細かさの格子の値に線形補間で直す関数

        i 番目の点は, 軸の長さを 1 としたときの i / 点の数 の位置にあるとみな
        し, 最後の点の先は最初の点につなぐ. 学習と違う細かさの入力を, 学習の
        細かさに直すときに使う

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, チャンネル, 空間...) のテンソル. 空間の軸の数は size と同
            じ

        Returns
        ----------
        output: torch.Tensor
            (バッチ, チャンネル, *size) のテンソル

        Raises
        ----------
        ValueError
            空間の軸の数が size と違う場合
        """
        if input.dim() != len(self.size) + 2:
            raise ValueError(
                "(バッチ, チャンネル, 空間...) の、空間の軸が "
                f"{len(self.size)} 個の入力を入れてください。"
            )
        output = input
        for axis, length in enumerate(self.size, start=2):
            count = output.shape[axis]
            place = torch.arange(length, device=output.device) * count / length
            left = place.floor().long()
            shape = [1] * output.dim()
            shape[axis] = length
            weight = (place - left).reshape(shape).to(output.real.dtype)
            output = (
                output.index_select(axis, left % count) * (1 - weight)
                + output.index_select(axis, (left + 1) % count) * weight
            )

        return output


class PeriodicResizeLike(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(PeriodicResizeLike, self).__init__()

    def forward(
        self, input: torch.Tensor, like: torch.Tensor
    ) -> torch.Tensor:
        """
        端がつながる格子の値を, like と同じ細かさの格子の値に線形補間で直す
        関数

        点の位置の決め方は op.PeriodicResize と同じ. 学習の細かさで計算した
        値を, 受け取った入力の細かさに戻すときに使う

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, チャンネル, 空間...) のテンソル
        like: torch.Tensor
            空間の大きさを合わせる相手 (値は使わない). 軸の数は input と同じ

        Returns
        ----------
        output: torch.Tensor
            (バッチ, チャンネル, like の空間の大きさ) のテンソル

        Raises
        ----------
        ValueError
            軸の数が違う場合
        """
        if input.dim() != like.dim():
            raise ValueError("input と like の軸の数をそろえてください。")
        output = input
        for axis in range(2, output.dim()):
            count, length = output.shape[axis], like.shape[axis]
            place = torch.arange(length, device=output.device) * count / length
            left = place.floor().long()
            shape = [1] * output.dim()
            shape[axis] = length
            weight = (place - left).reshape(shape).to(output.real.dtype)
            output = (
                output.index_select(axis, left % count) * (1 - weight)
                + output.index_select(axis, (left + 1) % count) * weight
            )

        return output
