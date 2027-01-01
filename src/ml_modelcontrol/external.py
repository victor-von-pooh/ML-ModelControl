import importlib
import inspect
import warnings
from typing import Any, Optional

import torch
from torch import nn

from ml_modelcontrol.grouped import in_groups, is_learned
from ml_modelcontrol.libraries import has_module, register_class
from ml_modelcontrol.registry import (
    ParamSpec, PortSpec, UnitSpec, apply_notes, register
)
from ml_modelcontrol.sentence import end_sentence, error_text

# ライブラリが無い場合も一覧に出す, PyTorch Geometric のよく使う部品
GEOMETRIC_COMMON = [
    "GCNConv", "GATConv", "SAGEConv", "GINConv", "GraphConv",
    "TransformerConv", "MeanAggregation", "SumAggregation", "MaxAggregation"
]

# 部品にしない PyTorch Geometric のクラス (土台, CUDA だけのクラス)
EXCLUDED_GEOMETRIC = {"MessagePassing", "Aggregation", "MultiAggregation"}

# よく使う PyTorch Geometric の部品の説明
GEOMETRIC_NOTES = {
    "GCNConv": {
        "description": (
            "グラフ畳み込み層 (GCN)。x は (ノード数, 特徴量)、edge_index は "
            "(2, エッジ数) の int64"
        ),
        "params": {
            "in_channels": {"description": "入力の特徴量の数", "minimum": 1},
            "out_channels": {"description": "出力の特徴量の数", "minimum": 1}
        }
    },
    "GATConv": {
        "description": "注意機構によるグラフ畳み込み層 (GAT)",
        "params": {
            "out_channels": {"description": "ヘッドごとの出力の特徴量の数",
                             "minimum": 1},
            "heads": {"description": "ヘッドの数", "minimum": 1}
        }
    },
    "SAGEConv": {"description": "近傍を集約するグラフ畳み込み層 (GraphSAGE)"},
    "GraphConv": {"description": "重み付きの近傍の和によるグラフ畳み込み層"},
    "TransformerConv": {"description": "Transformer の注意によるグラフ畳み込み層"},
    "MeanAggregation": {
        "description": (
            "ノードの特徴量をグラフごとに平均する (index にグラフの番号 batch "
            "をつなぐ。つながない場合は全体の平均)"
        )
    },
    "SumAggregation": {"description": "ノードの特徴量をグラフごとに合計する"},
    "MaxAggregation": {"description": "ノードの特徴量をグラフごとの最大値にする"}
}

# Hugging Face のモデルの種類 (部品の名前, transformers のクラス, 入力
# (text は文, image は画像, audio は音声, text_seq2seq は文から文,
# speech_seq2seq は音声から文, image_seq2seq は画像から文. 音声から文を
# 1 度に出す CTC のモデルと, 刻みごとに分類するモデルは audio), 説明,
# 出力ポート, 分類のクラスの数を持つか). 本体の AutoAudioModel と
# AutoVisionModel は transformers のクラスの名前ではなく, AutoModel で読む.
# AutoAudioModel は, 設定の is_encoder_decoder が真のモデル (Whisper など)
# ではエンコーダーだけを, AutoVisionModel は, 画像と文を比べるモデル (CLIP
# など) では画像の側だけを残す
HUGGINGFACE_MODELS = [
    (
        "AutoModel", "AutoModel", "text",
        (
            "Hugging Face の文のモデルの本体 (BERT など)。出力は最後の層 "
            "(layer を書けばその層) の隠れ状態"
        ),
        [("last_hidden_state",
          "最後の層 (layer を書けばその層) の隠れ状態 (バッチ, 系列, "
          "隠れ層)"),
         ("pooler_output",
          "文全体の表現 (モデルによっては None。layer で途中の層を選んだ"
          "ときも None)")],
        False
    ),
    (
        "AutoModelForSequenceClassification",
        "AutoModelForSequenceClassification", "text",
        "Hugging Face の文の分類のモデル。出力は分類のロジット",
        [("logits", "分類のロジット (バッチ, num_labels)")], True
    ),
    (
        "AutoModelForTokenClassification", "AutoModelForTokenClassification",
        "text",
        "Hugging Face の単語ごとの分類のモデル (固有表現の抽出など)",
        [("logits", "単語ごとのロジット (バッチ, 系列, num_labels)")], True
    ),
    (
        "AutoModelForMaskedLM", "AutoModelForMaskedLM", "text",
        "Hugging Face のマスク言語モデル (BERT など)",
        [("logits", "語彙ごとのロジット (バッチ, 系列, 語彙)")], False
    ),
    (
        "AutoModelForCausalLM", "AutoModelForCausalLM", "text",
        "Hugging Face の次の単語を予測する言語モデル (GPT など)",
        [("logits", "語彙ごとのロジット (バッチ, 系列, 語彙)")], False
    ),
    (
        "AutoModelForQuestionAnswering", "AutoModelForQuestionAnswering",
        "text",
        "Hugging Face の抽出型の質問応答のモデル",
        [("start_logits", "答えの始まりの位置のロジット (バッチ, 系列)"),
         ("end_logits", "答えの終わりの位置のロジット (バッチ, 系列)")],
        False
    ),
    (
        "AutoVisionModel", "AutoVisionModel", "image",
        (
            "Hugging Face の画像のモデルの本体 (ViT、ResNet など。transformers "
            "の AutoModel で読み、CLIP のように画像と文を比べるモデルは画像の"
            "側だけを残す)"
        ),
        [("last_hidden_state",
          "最後の層 (layer を書けばその層) の特徴 (ViT などは (バッチ, 系列, "
          "隠れ層)、ResNet などは (バッチ, チャンネル, 高さ, 幅))"),
         ("pooler_output",
          "画像全体の表現 (モデルによっては None。layer で途中の層を選んだ"
          "ときも None)")],
        False
    ),
    (
        "AutoModelForImageClassification", "AutoModelForImageClassification",
        "image",
        "Hugging Face の画像の分類のモデル。出力は分類のロジット",
        [("logits", "分類のロジット (バッチ, num_labels)")], True
    ),
    (
        "AutoAudioModel", "AutoAudioModel", "audio",
        (
            "Hugging Face の音声のモデルの本体 (wav2vec 2.0、Whisper など。"
            "transformers の AutoModel で読み、Whisper のようにエンコーダーと"
            "デコーダーを持つモデルはエンコーダーだけを残す)。出力は最後の層 "
            "(layer を書けばその層) の隠れ状態"
        ),
        [("last_hidden_state",
          "最後の層 (layer を書けばその層) の隠れ状態 (バッチ, フレーム, "
          "隠れ層)")],
        False
    ),
    (
        "AutoModelForAudioClassification", "AutoModelForAudioClassification",
        "audio",
        "Hugging Face の音声の分類のモデル。出力は分類のロジット",
        [("logits", "分類のロジット (バッチ, num_labels)")], True
    ),
    (
        "AutoModelForAudioFrameClassification",
        "AutoModelForAudioFrameClassification", "audio",
        (
            "Hugging Face の音声を刻みごとに分類するモデル (wav2vec 2.0、"
            "WavLM など)。音声を受け、時間の刻みごとにクラスごとのロジットを"
            "返す。頭の無いモデルを読むと、分類の頭を新しく作る"
        ),
        [("logits",
          "時間の刻みごとのクラスのロジット (バッチ, 刻み, num_labels)")],
        True
    ),
    (
        "AutoModelForSpeechSeq2Seq", "AutoModelForSpeechSeq2Seq",
        "speech_seq2seq",
        (
            "Hugging Face の音声から文へのモデル (Whisper など)。音声と、"
            "文の番号の並び (教師の並び) を受け、次の番号の語彙ごとの"
            "ロジットを返す"
        ),
        [("logits", "語彙ごとのロジット (バッチ, 系列, 語彙)")], False
    ),
    (
        "AutoModelForCTC", "AutoModelForCTC", "audio",
        (
            "Hugging Face の CTC で音声から文を出すモデル (wav2vec 2.0、HuBERT "
            "など)。音声を受け、時間の刻みごとに語彙ごとのロジットを返す"
            "。文の側の入力は無い"
        ),
        [("logits", "時間の刻みごとの語彙のロジット (バッチ, 刻み, 語彙)")],
        False
    ),
    (
        "AutoModelForSeq2SeqLM", "AutoModelForSeq2SeqLM", "text_seq2seq",
        (
            "Hugging Face の文から文へのモデル (翻訳の Marian、BART、T5 など)"
            "。元の文の番号の並びと、出す文の番号の並び (教師の並び) を受け、"
            "次の番号の語彙ごとのロジットを返す"
        ),
        [("logits", "語彙ごとのロジット (バッチ, 系列, 語彙)")], False
    ),
    (
        "AutoModelForImageTextToText", "AutoModelForImageTextToText",
        "image_seq2seq",
        (
            "Hugging Face の画像から文へのモデル (画像の説明文や文字の読み取り"
            "に使う、ViT と GPT-2 を組んだ VisionEncoderDecoder など)。画像と、"
            "出す文の番号の並び (教師の並び) を受け、次の番号の語彙ごとの"
            "ロジットを返す"
        ),
        [("logits", "語彙ごとのロジット (バッチ, 系列, 語彙)")], False
    )
]

# 入力の種類ごとのポート
HUGGINGFACE_INPUTS = {
    "text": [
        PortSpec("input_ids", "単語の番号 (バッチ, 系列) の int64"),
        PortSpec("attention_mask", "注意のマスク (1 の位置を使う)",
                 optional=True),
        PortSpec("token_type_ids", "文を区別する番号", optional=True)
    ],
    "image": [
        PortSpec("pixel_values", "画像 (バッチ, 3, 高さ, 幅)")
    ],
    "audio": [
        PortSpec(
            "input_values",
            (
                "波形 (バッチ, 標本の数)。wav2vec 2.0 などが受け取る。ML-EDA "
                "で特徴を取り出して書き出した input_values をつなぐ"
            ),
            optional=True
        ),
        PortSpec(
            "input_features",
            (
                "メルスペクトログラム (バッチ, メルの数, フレームの数)。Whisper "
                "などが受け取る。ML-EDA で特徴を取り出して書き出した "
                "input_features をつなぐ"
            ),
            optional=True
        ),
        PortSpec("attention_mask", "注意のマスク (1 の位置を使う)",
                 optional=True)
    ]
}

# エンコーダーとデコーダーを持つモデルで, デコーダーに渡すポート
DECODER_INPUTS = [
    PortSpec(
        "decoder_input_ids",
        (
            "文の側に渡す番号の並び (バッチ, 系列) の int64。学習では正解の"
            "並びを 1 つずらした教師の並び、生成ではそれまでに出した並び"
        )
    ),
    PortSpec("decoder_attention_mask", "文の側の注意のマスク", optional=True)
]

# 音声から文へのモデルのポート (音声の入力に, 文の側の入力を足す)
HUGGINGFACE_INPUTS["speech_seq2seq"] = [
    *HUGGINGFACE_INPUTS["audio"], *DECODER_INPUTS
]

# 文から文へのモデルのポート (元の文の番号とマスクに, 出す文の側の入力を
# 足す. Marian や BART は token_type_ids を受け取らないので置かない)
HUGGINGFACE_INPUTS["text_seq2seq"] = [
    *HUGGINGFACE_INPUTS["text"][:2], *DECODER_INPUTS
]

# 画像から文へのモデルのポート (画像に, 出す文の側の入力を足す)
HUGGINGFACE_INPUTS["image_seq2seq"] = [
    *HUGGINGFACE_INPUTS["image"], *DECODER_INPUTS
]

# Hugging Face のモデルの共通の引数
HUGGINGFACE_PARAMS = [
    ParamSpec("model_name", "str", required=True,
              description="モデルの名前 (例: bert-base-uncased) かローカルのパス"),
    ParamSpec("pretrained", "bool", True,
              description="学習済みの重みを読むか (false なら設定だけから作る)"),
    ParamSpec("revision", "str", "main", description="モデルのリビジョン (ブランチかコミット)"),
    ParamSpec("local_files_only", "bool", False,
              description="手元のファイルだけを使い、ネットワークを使わないか")
]

# 何番目の層の出力を使うかの引数 (特徴を出す部品だけが持つ)
LAYER_PARAM = ParamSpec(
    "layer", "int", None, minimum=0,
    description=(
        "何番目の層の出力を使うか。0 は最初の層に入る前 (埋め込みの直後)、n は "
        "n 番目の層の後。書かなければ最後の層。ResNet や Swin のように段を"
        "重ねるモデルでは段を数える。0 を選べないモデルや、何番目の層かを確かめ"
        "られないので layer を使えないモデルもある"
    )
)

# 画像の部品だけの設定
RESIZE_PARAM = ParamSpec(
    "resize", "bool", False,
    description=(
        "受け取った画像を、モデルが学習した大きさに広げるか縮めてから計算する"
        "か。同じ画像を、大きさの違うモデルにも渡すときに使う。縦と横の比が違う"
        "画像は、比を変えてそろえる"
    )
)


# 選んだ層を使えないときのエラー. 画像の大きさや音の長さの案内に書き換えられない
# ように, ほかのエラーと見分ける
class LayerError(ValueError):
    pass


# Hugging Face のモデルを, 定義のポートで呼べるようにする入れ物
class HuggingFaceModel(nn.Module):
    # 番号と層の対応を確かめる計算は, 層に付けた目印で値を集める. 同じモデルを別の
    # スレッドから同時に始めて呼んでも混ざらないように, 1 つずつ行う
    LAYER_LOCK = importlib.import_module("threading").RLock()

    def __init__(
        self, kind: str, model_name: str, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False,
        num_labels: Optional[int] = None,
        ignore_mismatched_sizes: bool = False, find_missing: bool = False,
        layer: Optional[int] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(HuggingFaceModel, self).__init__()

        # 何番目の層の出力を使うかを保存 (None なら最後の層)
        if layer is not None and layer < 0:
            raise LayerError(
                f"layer には 0 以上の番号を書いてください (今は {layer} です)。"
                "最後の層を使うときは、layer を書かないでください。"
            )
        self.layer = layer
        self.place: Optional[dict] = None

        # 配布元の重みに無く, 乱数のままになった重みの名前を調べるか
        self.find_missing = find_missing
        self.missing: list[str] = []

        # transformers のクラスで, 重みを読むか設定だけから作成
        # 外部のコード (trust_remote_code) は不使用. 音声, 画像, 文のモデルの本
        # 体 (AutoAudioModel, AutoVisionModel, AutoTextModel) は AutoModel で読
        # み込み
        transformers = importlib.import_module("transformers")
        encoder_only = kind in ("AutoAudioModel", "AutoTextModel")
        vision_only = kind == "AutoVisionModel"
        # 本体の後に, 分類などの頭を持つか
        self.headed = kind.startswith("AutoModelFor")
        self.audio = kind in (
            "AutoAudioModel", "AutoModelForAudioClassification",
            "AutoModelForAudioFrameClassification",
            "AutoModelForSpeechSeq2Seq", "AutoModelForCTC"
        )
        # transformers の版によって名前が違うクラスは, 先に見つかった名前で
        # 読む (AutoModelForImageTextToText が無い版では
        # AutoModelForVision2Seq). 書き出したコードでも動くように, 対応は
        # クラスの中に置く
        names = {
            "AutoModelForImageTextToText": (
                "AutoModelForImageTextToText", "AutoModelForVision2Seq"
            )
        }.get(kind, (
            "AutoModel" if encoder_only or vision_only else kind,
        ))
        model_cls = next(
            getattr(transformers, name) for name in names
            if hasattr(transformers, name)
        )
        options: dict[str, Any] = {
            "revision": revision, "local_files_only": local_files_only,
            "trust_remote_code": False
        }
        extra = {} if num_labels is None else {"num_labels": num_labels}
        # 変換した重みで読み直したときの, そのファイルの場所 (読み直して
        # いなければ None)
        self.weights_file: Optional[str] = None
        if pretrained:
            # 古い形式 (zip でない pickle) の重みしか無いモデルは, 安全な
            # 読み方 (weights_only) で止まる. その場合は, Hub のボットが
            # safetensors に変換した重みで読み直す (安全でない読み方はしない)
            try:
                self.model = self.read_model(
                    model_cls, model_name, **options, **extra,
                    ignore_mismatched_sizes=ignore_mismatched_sizes
                )
            except Exception as error:
                if not self.legacy_weights(error):
                    raise
                self.model = self.converted_model(
                    model_cls, model_name, revision, local_files_only,
                    {**extra,
                     "ignore_mismatched_sizes": ignore_mismatched_sizes},
                    error
                )
        else:
            config = transformers.AutoConfig.from_pretrained(
                model_name, **options, **extra
            )
            self.model = model_cls.from_config(config)
        whole = self.model

        # エンコーダーとデコーダーを持つ音声のモデル (Whisper など) と文のモデ
        # ル (T5 など) は, エンコーダーだけを保持
        # (デコーダーの入力が無いと呼べないため)
        if encoder_only and getattr(
            self.model.config, "is_encoder_decoder", False
        ):
            self.model = self.model.get_encoder()

        # 画像と文を比べるモデル (CLIP, SigLIP など) は画像の側だけを保持
        # (文の入力が無いと呼べないため)
        if vision_only and hasattr(self.model, "vision_model") and (
            hasattr(self.model.config, "vision_config")
        ):
            self.model = self.model.vision_model

        # 乱数のままの重みの名前を, 残した側の名前だけに直す
        if self.missing:
            fresh = [value for name, value in whole.named_parameters()
                     if name in self.missing]
            self.missing = [
                name for name, value in self.model.named_parameters()
                if any(value is item for item in fresh)
            ]

        # 特徴を (バッチ, 高さ, 幅, チャンネル) の並びで出すモデル (timm の
        # Swin, SAM 2 の画像の側など) か. timm のモデルは, 読んだモデルの
        # output_fmt で判定. 種類の一覧は, 書き出したコードでも動くようにクラ
        # スの中に置く. 出力を並べ替えるのは, 画像の部品だけ
        layout = getattr(
            getattr(self.model, "timm_model", None), "output_fmt", None
        )
        self.turned = (
            layout == "NHWC"
            or self.model.config.model_type in (
                "sam2_hiera_det_model", "sam2_vision_model",
                "edgetam_vision_model"
            )
        )
        self.channels_last = vision_only and self.turned

        # 画像から文への部品で, 文の側を decoder_input_ids で受けないモデル
        # (BLIP や LLaVA などエンコーダーとデコーダーに分かれていないもの)
        # を読んだら, 呼んだときに分かりにくいエラーになる前に案内して止める
        if kind == "AutoModelForImageTextToText" and not getattr(
            self.model.config, "is_encoder_decoder", False
        ):
            raise ValueError(
                "このモデルは文の側を decoder_input_ids で受け取らないので、"
                "この部品では使えません。ViT と GPT-2 などを組んだ "
                "VisionEncoderDecoder のモデルを選んでください。"
            )

        # 文を 1 語ずつ生成するとき, 同じ入力のエンコーダーの出力を使い回す
        # ための控え (入力の tensor, その版, エンコーダーの出力)
        self.seq2seq = kind in (
            "AutoModelForSpeechSeq2Seq", "AutoModelForSeq2SeqLM",
            "AutoModelForImageTextToText"
        )
        self.encoded: Optional[tuple] = None

        # 途中の層を番号で選ぶ準備
        if layer is not None:
            self.prepare_layers()

    def prepare_layers(self) -> None:
        """
        途中の層の出力を, 番号で選べるようにする関数

        Parameters
        ----------
        None

        Returns
        ----------
        None

        Raises
        ----------
        LayerError
            途中の層の出力を返さないモデルの場合
        """
        self.check_layers()

        # 学習の間に層をでたらめに飛ばす設定 (LayerDrop) を外す. 飛ばした層の
        # 出力は並びに入らず, 番号の指す層が呼ぶたびに変わるため
        for module in [*self.model.modules(), self.model.config]:
            for name in ("layerdrop", "encoder_layerdrop"):
                if getattr(module, name, None):
                    setattr(module, name, 0.0)

    def check_layers(self) -> None:
        """
        途中の層の出力を返すモデルかを確かめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        None

        Raises
        ----------
        LayerError
            途中の層の出力を返さないモデルの場合
        """
        # 途中の層の出力を返すように指定する引数を受け取らないモデルの確認.
        # timm のモデルは, 途中の特徴を返す関数を持つものだけが使える
        inspect = importlib.import_module("inspect")
        accepted = inspect.signature(self.model.forward).parameters.values()
        backbone = getattr(self.model, "timm_model", None)
        if not any(
            item.name == "output_hidden_states"
            or item.kind is item.VAR_KEYWORD for item in accepted
        ) or (
            backbone is not None
            and not hasattr(backbone, "forward_intermediates")
        ):
            raise LayerError(
                "このモデルは途中の層の出力を返さないので、layer を使えません。"
                "layer を書かずに最後の層を使うか、別のモデルを選んでください。"
            )

    @staticmethod
    def first_tensor(value: Any) -> Optional[torch.Tensor]:
        """
        層の入力か出力から, 特徴の tensor を取り出す関数

        Parameters
        ----------
        value: Any
            tensor か, tensor が入った並びか辞書 (入れ子でもよい)

        Returns
        ----------
        found: Optional[torch.Tensor]
            始めの小数の tensor (無ければ None)
        """
        found = None
        if isinstance(value, torch.Tensor):
            found = value if value.is_floating_point() else None
        elif isinstance(value, (dict, list, tuple)):
            items = value.values() if isinstance(value, dict) else value
            found = next((
                item for item in map(HuggingFaceModel.first_tensor, items)
                if item is not None
            ), None)

        return found

    @staticmethod
    def same_features(first: Any, second: Any, exact: bool = False) -> bool:
        """
        2 つの特徴が, 次元の並べ方のほかは同じかを返す関数

        Parameters
        ----------
        first: Any
            層が出した特徴 (件数の後が, 系列と特徴か, 高さと幅と特徴か, 特徴と
            高さと幅). 系列の先頭には, 位置に当たらない印があってもよい
        second: Any
            モデルが返した途中の特徴
        exact: bool = False
            メモリの同じ場所を指すときだけ同じとみなすか. False の場合は, 写した
            ものも値を比べて同じとみなす

        Returns
        ----------
        same: bool
            同じなら True (tensor でなければ False)
        """
        if not (
            isinstance(first, torch.Tensor)
            and isinstance(second, torch.Tensor)
        ):
            return False
        if exact:
            same = (
                first.data_ptr() == second.data_ptr()
                and first.numel() == second.numel()
            )
            return same
        views = [first]
        if first.ndim == 4 and second.ndim == 4:
            views.append(first.permute(0, 3, 1, 2))
        elif first.ndim == 4 and second.ndim == 3:
            views = [first.flatten(2).transpose(1, 2), first.flatten(1, 2)]
        elif first.ndim == 3 and second.ndim == 3:
            # 件数を 2 番目の次元に置いて計算するモデル (XLNet など)
            views.append(first.transpose(0, 1))
        elif first.ndim == 3 and second.ndim == 4:
            height, width = second.shape[2:]
            if first.shape[1] >= height * width:
                views = [
                    first[:, -height * width:].transpose(1, 2).unflatten(
                        2, (height, width)
                    )
                ]
        same = any(
            view.shape == second.shape and torch.equal(view, second)
            for view in views
        )

        return same

    def trial_inputs(self, given: dict) -> dict:
        """
        層の値を見分けるために計算する, 1 件の入力を作る関数

        渡された値のままだと, 音の無い波形や真っ黒な画像で, どの層の出力も同じ
        値になって見分けられないことがあるので, 形だけを使う. 画像と音は 0 か
        ら 1 に散らばる決まった値, 単語の番号は語彙の始めから順の番号, 文の印は全
        ての単語を使う値にする

        Parameters
        ----------
        given: dict
            モデルに渡す入力

        Returns
        ----------
        trial: dict
            同じ形で, 件数だけが 1 の入力
        """
        trial = {}
        for name, value in given.items():
            shape = torch.Size((1, *value.shape[1:]))
            order = torch.arange(shape.numel(), device="cpu").reshape(shape)
            if name == "attention_mask":
                made = torch.ones(shape)
            elif value.is_floating_point():
                # 乱数を作ると torch.vmap の中で止まるので, 順の番号から 0 から
                # 1 の間に散らばる値を計算する
                made = torch.sin(order.double() * 12.9898) * 43758.5453
                made = made - made.floor()
            else:
                words = getattr(self.model.config, "vocab_size", None)
                made = order % (words if name == "input_ids" and words else 1)
            trial[name] = made.to(dtype=value.dtype, device=value.device)

        return trial

    def watch_layers(self, lists: dict, trial: dict) -> tuple[dict, Any]:
        """
        層を並べた部品の, 呼ばれた順の入力と出力を集める関数

        学習の状態でも値が揺れないように, 評価の状態で計算する. 重みも乱数の状
        態も変えない. 混合精度では, 勾配を付けずに変換した重みが控えに残ると, 続
        く本番の計算でも使われて勾配が重みに届かないので, 控えを使わない

        Parameters
        ----------
        lists: dict
            並びの名前から, 層の部品の並びへの辞書
        trial: dict
            計算する 1 件の入力

        Returns
        ----------
        calls: dict
            並びの名前から, (入力, 出力) の並びへの辞書
        outputs: Any
            途中の層の出力も入ったモデルの出力
        """
        # 目印は, 同じモデルを同時に計算している別のスレッドでも動くので, 自分の
        # 計算の値だけを集める
        ident = importlib.import_module("threading").get_ident
        thread = ident()
        calls: dict = {name: [] for name in lists}
        handles = []
        for name, layers in lists.items():
            def keep(
                layer: Any, args: Any, kwargs: Any, output: Any,
                name: str = name
            ) -> None:
                if ident() != thread:
                    return
                source = self.first_tensor(args)
                if source is None:
                    source = self.first_tensor(kwargs)
                calls[name].append((source, self.first_tensor(output)))

            handles += [
                layer.register_forward_hook(keep, with_kwargs=True)
                for layer in dict.fromkeys(layers)
            ]
        states = [(item, item.training) for item in self.model.modules()]
        cached = torch.is_autocast_cache_enabled()
        self.model.eval()
        torch.set_autocast_cache_enabled(False)
        try:
            with torch.no_grad():
                outputs = self.model(**trial, output_hidden_states=True)
        finally:
            torch.set_autocast_cache_enabled(cached)
            for handle in handles:
                handle.remove()
            for item, training in states:
                item.training = training

        return calls, outputs

    def locate_layers(self, given: dict) -> dict:
        """
        モデルが返す途中の層の出力の並びが, 何番目の層のものかを確かめる関数

        並びの始めは, モデルによって最初の層に入る前か 1 番目の層の後かが違い,
        設定や並びの長さだけでは見分けられない. 層が実際に出した値と照らし合わ
        せて決め, 決められなければ推測せずに断る

        Parameters
        ----------
        given: dict
            モデルに渡す入力

        Returns
        ----------
        place: dict
            first (選べる始めの番号), last (最後の層の番号), shift (番号に足す
            と並びの中の位置になる数), count (途中の層の出力の並びの長さ),
            head (timm のモデルの層の部品の名前の, 番号の前の部分. ほかは None)

        Raises
        ----------
        LayerError
            途中の層の出力が無い場合と, 何番目の層のものかを決められない場合
        """
        backbone = getattr(self.model, "timm_model", None)
        if backbone is None:
            # 段ごとに層の並びを分けて持つモデルでは, 全ての段の層をつないだ並び
            # (PVT など) と, 段の終わりの層だけの並び (PoolFormer など) を候補
            # にする
            kind = torch.nn.ModuleList
            lists = {}
            for name, module in self.model.named_modules():
                if not isinstance(module, kind) or not len(module):
                    continue
                if all(isinstance(part, kind) and len(part)
                       for part in module):
                    lists[f"{name} (層)"] = [
                        layer for part in module for layer in part
                    ]
                    lists[f"{name} (段)"] = [part[-1] for part in module]
                else:
                    lists[name] = list(module)
        else:
            lists = self.timm_layers(backbone)

        # 段の間の縮小だけをする部品が混ざる並び (SwiftFormer など) は, 番号が段
        # の数と合わないので使わない
        between = ("Embedding", "Embeddings", "PatchEmbed", "Downsample",
                   "PatchMerging")
        lists = {
            name: layers for name, layers in lists.items()
            if not any(
                type(layer).__name__.endswith(between) for layer in layers
            )
        }
        trial = self.trial_inputs(given)
        calls, outputs = self.watch_layers(lists, trial)
        hidden = list(getattr(outputs, "hidden_states", None) or [])
        if not hidden:
            raise LayerError(
                "このモデルは途中の層の出力を返さないので、layer を使えません。"
                "layer を書かずに最後の層を使うか、別のモデルを選んでください。"
            )

        # 層の並びごとに, 途中の出力と全て合う位置のずれを探す. 最後の層の出力
        # は, 最後の正規化を通した値に替わっていることがあるので比べない. 重みが
        # 0 に近いとどの層の値も同じになるので, 先にメモリの場所で見分け, 写した
        # 値を返すモデルだけ値を比べる
        found: list = []
        for exact in (True, False):
            for name, items in calls.items():
                if backbone is not None:
                    shifts = [0] if self.timm_matches(
                        backbone, name, items, hidden, exact
                    ) else []
                else:
                    shifts = [
                        shift for shift in (0, -1)
                        if self.shift_fits(
                            items, hidden, shift, outputs, exact
                        )
                    ]
                found += [(len(items), shift, name) for shift in shifts]
            if found:
                break
        longest = [
            item for item in found if item[0] == max(row[0] for row in found)
        ]
        if len({item[:2] for item in longest}) != 1:
            raise LayerError(
                "このモデルが返す途中の値は、何番目の層の出力かを確かめられない"
                "ので、layer を使えません。layer を書かずに最後の層を使うか、"
                "別のモデルを選んでください。"
            )

        # 並びの始めが, 最初の層に入る値と違うか, 渡した入力そのもののモデルでは,
        # 0 を選べない
        last, shift, name = longest[0]
        source = calls[name][0][0]
        first = 0 if source is not None and (
            backbone is not None
            or shift == 0 and self.same_features(source, hidden[0])
        ) and not any(
            self.same_features(source, value) for value in trial.values()
        ) else 1
        place = {
            "first": first, "last": last, "shift": shift,
            "count": len(hidden),
            "head": name if backbone is not None else None
        }

        return place

    def shift_fits(
        self, items: list, hidden: list, shift: int, outputs: Any,
        exact: bool
    ) -> bool:
        """
        番号にずれを足した位置の途中の出力が, どの層でも合うかを返す関数

        Parameters
        ----------
        items: list
            層の (入力, 出力) の, 呼ばれた順の並び
        hidden: list
            モデルが返した途中の層の出力
        shift: int
            番号に足す数 (0 なら始めが最初の層に入る前, -1 なら 1 番目の層の後)
        outputs: Any
            モデルの出力
        exact: bool
            same_features と同じ

        Returns
        ----------
        fits: bool
            最後の層の前までの全てが合い, 並びの後ろに別の値が無ければ True
        """
        count = len(items)
        if not count or len(hidden) < count + shift:
            return False
        # 値を比べるときは, 途中の値が互いに違わないと位置を見分けられない
        used = hidden[:count + shift]
        if not exact and any(
            self.same_features(value, after)
            for value, after in zip(used, used[1:])
        ):
            return False
        # 層が 1 つだけなら比べる途中の出力が無いので, 入力で確かめる
        if count == 1:
            fits = shift == 0 and self.same_features(
                items[0][0], hidden[0], exact
            )
        else:
            fits = all(
                self.same_features(
                    items[number - 1][1], hidden[number + shift], exact
                )
                for number in range(1, count)
            )
        ends = [items[-1][1], getattr(outputs, "last_hidden_state", None)]
        fits = fits and all(
            any(self.same_features(end, extra) for end in ends)
            for extra in hidden[count + shift + 1:]
        )

        return fits

    @staticmethod
    def timm_layers(backbone: Any) -> dict:
        """
        timm のモデルの, 番号の付いた層か段の部品を並べる関数

        Parameters
        ----------
        backbone: Any
            timm のモデル

        Returns
        ----------
        lists: dict
            名前の番号の前の部分 (blocks. や layer など) から, 番号の順に並べた
            部品への辞書. 決められなければ空
        """
        re = importlib.import_module("re")
        split = re.compile(r"(.*?)(\d+)")
        names = [
            split.fullmatch(str(item["module"]))
            for item in getattr(backbone, "feature_info", None) or []
        ]
        heads = [item.group(1) for item in names if item]
        head = max(heads, key=heads.count, default=None)
        numbered = {
            int(item.group(2)): module
            for name, module in backbone.named_modules()
            if (item := split.fullmatch(name)) and item.group(1) == head
        }

        # 番号が続いていて, どれも中に部品を持つものだけを層とみなす (畳み込みと
        # 活性化関数を 1 列に並べたモデルでは, 層の区切りが決まらない)
        order = sorted(numbered)
        whole = bool(order) and order == list(
            range(order[0], order[0] + len(order))
        ) and all(list(module.children()) for module in numbered.values())
        lists = {head: [numbered[key] for key in order]} if whole else {}

        return lists

    def timm_matches(
        self, backbone: Any, head: str, items: list, hidden: list,
        exact: bool
    ) -> bool:
        """
        timm のモデルの層の出力が, timm が返す途中の特徴と合うかを返す関数

        Parameters
        ----------
        backbone: Any
            timm のモデル
        head: str
            層の名前の, 番号の前の部分
        items: list
            層の (入力, 出力) の, 呼ばれた順の並び
        hidden: list
            timm が返した途中の特徴
        exact: bool
            same_features と同じ

        Returns
        ----------
        matches: bool
            どの層も 1 回ずつ呼ばれ, 名前の合う途中の特徴が 1 つ以上あって, 全て
            同じなら True
        """
        layers = self.timm_layers(backbone)[head]
        names = [str(item["module"]) for item in backbone.feature_info]
        modules = dict(backbone.named_modules())
        # 最後の段の値は, 最後の正規化を通した値に替わっていることがあるので比べ
        # ない. ほかに比べる段が無ければ, 確かめられないとみなす
        pairs = [
            (index, value) for name, value in zip(names, hidden)
            for index, layer in enumerate(layers[:-1])
            if modules.get(name) is layer
        ]
        matches = (
            len(items) == len(layers) and len(names) == len(hidden)
            and bool(pairs) and all(
                self.same_features(items[index][1], value, exact)
                for index, value in pairs
            )
        )

        return matches

    def find_place(self, kwargs: dict) -> dict:
        """
        番号と層の対応を, 始めの 1 回だけ確かめて返す関数

        Parameters
        ----------
        kwargs: dict
            モデルに渡す入力

        Returns
        ----------
        place: dict
            locate_layers の結果

        Raises
        ----------
        LayerError
            locate_layers と同じ場合
        """
        # 決まった後は, 別のモデルを確かめている間も待たない
        if self.place is None:
            with self.LAYER_LOCK:
                if self.place is None:
                    self.place = self.locate_layers(kwargs)
        place = self.place

        return place

    def run_layer(self, kwargs: dict) -> Any:
        """
        モデルを計算し, 選んだ層の出力だけを残す関数

        Parameters
        ----------
        kwargs: dict
            モデルに渡す入力

        Returns
        ----------
        picked: Any
            last_hidden_state に選んだ層の出力を入れたもの. pooler_output は最後
            の層から作る値なので, 途中の層を選んだときは None にする

        Raises
        ----------
        LayerError
            locate_layers と同じ場合と, 番号の層が無い場合
        """
        place = self.find_place(kwargs)
        if not place["first"] <= self.layer <= place["last"]:
            raise LayerError(
                f"このモデルの layer に書けるのは {place['first']} から "
                f"{place['last']} までです (今は {self.layer} です)。"
                f"{place['last']} が最後の層です。"
            )
        picked = self.pick_layers(kwargs, [self.layer])[self.layer]

        return picked

    def pick_layers(self, kwargs: dict, numbers: list[int]) -> dict[int, Any]:
        """
        モデルを 1 回だけ計算し, 選んだ番号の層の出力をまとめて返す関数

        Parameters
        ----------
        kwargs: dict
            モデルに渡す入力
        numbers: list[int]
            層の番号 (find_place の範囲の中)

        Returns
        ----------
        found: dict[int, Any]
            番号から, last_hidden_state にその層の出力を入れたものへの辞書.
            pooler_output を持つのは最後の層だけ

        Raises
        ----------
        LayerError
            渡す値によって途中の層の数が変わるモデルの場合
        """
        # 最後の層の番号では, layer を書かないときと同じ値を返す. 途中の出力の並
        # びの最後は, モデルと transformers の版によって最後の正規化の前か後かが
        # 違い, そのまま返すと, 同じ層なのに書き方で値が変わるため
        place = self.place
        inner = [number for number in numbers if number != place["last"]]
        found: dict[int, Any] = {}
        if not inner:
            found[place["last"]] = self.model(**kwargs)
            return found

        # timm は, 途中の特徴から先頭の印を外して返すので, 最後の層と同じ形になる
        # ように, 層の出力をそのまま使う
        if place["head"] is not None:
            kept: dict[int, Any] = {}
            layers = self.timm_layers(self.model.timm_model)[place["head"]]
            ident = importlib.import_module("threading").get_ident
            thread = ident()
            handles = []
            for number in inner:
                def keep(
                    layer: Any, args: Any, kwargs: Any, output: Any,
                    number: int = number
                ) -> None:
                    # 目印は, 同じモデルを同時に計算している別のスレッドでも動く
                    # ので, 自分の計算の値だけを取る
                    if ident() == thread:
                        kept.setdefault(number, self.first_tensor(
                            output if number else [args, kwargs]
                        ))

                handles.append(
                    layers[max(number - 1, 0)].register_forward_hook(
                        keep, with_kwargs=True
                    )
                )
            try:
                outputs = self.model(**kwargs)
            finally:
                for handle in handles:
                    handle.remove()
            others: list = []
        else:
            outputs = self.model(**kwargs, output_hidden_states=True)
            others = list(outputs.hidden_states)
            # 渡す値で並びの長さが変わるモデルでは, 番号の指す層も変わる
            if len(others) != place["count"]:
                raise LayerError(
                    "このモデルは、渡す値によって途中の層の数が変わるので、"
                    "layer を使えません。layer を書かずに最後の層を使うか、"
                    "別のモデルを選んでください。"
                )
            kept = {number: others[number + place["shift"]]
                    for number in inner}
        result = importlib.import_module("transformers.modeling_outputs")
        for number in inner:
            value = self.match_layout(
                kept[number], others, outputs.last_hidden_state,
                kwargs.get("pixel_values")
            )
            found[number] = result.BaseModelOutputWithPooling(
                last_hidden_state=value
            )
        if place["last"] in numbers:
            found[place["last"]] = result.BaseModelOutputWithPooling(
                last_hidden_state=outputs.last_hidden_state,
                pooler_output=getattr(outputs, "pooler_output", None)
            )

        return found

    def every_layer(self, **kwargs: torch.Tensor) -> dict[int, Any]:
        """
        モデルを 1 回だけ計算し, 全ての層の出力を番号ごとに返す関数

        どの番号の値も, その番号を layer に書いて計算した値と同じになる. 評価の状
        態で呼ぶ (学習の状態では, 層を飛ばすモデルの番号がずれる). 縦横に並ぶ特徴
        は, どの部品でも (件数, 特徴, 高さ, 幅) にする

        Parameters
        ----------
        **kwargs: torch.Tensor
            モデルに渡す入力 (model_inputs の結果)

        Returns
        ----------
        found: dict[int, Any]
            選べる番号の全てから, その層の出力への辞書 (番号の順)

        Raises
        ----------
        LayerError
            途中の層の出力を返さないモデルの場合と, 何番目の層のものかを決められ
            ない場合
        """
        self.check_layers()
        place = self.find_place(kwargs)
        numbers = list(range(place["first"], place["last"] + 1))
        found = self.pick_layers(kwargs, numbers)
        if self.turned:
            self.move_channels(found[place["last"]])

        return found

    def move_channels(self, outputs: Any) -> None:
        """
        チャンネルを最後に置いた特徴を, 他の画像のモデルと同じ (バッチ, チャンネ
        ル, 高さ, 幅) に並べ替える関数

        後ろの部品が次元を取り違えても, エラーにならないことがあるため

        Parameters
        ----------
        outputs: Any
            最後の層の出力 (この場で書き換える)

        Returns
        ----------
        None
        """
        if outputs.last_hidden_state.ndim == 4:
            outputs.last_hidden_state = (
                outputs.last_hidden_state.permute(0, 3, 1, 2)
            )

    def match_layout(
        self, value: torch.Tensor, others: list, final: Any,
        image: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        途中の層の画像の特徴の次元を, 最後の層と同じ並べ方にする関数

        Parameters
        ----------
        value: torch.Tensor
            選んだ層の出力
        others: list
            ほかの層の出力 (特徴の次元の場所を見分けるのに使う)
        final: Any
            最後の層の出力 (並べ替える前)
        image: Optional[torch.Tensor]
            渡した画像 (画像のモデルでなければ None)

        Returns
        ----------
        value: torch.Tensor
            縦横に並ぶ特徴は (件数, 特徴, 高さ, 幅). 最後の層が 1 列に並べて返す
            モデルでは (件数, 位置, 特徴)
        """
        if image is None or value.ndim != 4:
            return value

        # 高さと幅の比が画像と同じになる 2 つの次元を探し, 残りを特徴の次元と
        # する. 特徴の数が高さや幅と同じ層では決まらないので, ほかの層も見る.
        # どの層でも決まらなければ, 最後の層と同じとみなす
        height, width = image.shape[2:]
        ends = []
        for item in [value, *others]:
            if item.ndim != 4:
                continue
            front, back = (
                abs(rows * width / height - columns) <= 1
                for rows, columns in (item.shape[2:], item.shape[1:3])
            )
            ends += [back] if front != back else []
        if ends[0] if ends else self.channels_last:
            value = value.permute(0, 3, 1, 2)
        if isinstance(final, torch.Tensor) and final.ndim == 3:
            value = value.flatten(2).transpose(1, 2)

        return value

    def read_model(
        self, model_cls: Any, place: str, **options: Any
    ) -> Any:
        """
        学習済みの重みを読み, 頼まれていれば足りない重みの名前を残す関数

        Parameters
        ----------
        model_cls: Any
            transformers のクラス
        place: str
            モデルの名前かディレクトリ
        **options: Any
            from_pretrained に渡す残りの引数

        Returns
        ----------
        model: Any
            読んだ transformers のモデル
        """
        if not self.find_missing:
            return model_cls.from_pretrained(place, **options)
        model, report = model_cls.from_pretrained(
            place, output_loading_info=True, **options
        )
        self.missing = sorted(report["missing_keys"])

        return model

    @staticmethod
    def legacy_weights(error: BaseException) -> bool:
        """
        読み込みのエラーが, 古い形式の重みを安全な読み方で開けなかった
        ためかを返す関数

        transformers 5 は pickle.UnpicklingError をそのまま出し, 4 は
        OSError に包んで出す (元の例外は __context__ に残る) ので, 例外の
        つながりをたどって探す

        Parameters
        ----------
        error: BaseException
            読み込みで出た例外

        Returns
        ----------
        legacy: bool
            つながりに pickle.UnpicklingError があれば True
        """
        pickle = importlib.import_module("pickle")
        seen: set = set()
        current: Optional[BaseException] = error
        legacy = False
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, pickle.UnpicklingError):
                legacy = True
                break
            current = current.__cause__ or current.__context__

        return legacy

    @staticmethod
    def converted_weights(
        model_name: str, local_files_only: bool
    ) -> tuple[Optional[str], str]:
        """
        Hub のボット (SFconvertbot) が safetensors に変換して PR に置いた
        重みのファイルを探す関数

        ネットワークを使ってよいときは, キャッシュにあっても Hub で確かめる
        (transformers の見分け方に, ボットが開いたことを足す). 手元だけの
        ときは, キャッシュの PR のうち model.safetensors を持つものが 1 つ
        だけなら使う (2 つ以上あると, どれがボットのものか分からないため).
        ボットに変換を頼むこと (第三者のリポジトリに PR を作らせること) は
        しない. 分けて保存した重みは扱わない

        Parameters
        ----------
        model_name: str
            モデルの名前 (保存場所の名前)
        local_files_only: bool
            手元のファイルだけを使うか

        Returns
        ----------
        found: tuple[Optional[str], str]
            変換した model.safetensors の場所 (見つからなければ None) と,
            見つからない理由の添え書き (画面に出す文. 無ければ空)
        """
        hub = importlib.import_module("huggingface_hub")
        constants = importlib.import_module("huggingface_hub.constants")
        pathlib = importlib.import_module("pathlib")

        # キャッシュの PR (refs/refs/pr/番号) のうち, 変換した重みを持つもの
        cached = []
        config = hub.try_to_load_from_cache(model_name, "config.json")
        if isinstance(config, str):
            folder = (pathlib.Path(config).parents[2] / "refs" / "refs"
                      / "pr")
            for item in sorted(folder.iterdir() if folder.is_dir() else []):
                found = hub.try_to_load_from_cache(
                    model_name, "model.safetensors",
                    revision=f"refs/pr/{item.name}"
                )
                if item.name.isdigit() and isinstance(found, str):
                    cached.append(str(pathlib.Path(found).resolve()))
        only = cached[0] if len(cached) == 1 else None
        hint = (
            "手元に変換した重みが 2 つ以上あり、どれを使うか決められ"
            "ません。ネットワークにつないだ状態で読み直してください。"
            if cached else
            "ネットワークにつないだ状態で一度読むと、Hub で変換した重み"
            "が手元に入ります。"
        )

        # 手元だけのときは, キャッシュの 1 つだけの変換した重みを使う
        if local_files_only or constants.HF_HUB_OFFLINE:
            return only, "" if only else hint

        # 今の main から作ったボットの PR を探す. つながらないときと Hub の
        # エラーは見つからないとする
        try:
            api = hub.HfApi()
            main = api.list_repo_commits(model_name)[0].commit_id
            for discussion in hub.get_repo_discussions(repo_id=model_name):
                if not (
                    discussion.is_pull_request
                    and discussion.status == "open"
                    and discussion.author == "SFconvertbot"
                    and discussion.title
                    == "Adding `safetensors` variant of this model"
                ):
                    continue
                commits = api.list_repo_commits(
                    model_name, revision=discussion.git_reference
                )
                if len(commits) > 1 and commits[1].commit_id == main:
                    path = hub.hf_hub_download(
                        model_name, "model.safetensors",
                        revision=discussion.git_reference
                    )
                    return str(pathlib.Path(path).resolve()), ""
        except Exception:
            # つながらなければ, 手元だけのときと同じくキャッシュの 1 つだけ
            # の変換した重みを使う
            if only:
                return only, ""
            return None, (
                "Hub に問い合わせられませんでした。ネットワークにつないだ"
                "状態で読み直してください。"
            )

        return None, ""

    def converted_model(
        self, model_cls: Any, model_name: str, revision: str,
        local_files_only: bool, options: dict, error: BaseException
    ) -> Any:
        """
        古い形式の重みしか無いモデルを, 変換した safetensors で読む関数

        main の設定のファイルと変換した重みを一時ディレクトリに並べ,
        そこから読む (PR の版には設定のファイルが無く, ネットワークが無い
        と版を指定して読めないため)

        Parameters
        ----------
        model_cls: Any
            transformers のクラス
        model_name: str
            モデルの名前
        revision: str
            モデルのリビジョン (main のときだけ変換した重みを探す)
        local_files_only: bool
            手元のファイルだけを使うか
        options: dict
            from_pretrained に渡す残りの引数
        error: BaseException
            最初の読み込みで出た例外 (見つからないときにつなぐ)

        Returns
        ----------
        model: Any
            読んだ transformers のモデル

        Raises
        ----------
        ValueError
            変換した重みが見つからない場合
        """
        hub = importlib.import_module("huggingface_hub")
        pathlib = importlib.import_module("pathlib")
        tempfile = importlib.import_module("tempfile")
        local = pathlib.Path(model_name).expanduser().is_dir()
        weights, hint = None, ""
        if revision == "main" and not local:
            weights, hint = self.converted_weights(
                model_name, local_files_only
            )
        if weights is None:
            raise ValueError(
                "このモデルの重みは古い形式の pytorch_model.bin しか無く、"
                "この PyTorch では安全に読めません。safetensors の重みを"
                f"用意してください。{hint}"
            ) from error

        # 設定のファイル (読めたものだけ) と変換した重みを並べて読む
        with tempfile.TemporaryDirectory() as place:
            folder = pathlib.Path(place)
            for name in ("config.json", "generation_config.json"):
                found = hub.try_to_load_from_cache(model_name, name)
                if isinstance(found, str):
                    (folder / name).symlink_to(pathlib.Path(found).resolve())
            (folder / "model.safetensors").symlink_to(weights)
            model = self.read_model(
                model_cls, str(folder), local_files_only=True,
                trust_remote_code=False, **options
            )

        # 読んだ重みのファイルを残し (学習のスクリプトが作り直した層を
        # 数えるときに同じファイルを見る), 消した一時ディレクトリを指す
        # モデルの名前を元に戻す
        self.weights_file = weights
        model.config._name_or_path = model_name
        if hasattr(model, "name_or_path"):
            model.name_or_path = model_name

        return model

    def encoder_outputs(
        self, name: str, source: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Any:
        """
        エンコーダーとデコーダーを持つモデルで, 同じ入力のエンコーダーの
        出力を使い回す関数

        生成の手順は 1 語ごとにモデル全体を呼ぶので, 使い回さないと毎回
        エンコーダーを計算し直す. 使い回すのは, 評価の状態で勾配を計算
        しないときに, 前の呼び出しと同じ入力とマスクの tensor (同じ版) を
        受け, エンコーダーの重みも書き換わっていないときだけ

        Parameters
        ----------
        name: str
            エンコーダーに渡す入力の名前 (input_ids, pixel_values,
            input_features など)
        source: torch.Tensor
            エンコーダーに渡す入力 (元の文の番号の並び, 画像, 音声の特徴の
            どれか)
        mask: Optional[torch.Tensor]
            入力の注意のマスク (無ければ None)

        Returns
        ----------
        outputs: Any
            エンコーダーの出力 (使い回せないときは None)
        """
        # 学習の間と勾配を計算するときは控えを捨てる. inference_mode の
        # tensor は版を持たないので控えない
        given = [source] + ([] if mask is None else [mask])
        if self.training or torch.is_grad_enabled() or (
            torch.is_inference_mode_enabled()
            or any(value.is_inference() for value in given)
        ):
            self.encoded = None
            return None

        # 入力の tensor とその版, エンコーダーの重みとバッファの版
        # (load_state_dict や copy_ で上がる) が全て同じなら使い回す
        encoder = self.model.get_encoder()
        key = (
            tuple(value._version for value in given),
            tuple(
                value._version for value in
                [*encoder.parameters(), *encoder.buffers()]
            )
        )
        cached = self.encoded
        if cached is not None and len(cached[0]) == len(given) and all(
            old is new for old, new in zip(cached[0], given)
        ) and cached[1] == key:
            return cached[2]
        options = {} if mask is None else {"attention_mask": mask}
        outputs = encoder(**{name: source}, **options)
        self.encoded = (given, key, outputs)

        return outputs

    def model_inputs(self, values: dict) -> dict:
        """
        forward の引数から, モデルに渡す入力だけを確かめて返す関数

        Parameters
        ----------
        values: dict
            forward の引数の名前から値 (つながっていなければ None)

        Returns
        ----------
        kwargs: dict
            渡した値だけの, 名前から値

        Raises
        ----------
        ValueError
            文か画像の部品で音声のモデルを読んだ場合と, 音声のモデルに
            受け取る名前 (input_values か input_features) の入力だけが
            つながっていない場合
        """
        # 音声のモデルを読んだ文か画像の部品は, 音声の部品への案内
        audio = {name: values.get(name)
                 for name in ("input_values", "input_features")}
        main = getattr(self.model, "main_input_name", None)
        if main in audio and not self.audio:
            raise ValueError(
                f"このモデルは音声を {main} で受け取るので、この部品では"
                "使えません。音声の部品を使ってください (本体は "
                "hf.AutoAudioModel、分類は hf.AutoModelForAudioClassification"
                "、刻みごとの分類は hf.AutoModelForAudioFrameClassification、"
                "文字起こしは hf.AutoModelForSpeechSeq2Seq か "
                "hf.AutoModelForCTC)。"
            )

        # 入力の名前の確認 (名前が違えば特徴の抽出も違うので, 付け替えずに
        # エラー)
        given = [key for key, value in audio.items() if value is not None]
        if main in audio and given != [main]:
            found = (
                f"{' と '.join(given)} がつながっています"
                if given else "どちらもつながっていません"
            )
            raise ValueError(
                f"このモデルは音声を {main} で受け取りますが、{found}。"
                "データの分析の段階で、同じモデルの特徴の抽出の手順が"
                f"書き出した {main} をつないでください。"
            )

        kwargs = {
            key: value for key, value in values.items() if value is not None
        }

        return kwargs

    def forward(
        self, input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        input_values: Optional[torch.Tensor] = None,
        input_features: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_attention_mask: Optional[torch.Tensor] = None
    ) -> Any:
        """
        単語の番号, 画像, 音声のどれかから, モデルの出力を求める関数

        エンコーダーとデコーダーを持つモデル (文から文, 画像から文, 音声から
        文) では, 文の側の番号の並びも受け取る

        Parameters
        ----------
        input_ids: Optional[torch.Tensor] = None
            単語の番号 (バッチ, 系列) の int64 (文のモデルの場合)
        attention_mask: Optional[torch.Tensor] = None
            注意のマスク (1 が使う位置), None の場合は全て使う
        token_type_ids: Optional[torch.Tensor] = None
            文の区別の番号, None の場合は渡さない
        pixel_values: Optional[torch.Tensor] = None
            画像 (バッチ, 3, 高さ, 幅) (画像のモデルの場合)
        input_values: Optional[torch.Tensor] = None
            波形 (バッチ, 標本の数) (wav2vec 2.0 などの音声のモデルの場合)
        input_features: Optional[torch.Tensor] = None
            メルスペクトログラム (バッチ, メルの数, フレームの数) (Whisper
            などの音声のモデルの場合)
        decoder_input_ids: Optional[torch.Tensor] = None
            文の側に渡す番号の並び (バッチ, 系列) (文から文, 画像から文,
            音声から文へのモデルの場合)
        decoder_attention_mask: Optional[torch.Tensor] = None
            文の側の注意のマスク, None の場合は渡さない

        Returns
        ----------
        outputs: Any
            transformers のモデルの出力 (last_hidden_state などを持つ)

        Raises
        ----------
        ValueError
            文か画像の部品で音声のモデルを読んだ場合と, 音声のモデルに
            受け取る名前 (input_values か input_features) の入力だけが
            つながっていない場合
        LayerError
            選んだ番号の層を使えない場合
        """
        # 渡した値だけをキーワードで受け渡し
        kwargs = self.model_inputs({
            "input_ids": input_ids, "attention_mask": attention_mask,
            "token_type_ids": token_type_ids, "pixel_values": pixel_values,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "input_values": input_values, "input_features": input_features
        })

        # エンコーダーとデコーダーを持つモデルでは, エンコーダーに渡す入力
        # (元の文の番号の並び, 画像, 音声の特徴のどれか) が 1 つのとき,
        # 控えた出力の使い回し
        sources = [
            key for key in (
                "input_ids", "pixel_values", "input_values", "input_features"
            )
            if key in kwargs
        ]
        if self.seq2seq and len(sources) == 1 and (
            decoder_input_ids is not None
        ):
            encoded = self.encoder_outputs(
                sources[0], kwargs[sources[0]], attention_mask
            )
            if encoded is not None:
                kwargs.pop(sources[0])
                kwargs["encoder_outputs"] = encoded
        outputs = (
            self.model(**kwargs) if self.layer is None
            else self.run_layer(kwargs)
        )

        # 途中の層は, 選ぶときに並べ替えてある
        if self.channels_last and (
            self.layer is None or self.layer == self.place["last"]
        ):
            self.move_channels(outputs)

        return outputs


# 画像の位置ごとの特徴を, どの画像のモデルからも同じ形で取り出す部品
class ImageFeatures(nn.Module):
    # 勾配の要らない計算で 1 回に渡す, 画像の画素の数の合計. 縦横 224 画素なら 32
    # 枚, 518 画素なら 5 枚. これより減らすと, 小さい画像の計算が遅くなる
    most = 32 * 224 * 224

    def __init__(
        self, model_name: str, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False,
        layer: Optional[int] = None, resize: bool = False
    ):
        # 親クラスのコンストラクタを呼び出す
        super(ImageFeatures, self).__init__()

        # 画像のモデルの本体を読み込む. 配布元の重みに無い層は乱数のままなの
        # で, 公開の特徴として使えない. 画像の一部を隠す学習だけで使う値は除く
        self.body = HuggingFaceModel(
            "AutoVisionModel", model_name, pretrained, revision,
            local_files_only, find_missing=True, layer=layer
        )
        fresh = [name for name in self.body.missing if "mask" not in name]
        refuse_fresh(
            model_name, [name for name in fresh if "pooler" not in name]
        )

        # 半分の精度で配られた重みもあるので, 後ろの層の精度にそろえる
        self.body.float()

        # 0 から 1 の RGB から, モデルが学習したときの値への直し方と, 画像全体
        # の特徴を最後の層 (pooler) から取るか. 推論のときも同じ計算になるよう
        # に, 重みと一緒に保存する
        color, base, self.size = self.color_rule(
            model_name, revision, local_files_only
        )
        self.register_buffer("color", color)
        self.register_buffer("base", base)
        self.register_buffer("pooled", torch.tensor(not fresh))
        self.model_name, self.resize = model_name, resize

        # 1 つの位置にまとめる画素の数 (縦と横. 決まっていないモデルは None).
        # 段を重ねて縦横を半分ずつにするモデルは, 段の分も掛ける
        config = self.body.model.config
        step = getattr(config, "patch_stride", None) or getattr(
            config, "patch_size", None
        )
        step = [step, step] if isinstance(step, int) else step
        stages = getattr(config, "depths", None)
        steps = [] if not isinstance(step, (list, tuple)) or (
            len(step) != 2
        ) else [step]
        if steps and isinstance(stages, (list, tuple)):
            steps.insert(0, [side * 2 ** (len(stages) - 1) for side in step])
        self.patch = tuple(step) if steps else None
        self.unit = next((tuple(item) for item in steps if not any(
            whole % side for whole, side in zip(self.size, item)
        )), None)

    @staticmethod
    def color_rule(
        model_name: str, revision: str, local_files_only: bool
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        """
        モデルに付いている前処理が, 画像の値をどう直すかを調べる関数

        平均と標準偏差の書き方や色の順はモデルごとに違うので, 前処理の設定は
        読まずに, 単色の画像を通した結果から求める

        Parameters
        ----------
        model_name: str
            モデルの名前かディレクトリ
        revision: str
            モデルのリビジョン
        local_files_only: bool
            手元のファイルだけを使うか

        Returns
        ----------
        color: torch.Tensor
            0 から 1 の RGB に掛ける (3, 3) の値
        base: torch.Tensor
            掛けた後に足す, チャンネルごとの値
        size: tuple[int, int]
            前処理が作る画像の高さと幅

        Raises
        ----------
        ValueError
            前処理の記録を読めない場合と, 色ごとの掛け算と足し算だけでは同じ
            値を作れない前処理の場合
        """
        numpy = importlib.import_module("numpy")
        transformers = importlib.import_module("transformers")
        try:
            processor = transformers.AutoImageProcessor.from_pretrained(
                model_name, revision=revision, trust_remote_code=False,
                local_files_only=local_files_only
            )
        except Exception as error:
            raise ValueError(
                f"{model_name} の画像の前処理の設定 (preprocessor_config.json) "
                "を読めません。値をどう直して渡せばよいか分からないので、この"
                "部品では使えません。"
            ) from error

        # 黒, 赤, 緑, 青と, 確認に使う色. 余白を足す前処理もあるので, 画像の
        # 真ん中を見る. パラメータ数だけを数えるとき (meta デバイス) も計算する
        paints = [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255],
                  [51, 102, 204]]
        seen = []
        with torch.device("cpu"):
            for paint in paints:
                picture = numpy.full((64, 64, 3), paint, dtype=numpy.uint8)
                values = processor(images=picture, return_tensors="pt")[
                    "pixel_values"
                ]
                if values.ndim != 4 or values.shape[1] != 3:
                    raise ValueError(
                        f"{model_name} は、画像を (件数, 3, 高さ, 幅) の形で受"
                        "け取らないので、この部品では使えません。"
                    )
                height, width = values.shape[2:]
                seen.append(values[0, :, height // 2, width // 2].float())
            base = seen[0]
            color = torch.stack([value - base for value in seen[1:4]], dim=1)
            mixed = color @ (torch.tensor(paints[4]) / 255.0) + base
        if not torch.allclose(mixed, seen[4], atol=1e-3):
            raise ValueError(
                f"{model_name} の画像の前処理は、色ごとの掛け算と足し算だけでは"
                "同じ値を作れないので、この部品では使えません。"
            )

        return color, base, (height, width)

    def check_image(self, image: torch.Tensor) -> None:
        """
        画像の形, 値の範囲, 大きさが, モデルに渡せるものかを確認する関数

        間違えて渡しても, モデルは止まらずに違う特徴を返すため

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
            モデルに渡せない画像の場合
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
                f"{low:.4g} から {high:.4g})。平均と標準偏差はこの部品の中で合わ"
                "せるので、データの分析の「画素の正規化」と「学習済みのモデルの画像"
                "の前処理」は使いません。計算で作った画像は、0 から 1 に収めて"
                "から渡してください。"
            )
        height, width = image.shape[2:]
        if self.resize:
            return
        if self.unit is not None and (
            height % self.unit[0] or width % self.unit[1]
            or not height or not width
        ):
            nearest = " x ".join(
                str(max(round(side / unit), 1) * unit)
                for side, unit in zip((height, width), self.unit)
            )
            raise ValueError(
                f"{self.model_name} には、高さが {self.unit[0]} の倍数、幅が "
                f"{self.unit[1]} の倍数の画像を渡してください (渡した画像は "
                f"{height} x {width})。余った端は、使われずに捨てられます。デー"
                f"タの分析の「画像のリサイズ」で {nearest} などにそろえてくださ"
                f"い。このモデルが学習したときの前処理は {self.size[0]} x "
                f"{self.size[1]} にします。"
            )

    def forward(self, image: torch.Tensor) -> dict:
        """
        0 から 1 の RGB の画像から, 位置ごとの特徴と, 画像全体の特徴を求める
        関数

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅). 値は 0 から 1. resize を選ぶと, 高さと幅
            は何でもよい

        Returns
        ----------
        found: dict
            features (件数, 位置, 特徴) と summary (件数, 特徴). 位置は左上から
            右へ, 上の行から順に並べる. 画像の位置に当たらない, 先頭の印 (CLS
            など) は features に入れない

        Raises
        ----------
        ValueError
            モデルに渡せない画像の場合と, 特徴が画像の位置ごとに並ばないモデ
            ルの場合
        """
        self.check_image(image)
        height, width = self.size if self.resize else image.shape[2:]
        found = in_groups(self.seen, image, height * width, is_learned(self),
                          self.most)

        return found

    def layer_summaries(self, image: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        0 から 1 の RGB の画像から, 全ての層の画像全体の特徴を, モデルを 1 回だけ計算して求める関数

        どの番号の値も, その番号を layer に書いた部品の summary と同じになる

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅). 値は 0 から 1

        Returns
        ----------
        found: dict[int, torch.Tensor]
            選べる番号の全てから, (件数, 特徴) の値への辞書 (番号の順)

        Raises
        ----------
        ValueError
            forward と同じ場合
        LayerError
            途中の層を選べないモデルの場合
        """
        self.check_image(image)
        height, width = self.size if self.resize else image.shape[2:]
        found = in_groups(
            lambda part: self.seen(part, every=True), image, height * width,
            is_learned(self), self.most
        )

        return found

    def seen(self, image: torch.Tensor, every: bool = False) -> dict:
        """
        確認の済んだ画像から, 位置ごとの特徴と, 画像全体の特徴を求める関数

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅). 値は 0 から 1
        every: bool = False
            全ての層の summary を求めるか

        Returns
        ----------
        found: dict
            features (件数, 位置, 特徴) と summary (件数, 特徴). every なら, 層の
            番号から summary への辞書

        Raises
        ----------
        ValueError
            モデルに渡せない大きさの画像の場合と, 特徴が画像の位置ごとに並ば
            ないモデルの場合
        """
        if self.resize and tuple(image.shape[2:]) != self.size:
            image = self.fitted(image)
        values = torch.einsum("cd,bdhw->bchw", self.color, image)
        values = values + self.base[:, None, None]
        height, width = image.shape[2:]
        run = self.body.every_layer if every else self.body
        try:
            outputs = run(pixel_values=values)
        except LayerError:
            # 番号の間違いは, 画像の大きさの案内に書き換えない
            raise
        except (AssertionError, RuntimeError, ValueError) as error:
            # 決まった大きさの画像だけを受け取るモデル
            if (height, width) == self.size:
                raise
            raise ValueError(
                f"{self.model_name} は {height} x {width} の画像を計算できませ"
                "んでした。データの分析の「画像のリサイズ」で、このモデルが学習"
                f"したときの {self.size[0]} x {self.size[1]} にそろえてくださ"
                "い。"
            ) from error

        found = {
            number: self.gathered(output, height, width)["summary"]
            for number, output in outputs.items()
        } if every else self.gathered(outputs, height, width)

        return found

    def gathered(self, outputs: Any, height: int, width: int) -> dict:
        """
        モデルの出力から, 位置ごとの特徴と, 画像全体の特徴を取り出す関数

        Parameters
        ----------
        outputs: Any
            モデルか, 選んだ層の出力
        height: int
            渡した画像の高さ
        width: int
            渡した画像の幅

        Returns
        ----------
        found: dict
            features (件数, 位置, 特徴) と summary (件数, 特徴)

        Raises
        ----------
        ValueError
            特徴が画像の位置ごとに並ばないモデルの場合
        """
        # 位置ごとの特徴. 縦横に並べて返すモデルは 1 列に並べ直す
        hidden, first = outputs.last_hidden_state, None
        if hidden.ndim == 4:
            features = hidden.flatten(2).transpose(1, 2)
        else:
            extra = self.extra_tokens(hidden, height, width)
            features = hidden[:, extra:]
            first = hidden[:, 0] if extra else None

        # 画像全体の特徴. モデルがまとめた値, 先頭の印, 位置の平均の順に選ぶ
        # (途中の層を選ぶと, 最後の層からまとめた値は None になっている)
        summary = getattr(outputs, "pooler_output", None)
        if summary is None or not self.pooled:
            summary = features.mean(dim=1) if first is None else first
        found = {"features": features, "summary": summary.flatten(1)}

        return found

    def fitted(self, image: torch.Tensor) -> torch.Tensor:
        """
        画像を, モデルが学習した大きさに変える関数

        多くのモデルに付いている前処理と同じ, 3 次の補間を使う. 縮めるときは,
        細かい模様が別の模様にならないように, 周りの画素も混ぜる (antialias).
        補間で 0 から 1 を超えた分は, 画像のファイルを作るときと同じように切る

        Parameters
        ----------
        image: torch.Tensor
            画像 (件数, 3, 高さ, 幅)

        Returns
        ----------
        image: torch.Tensor
            大きさを変えた画像. 画像までの微分も届く
        """
        image = nn.functional.interpolate(
            image, self.size, mode="bicubic", align_corners=False,
            antialias=True
        ).clamp(0.0, 1.0)

        return image

    def extra_tokens(
        self, hidden: torch.Tensor, height: int, width: int
    ) -> int:
        """
        1 列に並んだ特徴の先頭にある, 画像の位置に当たらない値の数を返す関数

        Parameters
        ----------
        hidden: torch.Tensor
            モデルの最後の層の特徴
        height: int
            画像の高さ
        width: int
            画像の幅

        Returns
        ----------
        extra: int
            先頭の印 (CLS と register) の数

        Raises
        ----------
        ValueError
            特徴の数が, 画像の位置の数と合わない場合
        """
        # 段を重ねるモデルは, 縦横を半分にした位置の数だけを返す. 印は多くて
        # も 16 個とみなす (後ろに別の目的の値を何十個も並べるモデルを除く)
        count = hidden.shape[1] if hidden.ndim == 3 else 0
        if self.patch is not None and count:
            rows, columns = height // self.patch[0], width // self.patch[1]
            if 0 <= count - rows * columns <= 16:
                return count - rows * columns
            if any(count == (rows >> depth) * (columns >> depth)
                   for depth in range(1, 6)):
                return 0
        raise ValueError(
            f"{self.model_name} の特徴は、画像の位置ごとに 1 つずつ並んでいない"
            f"ので、この部品では使えません (特徴の形は {list(hidden.shape)})。"
        )


# 音の刻みごとの特徴を, どの音のモデルからも同じ形で取り出す部品
class AudioFeatures(nn.Module):
    # 勾配の要らない計算で 1 回に渡す, 音の標本の数の合計. 16 kHz の音なら 8 秒分.
    # 波形に近い層は, 標本の 5 分の 1 ほどの刻みごとに 512 の特徴を持つので, 使う
    # メモリは音の長さに比例する. これより増やしても, GPU でも CPU でもほぼ速くな
    # らない
    most = 8 * 16000

    def __init__(
        self, model_name: str, sampling_rate: int, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False,
        layer: Optional[int] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(AudioFeatures, self).__init__()

        # モデルに付いている特徴抽出器. 波形の大きさのそろえ方やメルスペクトロ
        # グラムの作り方はモデルごとに違うので, 配布元のものをそのまま使う.
        # 周波数の違う音は重みを読む前に止める
        self.model_name, self.rate = model_name, sampling_rate
        self.extractor = self.read_extractor(revision, local_files_only)

        # 音のモデルの本体を読み込む. 配布元の重みに無い層は乱数のままなので,
        # 公開の特徴として使えない. 音の一部を隠す学習だけで使う値は除く
        self.body = HuggingFaceModel(
            "AutoAudioModel", model_name, pretrained, revision,
            local_files_only, find_missing=True, layer=layer
        )
        refuse_fresh(model_name, [
            name for name in self.body.missing if "mask" not in name
        ])

        # 半分の精度で配られた重みもあるので, 特徴抽出器の値の精度にそろえる
        self.body.float()
        self.main = getattr(self.body.model, "main_input_name", None)
        if self.main not in ("input_values", "input_features"):
            raise ValueError(
                f"{model_name} は波形やメルスペクトログラムだけからは特徴を計"
                "算できないので、この部品では使えません。HuBERT や wav2vec 2.0 "
                "などの音のモデルを選んでください。"
            )

        # LoRA などで学ぶときに, 音の一部をでたらめに隠す設定を外す. 隠した所に
        # 入れる値は配布元の重みに無いことがあり, 短い音では計算も止まる
        config = self.body.model.config
        if getattr(config, "apply_spec_augment", False):
            config.apply_spec_augment = False
        self.limit = self.fixed_length()

    def read_extractor(self, revision: str, local_files_only: bool) -> Any:
        """
        モデルに付いている特徴抽出器を読み, 音の周波数が合うかを確認する関数

        Parameters
        ----------
        revision: str
            モデルのリビジョン
        local_files_only: bool
            手元のファイルだけを使うか

        Returns
        ----------
        extractor: Any
            transformers の特徴抽出器

        Raises
        ----------
        ValueError
            特徴抽出器を読めない場合と, 渡す音の周波数が, モデルが学習したとき
            の周波数と違う場合
        """
        transformers = importlib.import_module("transformers")
        # 名前の間違いと接続の失敗は, 先にモデルの設定を読んで見分ける. 特徴抽
        # 出器は, 接続できないときも, 設定が無いときと同じ文で伝えるため
        transformers.AutoConfig.from_pretrained(
            self.model_name, revision=revision, trust_remote_code=False,
            local_files_only=local_files_only
        )
        try:
            extractor = transformers.AutoFeatureExtractor.from_pretrained(
                self.model_name, revision=revision, trust_remote_code=False,
                local_files_only=local_files_only
            )
            wanted = int(extractor.sampling_rate)
        except Exception as error:
            raise ValueError(
                f"{self.model_name} の音の特徴抽出の設定 "
                "(preprocessor_config.json) を読めません。音をどう直して渡せば"
                "よいか分からないので、この部品では使えません。"
            ) from error
        if wanted != self.rate:
            raise ValueError(
                f"{self.model_name} は {wanted:,} Hz の音で学習したモデルなの"
                f"で、{self.rate:,} Hz の音を渡すと、違う高さと速さの音として読"
                "みます。データの分析の「リサンプリング」で "
                f"{wanted:,} Hz にそろえてください。"
            )

        return extractor

    def extracted(self, wave: torch.Tensor) -> torch.Tensor:
        """
        波形を特徴抽出器に通し, モデルに渡す値にする関数

        Parameters
        ----------
        wave: torch.Tensor
            波形 (件数, 標本の数)

        Returns
        ----------
        values: torch.Tensor
            同じデバイスに置いた, 波形かメルスペクトログラム
        """
        rows = [row.numpy() for row in wave.detach().float().cpu()]
        values = self.extractor(
            rows, sampling_rate=self.rate, return_tensors="pt"
        )[self.main].to(wave.device)

        return values

    def fixed_length(self) -> Optional[int]:
        """
        特徴抽出器が, どの音も同じ長さにそろえる標本の数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        limit: Optional[int]
            標本の数. 渡した音の長さのまま計算するモデルは None

        Raises
        ----------
        ValueError
            そろえる長さが分からないか, 長い音の後ろを切るモデルの場合
        """
        # 1 秒と 2 秒の音で比べる. パラメータ数だけを数えるとき (meta デバイス)
        # も計算する
        with torch.device("cpu"):
            short, long = (
                self.extracted(torch.zeros(1, seconds * self.rate)).shape
                for seconds in (1, 2)
            )
        limit = getattr(self.extractor, "n_samples", None)
        if short != long:
            limit = None
        elif limit is None:
            raise ValueError(
                f"{self.model_name} はどの音も決まった長さに切るか、無音を足し"
                "てから読むモデルで、特徴が音の刻みごとに並ばないので、この部品"
                "では使えません。HuBERT や wav2vec 2.0 などの音のモデルを選んで"
                "ください。"
            )

        return limit

    def checked(self, audio: torch.Tensor) -> torch.Tensor:
        """
        音の形, 値の範囲, 長さが, モデルに渡せるものかを確認する関数

        間違えて渡しても, モデルは止まらずに違う特徴を返すため

        Parameters
        ----------
        audio: torch.Tensor
            波形 (件数, 標本の数) か (件数, 1, 標本の数)

        Returns
        ----------
        wave: torch.Tensor
            波形 (件数, 標本の数)

        Raises
        ----------
        ValueError
            モデルに渡せない音の場合
        """
        shape = " x ".join(str(side) for side in audio.shape)
        wave = audio.squeeze(1) if audio.ndim == 3 else audio
        if wave.ndim != 2 or not wave.numel():
            raise ValueError(
                "音は (件数, 標本の数) か (件数, 1, 標本の数) の波形で渡してく"
                f"ださい (渡した値は {shape})。ステレオの音は、データの分析の"
                "「チャンネル数の統一」で 1 つにまとめます。"
            )

        # 数でない値 (nan) も止める. 割れる手前の音は周波数を変えると 1 を少し
        # 超えるので, その分は見逃す
        low, high = (float(side) for side in wave.detach().aminmax())
        if not wave.is_floating_point() or not (low >= -1.5 and high <= 1.5):
            raise ValueError(
                "音の波形は -1 から 1 の小数で渡してください (渡した値は "
                f"{low:.4g} から {high:.4g})。音の大きさのそろえ方とメルスペク"
                "トログラムへの変換はこの部品の中で行うので、データの分析の"
                "「学習済みのモデルの特徴の抽出」は使いません。"
            )
        if self.limit is not None and wave.shape[1] > self.limit:
            raise ValueError(
                f"{self.model_name} が一度に読めるのは "
                f"{self.limit / self.rate:g} 秒までです (渡した音は "
                f"{wave.shape[1] / self.rate:.1f} 秒)。それより後ろは黙って捨て"
                "られるので、データの分析の「長さの統一」で短くしてください。"
            )

        # 特徴抽出器は NumPy で計算するので, 勾配が途切れる
        if torch.is_grad_enabled() and wave.requires_grad:
            raise ValueError(
                "この部品は、学ぶモデルが作った音や、学ぶ値で変えた音を受け取れ"
                "ません。音から特徴までの計算で、学習に使う勾配が途切れます。"
            )

        return wave

    def forward(self, audio: torch.Tensor) -> dict:
        """
        波形から, 刻みごとの特徴と, 音全体の特徴を求める関数

        Parameters
        ----------
        audio: torch.Tensor
            波形 (件数, 標本の数) か (件数, 1, 標本の数). 値は -1 から 1

        Returns
        ----------
        found: dict
            features (件数, 刻み, 特徴) と summary (件数, 特徴. 刻みの平均). 特
            徴抽出器が後ろに足した無音の刻みは入れない

        Raises
        ----------
        ValueError
            モデルに渡せない音の場合と, 特徴が音の刻みごとに並ばないモデルの場
            合
        """
        # 特徴抽出器が無音を足してそろえるモデルでは, そろえた後の長さで分ける
        wave = self.checked(audio)
        found = in_groups(self.heard, wave, self.limit or wave.shape[1],
                          is_learned(self), self.most)

        return found

    def layer_summaries(self, audio: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        波形から, 全ての層の音全体の特徴を, モデルを 1 回だけ計算して求める関数

        どの番号の値も, その番号を layer に書いた部品の summary と同じになる

        Parameters
        ----------
        audio: torch.Tensor
            波形 (件数, 標本の数) か (件数, 1, 標本の数). 値は -1 から 1

        Returns
        ----------
        found: dict[int, torch.Tensor]
            選べる番号の全てから, (件数, 特徴) の値への辞書 (番号の順)

        Raises
        ----------
        ValueError
            forward と同じ場合
        LayerError
            途中の層を選べないモデルの場合
        """
        wave = self.checked(audio)
        found = in_groups(
            lambda part: self.heard(part, every=True), wave,
            self.limit or wave.shape[1], is_learned(self), self.most
        )

        return found

    def heard(self, wave: torch.Tensor, every: bool = False) -> dict:
        """
        確認の済んだ波形から, 刻みごとの特徴と, 音全体の特徴を求める関数

        Parameters
        ----------
        wave: torch.Tensor
            波形 (件数, 標本の数)
        every: bool = False
            全ての層の summary を求めるか

        Returns
        ----------
        found: dict
            features (件数, 刻み, 特徴) と summary (件数, 特徴). every なら, 層の
            番号から summary への辞書

        Raises
        ----------
        ValueError
            音が短すぎる場合と, 特徴が音の刻みごとに並ばないモデルの場合
        """
        length = wave.shape[1]
        run = self.body.every_layer if every else self.body
        try:
            outputs = run(**{self.main: self.extracted(wave)})
        except LayerError:
            # 番号の間違いは, 音の長さの案内に書き換えない
            raise
        except (RuntimeError, ValueError) as error:
            # 0.1 秒より短い音は, 層を重ねる途中で刻みが無くなることがある
            if length >= self.rate // 10:
                raise
            raise ValueError(
                f"{self.model_name} は {length:,} 個の標本 "
                f"({length / self.rate:.3f} 秒) の音を計算できませんでした。短す"
                "ぎるので、0.1 秒より長い音を渡してください。"
            ) from error
        found = {
            number: self.gathered(output, length)["summary"]
            for number, output in outputs.items()
        } if every else self.gathered(outputs, length)

        return found

    def gathered(self, outputs: Any, length: int) -> dict:
        """
        モデルの出力から, 刻みごとの特徴と, 音全体の特徴を取り出す関数

        Parameters
        ----------
        outputs: Any
            モデルか, 選んだ層の出力
        length: int
            渡した波形の標本の数

        Returns
        ----------
        found: dict
            features (件数, 刻み, 特徴) と summary (件数, 特徴)

        Raises
        ----------
        ValueError
            特徴が音の刻みごとに並ばないモデルの場合
        """
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None or hidden.ndim != 3:
            raise ValueError(
                f"{self.model_name} の特徴は、音の刻みごとに 1 つずつ並んでいな"
                "いので、この部品では使えません。"
            )

        # 無音を足した長さから, 渡した音に当たる刻みだけを残す (端数は切り上げ)
        count = hidden.shape[1]
        if self.limit is not None:
            count = -(-length * count // self.limit)
        features = hidden[:, :count]
        found = {"features": features, "summary": features.mean(dim=1)}

        return found


# 文 1 つを 1 つの数の並びにまとめる特徴を, どの文のモデルからも同じ形で取り出す
# 部品
class TextFeatures(nn.Module):
    # まとめ方. 番号を重みと一緒に保存する
    WAYS = ("mean", "cls", "max", "lasttoken")

    def __init__(
        self, model_name: str, pretrained: bool = True,
        revision: str = "main", local_files_only: bool = False,
        layer: Optional[int] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(TextFeatures, self).__init__()

        # 文のまとめ方は, 配布元の設定に従う. 使えないモデルは, 重みを読む前に
        # 止める. 推論のときも同じ計算になるように, 重みと一緒に保存する
        self.model_name = model_name
        way = self.read_way(revision, local_files_only, layer is not None)
        self.register_buffer("way", torch.tensor(self.WAYS.index(way)))

        # 文のモデルの本体を読み込む. 配布元の重みに無い層は乱数のままなので,
        # 公開の特徴として使えない. ここで使わない最後の層 (pooler) は除く
        self.body = HuggingFaceModel(
            "AutoTextModel", model_name, pretrained, revision,
            local_files_only, find_missing=True, layer=layer
        )
        refuse_fresh(model_name, [
            name for name in self.body.missing if "pooler" not in name
        ])

        # 半分の精度で配られた重みもあるので, 後ろの層の精度にそろえる
        self.body.float()
        if getattr(self.body.model, "main_input_name", "") != "input_ids":
            raise ValueError(
                f"{model_name} は文を読むモデルではないので、この部品では使えま"
                "せん。sentence-transformers/paraphrase-multilingual-MiniLM-L12-"
                "v2 のような文のモデルを選んでください。"
            )
        self.words, self.limit = self.sizes_of(self.body.model)

    def read_way(
        self, revision: str, local_files_only: bool, picked: bool
    ) -> str:
        """
        文 1 つを 1 つの数の並びにまとめる方法を, 配布元の設定から決める関数

        まとめ方はモデルごとに違い, 違う方法でまとめても止まらずに別の値になる

        Parameters
        ----------
        revision: str
            モデルのリビジョン
        local_files_only: bool
            手元のファイルだけを使うか
        picked: bool
            使う層を番号で選んでいるか

        Returns
        ----------
        way: str
            mean (単語の平均), cls (先頭の印), max (単語ごとの最大), lasttoken
            (最後の単語). まとめ方を書いていないモデルは mean

        Raises
        ----------
        ValueError
            画像と文を比べるモデルの場合と, 層の番号を選ばずに, まとめた後に別
            の層を通すモデルを使う場合と, この部品で計算できないまとめ方の場合
        """
        # 名前の間違いと接続の失敗は, 先にモデルの設定を読んで見分ける
        transformers = importlib.import_module("transformers")
        config = transformers.AutoConfig.from_pretrained(
            self.model_name, revision=revision, trust_remote_code=False,
            local_files_only=local_files_only
        )
        if hasattr(config, "vision_config"):
            raise ValueError(
                f"{self.model_name} は画像と文を比べるモデルなので、この部品では"
                "使えません。文だけを読むモデルを選んでください。"
            )

        # 部品の並び. まとめた後に別の層を通すモデルは, その層が無いと配布元と
        # 違う値になる. 長さを 1 にそろえる段 (Normalize) は, 式の側で書ける
        # ので飛ばす
        steps = self.read_setting(
            "modules.json", revision, local_files_only
        ) or []
        kinds = [str(step.get("type")).split(".")[-1] for step in steps]
        cut = kinds.index("Pooling") + 1 if "Pooling" in kinds else len(kinds)
        before, after = (
            [kind for kind in part
             if kind not in ("Transformer", "Pooling", "Normalize")]
            for part in (kinds[:cut], kinds[cut:])
        )
        other = (
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 のよう"
            "な別の文のモデルを選んでください。"
        )
        if before:
            raise ValueError(
                f"{self.model_name} は、{before[0]} という部品で文を読むモデルな"
                f"ので、この部品では使えません。{other}"
            )

        # まとめた後の層は, 最後の層の値を受け取るように学習されている. 番号で選
        # んだときに欲しいのはその層の値なので, 後の層を通さなくてよい
        if after and not picked:
            raise ValueError(
                f"{self.model_name} は、文をまとめた後に {after[0]} という層を"
                "通すモデルなので、配布元と同じ特徴を計算できません。その層を通"
                "す前の特徴でよければ、layer に層の番号を書くと使えます。配布元"
                f"と同じ特徴が要るなら、{other}"
            )
        if "Pooling" not in kinds:
            return "mean"

        # 新しい設定は pooling_mode に名前を, 前からの設定は名前ごとに true か
        # false を書く
        setting = self.read_setting(
            "1_Pooling/config.json", revision, local_files_only
        ) or {}
        written = setting.get("pooling_mode")
        ways = [written] if isinstance(written, str) else list(written or [])
        if written is None:
            ways = [
                key.removeprefix("pooling_mode_").removesuffix("_tokens")
                .removesuffix("_token") for key, used in setting.items()
                if key.startswith("pooling_mode_") and used is True
            ]
        if len(ways) != 1 or ways[0] not in self.WAYS:
            raise ValueError(
                f"{self.model_name} の文のまとめ方 "
                f"({'、'.join(map(str, ways)) or '記載なし'}) は、この部品では計"
                "算できません。使えるのは、単語の平均、先頭の印、単語ごとの最大"
                "、最後の単語のどれか 1 つでまとめるモデルです。"
            )

        return ways[0]

    def read_setting(
        self, name: str, revision: str, local_files_only: bool
    ) -> Any:
        """
        配布元の設定のファイルを読む関数

        Parameters
        ----------
        name: str
            ファイルの名前
        revision: str
            モデルのリビジョン
        local_files_only: bool
            手元のファイルだけを使うか

        Returns
        ----------
        setting: Any
            JSON の中身 (配布元に無いファイルなら None)

        Raises
        ----------
        ValueError
            配布元にあるかどうかを確認できない場合
        """
        place = importlib.import_module("pathlib").Path(
            self.model_name
        ).expanduser()
        if place.is_dir():
            found = place / name if (place / name).is_file() else None
        else:
            hub = importlib.import_module("huggingface_hub")
            errors = importlib.import_module("huggingface_hub.errors")

            # 配布元に無いと前に確かめたファイルでは, 文字でない印が返る
            found = hub.try_to_load_from_cache(
                self.model_name, name, revision=revision
            )
            if found is None:
                try:
                    found = hub.hf_hub_download(
                        self.model_name, name, revision=revision,
                        local_files_only=local_files_only
                    )
                except errors.EntryNotFoundError as error:
                    # 接続できないときのエラーも, この種類に入る
                    if isinstance(error, errors.LocalEntryNotFoundError):
                        raise ValueError(
                            f"{self.model_name} の文のまとめ方の設定 ({name}) が"
                            "配布元にあるかを確認できません。まとめ方が分からな"
                            "いまま計算すると、別の値になります。ネットワークに"
                            "つながる所で、1 度組み立ててください。"
                        ) from error
            elif not isinstance(found, str):
                found = None
        if found is None:
            return None
        text = importlib.import_module("pathlib").Path(found).read_text(
            encoding="utf-8"
        )
        setting = importlib.import_module("json").loads(text)

        return setting

    @staticmethod
    def sizes_of(model: Any) -> tuple[int, Optional[int]]:
        """
        モデルが読める番号の種類の数と, 1 つの文の長さの上限を返す関数

        範囲の外の番号を渡すと, GPU では原因の分からないエラーで止まるため

        Parameters
        ----------
        model: Any
            transformers のモデル

        Returns
        ----------
        words: int
            番号の種類の数
        limit: Optional[int]
            長さの上限 (位置の表を持たないモデルは None)
        """
        words = model.get_input_embeddings().num_embeddings

        # 位置の番号を途中から数え始めるモデル (RoBERTa など) は, その分だけ短い
        limit = None
        for name, layer in model.named_modules():
            if name.endswith("position_embeddings") and hasattr(
                layer, "num_embeddings"
            ):
                skipped = -1 if layer.padding_idx is None else (
                    layer.padding_idx
                )
                limit = layer.num_embeddings - skipped - 1

        return words, limit

    def check_text(self, text: torch.Tensor) -> None:
        """
        文の番号の形と範囲が, モデルに渡せるものかを確認する関数

        Parameters
        ----------
        text: torch.Tensor
            文の番号

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            モデルに渡せない値の場合
        """
        shape = " x ".join(str(side) for side in text.shape)
        step = (
            "データの分析の「学習済みのモデルの tokenizer でトークン化」の"
            f"手順で、学習済みのモデルに {self.model_name} を選ぶと、この部品に"
            "渡せる値になります。"
        )
        whole = not (text.is_floating_point() or text.is_complex())
        if text.ndim != 3 or text.shape[1] != 2 or not whole:
            raise ValueError(
                "文は、番号とマスクを並べた整数の値 (件数, 2, 長さ) で渡してく"
                f"ださい (渡した値は {shape} の "
                f"{str(text.dtype).removeprefix('torch.')})。{step}"
            )
        if not text.numel():
            return
        low, high = (int(side) for side in text[:, 0].aminmax())
        least, most = (int(side) for side in text[:, 1].aminmax())
        if low < 0 or high >= self.words or least < 0 or most > 1:
            raise ValueError(
                f"{self.model_name} が読めるのは、0 から {self.words - 1:,} まで"
                f"の番号と、0 か 1 のマスクです (渡した番号は {low:,} から "
                f"{high:,}、マスクは {least} から {most})。別のモデルの区切り方"
                f"で番号にした文は読めません。{step}"
            )
        if self.limit is not None and text.shape[2] > self.limit:
            raise ValueError(
                f"{self.model_name} が一度に読めるのは、{self.limit:,} 個の番号"
                f"までです (渡した文は {text.shape[2]:,} 個)。データの分析の"
                "「学習済みのモデルの tokenizer でトークン化」の「並びの長さ」を "
                f"{self.limit:,} 以下にしてください。"
            )

    def forward(self, text: torch.Tensor) -> dict:
        """
        文の番号から, 単語ごとの特徴と, 文 1 つにまとめた特徴を求める関数

        Parameters
        ----------
        text: torch.Tensor
            文の番号とマスク (件数, 2, 長さ). 0 行目は番号, 1 行目は文のある所
            が 1 で, 長さをそろえるために足した所が 0

        Returns
        ----------
        found: dict
            features (件数, 長さ, 特徴. 足した所は 0) と summary (件数, 特徴).
            長さを 1 にそろえる段は通さない. 途中の層を選ぶと, その層の値を同
            じ方法でまとめる

        Raises
        ----------
        ValueError
            モデルに渡せない値の場合と, 選んだ番号の層が無い場合
        """
        self.check_text(text)
        numbers, mask = text[:, 0].long(), text[:, 1].long()
        found = self.gathered(
            self.body(input_ids=numbers, attention_mask=mask), mask
        )

        return found

    def layer_summaries(self, text: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        文の番号から, 全ての層の文 1 つにまとめた特徴を, モデルを 1 回だけ計算して求める関数

        どの番号の値も, その番号を layer に書いた部品の summary と同じになる

        Parameters
        ----------
        text: torch.Tensor
            文の番号とマスク (件数, 2, 長さ)

        Returns
        ----------
        found: dict[int, torch.Tensor]
            選べる番号の全てから, (件数, 特徴) の値への辞書 (番号の順)

        Raises
        ----------
        ValueError
            forward と同じ場合
        LayerError
            途中の層を選べないモデルの場合
        """
        self.check_text(text)
        numbers, mask = text[:, 0].long(), text[:, 1].long()
        outputs = self.body.every_layer(input_ids=numbers, attention_mask=mask)
        found = {
            number: self.gathered(output, mask)["summary"]
            for number, output in outputs.items()
        }

        return found

    def gathered(self, outputs: Any, mask: torch.Tensor) -> dict:
        """
        モデルの出力から, 単語ごとの特徴と, 文 1 つにまとめた特徴を取り出す関数

        Parameters
        ----------
        outputs: Any
            モデルか, 選んだ層の出力
        mask: torch.Tensor
            文のある所が 1 のマスク (件数, 長さ)

        Returns
        ----------
        found: dict
            features (件数, 長さ, 特徴. 足した所は 0) と summary (件数, 特徴)
        """
        hidden = outputs.last_hidden_state
        used = mask[..., None].to(hidden.dtype)
        features = hidden * used

        # 足した所を除いてまとめる
        way = self.WAYS[int(self.way)]
        if way == "mean":
            summary = features.sum(dim=1) / used.sum(dim=1).clamp(min=1)
        elif way == "max":
            summary = hidden.masked_fill(used == 0, -torch.inf).amax(
                dim=1
            ).masked_fill(used.sum(dim=1) == 0, 0)
        else:
            # 前に足すモデルもあるので, 文のある所の端を探す
            places = torch.arange(mask.shape[1], device=mask.device) * mask
            place = places.argmax(dim=1) if way == "lasttoken" else (
                mask.argmax(dim=1)
            )
            summary = hidden[torch.arange(len(hidden), device=mask.device),
                             place]
        found = {"features": features, "summary": summary}

        return found


def refuse_fresh(model_name: str, lost: list[str]) -> None:
    """
    配布元の重みに無い層があるモデルを断る関数

    Parameters
    ----------
    model_name: str
        モデルの名前
    lost: list[str]
        乱数のままの重みの名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        乱数のままの重みがある場合
    """
    if lost:
        raise ValueError(
            f"{model_name} の配布元の重みに、{len(lost)} 個の層の値がありません "
            f"({lost[0]} など)。乱数のままの層があると公開のモデルの特徴になら"
            "ないので、別のモデルを選んでください。"
        )


def load_geometric_units() -> None:
    """
    PyTorch Geometric の畳み込み, 集約, 正規化の層を登録簿に読み込む関数

    ライブラリが無い場合は, よく使う部品を使えないものとして登録する

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ライブラリが無いか読み込めない場合は, 理由付きで使えない部品にして終了
    # 読み込みの警告 (PyTorch の古い機能の案内など) は表示しない
    reason = (
        "PyTorch Geometric (torch_geometric) がインストールされていません (pip install -e "
        "\".[geometric]\")。"
    )
    geometric = None
    if has_module("torch_geometric"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                geometric = importlib.import_module("torch_geometric.nn")
        except Exception as error:
            reason = (
                "PyTorch Geometric を読み込めません: "
                + end_sentence(error_text(error))
            )
    if geometric is None:
        for name in GEOMETRIC_COMMON:
            spec = UnitSpec(
                name=f"pyg.{name}", category="graph",
                source="torch_geometric", available=False, reason=reason
            )
            apply_notes(spec, {
                "description": GEOMETRIC_NOTES.get(name, {}).get(
                    "description", ""
                )
            })
            register(spec)
        return
    groups = [
        ("graph_conv", geometric.conv), ("graph_aggr", geometric.aggr),
        ("graph_norm", geometric.norm)
    ]
    for category, module in groups:
        for name in getattr(module, "__all__", []):
            cls = getattr(module, name, None)
            if (
                not inspect.isclass(cls) or not issubclass(cls, nn.Module)
                or name in EXCLUDED_GEOMETRIC or name.startswith("CuGraph")
                or name.startswith("Hetero")
            ):
                continue
            try:
                register_geometric_unit(cls, category)
            except Exception:
                continue


def register_geometric_unit(cls: type, category: str) -> UnitSpec:
    """
    PyTorch Geometric のクラスを部品として登録する関数

    Parameters
    ----------
    cls: type
        torch_geometric.nn のクラス
    category: str
        分類 (graph_conv, graph_aggr, graph_norm)

    Returns
    ----------
    spec: UnitSpec
        登録した部品
    """
    # 他のライブラリのクラスと同じ方法で登録
    spec = register_class(
        cls, f"pyg.{cls.__name__}", category, "torch_geometric",
        cls.__name__, f"from torch_geometric.nn import {cls.__name__}",
        GEOMETRIC_NOTES.get(cls.__name__, {})
    )

    return spec


def load_huggingface_units() -> None:
    """
    Hugging Face のモデルの部品を登録簿に読み込む関数

    ライブラリが無い場合は, 使えないものとして登録する

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 種類ごとに, 共通の引数とポートで登録
    available = has_module("transformers")
    reason = "" if available else (
        "Hugging Face の transformers がインストールされていません (pip install -e "
        "\".[huggingface]\")。"
    )
    for name, kind, input_kind, description, outputs, labels in (
        HUGGINGFACE_MODELS
    ):
        params = [ParamSpec(**vars(param)) for param in HUGGINGFACE_PARAMS]
        if "last_hidden_state" in dict(outputs):
            params.append(ParamSpec(**vars(LAYER_PARAM)))
        if labels:
            params += [
                ParamSpec(
                    "num_labels", "int", 2, description="分類のクラスの数",
                    minimum=1
                ),
                ParamSpec(
                    "ignore_mismatched_sizes", "bool", False,
                    description=(
                        "学習済みの分類の層と num_labels が違う場合に、分類の"
                        "層を作り直すか"
                    )
                )
            ]
        register(UnitSpec(
            name=f"hf.{name}", category="huggingface", source="transformers",
            description=description, params=params,
            inputs=[
                PortSpec(**vars(port))
                for port in HUGGINGFACE_INPUTS[input_kind]
            ],
            outputs=[
                PortSpec(port, text, path=[port]) for port, text in outputs
            ],
            available=available, reason=reason,
            builder=make_huggingface_builder(kind),
            code_name="HuggingFaceModel",
            code_import=(
                "from ml_modelcontrol.external import HuggingFaceModel"
            ),
            code_args=[kind], offline={"pretrained": False}
        ))

    # 画像の位置ごとの特徴を, 値の範囲を合わせて取り出す部品
    register(UnitSpec(
        name="hf.ImageFeatures", category="huggingface",
        source="transformers", params=[
            ParamSpec(**vars(param))
            for param in [*HUGGINGFACE_PARAMS, LAYER_PARAM, RESIZE_PARAM]
        ],
        description=(
            "Hugging Face の画像のモデル (DINOv2、ViT、ResNet など) から特徴を"
            "取り出す部品。0 から 1 の RGB の画像を受け取り、平均と標準偏差は中"
            "で合わせる。どのモデルでも、特徴を同じ並びで返す"
        ),
        inputs=[PortSpec("image", "0 から 1 の画像 (件数, 3, 高さ, 幅)")],
        outputs=[
            PortSpec("features", "画像の位置ごとの特徴 (件数, 位置, 特徴)",
                     path=["features"]),
            PortSpec("summary", "画像全体の特徴 (件数, 特徴)",
                     path=["summary"])
        ],
        available=available, reason=reason, builder=ImageFeatures,
        code_name="ImageFeatures", code_import=(
            "from ml_modelcontrol.external import ImageFeatures"
        ),
        offline={"pretrained": False}
    ))

    # 音の刻みごとの特徴を, 波形から取り出す部品
    name, *others = HUGGINGFACE_PARAMS
    register(UnitSpec(
        name="hf.AudioFeatures", category="huggingface",
        source="transformers", params=[
            ParamSpec(**vars(name)),
            ParamSpec(
                "sampling_rate", "int", required=True, minimum=1,
                description=(
                    "渡す音のサンプリング周波数 (1 秒の標本の数)。モデルが学習"
                    "した周波数と違えば、作るときに止まる"
                )
            ),
            *(ParamSpec(**vars(param)) for param in [*others, LAYER_PARAM])
        ],
        description=(
            "Hugging Face の音のモデル (HuBERT、wav2vec 2.0、Whisper など) から"
            "特徴を取り出す部品。-1 から 1 の波形を受け取り、モデルに付いている"
            "特徴抽出器を中で通す。どのモデルでも、特徴を同じ並びで返す"
        ),
        inputs=[PortSpec("audio", "-1 から 1 の波形 (件数, 標本の数)")],
        outputs=[
            PortSpec("features", "音の刻みごとの特徴 (件数, 刻み, 特徴)",
                     path=["features"]),
            PortSpec("summary", "音全体の特徴 (件数, 特徴)",
                     path=["summary"])
        ],
        available=available, reason=reason, builder=AudioFeatures,
        code_name="AudioFeatures", code_import=(
            "from ml_modelcontrol.external import AudioFeatures"
        ),
        offline={"pretrained": False}
    ))

    # 文 1 つを 1 つの数の並びにまとめる特徴を, 文の番号から取り出す部品
    register(UnitSpec(
        name="hf.TextFeatures", category="huggingface",
        source="transformers", params=[
            ParamSpec(**vars(param))
            for param in [*HUGGINGFACE_PARAMS, LAYER_PARAM]
        ],
        description=(
            "Hugging Face の文のモデル (sentence-transformers のモデル、BERT な"
            "ど) から特徴を取り出す部品。データの分析で番号にした文を受け取り、"
            "文 1 つにつき 1 つの数の並びを返す。まとめ方は配布元の設定に従う。"
            "途中の層を選んだときも、同じ方法でまとめる"
        ),
        inputs=[PortSpec("text", "文の番号とマスク (件数, 2, 長さ) の int64")],
        outputs=[
            PortSpec("features", "単語ごとの特徴 (件数, 長さ, 特徴)",
                     path=["features"]),
            PortSpec("summary", "文 1 つにまとめた特徴 (件数, 特徴)",
                     path=["summary"])
        ],
        available=available, reason=reason, builder=TextFeatures,
        code_name="TextFeatures", code_import=(
            "from ml_modelcontrol.external import TextFeatures"
        ),
        offline={"pretrained": False}
    ))


def make_huggingface_builder(kind: str) -> Any:
    """
    Hugging Face のモデルの種類ごとに, 部品を作る関数を作る関数

    Parameters
    ----------
    kind: str
        transformers のクラスの名前 (AutoModel など). 音声と文のモデルの本体は
        AutoAudioModel と AutoTextModel (AutoModel で読み, エンコーダーとデコー
        ダーを持つモデルではエンコーダーだけを残す). 画像のモデルの本体は
        AutoVisionModel (AutoModel で読み, 画像と文を比べるモデルでは画像の
        側だけを残す)

    Returns
    ----------
    builder: Any
        引数を受け取って HuggingFaceModel を作る関数
    """
    def builder(**values: Any) -> nn.Module:
        """
        引数の値から Hugging Face のモデルの部品を作る関数

        Parameters
        ----------
        **values: Any
            model_name, pretrained, revision, local_files_only, num_labels,
            layer

        Returns
        ----------
        module: nn.Module
            作った部品
        """
        module = HuggingFaceModel(kind, **values)

        return module

    return builder
