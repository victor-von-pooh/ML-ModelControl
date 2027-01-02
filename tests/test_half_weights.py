"""
16 ビットの重みで配られた公開モデルも, 32 ビットで学習できることのテスト
"""

from pathlib import Path

import pytest
import torch

from ml_modelcontrol.external import HuggingFaceModel

transformers = pytest.importorskip("transformers")


@pytest.mark.parametrize("pretrained", [True, False])
@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_half_weights_are_trained_in_full_precision(
    tmp_path: Path, half: torch.dtype, pretrained: bool
) -> None:
    """
    16 ビットの翻訳のモデルを読むと重みが 32 ビットになり, 何回か更新しても
    損失と重みが有限のままであることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    half: torch.dtype
        配る重みの型
    pretrained: bool
        重みを読むか (読まなければ設定だけから作る. 設定にも重みの型が残る)

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    config = transformers.MarianConfig(
        vocab_size=32, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=16, decoder_ffn_dim=16, max_position_embeddings=16,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0
    )
    original = transformers.MarianMTModel(config)
    original.to(half).save_pretrained(tmp_path)

    model = HuggingFaceModel(
        "AutoModelForSeq2SeqLM", str(tmp_path), pretrained=pretrained
    )
    assert {value.dtype for value in model.parameters()} == {torch.float32}
    if pretrained:
        # 値は配られた重みのまま
        saved = original.state_dict()["model.shared.weight"]
        read = model.model.state_dict()["model.shared.weight"]
        assert torch.equal(read, saved.float())

    words = torch.tensor([[5, 6, 7, 1], [8, 9, 1, 0]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(4):
        loss = model.model(input_ids=words, labels=words).loss
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert all(torch.isfinite(value).all() for value in model.parameters())


def test_quantized_model_is_still_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    量子化したモデルは自分の float() を断るので, それを呼ばずに読めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        float() を, 量子化したモデルと同じように断る関数に替える

    Returns
    ----------
    None
    """
    config = transformers.BertConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16
    )
    transformers.BertModel(config).half().save_pretrained(tmp_path)

    def refuse(self: torch.nn.Module, *args: object) -> None:
        raise ValueError("`.float()` is not supported for quantized model.")

    monkeypatch.setattr(transformers.PreTrainedModel, "float", refuse)
    model = HuggingFaceModel("AutoModel", str(tmp_path))
    assert {value.dtype for value in model.parameters()} == {torch.float32}


@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_language_model_keeps_given_precision(
    tmp_path: Path, half: torch.dtype
) -> None:
    """
    言語モデルは, LoRA で元の重みを小さいまま持てるように, 配られた型の
    まま読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    half: torch.dtype
        配る重みの型

    Returns
    ----------
    None
    """
    config = transformers.GPT2Config(
        vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=16
    )
    transformers.GPT2LMHeadModel(config).to(half).save_pretrained(tmp_path)
    model = HuggingFaceModel("AutoModelForCausalLM", str(tmp_path))
    assert {value.dtype for value in model.parameters()} == {half}


def test_captioning_model_is_read_in_full_precision(tmp_path: Path) -> None:
    """
    画像から文を書くモデルは, 学習で損失が nan にならないように, 16 ビットで
    配られていても 32 ビットで読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    config = transformers.VisionEncoderDecoderConfig(
        encoder=transformers.ViTConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, image_size=16, patch_size=8
        ).to_dict(),
        decoder=transformers.GPT2Config(
            vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=16,
            add_cross_attention=True
        ).to_dict()
    )
    transformers.VisionEncoderDecoderModel(config).to(
        torch.float16
    ).save_pretrained(tmp_path)
    model = HuggingFaceModel("AutoModelForImageTextToText", str(tmp_path))
    assert {value.dtype for value in model.parameters()} == {torch.float32}
