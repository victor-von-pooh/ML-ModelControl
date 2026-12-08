def end_sentence(text: str) -> str:
    """
    外から来た文 (例外の文など) の終わりを「。」にそろえる関数

    Parameters
    ----------
    text: str
        文. 末尾の空白と改行, 「。」, 1 つの「.」は取り除く.
        「?」「!」「？」「！」で終わる文と, 末尾の「...」は残す

    Returns
    ----------
    sentence: str
        「。」で閉じた文
    """
    # 末尾の空白と改行を外し, 問いと感嘆で終わる文はそのまま
    sentence = text.rstrip()
    if sentence.endswith(("?", "!", "？", "！")):
        return sentence

    # 「。」と 1 つの「.」を外して「。」を付ける (「...」は省略なので残す)
    sentence = sentence.rstrip("。")
    if sentence.endswith(".") and not sentence.endswith("..."):
        sentence = sentence[:-1]
    sentence = sentence.rstrip() + "。"

    return sentence


def error_text(error: BaseException) -> str:
    """
    例外を「型の名前: 文」にし, 文が空なら型の名前だけにする関数

    Parameters
    ----------
    error: BaseException
        例外

    Returns
    ----------
    text: str
        「ValueError: 文」, 文が空なら「ValueError」
    """
    name = type(error).__name__
    detail = str(error).strip()
    text = f"{name}: {detail}" if detail else name

    return text
