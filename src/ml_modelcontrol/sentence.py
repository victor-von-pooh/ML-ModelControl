def end_sentence(text: str) -> str:
    """
    外から来た文 (例外の文など) の終わりを「。」にそろえる関数

    Parameters
    ----------
    text: str
        文. 末尾の空白と改行, 「.」「。」は取り除く

    Returns
    ----------
    sentence: str
        「。」で閉じた文
    """
    # 末尾の空白, 改行と句点を外して「。」を付ける
    sentence = text.rstrip().rstrip(".。").rstrip() + "。"

    return sentence
