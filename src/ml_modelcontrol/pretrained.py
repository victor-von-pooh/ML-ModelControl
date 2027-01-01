import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from ml_modelcontrol.libraries import import_quietly
from ml_modelcontrol.registry import UnitSpec, get_unit

# ライセンスの識別子 (Hugging Face の license の書き方. 小文字) ごとの分類.
# commercial は許諾の広い (商用で使えて再配布もできる. 表示の義務は残る)
# もの, noncommercial は商用で使えないもの. 表に無いもの (other, llama
# などの独自の条件, openrail などの利用の制限つき, GPL, cc-by-nd, cc-by-sa
# などの条件の確認が要るもの) は全て unknown で, 確認を促す警告
LICENSE_TABLE = {
    "apache-2.0": "commercial",
    "mit": "commercial",
    "bsd": "commercial",
    "bsd-2-clause": "commercial",
    "bsd-3-clause": "commercial",
    "bsd-3-clause-clear": "commercial",
    "isc": "commercial",
    "zlib": "commercial",
    "unlicense": "commercial",
    "cc0-1.0": "commercial",
    "cc-by-2.0": "commercial",
    "cc-by-2.5": "commercial",
    "cc-by-3.0": "commercial",
    "cc-by-4.0": "commercial",
    "cc-by-nc-2.0": "noncommercial",
    "cc-by-nc-3.0": "noncommercial",
    "cc-by-nc-4.0": "noncommercial",
    "cc-by-nc-nd-3.0": "noncommercial",
    "cc-by-nc-nd-4.0": "noncommercial",
    "cc-by-nc-sa-2.0": "noncommercial",
    "cc-by-nc-sa-3.0": "noncommercial",
    "cc-by-nc-sa-4.0": "noncommercial"
}

# 表に無い識別子のうち, 頭で商用で使えないと分かるもの (バージョンの違い)
NONCOMMERCIAL_PREFIXES = ("cc-by-nc",)

# 表に無い識別子のうち, 含む語で商用で使えないと分かるもの
# (fair-noncommercial-research-license など)
NONCOMMERCIAL_WORDS = ("noncommercial", "non-commercial")

# 読む重みを名前とバージョン (と下の timm の pretrained_cfg の名前) 以外で変える
# 引数. 書いてあれば配布元の情報と読む重みが合うか分からないので unknown
# (timm の重みの設定の上書きと手元のファイル, MONAI の重みの URL など)
WEIGHT_OVERRIDE_PARAMS = (
    "pretrained_cfg_overlay", "checkpoint_path", "pretrained_url",
    "weights_url", "pretrained_path"
)

# 手元のパスと, 保存場所の名前の形でない名前の説明 (サーバーにディレクトリが
# あるかを文で分からせないように 1 つにまとめる)
LOCAL_SOURCE = (
    "読めなかった (手元のパスか、Hugging Face のリポジトリの名前の形でない。"
    "配布元の情報が無い)"
)

# ライセンスの識別子の頭ごとの表示の義務 (長い頭を先に見る. 無いものは
# 配布元の条件を原文で確かめる)
ATTRIBUTION_TABLE = (
    ("apache-2.0", (
        "ライセンスの文と著作権の表示を添え、NOTICE のファイルがあれば"
        "その中身も添える。変更したファイルには変更した旨を書く。"
    )),
    ("cc-by-nc-nd", (
        "作者の名前、作品の名前、ライセンスへのリンクを表示する。変えた"
        "ものは配らず、商用には使わない。"
    )),
    ("cc-by-nc-sa", (
        "作者の名前、作品の名前、ライセンスへのリンク、変えた場合はその"
        "ことを表示し、変えたものは同じライセンスで配る。商用には使わない。"
    )),
    ("cc-by-nc", (
        "作者の名前、作品の名前、ライセンスへのリンク、変えた場合はその"
        "ことを表示する。商用には使わない。"
    )),
    ("cc-by-sa", (
        "作者の名前、作品の名前、ライセンスへのリンク、変えた場合はその"
        "ことを表示し、変えたものは同じライセンスで配る。"
    )),
    ("cc-by-nd", (
        "作者の名前、作品の名前、ライセンスへのリンクを表示する。変えた"
        "ものは配らない。"
    )),
    ("cc-by", (
        "作者の名前、作品の名前、ライセンスへのリンク、変えた場合はその"
        "ことを表示する。"
    )),
    ("cc0", "表示の義務は無い (出どころを書くことを勧める)。"),
    ("unlicense", "表示の義務は無い (出どころを書くことを勧める)。"),
    ("mit", "ライセンスの文と著作権の表示を添える。"),
    ("bsd", "ライセンスの文と著作権の表示を添える。"),
    ("isc", "ライセンスの文と著作権の表示を添える。"),
    ("zlib", (
        "配布するものにライセンスの文を残し、変更したものを元のものと"
        "偽らない。"
    ))
)

# 表に無いライセンスと, 配布元の説明で確かめられなかった重みの表示の義務
ATTRIBUTION_UNKNOWN = "配布元の条件を原文で確認し、求められる表示をする。"

# 使う人が定義に書いたライセンスの説明に足す文 (配布元の記載と分けるため)
USER_BASIS_TEXT = (
    "使う人の記載による分類で、配布元の記載とは照合していない。"
)

# 重みの大きさを読むファイル (ライブラリが読む順. 分けたファイルは全ての
# 合計)
WEIGHT_FILES = (
    re.compile(r"model\.safetensors"),
    re.compile(r"model-\d+-of-\d+\.safetensors"),
    re.compile(r"pytorch_model\.bin"),
    re.compile(r"pytorch_model-\d+-of-\d+\.bin")
)

# 覚えるファイルの大きさの拡張子 (保存場所の全てのファイルは覚えない)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth", ".pt", ".ckpt", ".npz")

# 分類の厳しさの順 (複数のライセンスを持つ重みは最も厳しいもの)
STATUS_ORDER = ("commercial", "unknown", "noncommercial")

# Hugging Face の保存場所の名前の形 (組織の名前/モデルの名前. .. は除く)
HUB_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?")

# 分類ごとの画面に出す名前 (キーは classify_license が返す status). 名前は
# この 1 か所にだけ置き, ML-Inference などはここから読む
LICENSE_STATUS_NAMES = {
    "commercial": "商用で使える",
    "noncommercial": "商用で使えない",
    "unknown": "商用で使えるか分からない"
}

# 「商用で使えるか分からない」の理由の印ごとの, 画面に出す理由. 分類の名前と
# 同じく 1 か所にだけ置き, ML-Provide などはここから読む
UNKNOWN_REASON_NAMES = {
    "not_read": "配布元からライセンスを読めなかった",
    "not_written": "配布元がライセンスを書いていない",
    "not_in_table": (
        "自動で判定できないライセンス (独自の条件、利用の制限つき、GPL など)"
    ),
    "no_metadata": "ライブラリの重みに、機械で読めるライセンスの情報が無い",
    "overridden": "読む重みを引数で変えている",
    "gated": "申請制の重みである",
    "local_file": "手元のファイルで、出どころが分からない"
}

# 理由の印ごとの, 使う人が確認する手順 (画面にそのまま出す文)
UNKNOWN_REASON_STEPS = {
    "not_read": (
        "読めなかった原因を直して読み込み直す。直せないときは、配布元の"
        "ページでライセンスを確認する。"
    ),
    "not_written": (
        "配布元のページとモデルの説明で利用の条件を探し、書かれていなければ"
        "作者に確認する。"
    ),
    "not_in_table": (
        "配布元の条件を原文で読み、商用で使えるかと利用の制限を確認する。"
    ),
    "no_metadata": (
        "ライブラリの文書で重みの出どころを調べ、元の重みのライセンスと、"
        "学習に使ったデータのライセンスを確認する。"
    ),
    "overridden": "引数で変えた先の重みについて、配布元とライセンスを確認する。",
    "gated": "配布元のページで申請の条件を読み、商用で使えるかを確認する。",
    "local_file": "ファイルの入手元を調べ、元の重みのライセンスを確認する。"
}

# torchvision のモデルの文書のページ (モデルを作る関数の名前ごと. 末尾に
# 「<モジュール>.<関数の名前>.html」を付ける)
TORCHVISION_DOCS = (
    "https://docs.pytorch.org/vision/stable/models/generated/"
)

# 覚えた Hugging Face の結果を読み直さない秒数 (読めた結果は 1 日,
# 読めなかった結果はつながった後に読み直せるように 10 分)
CACHE_SECONDS = 24 * 60 * 60
FAILURE_CACHE_SECONDS = 10 * 60

# 覚える結果の数の上限 (画面から打ちかけの名前が来ても増え続けないように,
# 超えたら古いものから消す)
CACHE_LIMIT = 512

# Hugging Face の API を待つ秒数 (つなぐ, 読むなどのソケットの操作ごとの
# 上限で, 全体の上限ではない)
FETCH_TIMEOUT = 10.0

# 保存場所の URL, 保存場所の名前, バージョン, トークンの hash ごとの Hugging Face の
# 結果 (読んだ時刻, 結果)
CACHE: dict[tuple[str, str, str, str], tuple[float, dict]] = {}
CACHE_LOCK = threading.Lock()


class HubError(Exception):
    # Hugging Face の情報を読めなかった理由 (画面に出す日本語)
    pass


# 申請制の重みを読めなかった理由ごとの説明と次にすること
GATED_TEXT = {
    "no_token": (
        "環境変数 HF_TOKEN (無ければ HUGGING_FACE_HUB_TOKEN) にトークンが"
        "設定されていません。配布元のページで利用を申請し、承認されたアカウント"
        "のトークンを HF_TOKEN に設定してから、再起動して読み込み直してくださ"
        "い。"
    ),
    "invalid_token": (
        "環境変数 HF_TOKEN (無ければ HUGGING_FACE_HUB_TOKEN) のトークンが"
        "無効です。Hugging Face の設定のページでトークンを作り直して設定し、"
        "再起動して読み込み直してください。"
    ),
    "not_granted": (
        "環境変数 HF_TOKEN (無ければ HUGGING_FACE_HUB_TOKEN) のトークンの"
        "アカウントは、まだ利用を承認されていません (未申請か審査中)。"
        "配布元のページで申請し、承認されてから読み込み直してください。"
    )
}


# transformers が申請制の重みを読めなかった場合の文 (小文字)
GATED_PHRASE = "trying to access a gated repo"


class GatedWeightsError(ValueError):
    def __init__(self, reason: str, hub_id: Optional[str]):
        # 保存場所の名前と配布元のページを添えた説明
        self.reason = reason
        self.hub_id = hub_id
        self.url = f"{hub_endpoint()}/{hub_id}" if hub_id else None
        where = (
            f" (リポジトリ {hub_id}、配布元のページ {self.url}) "
            if hub_id else ""
        )

        # 親クラスのコンストラクタを呼び出す
        super(GatedWeightsError, self).__init__(
            f"申請制の重み{where}を読めません。モデルの名前は合っていて、配布元"
            f"にも接続できています。{GATED_TEXT[reason]}"
        )


# Hugging Face のモデルを読めなかった理由ごとの, huggingface_hub と通信の
# ライブラリのエラーのクラスの名前と, transformers と diffusers の文 (小文字).
# 上から順に見る (つながりには, 後の理由のエラーも入ることがあるため)
UNREAD_SIGNS = (
    ("bad_form", ("HFValidationError",), "repo id must be in the form"),
    ("no_revision", ("RevisionNotFoundError",), "not a valid git identifier"),
    ("not_found", ("RepositoryNotFoundError",),
     "not a valid model identifier"),
    ("offline", ("OfflineModeIsEnabled",),
     "outgoing traffic has been disabled"),
    ("unreachable", (
        "LocalEntryNotFoundError", "ConnectError", "ConnectTimeout",
        "ReadError", "ReadTimeout"
    ), "couldn't connect to")
)

# Hugging Face のモデルを読めなかった理由ごとの説明と次にすること
UNREAD_TEXT = {
    "bad_form": (
        "{name} は、モデルの名前の形ではありません。facebook/dinov2-small のよ"
        "うに「持ち主/名前」の形で書いてください (ページの URL では読めませ"
        "ん)。手元のフォルダを書いたなら、その場所にフォルダがあるかを確認して"
        "ください。"
    ),
    "no_revision": (
        "{name} に、書いたリビジョンがありません。配布元のページで、ブランチか"
        "コミットの名前を確認してください。決めていなければ main と書きます。"
    ),
    "not_found": (
        "{name} は Hugging Face に見つかりません。名前に打ち間違いが無いかを確"
        "認してください。手元のフォルダを書いたなら、その場所にフォルダがあるか"
        "を確認してください。非公開のモデルなら、読めるアカウントのトークンを環"
        "境変数 HF_TOKEN に設定してから、再起動して読み込み直してください。"
    ),
    "offline": (
        "{name} はこの PC に保存されていません。ネットワークを使わない設定なの"
        "で、Hugging Face からも読めません。環境変数 HF_HUB_OFFLINE を消して"
        "再起動するか、引数 local_files_only を false にしてから、読み込み直し"
        "てください。"
    ),
    "unreachable": (
        "Hugging Face に接続できないので、{name} を読めません。名前が正しいかど"
        "うかは、まだ分かりません。ネットワークにつながっているかを確認してか"
        "ら、読み込み直してください。ネットワークにつながない PC で使うなら、"
        "つながる PC でモデルをダウンロードし、そのフォルダの場所を書いてくださ"
        "い。"
    )
}


class HubReadError(ValueError):
    def __init__(self, reason: str, name: str):
        # 理由の印と, 定義に書いたモデルの名前
        self.reason = reason
        self.name = name

        # 親クラスのコンストラクタを呼び出す
        super(HubReadError, self).__init__(
            UNREAD_TEXT[reason].format(name=name or "書いたモデル")
        )


def linked_errors(error: BaseException) -> list[BaseException]:
    """
    エラーと, その原因のエラーを, 外側から順に並べる関数

    Parameters
    ----------
    error: BaseException
        外部のライブラリなどのエラー

    Returns
    ----------
    errors: list[BaseException]
        エラーと原因の並び (同じエラーは 1 度だけ)
    """
    errors: list[BaseException] = []
    item: Optional[BaseException] = error
    while item is not None and all(item is not one for one in errors):
        errors.append(item)
        item = item.__cause__ or item.__context__

    return errors


def class_names(error: BaseException) -> list[str]:
    """
    エラーのクラスと, その親のクラスの名前を返す関数

    Parameters
    ----------
    error: BaseException
        エラー

    Returns
    ----------
    names: list[str]
        クラスの名前 (外部のライブラリを読み込まずに見分けるため)
    """
    names = [cls.__name__ for cls in type(error).__mro__]

    return names


def hub_read_error(error: BaseException, name: str) -> Optional[HubReadError]:
    """
    外部のライブラリのエラーが Hugging Face のモデルの読み込みの失敗なら, 理由
    と次にすることを添えたエラーに直す関数

    申請制の重みのエラーは gated_error が扱う (GatedRepoError は
    RepositoryNotFoundError の子なので, 先に gated_error を見る)

    Parameters
    ----------
    error: BaseException
        部品の組み立てで起きたエラー (原因のエラーもたどる)
    name: str
        定義に書いたモデルの名前. 無ければ空

    Returns
    ----------
    unread: Optional[HubReadError]
        名前の形が違う (bad_form), 見つからない (not_found), リビジョンが無
        い (no_revision), 接続できない (unreachable), ネットワークを使わない
        設定 (offline) のどれかの理由を持つエラー. それ以外は None
    """
    # 部分モデルの中で直したエラーは, モデルの名前を持つのでそのまま使う
    errors = linked_errors(error)
    for item in errors:
        if isinstance(item, HubReadError):
            return item

    # クラスの名前か文が合う, 最初の理由
    classes = {one for item in errors for one in class_names(item)}
    text = " ".join(str(item) for item in errors).lower()
    reason = next(
        (key for key, names, phrase in UNREAD_SIGNS
         if classes & set(names) or phrase in text), None
    )
    if reason is None:
        return None

    # ネットワークを使わない設定でも, 接続のエラーとして届くことがある
    if reason == "unreachable" and hub_offline():
        reason = "offline"
    unread = HubReadError(reason, name)

    return unread


def gated_error(error: BaseException) -> Optional[GatedWeightsError]:
    """
    外部のライブラリのエラーが申請制の重みの読み込みの失敗なら, 理由と次に
    することを添えたエラーに直す関数

    Parameters
    ----------
    error: BaseException
        重みの読み込みで起きたエラー (原因のエラーもたどる)

    Returns
    ----------
    gated: Optional[GatedWeightsError]
        申請制の重みのエラーなら理由 (no_token, invalid_token, not_granted)
        と保存場所の名前を持つエラー, それ以外は None
    """
    # 原因のエラーをたどり, huggingface_hub の GatedRepoError か,
    # transformers の申請制の文を探す (保存場所が無いか非公開のエラーメッセージにも
    # gated repo の語はあるので, 語だけでは見分けない)
    found: Optional[BaseException] = None
    for item in linked_errors(error):
        if isinstance(item, GatedWeightsError):
            return item
        if "GatedRepoError" in class_names(item) or (
            GATED_PHRASE in str(item).lower()
        ):
            found = item
            break
    if found is None:
        return None

    # 応答の番号 (401 はトークンが無いか無効, 403 は申請が通っていない) と
    # トークンの有無で理由を決定 (包み直したエラーは番号も保存場所の名前も持た
    # ないので, 原因のエラーから読む)
    behind = linked_errors(found)
    status = next(
        (one.response.status_code for one in behind
         if hasattr(getattr(one, "response", None), "status_code")), None
    )
    text = str(found)
    if hub_token() is None:
        reason = "no_token"
    elif status == 403 or "authorized list" in text:
        reason = "not_granted"
    elif status == 401:
        reason = "invalid_token"
    else:
        reason = "not_granted"

    # 保存場所の名前はエラーの repo_id (huggingface_hub が持つ場合) か, エラーの
    # 文の URL から (API とファイルの URL のどちらも)
    hub_id = next(
        (one.repo_id for one in behind
         if isinstance(getattr(one, "repo_id", None), str)), None
    )
    if hub_id is None:
        pattern = (
            re.escape(hub_endpoint())
            + r"/(?:api/models/)?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)"
        )
        match = re.search(pattern, text)
        # 文の終わりの「.」は名前に入れない
        hub_id = match.group(1).rstrip(".") if match else None
    if hub_id is not None and not valid_hub_id(hub_id):
        hub_id = None
    gated = GatedWeightsError(reason, hub_id)

    return gated


def classify_license(license_id: Optional[str]) -> str:
    """
    ライセンスの識別子を, 商用で使えるかで分ける関数

    Parameters
    ----------
    license_id: Optional[str]
        ライセンスの識別子 (apache-2.0 など), 読めなかった場合は None

    Returns
    ----------
    status: str
        commercial, noncommercial, unknown のどれか
    """
    # 表と頭で分け, それ以外は分からないもの
    key = (license_id or "").strip().lower()
    status = LICENSE_TABLE.get(key, "unknown")
    if status == "unknown" and (
        key.startswith(NONCOMMERCIAL_PREFIXES)
        or any(word in key for word in NONCOMMERCIAL_WORDS)
    ):
        status = "noncommercial"

    return status


def classify_licenses(license_ids: list[str]) -> str:
    """
    複数のライセンスの識別子を, 最も厳しい分類にまとめる関数

    Parameters
    ----------
    license_ids: list[str]
        ライセンスの識別子のリスト (空なら分からないもの)

    Returns
    ----------
    status: str
        commercial, noncommercial, unknown のどれか
    """
    # 1 つも無ければ分からないもの, あれば厳しさの順で最大
    statuses = [classify_license(item) for item in license_ids]
    status = max(statuses or ["unknown"], key=STATUS_ORDER.index)

    return status


def valid_hub_id(hub_id: str) -> bool:
    """
    Hugging Face の保存場所の名前として読める形かを返す関数

    Parameters
    ----------
    hub_id: str
        保存場所の名前

    Returns
    ----------
    valid: bool
        組織の名前/モデルの名前 (か名前だけ) の形で, . と .. でない場合は
        True (API の別の道を読まないため)
    """
    parts = hub_id.split("/")
    valid = bool(HUB_ID_PATTERN.fullmatch(hub_id)) and all(
        part not in (".", "..") for part in parts
    )

    return valid


def hub_token() -> Optional[str]:
    """
    Hugging Face のトークンを環境変数から読む関数

    Parameters
    ----------
    None

    Returns
    ----------
    token: Optional[str]
        HF_TOKEN (無ければ HUGGING_FACE_HUB_TOKEN) の値, 無ければ None
    """
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    )

    return token


def hub_endpoint() -> str:
    """
    Hugging Face の保存場所の URL を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    endpoint: str
        HF_ENDPOINT の値 (無ければ https://huggingface.co), 末尾の / なし
    """
    endpoint = (
        os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    ).rstrip("/")

    return endpoint


def hub_offline() -> bool:
    """
    ネットワークを使わない設定 (HF_HUB_OFFLINE) かを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    offline: bool
        HF_HUB_OFFLINE が 1, true, yes, on のどれかなら True
    """
    value = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    offline = value in ("1", "true", "yes", "on")

    return offline


def fetch_hub_metadata(hub_id: str, revision: str) -> dict:
    """
    Hugging Face の API からモデルの情報を読む関数

    テストではこの関数を差し替え, ネットワークを使わない

    Parameters
    ----------
    hub_id: str
        保存場所の名前 (google-bert/bert-base-uncased など)
    revision: str
        バージョン (ブランチかコミット)

    Returns
    ----------
    metadata: dict
        API の JSON (cardData, tags, sha, gated, author と, ファイルの
        大きさ付きの siblings などを持つ)
    """
    # 名前とバージョンを URL の形にし (ファイルの大きさも求める), トークンがあれば
    # 添えて読み込み
    url = (
        f"{hub_endpoint()}/api/models/{urllib.parse.quote(hub_id)}"
        f"/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    )
    request = urllib.request.Request(url)
    token = hub_token()
    if token:
        # 転送先 (別のホストのこともある) には渡さない
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(
            request, timeout=FETCH_TIMEOUT
        ) as response:
            metadata = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            raise HubError(
                "Hugging Face にモデルが無いか、非公開 (トークンが必要な場合は"
                "環境変数 HF_TOKEN に設定)"
            ) from error
        raise HubError(
            f"Hugging Face がエラーを返した (HTTP {error.code})"
        ) from error
    except (
        urllib.error.URLError, http.client.HTTPException, TimeoutError,
        OSError
    ) as error:
        raise HubError("ネットワークのエラー") from error
    except ValueError as error:
        raise HubError("Hugging Face の応答を読めない") from error
    if not isinstance(metadata, dict):
        raise HubError("Hugging Face の応答を読めない")

    return metadata


def licenses_from_metadata(metadata: dict) -> list[str]:
    """
    Hugging Face のモデルの情報からライセンスの識別子を取り出す関数

    Parameters
    ----------
    metadata: dict
        API の JSON

    Returns
    ----------
    license_ids: list[str]
        モデルの説明の license の全て (無ければ license: のタグの全て),
        無ければ空
    """
    # モデルの説明を先に, 無ければタグ (どちらもリストの全て)
    card = metadata.get("cardData")
    value = card.get("license") if isinstance(card, dict) else None
    values = value if isinstance(value, list) else [value]
    license_ids = [item for item in values if isinstance(item, str) and item]
    tags = metadata.get("tags")
    if not license_ids and isinstance(tags, list):
        license_ids = [
            tag.split(":", 1)[1] for tag in tags
            if isinstance(tag, str) and tag.startswith("license:")
            and tag.split(":", 1)[1]
        ]

    return license_ids


def files_from_metadata(metadata: dict) -> dict[str, int]:
    """
    Hugging Face のモデルの情報から重みのファイルの大きさを取り出す関数

    Parameters
    ----------
    metadata: dict
        API の JSON

    Returns
    ----------
    files: dict[str, int]
        重みの拡張子のファイルの, 保存場所の中の名前ごとのバイト数 (大きさの
        無いものは除く)
    """
    # siblings の rfilename と size (LFS のファイルは lfs.size もある)
    files: dict[str, int] = {}
    siblings = metadata.get("siblings")
    for item in siblings if isinstance(siblings, list) else []:
        if not isinstance(item, dict):
            continue
        name = item.get("rfilename")
        size = item.get("size")
        lfs = item.get("lfs")
        if not isinstance(size, int) and isinstance(lfs, dict):
            size = lfs.get("size")
        if (
            isinstance(name, str) and name.endswith(WEIGHT_SUFFIXES)
            and isinstance(size, int) and not isinstance(size, bool)
            and size >= 0
        ):
            files[name] = size

    return files


def params_from_metadata(metadata: dict) -> Optional[int]:
    """
    Hugging Face のモデルの情報からパラメータの数を取り出す関数

    Parameters
    ----------
    metadata: dict
        API の JSON

    Returns
    ----------
    count: Optional[int]
        safetensors の重みのパラメータの数 (safetensors.total), 無ければ
        None
    """
    # Hugging Face が safetensors のファイルから数えた値 (他の形式は無い)
    tensors = metadata.get("safetensors")
    count = tensors.get("total") if isinstance(tensors, dict) else None
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        count = None

    return count


def weight_size(
    files: dict[str, int], filename: Optional[str] = None
) -> Optional[int]:
    """
    読む重みのファイルの大きさを求める関数

    Parameters
    ----------
    files: dict[str, int]
        重みのファイルの名前ごとのバイト数
    filename: Optional[str] = None
        読むファイルの名前 (外部の重みの hub). None ならライブラリが読む
        順 (WEIGHT_FILES) で最初に見つかったもの

    Returns
    ----------
    size: Optional[int]
        バイト数 (分けたファイルは合計), 分からなければ None
    """
    # 名前を決めた場合はそのファイル, それ以外は保存場所の一番上で読む順
    if filename is not None:
        size = files.get(filename)
        return size
    size = None
    for pattern in WEIGHT_FILES:
        found = [
            value for name, value in files.items()
            if pattern.fullmatch(name)
        ]
        if found:
            size = sum(found)
            break

    return size


def read_hub(hub_id: str, revision: str, fetch: bool) -> dict:
    """
    Hugging Face のライセンス, コミット, 申請制かを, 覚えた結果か API から
    読む関数

    Parameters
    ----------
    hub_id: str
        保存場所の名前
    revision: str
        バージョン
    fetch: bool
        覚えた結果が無い場合にネットワークを使うか

    Returns
    ----------
    result: dict
        ok (読めたか), licenses, sha, gated, author, files (重みの
        ファイルの大きさ), num_params (パラメータの数), error (読めなかった
        理由)
    """
    # 期限の内の覚えた結果があれば使用 (保存場所の URL かトークンを変えたら
    # 読み直す. トークンそのものは覚えず hash だけ)
    token = hub_token()
    token_hash = (
        hashlib.sha256(token.encode("utf-8")).hexdigest() if token else ""
    )
    key = (hub_endpoint(), hub_id, revision, token_hash)
    now = time.monotonic()
    with CACHE_LOCK:
        cached = CACHE.get(key)
    if cached is not None:
        limit = CACHE_SECONDS if cached[1]["ok"] else FAILURE_CACHE_SECONDS
        if now - cached[0] < limit:
            result = dict(cached[1])
            return result
    if not fetch or hub_offline():
        result = {
            "ok": False, "licenses": [], "sha": None, "gated": False,
            "author": None, "files": {}, "num_params": None,
            "error": "ネットワークを使わない設定"
        }
        return result

    # API から読み, 結果を覚える
    try:
        metadata = fetch_hub_metadata(hub_id, revision)
        sha = metadata.get("sha")
        author = metadata.get("author")
        result = {
            "ok": True, "licenses": licenses_from_metadata(metadata),
            "sha": sha if isinstance(sha, str) else None,
            "gated": bool(metadata.get("gated")),
            "author": author if isinstance(author, str) and author else None,
            "files": files_from_metadata(metadata),
            "num_params": params_from_metadata(metadata), "error": ""
        }
    except HubError as error:
        result = {
            "ok": False, "licenses": [], "sha": None, "gated": False,
            "author": None, "files": {}, "num_params": None,
            "error": str(error)
        }
    with CACHE_LOCK:
        CACHE.pop(key, None)
        CACHE[key] = (now, dict(result))
        while len(CACHE) > CACHE_LIMIT:
            CACHE.pop(next(iter(CACHE)))

    return result


def clear_pretrained_cache() -> None:
    """
    覚えた Hugging Face の結果を消す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with CACHE_LOCK:
        CACHE.clear()


def loads_weights(spec: UnitSpec, params: dict) -> bool:
    """
    引数の値で, 部品が学習済みの重みを読むかを返す関数

    Parameters
    ----------
    spec: UnitSpec
        部品
    params: dict
        ノードの引数の値 (書いていない引数は既定値)

    Returns
    ----------
    loads: bool
        重みを読む引数のどれかが, 読まない値 (offline) と違い空でも偽でも
        ない場合は True
    """
    # 既定値に書いた値を重ねて, 読まない値と比べる
    values = {param.name: param.default for param in spec.params}
    values.update(params)
    loads = False
    for name, offline in spec.offline.items():
        value = values.get(name)
        if value != offline and value not in (None, False, ""):
            loads = True

    return loads


def make_info(
    library: str, model: str, hub_id: Optional[str] = None,
    revision: Optional[str] = None
) -> dict:
    """
    ライセンスの情報の辞書のテンプレートを作る関数

    Parameters
    ----------
    library: str
        重みの出どころのライブラリ (huggingface, timm など)
    model: str
        書いたモデルの名前
    hub_id: Optional[str] = None
        Hugging Face の保存場所の名前
    revision: Optional[str] = None
        求めたバージョン

    Returns
    ----------
    info: dict
        分からないものとして埋めた情報
    """
    info = {
        "library": library, "model": model, "hub_id": hub_id,
        "revision": revision, "pinned_revision": None, "license": None,
        "licenses": [], "confirmed": False, "status": "unknown",
        "redistributable": False, "gated": False,
        "alert": True, "message": "", "source": "", "author": None,
        "attribution": "", "credit": None, "size_bytes": None,
        "num_params": None,
        "url": f"{hub_endpoint()}/{hub_id}" if hub_id else None,
        "unknown_reason": None, "basis": "source"
    }

    return info


def fill_from_hub(
    info: dict, fetch: bool, filename: Optional[str] = None
) -> bool:
    """
    Hugging Face の情報でライセンス, バージョン, 申請制か, 作者, 重みの大きさ,
    パラメータの数を埋める関数

    Parameters
    ----------
    info: dict
        hub_id と revision を持つ情報 (書き換える)
    fetch: bool
        ネットワークを使うか
    filename: Optional[str] = None
        読むファイルの名前 (外部の重みの hub. None ならライブラリが読む
        ファイル)

    Returns
    ----------
    ok: bool
        読めた場合は True, 読めなかった場合は False (source に理由)
    """
    # 保存場所の名前の形でないものと, . か .. のバージョンは読まない (API の別の道を
    # 読まないため)
    revision = info["revision"] or "main"
    if not valid_hub_id(info["hub_id"]) or revision in (".", ".."):
        info["source"] = LOCAL_SOURCE
        info["url"] = None
        info["unknown_reason"] = "local_file"
        return False

    # 読めた場合はライセンスとバージョン, 読めなかった場合は理由を記録
    result = read_hub(info["hub_id"], revision, fetch)
    ok = bool(result["ok"])
    if ok:
        info["licenses"] = list(result["licenses"])
        info["license"] = ", ".join(info["licenses"]) or None
        info["confirmed"] = True
        info["pinned_revision"] = result["sha"]
        info["gated"] = result["gated"]
        info["author"] = result["author"]
        info["size_bytes"] = weight_size(result["files"], filename)
        # パラメータの数は保存場所の safetensors の全てから数えた値なので,
        # 読むファイルを決めた外部の重みには使わない
        if filename is None:
            info["num_params"] = result.get("num_params")
        info["source"] = (
            f"Hugging Face のモデルの説明から読んだ ({info['hub_id']})"
        )
    else:
        info["source"] = (
            f"Hugging Face から読めなかった ({info['hub_id']}: "
            f"{result['error']})"
        )
        info["unknown_reason"] = "not_read"

    return ok


def timm_config(model_name: str) -> Any:
    """
    timm のモデルの学習済みの重みの設定を返す関数

    Parameters
    ----------
    model_name: str
        timm のモデルの名前 (resnet50.a1_in1k のように重みの名前も可)

    Returns
    ----------
    config: Any
        timm の PretrainedCfg (hf_hub_id, license を持つ), 無ければ None
    """
    # timm が無い場合と, 知らない名前の場合は None
    timm, _ = import_quietly("timm.models")
    config = None
    if timm is not None:
        try:
            config = timm.get_pretrained_cfg(model_name)
        except Exception:
            config = None

    return config


def timm_info(
    model_name: str, fetch: bool, pretrained_cfg: Any = None
) -> dict:
    """
    timm のモデルの重みのライセンスの情報を作る関数

    Parameters
    ----------
    model_name: str
        timm のモデルの名前 (resnet50.a1_in1k のように重みの名前も可)
    fetch: bool
        ネットワークを使うか
    pretrained_cfg: Any = None
        timm の pretrained_cfg の引数 (重みの名前の文字なら, timm と同じく
        モデルの名前の重みの名前の代わりに使う. 辞書は確かめられない)

    Returns
    ----------
    info: dict
        ライセンスの情報
    """
    # 重みの設定を辞書で渡した場合は, 出どころを確かめられない
    if pretrained_cfg and not isinstance(pretrained_cfg, str):
        info = make_info("timm", model_name)
        info["source"] = (
            "読めなかった (pretrained_cfg を辞書で書いていて、読む重みの"
            "出どころを確認できない)"
        )
        info["unknown_reason"] = "overridden"
        return info

    # timm と同じく, pretrained_cfg の名前をモデルの名前の重みの名前に
    # 置き換え (resnet50.a1_in1k と pretrained_cfg: x は resnet50.x)
    if pretrained_cfg:
        model_name = f"{model_name.split('.', 1)[0]}.{pretrained_cfg}"

    # 設定の Hugging Face の保存場所 (@ の後ろはバージョン) を先に読み, 読めなければ
    # 設定の license を参考に表示 (配布元で確かめていないので分からないもの)
    config = timm_config(model_name)
    hub_id = getattr(config, "hf_hub_id", None) or None
    revision = "main" if hub_id else None
    if hub_id and "@" in hub_id:
        hub_id, revision = hub_id.split("@", 1)
    info = make_info("timm", model_name, hub_id, revision)
    if config is None:
        info["source"] = (
            "読めなかった (timm が無いか、timm の知らないモデルの名前)"
        )
        info["unknown_reason"] = "not_read"
        return info
    if hub_id and fill_from_hub(info, fetch):
        return info
    license_id = getattr(config, "license", None) or None
    if license_id:
        info["license"] = license_id
        info["source"] = (
            "timm のモデルの設定から読んだ (配布元の説明では確認していない)"
            + (f"。{info['source']}" if info["source"] else "")
        )
        info["unknown_reason"] = info["unknown_reason"] or "not_read"
    elif not info["source"]:
        info["source"] = "読めなかった (timm のモデルの設定に情報が無い)"
        info["unknown_reason"] = "no_metadata"

    return info


def smp_info(params: dict, fetch: bool) -> dict:
    """
    segmentation_models_pytorch の符号化器の重みのライセンスの情報を作る
    関数

    Parameters
    ----------
    params: dict
        ノードの引数の値 (encoder_name, encoder_weights)
    fetch: bool
        ネットワークを使うか

    Returns
    ----------
    info: dict
        ライセンスの情報
    """
    # timm の符号化器は timm と同じに読む
    encoder = str(params.get("encoder_name") or "resnet34")
    weights = str(params.get("encoder_weights"))
    if encoder.startswith("tu-"):
        info = timm_info(encoder[3:], fetch)
        info["library"] = "smp"
        return info

    # ライブラリが持つ保存場所の名前とバージョンから Hugging Face を読む
    smp, _ = import_quietly("segmentation_models_pytorch.encoders")
    settings: Any = {}
    if smp is not None:
        encoders = getattr(smp, "encoders", {})
        settings = (
            encoders.get(encoder, {}).get("pretrained_settings", {})
            .get(weights, {})
        )
    hub_id = settings.get("repo_id") if isinstance(settings, dict) else None
    info = make_info(
        "smp", f"{encoder} ({weights})", hub_id,
        (settings.get("revision") or "main") if hub_id else None
    )
    if hub_id:
        fill_from_hub(info, fetch)
    else:
        info["source"] = (
            "読めなかった (segmentation_models_pytorch が無いか、エンコーダーと"
            "重みの組み合わせにリポジトリの情報が無い)"
        )
        info["unknown_reason"] = "not_read"

    return info


def huggingface_info(params: dict, fetch: bool) -> dict:
    """
    Hugging Face のモデルの重みのライセンスの情報を作る関数

    Parameters
    ----------
    params: dict
        ノードの引数の値 (model_name, revision)
    fetch: bool
        ネットワークを使うか

    Returns
    ----------
    info: dict
        ライセンスの情報
    """
    # 手元のディレクトリは配布元が分からないので読まない (保存場所の名前の
    # 形でない名前と同じ文)
    model_name = str(params.get("model_name") or "")
    revision = str(params.get("revision") or "main")
    if not model_name or os.path.isdir(model_name):
        info = make_info("huggingface", model_name)
        info["source"] = (
            LOCAL_SOURCE if model_name else "読めなかった (モデルの名前が空)"
        )
        info["unknown_reason"] = "local_file" if model_name else "not_read"
        return info
    info = make_info("huggingface", model_name, model_name, revision)
    fill_from_hub(info, fetch)

    return info


def library_info(spec: UnitSpec, params: dict) -> dict:
    """
    機械で読めるライセンスの情報の無いライブラリの重みの情報を作る関数

    Parameters
    ----------
    spec: UnitSpec
        部品 (torchvision, MONAI など)
    params: dict
        ノードの引数の値

    Returns
    ----------
    info: dict
        分からないものとしての情報
    """
    # モデルの名前と重みの名前が分かれば並べて表示
    names = [
        str(params[key]) for key in ("name", "weights") if params.get(key)
    ]
    info = make_info(spec.source, " ".join(names) or spec.name)
    info["source"] = (
        f"読めなかった ({spec.source} の重みには機械で読めるライセンスの"
        "情報が無い。配布元のページで確認する)"
    )
    info["unknown_reason"] = "no_metadata"

    return info


def torchvision_info(spec: UnitSpec, params: dict) -> dict:
    """
    torchvision の重みの情報 (大きさ, パラメータの数, 文書のページ) を作る
    関数

    ライセンスは読めないので library_info と同じく分からないものにし,
    torchvision が持つ重みの情報 (ネットワークを使わずに読める) から, 選ぶ
    前に判断する入力データだけを足す

    Parameters
    ----------
    spec: UnitSpec
        部品 (tv.Model)
    params: dict
        ノードの引数の値 (name, weights)

    Returns
    ----------
    info: dict
        ライセンスが分からない扱いの情報に url, size_bytes, num_params を
        足したもの. 知らない名前なら None
    """
    # torchvision が無いか, 知らない名前なら library_info のまま
    info = library_info(spec, params)
    models, _ = import_quietly("torchvision.models")
    name = params.get("name")
    if models is None or not isinstance(name, str):
        return info
    try:
        builder = models.get_model_builder(name)
    except (KeyError, ValueError, AttributeError):
        return info

    # 文書のページは, 作る関数のモジュール (detection などのサブパッケージ
    # はそこまで) と関数の名前から作る (quantized_resnet18 の関数は
    # quantization の resnet18 なので, 一覧の名前でなく関数の名前)
    module = builder.__module__.split(".")
    page = ".".join(module[:3] if len(module) > 3 else module[:2])
    info["url"] = f"{TORCHVISION_DOCS}{page}.{builder.__name__}.html"

    # 重みの情報の大きさ (MiB) とパラメータの数. weights は重みの名前
    # (IMAGENET1K_V1, DEFAULT) か, 型の名前を付けた名前
    weights = params.get("weights")
    if not isinstance(weights, str):
        return info
    try:
        if "." in weights:
            meta = models.get_weight(weights).meta
        else:
            meta = models.get_model_weights(name)[weights].meta
    except (KeyError, ValueError, AttributeError):
        return info
    size = meta.get("_file_size")
    if isinstance(size, (int, float)) and not isinstance(size, bool) and (
        size >= 0
    ):
        info["size_bytes"] = round(size * 1024 * 1024)
    count = meta.get("num_params")
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        info["num_params"] = count

    return info


def check_overrides(info: dict, params: dict) -> dict:
    """
    読む重みを名前とバージョン以外で変える引数がある場合に, 確かめていないものに
    する関数

    Parameters
    ----------
    info: dict
        ライセンスの情報 (書き換える)
    params: dict
        ノードの引数の値

    Returns
    ----------
    info: dict
        上書きの引数があれば confirmed を偽にし, source に理由を足し,
        unknown_reason を overridden にした情報
    """
    # 空でない上書きの引数の名前を並べて理由に追加
    names = [
        name for name in WEIGHT_OVERRIDE_PARAMS
        if params.get(name) not in (None, False, "", {}, [])
    ]
    if names:
        info["confirmed"] = False
        info["source"] = (
            f"{info['source']}。ただし {'、'.join(names)} で読む重みを変えて"
            "いるので、配布元の情報と合うか分からない"
        )
        info["unknown_reason"] = "overridden"

    return info


def attribution_text(info: dict) -> str:
    """
    ライセンスが求める表示の義務の文を作る関数

    Parameters
    ----------
    info: dict
        licenses と confirmed を持つ情報

    Returns
    ----------
    text: str
        画面にそのまま出す表示の義務 (複数のライセンスはライセンスごと).
        配布元の説明で確かめられなかったものと表に無いものは, 原文で確かめる
        案内
    """
    # 識別子ごとに頭の表から引き, 同じ文はまとめる (使う人が書いた
    # ライセンスも, 確認できたものと同じに引く)
    if (not info["confirmed"] and not user_written(info)) or (
        not info["licenses"]
    ):
        text = ATTRIBUTION_UNKNOWN
        return text
    parts: list[str] = []
    for license_id in info["licenses"]:
        key = license_id.strip().lower()
        duty = next(
            (value for prefix, value in ATTRIBUTION_TABLE
             if key.startswith(prefix)),
            ATTRIBUTION_UNKNOWN
        )
        parts.append(duty if len(info["licenses"]) == 1 else (
            f"{license_id}: {duty}"
        ))
    text = " ".join(dict.fromkeys(parts))

    return text


def credit_text(info: dict) -> Optional[str]:
    """
    出どころの表記の例を作る関数

    Parameters
    ----------
    info: dict
        hub_id, author, url, pinned_revision, license を持つ情報

    Returns
    ----------
    credit: Optional[str]
        作者, 保存場所, バージョン, ページ, ライセンスを並べた表記の例. 保存場所が
        分からなければ None
    """
    # 作者が読めなければ保存場所の組織の名前 (表記の例なので確認は利用者)
    hub_id = info["hub_id"]
    if not hub_id or not info["url"]:
        return None
    author = info["author"] or (
        hub_id.split("/")[0] if "/" in hub_id else None
    )
    revision = info["pinned_revision"] or info["revision"]
    credit = (
        (f"{author} の " if author else "") + f"{hub_id}"
        + (f" (リビジョン {revision[:12]})" if revision else "")
        + f", {info['url']}, ライセンス {info['license'] or '不明'}"
    )

    return credit


def user_written(info: dict) -> bool:
    """
    使う人が書いたライセンスを持つ情報かを返す関数

    Parameters
    ----------
    info: dict
        basis と licenses を持つ情報

    Returns
    ----------
    written: bool
        分類の元が使う人の記載 (user) で, ライセンスがある場合は True
    """
    # 分類の元と, ライセンスの有無
    written = info.get("basis") == "user" and bool(info["licenses"])

    return written


def unknown_reason(info: dict, status: str) -> Optional[str]:
    """
    「商用で使えるか分からない」の理由の印を決める関数

    Parameters
    ----------
    info: dict
        confirmed, gated, licenses と, 読めなかった場合の印
        (unknown_reason) を持つ情報
    status: str
        分類

    Returns
    ----------
    reason: Optional[str]
        UNKNOWN_REASON_NAMES のキーのどれか, 分類が unknown でなければ
        None
    """
    # 配布元の説明で確かめていないものは, 読めなかった所で決めた印 (無ければ
    # 読めなかったもの). 確かめたものと使う人が書いたものは, 申請制,
    # ライセンスが無い, 表に無いの順
    if status != "unknown":
        reason = None
    elif not info["confirmed"] and not user_written(info):
        reason = info.get("unknown_reason") or "not_read"
    elif info["gated"]:
        reason = "gated"
    elif not info["licenses"]:
        reason = "not_written"
    else:
        reason = "not_in_table"

    return reason


def finish_info(info: dict) -> dict:
    """
    読んだライセンスから分類, 再配布, 警告と説明を埋める関数

    Parameters
    ----------
    info: dict
        licenses, confirmed, gated, source を持つ情報 (書き換える)

    Returns
    ----------
    info: dict
        status, unknown_reason, redistributable, alert, message,
        attribution, credit を埋めた情報
    """
    # 複数のライセンスは最も厳しいもの. 配布元の説明で確かめていないもの
    # (読めなかった) と申請制の重みは, ライセンスに依らず分からないもの.
    # ただし使う人が書いたライセンスは, その記載で分類
    status = classify_licenses(info["licenses"])
    unconfirmed = not info["confirmed"] and not user_written(info)
    if status != "noncommercial" and (unconfirmed or info["gated"]):
        status = "unknown"
    info["status"] = status
    info["unknown_reason"] = unknown_reason(info, status)
    # 使う人の記載は配布元で確認していないので, 再配布しない側
    info["redistributable"] = (
        status == "commercial" and info.get("basis") != "user"
    )
    info["alert"] = status != "commercial"

    # 画面にそのまま出す説明 (ライセンス, 分類, 分からない理由と確認の手順)
    license_text = info["license"] or "不明"
    parts = [f"ライセンス: {license_text} ({LICENSE_STATUS_NAMES[status]})。"]
    if user_written(info):
        parts.append(USER_BASIS_TEXT)
    reason = info["unknown_reason"]
    if reason is not None:
        parts.append(f"{UNKNOWN_REASON_NAMES[reason]}。")
        parts.append(UNKNOWN_REASON_STEPS[reason])
    elif info["gated"] and status == "noncommercial":
        parts.append(
            "申請制の重みで、研究や評価だけに使い、商用の製品には使わない。"
        )
    elif status == "noncommercial":
        parts.append("研究や評価だけに使い、商用の製品には使わない。")
    info["message"] = "".join(parts)

    # 表示の義務と出どころの表記の例
    info["attribution"] = attribution_text(info)
    info["credit"] = credit_text(info)

    return info


def pretrained_info(
    unit: str, params: Optional[dict] = None, fetch: bool = True
) -> Optional[dict]:
    """
    ノードが読む学習済みの重みのライセンスの情報を返す関数

    ライセンスは配布元 (Hugging Face のモデルの説明など) から読み, 商用で
    使えないものと分からないものは警告 (alert) にする. Hugging Face から
    読むときは, 環境変数 HF_TOKEN (無ければ HUGGING_FACE_HUB_TOKEN) の
    トークンを使う

    Parameters
    ----------
    unit: str
        部品の名前 (hf.AutoModel, timm.Model など)
    params: Optional[dict] = None
        ノードの引数の値
    fetch: bool = True
        覚えた結果が無い場合にネットワークを使うか (環境変数
        HF_HUB_OFFLINE が 1 などの場合は使わない)

    Returns
    ----------
    info: Optional[dict]
        ライセンスの情報 (unit, library, model, hub_id, revision,
        pinned_revision, license, licenses, confirmed, status,
        unknown_reason, basis, redistributable, gated, alert, message,
        source, url, author, attribution, credit, size_bytes,
        num_params), 重みを読まない場合は None. 主なキーの意味は次の通り

        - status: classify_license と同じ分類
        - unknown_reason: unknown の理由の印 (UNKNOWN_REASON_NAMES のキー)
        - basis: 分類の元 (配布元の記載なら source, 使う人の記載なら user)
        - confirmed: 配布元の記載で確かめたか
        - redistributable: 推論パッケージにコピーしてよいか
        - pinned_revision: 読んだリビジョン
        - message: 画面に出す説明
        - source: 情報の出どころ
        - attribution: 表示の義務
        - credit: クレジット表記の例
        - url: 配布元のページ (torchvision ではモデルの文書のページ)
    """
    # 重みを読まない部品と引数の値では情報なし
    if params is not None and not isinstance(params, dict):
        raise TypeError("params は引数の名前と値の辞書にしてください。")
    spec = get_unit(unit)
    values = {param.name: param.default for param in spec.params}
    values.update(params or {})
    if not loads_weights(spec, values):
        return None

    # 部品の出どころごとに配布元の情報を読み, 分類と説明を付加
    if spec.source in ("transformers", "diffusers"):
        info = huggingface_info(values, fetch)
    elif spec.name == "timm.Model":
        info = timm_info(
            str(values.get("model_name") or ""), fetch,
            values.get("pretrained_cfg")
        )
    elif spec.source == "segmentation_models_pytorch" and (
        values.get("encoder_weights") is not None
    ):
        info = smp_info(values, fetch)
    elif spec.name == "tv.Model":
        info = torchvision_info(spec, values)
    else:
        info = library_info(spec, values)
    info = check_overrides(info, values)
    info["unit"] = unit
    info = finish_info(info)

    return info


def hub_weights_info(
    hub_id: str, revision: str = "main", fetch: bool = True,
    filename: Optional[str] = None
) -> dict:
    """
    Hugging Face の保存場所から読む外部の重みのライセンスの情報を返す関数

    定義の weights の hub に書いた保存場所について, pretrained_info と同じ
    読み方と分け方で情報を作る

    Parameters
    ----------
    hub_id: str
        Hugging Face の保存場所の名前
    revision: str = "main"
        バージョン
    fetch: bool = True
        覚えた結果が無い場合にネットワークを使うか
    filename: Optional[str] = None
        読むファイルの名前 (size_bytes はこのファイルの大きさ. None なら
        ライブラリが読むファイル)

    Returns
    ----------
    info: dict
        ライセンスの情報 (pretrained_info と同じ形. unit は None)
    """
    # 配布元の説明から読み, 分類と説明を付加
    info = make_info("huggingface", hub_id, hub_id, revision)
    fill_from_hub(info, fetch, filename)
    info["unit"] = None
    info = finish_info(info)

    return info


def file_weights_info(
    written: str, license_text: Optional[str] = None
) -> dict:
    """
    手元のファイルから読む外部の重みのライセンスの情報を返す関数

    定義の weights の path に書いたファイルは配布元が分からないので,
    分類の元を使う人の記載 (user) にした情報を作る. weights の license に
    書いたライセンスは classify_licenses で分類し, 書いていなければ分類を
    unknown, 理由の印を local_file にする

    Parameters
    ----------
    written: str
        定義に書いたパス
    license_text: Optional[str] = None
        定義の weights の license に書いたライセンスの識別子 (複数は
        カンマで区切る). 書いていなければ None

    Returns
    ----------
    info: dict
        ライセンスの情報 (pretrained_info と同じ形. unit は None.
        配布元で確認していないので confirmed は偽, 再配布は偽)
    """
    # 書いたライセンスの識別子を区切り, 空のものは除外
    info = make_info("file", written)
    info["basis"] = "user"
    info["unit"] = None
    info["licenses"] = [
        item.strip() for item in (license_text or "").split(",")
        if item.strip()
    ]
    info["license"] = ", ".join(info["licenses"]) or None

    # 書いていなければ配布元の情報が無いので分からないもの, 書いてあれば
    # 使う人の記載として分類
    if info["licenses"]:
        info["source"] = (
            "使う人が定義に書いた (手元のファイルで、配布元の記載とは"
            "照合していない)"
        )
    else:
        info["source"] = "読めなかった (手元のファイルで、配布元の情報が無い)"
        info["unknown_reason"] = "local_file"
    info = finish_info(info)

    return info
