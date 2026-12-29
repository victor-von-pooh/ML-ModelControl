# 公開のモデル (Hugging Face) の部品を, 配布元に届かない PC でも組み立てられるよ
# うにする部分. 部品は, 学習した重みを後から読むときも, 層の数や前処理の決まりを
# 配布元の設定のファイルから読む. そのファイルを定義の隣に写しておき, 組み立てる
# ときに先に見る
import contextvars
import importlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

from torch import nn

from ml_modelcontrol.registry import UnitSpec, get_unit

# 定義の隣の置き場所と, 写した設定の一覧の名前
PLACE, INDEX = "hub_settings", "index.json"

# 一覧の形のバージョン
INDEX_FORMAT_VERSION = 1

# 写すファイル. config.json は, どの部品も読む. 残りは, 画像と音の値の直し方と,
# 文 1 つを 1 つの数の並びにまとめる方法で, 配布元にあるときだけ写す
CONFIG = "config.json"
FILES = (CONFIG, "preprocessor_config.json", "processor_config.json",
         "modules.json", "1_Pooling/config.json")

# 学習済みの重みを読んでも読まなくても, 同じ計算の部品になるライブラリ.
# torchvision には, 重みを読むときだけ入力の直し方が変わるモデル (Inception な
# ど) があるので入れない
WEIGHT_FREE = (
    "transformers", "diffusers", "timm", "segmentation_models_pytorch"
)


@dataclass
class HubReading:
    # 写した設定の置き場所 (分からなければ None) と, 配布元の学習済みの重みを読
    # むか
    place: Optional[Path] = None
    pretrained: bool = True


# 組み立てで配布元から何を読むか (build_model の中だけで設定)
HUB_READING: contextvars.ContextVar[HubReading] = contextvars.ContextVar(
    "HUB_READING", default=HubReading()
)


def save_hub_settings(
    spec: Mapping[str, Any], directory: Union[str, Path]
) -> list[str]:
    """
    定義が使う公開のモデルの設定のファイルを, 定義の隣に写す関数

    ネットワークは使わない. 一度組み立てた定義なら, 要るファイルは手元の保存場所
    にある. 前に写したものは残し, 同じモデルは写し直す

    Parameters
    ----------
    spec: Mapping[str, Any]
        モデルの定義 (式でつないだモデルの定義も渡せる)
    directory: Union[str, Path]
        定義を置くディレクトリ. この中の hub_settings に写す

    Returns
    ----------
    missing: list[str]
        設定が手元に無くて写せなかったモデルの名前
    """
    place = Path(directory) / PLACE
    rows, missing = read_index(place), []
    for model_name, revision in hub_models(spec):
        found = kept_files(model_name, revision)
        if CONFIG not in found:
            missing.append(model_name)
            continue
        row = find_row(rows, model_name, revision)
        if row is None:
            row = {"model_name": model_name, "revision": revision,
                   "commit": None, "folder": str(len(rows) + 1)}
            rows.append(row)
        row["commit"] = commit_of(found[CONFIG])
        folder = place / row["folder"]
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for name, path in found.items():
            (folder / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(path, folder / name)
    if rows:
        (place / INDEX).write_text(json.dumps({
            "format_version": INDEX_FORMAT_VERSION, "models": rows
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return missing


def hub_models(spec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """
    定義が使う公開のモデルの名前とリビジョンを, 重ならないように返す関数

    Parameters
    ----------
    spec: Mapping[str, Any]
        モデルの定義

    Returns
    ----------
    models: list[tuple[str, str]]
        名前とリビジョン
    """
    models: dict[tuple[str, str], None] = {}
    for graph in graphs_of(spec):
        for node in (graph.get("nodes") or {}).values():
            try:
                unit = get_unit(str(node.get("unit")))
            except KeyError:
                continue
            name = hub_name(unit, node.get("params") or {})
            if name is not None:
                models[name] = None

    return list(models)


def graphs_of(spec: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """
    定義の中の, ノードを持つ部分を順に返す関数

    Parameters
    ----------
    spec: Mapping[str, Any]
        モデルの定義

    Yields
    ----------
    graph: Mapping[str, Any]
        定義の本体, 部分モデル, 式でつないだモデルの 1 つずつ
    """
    yield spec
    for graph in (spec.get("subgraphs") or {}).values():
        yield graph
    for item in (spec.get("models") or {}).values():
        yield from graphs_of(item["spec"])


def hub_name(
    unit: UnitSpec, params: Mapping[str, Any]
) -> Optional[tuple[str, str]]:
    """
    部品が読む公開のモデルの名前とリビジョンを返す関数

    Parameters
    ----------
    unit: UnitSpec
        部品
    params: Mapping[str, Any]
        定義に書いた引数

    Returns
    ----------
    name: Optional[tuple[str, str]]
        名前とリビジョン (設定を配布元から読む部品でなければ None)
    """
    names = {param.name for param in unit.params}
    written = params.get("model_name")
    if not {"model_name", "revision"} <= names or not written:
        return None
    name = (str(written), str(params.get("revision") or "main"))

    return name


def kept_files(model_name: str, revision: str) -> dict[str, Path]:
    """
    手元にある, 公開のモデルの設定のファイルを返す関数

    Parameters
    ----------
    model_name: str
        モデルの名前かディレクトリ
    revision: str
        リビジョン

    Returns
    ----------
    found: dict[str, Path]
        ファイルの名前から場所 (手元に無いものは除く)
    """
    folder = Path(model_name).expanduser()
    if folder.is_dir():
        places = {name: folder / name for name in FILES}
        return {name: path for name, path in places.items() if path.is_file()}
    hub = importlib.import_module("huggingface_hub")
    places = {
        name: hub.try_to_load_from_cache(model_name, name, revision=revision)
        for name in FILES
    }

    # 配布元に無いと分かっているファイルは, 文字でない印が返る
    found = {name: Path(path) for name, path in places.items()
             if isinstance(path, str)}

    return found


def commit_of(path: Path) -> Optional[str]:
    """
    手元の保存場所のファイルから, コミットのハッシュを返す関数

    Parameters
    ----------
    path: Path
        ファイルの場所

    Returns
    ----------
    commit: Optional[str]
        ハッシュ (保存場所の中のファイルでなければ None)
    """
    folder = path.parent
    commit = folder.name if folder.parent.name == "snapshots" else None

    return commit


def read_index(place: Path) -> list[dict]:
    """
    写した設定の一覧を読む関数

    Parameters
    ----------
    place: Path
        写した設定の置き場所

    Returns
    ----------
    rows: list[dict]
        モデルの名前 (model_name), 定義に書いてあったリビジョン (revision), 写し
        たファイルのコミット (commit), フォルダの名前 (folder). 写していなければ
        空

    Raises
    ----------
    ValueError
        新しい形の一覧の場合
    """
    path = place / INDEX
    if not path.is_file():
        return []
    index = json.loads(path.read_text(encoding="utf-8"))
    version = index.get("format_version")
    if version != INDEX_FORMAT_VERSION:
        raise ValueError(
            f"公開のモデルの設定の一覧 ({path}) は、この ML-ModelControl では"
            f"読めない形 (バージョン {version}) です。ML-ModelControl を新しく"
            "してください。"
        )

    return index["models"]


def find_row(
    rows: list[dict], model_name: str, revision: str
) -> Optional[dict]:
    """
    名前とリビジョンの合う行を返す関数

    Parameters
    ----------
    rows: list[dict]
        写した設定の一覧
    model_name: str
        モデルの名前
    revision: str
        リビジョン. 定義に書いてあった名前でも, コミットのハッシュでもよい

    Returns
    ----------
    row: Optional[dict]
        行 (無ければ None)
    """
    row = next((row for row in rows if row["model_name"] == model_name
                and revision in (row["revision"], row["commit"])), None)

    return row


def build_unit(unit: UnitSpec, params: dict[str, Any]) -> nn.Module:
    """
    部品を作る関数. 配布元の重みを読まないときは, 写した設定を先に見る

    Parameters
    ----------
    unit: UnitSpec
        部品
    params: dict[str, Any]
        引数

    Returns
    ----------
    module: nn.Module
        作った部品

    Raises
    ----------
    ValueError
        写した設定では作れない場合
    """
    reading = HUB_READING.get()
    if not reading.pretrained and unit.source in WEIGHT_FREE:
        params = {**params, **unit.offline}
    name = hub_name(unit, params)
    if name is None or reading.place is None or params.get(
        "pretrained", True
    ):
        return unit.builder(**params)
    row = find_row(read_index(reading.place), *name)
    if row is None:
        return unit.builder(**params)

    # 部品には写したフォルダを渡し, 画面に出る名前は, 配布元の名前に戻す
    folder = str(reading.place / Path(row["folder"]).name)
    try:
        module = unit.builder(**{**params, "model_name": folder})
    except ValueError as error:
        raise ValueError(str(error).replace(folder, name[0])) from error
    if getattr(module, "model_name", None) == folder:
        module.model_name = name[0]

    return module
