# 小さくするもの, 満たす式, 測る値を 1 行の式で書くときの, 書き方の決まり.
# 計算はしないので PyTorch を読まない (問題の設定の画面が, 書いた式を
# その場で確かめるため). 計算は compute.py. 式は構文木で読み, Python の
# コードとしては実行しない (書いた式から任意の処理を動かせないように)
import ast
import keyword
import re
import unicodedata
from typing import Iterable, Optional, Union

# 式の長さと, 構文木の大きさと深さの上限 (計算が終わらない式を断るため)
MAX_LENGTH = 2000
MAX_NODES = 800
MAX_DEPTH = 40

# 重ねた微分と at の回数の上限 (微分は 1 回重ねるごとに, 計算の時間とメモリが
# 数倍になるため)
MAX_NESTED = 6

# 書ける数の大きさの上限 (小数にできない大きさの整数を断るため)
MAX_NUMBER = 1e300

# いつでも使える数の名前
CONSTANTS = ("pi",)

# 軸をまとめる関数に, 名前を付けて書く引数. keepdim=True は, まとめた軸を
# 長さ 1 で残す
KEEPING = ("dim", "keepdim")

# 名前を付けて書く整数の引数の, 一番小さい値 (dim は後ろからも数えるので除く)
LEAST = {"stride": 1, "pad": 0}

# einsum の 1 つ目の書き方. 例: ij,jk->ik
SUBSCRIPTS = re.compile(r"[A-Za-z]+(,[A-Za-z]+)*->[A-Za-z]*")

# 比べる記号と, 満たす式での意味
RELATIONS = {ast.Eq: "==", ast.Lt: "<=", ast.LtE: "<=", ast.Gt: ">=",
             ast.GtE: ">="}

# キーボードで打ちにくい記号と, 数式でよく使う記号の読み替え
REPLACEMENTS = (
    ("^", "**"), ("²", "**2"), ("³", "**3"), ("≦", "<="), ("≤", "<="),
    ("≧", ">="), ("≥", ">="), ("×", "*"), ("·", "*"), ("÷", "/"),
    ("−", "-"), ("（", "("), ("）", ")"), ("［", "["), ("］", "]"),
    ("，", ","), ("、", ","),
    ("＝", "="), ("＋", "+"), ("＊", "*"), ("／", "/"), ("：", ":"),
    ("π", "pi"), ("　", " ")
)

# 値や大きさを [ ] で囲まずに並べる関数と, 並べ始める引数の場所. 囲むと 1 つの
# 値になり, cat([a, b], dim=1) は何もつながずに進んでしまう
SPREAD = {"cat": 0, "stack": 0, "zeros": 0, "ones": 0, "normal": 0,
          "uniform": 0, "reshape": 1, "randint": 1}

# 関数の表. args は並べて書く引数の数の下限と上限 (上限が None なら
# いくつでも), options は名前を付けて書く引数, label は画面に出す説明
FUNCTIONS = {
    # 微分と, 場所を決めた値
    "d": {"args": (2, None), "options": (),
          "label": "微分。d(u, x) は u を x で微分した値、d(u, x, x) は 2 回"
                   "微分した値"},
    "at": {"args": (1, 1), "options": None,
           "label": "決めた場所での値。at(u, t=0) は t を 0 にした u、"
                    "at(u, x=a, t=b) は a と b に並べた点での u。繰り返しの状"
                    "態には 1 歩分の値も渡せる。at(out, w=w[-1]) は最後の w で"
                    "の out で、out の中の sum(w) は 1 歩分の合計になる。歩の"
                    "番号を使う量には step=50 のように番号も渡す"},
    # まとめる
    "mean": {"args": (1, 1), "options": KEEPING, "label": "平均"},
    "sum": {"args": (1, 1), "options": KEEPING,
            "label": "合計。sum(x, dim=1, keepdim=True) は、合計した軸を長さ "
                     "1 で残すので、x / sum(x, dim=1, keepdim=True) のように割"
                     "れる。ほかのまとめる関数も同じ"},
    "prod": {"args": (1, 1), "options": KEEPING, "label": "全ての積"},
    "max": {"args": (1, None), "options": KEEPING,
            "label": "最大。2 つ以上並べると、位置ごとに大きい方"},
    "min": {"args": (1, None), "options": KEEPING,
            "label": "最小。2 つ以上並べると、位置ごとに小さい方"},
    "var": {"args": (1, 1), "options": KEEPING, "label": "分散"},
    "std": {"args": (1, 1), "options": KEEPING, "label": "標準偏差"},
    "norm": {"args": (1, 1), "options": KEEPING,
             "label": "長さ (2 乗の合計の平方根)"},
    "logsumexp": {"args": (1, 1), "options": KEEPING,
                  "label": "exp の合計の log"},
    "count": {"args": (1, 1), "options": KEEPING,
              "label": "成り立つものの数。count(x > 0) のように書く"},
    # 要素ごとの計算
    "abs": {"args": (1, 1), "options": (),
            "label": "絶対値 (複素数なら大きさ)"},
    "sqrt": {"args": (1, 1), "options": (), "label": "平方根"},
    "exp": {"args": (1, 1), "options": (), "label": "指数関数"},
    "log": {"args": (1, 1), "options": (), "label": "自然対数"},
    "sin": {"args": (1, 1), "options": (), "label": "正弦"},
    "cos": {"args": (1, 1), "options": (), "label": "余弦"},
    "tan": {"args": (1, 1), "options": (), "label": "正接"},
    "atan2": {"args": (2, 2), "options": (),
              "label": "向きの角度。atan2(縦, 横)"},
    "sinh": {"args": (1, 1), "options": (), "label": "双曲線正弦"},
    "cosh": {"args": (1, 1), "options": (), "label": "双曲線余弦"},
    "tanh": {"args": (1, 1), "options": (), "label": "双曲線正接"},
    "sigmoid": {"args": (1, 1), "options": (), "label": "シグモイド"},
    "relu": {"args": (1, 1), "options": (),
             "label": "0 より小さい値を 0 にする"},
    "softplus": {"args": (1, 1), "options": (),
                 "label": "滑らかな relu"},
    "softmax": {"args": (1, 1), "options": ("dim",),
                "label": "合計が 1 の割合にする"},
    "log_softmax": {"args": (1, 1), "options": ("dim",),
                    "label": "softmax の log"},
    "cdf": {"args": (1, 1), "options": (),
            "label": "標準正規分布で、その値以下になる確率"},
    "sign": {"args": (1, 1), "options": (), "label": "符号"},
    "round": {"args": (1, 1), "options": (), "label": "四捨五入"},
    "floor": {"args": (1, 1), "options": (),
              "label": "その値以下で最も大きい整数。floor(-0.5) は -1"},
    "ceil": {"args": (1, 1), "options": (),
             "label": "その値以上で最も小さい整数。ceil(0.2) は 1"},
    "int": {"args": (1, 1), "options": (),
            "label": "小数点の下を切り捨てた整数。int(-0.5) は 0。番号に使う"
                     "ときに書く"},
    "clip": {"args": (3, 3), "options": (),
             "label": "範囲に収める。clip(x, 下限, 上限)"},
    "where": {"args": (3, 3), "options": (),
              "label": "条件で選ぶ。where(条件, 成り立つ所, 他の所)。選ぶ値が"
                       "どちらも整数なら整数"},
    # 複素数
    "real": {"args": (1, 1), "options": (), "label": "実部"},
    "imag": {"args": (1, 1), "options": (), "label": "虚部"},
    "conj": {"args": (1, 1), "options": (), "label": "共役"},
    "angle": {"args": (1, 1), "options": (), "label": "位相"},
    "complex": {"args": (2, 2), "options": (),
                "label": "実部と虚部から複素数を作る"},
    "polar": {"args": (2, 2), "options": (),
              "label": "大きさと位相から複素数を作る"},
    # 形
    "reshape": {"args": (2, None), "options": (),
                "label": "値の順を変えずに、形だけを変える。"
                         "reshape(x, 3, -1) の -1 は残りの数から決まる"},
    "cat": {"args": (1, None), "options": ("dim",),
            "label": "今ある軸に沿ってつなぐ。cat(a, b, dim=1)。dim を書か"
                     "なければ先頭の軸"},
    "stack": {"args": (1, None), "options": ("dim",),
              "label": "新しい軸を作って並べる。stack(a, b, dim=1)。dim を"
                       "書かなければ先頭の軸で、[a, b] と同じ"},
    "zeros": {"args": (1, None), "options": (),
              "label": "0 の表。zeros(3, 2) は 3 行 2 列"},
    "ones": {"args": (1, None), "options": (),
             "label": "1 の表。ones(3, 2) は 3 行 2 列。全て 5 の表は "
                      "5 * ones(3, 2)"},
    "arange": {"args": (1, 1), "options": (),
               "label": "0 から始まる整数の並び。arange(5) は 0 から 4"},
    "linspace": {"args": (3, 3), "options": (),
                 "label": "間隔の等しい並び。linspace(0, 1, 50) は 0 から 1 "
                          "の 50 点"},
    "put": {"args": (3, 3), "options": (),
            "label": "1 か所を替える。put(x, i, v) は、x の i 番目を v に"
                     "替えたもの (元の x は変わらない)"},
    # 番号
    "one_hot": {"args": (2, 2), "options": (),
                "label": "番号の所だけ 1、他は 0 の並び。one_hot(番号, 種類の"
                         "数)"},
    "argmax": {"args": (1, 1), "options": KEEPING,
               "label": "最大の値の番号。軸が 2 つ以上なら、argmax(x, dim=-1) "
                        "のように軸を書く"},
    "argmin": {"args": (1, 1), "options": KEEPING,
               "label": "最小の値の番号。軸が 2 つ以上なら、argmin(x, dim=-1) "
                        "のように軸を書く"},
    "argsort": {"args": (1, 1), "options": ("dim",),
                "label": "最後の軸に沿って、小さい順に並べたときの番号。表の列"
                         "ごとなら argsort(x, dim=0)"},
    "sum_at": {"args": (3, 3), "options": ("dim",),
               "label": "番号ごとの合計。sum_at(v, i, n) の k 番目は、i が k "
                        "の位置にある v を全て足した値 (そういう位置が"
                        "無ければ 0)。x[i] と逆の向きで、頂点につながる辺の値"
                        "をまとめるときに使う。n は番号の数で、並びを書くと"
                        "その長さにする"},
    "min_at": {"args": (3, 3), "options": ("dim",),
               "label": "番号ごとの最小。書き方は sum_at と同じ。値の無い番号"
                        "は無限大 (整数なら、最も大きい整数)"},
    "max_at": {"args": (3, 3), "options": ("dim",),
               "label": "番号ごとの最大。書き方は sum_at と同じ。値の無い番号"
                        "はマイナスの無限大 (整数なら、最も小さい整数)"},
    # 並びと格子
    "roll": {"args": (2, 2), "options": ("dim",),
             "label": "端をつないでずらす。roll(x, 1)。dim を書かなければ最後の"
                      "軸をずらすので、列が 2 つ以上ある表の行をずらすときは "
                      "roll(x, 1, dim=0)"},
    "diff": {"args": (1, 1), "options": ("dim",),
             "label": "最後の軸の、隣との差。表の行どうしなら diff(x, dim=0)"},
    "cumsum": {"args": (1, 1), "options": ("dim",),
               "label": "最後の軸に沿った累計 (整数なら整数)。表の上の行から"
                        "足すなら cumsum(x, dim=0)"},
    "cumprod": {"args": (1, 1), "options": ("dim",),
                "label": "最後の軸に沿って、先頭から順に掛けた積。表の上の行か"
                         "ら掛けるなら cumprod(x, dim=0)"},
    "sort": {"args": (1, 1), "options": ("dim",),
             "label": "最後の軸に沿って、小さい順に並べる。表の列ごとに並べる"
                      "なら sort(x, dim=0)"},
    "fft": {"args": (1, 1), "options": ("dim",),
            "label": "フーリエ変換 (大きさを保つ)"},
    "ifft": {"args": (1, 1), "options": ("dim",),
             "label": "逆フーリエ変換 (大きさを保つ)"},
    "fft2": {"args": (1, 1), "options": (),
             "label": "縦と横の 2 次元のフーリエ変換"},
    "ifft2": {"args": (1, 1), "options": (),
              "label": "縦と横の 2 次元の逆フーリエ変換"},
    "stft": {"args": (3, 3), "options": (),
             "label": "短い区間ごとのフーリエ変換 (Hann window)。"
                      "stft(x, 区間の長さ, ずらす数) の最後の 2 つの軸は、"
                      "周波数と時刻"},
    "istft": {"args": (3, 4), "options": (),
              "label": "stft の逆。周波数と時刻の表を波形に戻す。"
                       "istft(X, 区間の長さ, ずらす数) の X は複素数で、強さと"
                       "位相の表なら polar(強さ, 位相) を渡す。波形の長さは (時"
                       "刻の数 - 1) x ずらす数。元の波形と長さをそろえるなら、"
                       "4 つ目に長さか元の波形を書く"},
    "conv": {"args": (2, 2), "options": ("stride", "pad"),
             "label": "畳み込み (w は裏返さない)。conv(x, w) の w は、長さ "
                      "なら x の最後の軸、縦 × 横 なら最後の 2 つの軸、奥行き "
                      "× 縦 × 横 なら最後の 3 つの軸に掛けるフィルタ。出す数 "
                      "× 入れる数 × 長さ (か 縦 × 横、奥行き × 縦 × 横) なら、"
                      "チャンネルを混ぜる重み。stride は動かす幅、pad は端に"
                      "足す 0 の数。幅 3 の w なら pad=1、幅 5 なら pad=2 で、"
                      "結果が x と同じ大きさになる"},
    "blur": {"args": (2, 2), "options": ("dim",),
             "label": "ぼかす。blur(x, 4) は、最後の 2 つの軸 (縦と横) を画素 4 "
                      "つ分の広がり (ガウス関数の標準偏差) でぼかした、x と同じ大"
                      "きさの値。最後の 3 つの軸なら blur(x, [2, 2, 2])、1 つの軸"
                      "だけなら blur(x, 5, dim=1)。広がりは式でもよく、0 以下なら"
                      "ぼかさない。blur(x, 8 * (1 - progress / 0.6)) は、学習の始"
                      "めの 6 割で、だんだん元の x に近づく"},
    "resample": {"args": (2, 2), "options": (),
                 "label": "決めた場所の値を、間を埋めて取り出す。"
                          "resample(x, p) の p の最後の軸は x の番号 "
                          "(小数も可) で、2 つなら縦、横の順。端の外は端の値"},
    "between": {"args": (2, 2), "options": (),
                "label": "行と行の間も並べる。between(x, 10) は、隣り合う行の間"
                         "を直線で 10 等分した点を足した並び。1 行が 1 つの時刻"
                         "の動きで、時刻と時刻の間も確かめるときに使う"},
    # カメラと光線
    "rays": {"args": (3, 4), "options": (),
             "label": "写真の画素を通る光線。光線 = rays(image, camera_pose, "
                      "camera_intrinsics) と名前を付けると、光線[0] が始点、光"
                      "線[1] が向き、光線[2] が画素の色で、どれも 1 枚ごとに画素"
                      "の数だけ並ぶ (左上から右へ順に)。学習で一部だけを使うな"
                      "ら、4 つ目に画素の番号を randint(32 * 32, 64) のように書"
                      "く。32 × 32 の画像から 64 本で、更新のたびに引き直す。始"
                      "点 + 深度 * 向き で、深度の画像の値から、表面の点になる"},
    # 行列と点
    "transpose": {"args": (1, 1), "options": (), "label": "転置"},
    "trace": {"args": (1, 1), "options": (), "label": "対角の合計"},
    "det": {"args": (1, 1), "options": (), "label": "行列式"},
    "logdet": {"args": (1, 1), "options": (), "label": "行列式の log"},
    "inv": {"args": (1, 1), "options": (),
            "label": "逆行列。inv(A) @ b を計算するなら、solve(A, b) の方が正"
                     "確"},
    "solve": {"args": (2, 2), "options": (),
              "label": "連立方程式の解。solve(A, b) は A @ x = b になる x。b "
                       "が表なら列ごとに解く。行ごとに解くときは "
                       "transpose(solve(A, transpose(b)))。A が transpose(X) "
                       "@ X の形なら lstsq を使う (solve では、解けないことに"
                       "気付けない場合がある)"},
    "lstsq": {"args": (2, 3), "options": (),
              "label": "最小 2 乗法の解。lstsq(X, y) は X @ w と y の差の 2 乗"
                       "の合計が最小の w。lstsq(X, y, 0.01) は、差の 2 乗の合"
                       "計に、w の 2 乗の合計の 0.01 倍を足した値が最小の w "
                       "(リッジ回帰)"},
    "expm": {"args": (1, 1), "options": (), "label": "行列の指数関数"},
    "svd": {"args": (1, 1), "options": (),
            "label": "特異値分解。svd(A)[1] が特異値 (大きい順)、[0] と [2] "
                     "の列が左と右の特異ベクトル。同じ大きさの特異値があると、"
                     "[0] と [2] の勾配は計算できない (NaN になる)"},
    "eigh": {"args": (1, 1), "options": (),
             "label": "対称な行列の固有値。eigh(A)[0] が固有値 (小さい順)、"
                      "[1] の列が固有ベクトル"},
    "cross": {"args": (2, 2), "options": (),
              "label": "3 次元の外積 (最後の軸が 3 つの成分)"},
    "einsum": {"args": (2, None), "options": (),
               "label": "軸に名前を付けて掛け、残さない軸を合計する。"
                        "einsum('ij,jk->ik', a, b) は a @ b と同じ"},
    "eye": {"args": (1, 1), "options": (),
            "label": "単位行列。eye(3) は 3 行 3 列"},
    "dist": {"args": (1, 2), "options": (),
             "label": "点どうしの距離。dist(p) は全ての 2 点の組、dist(p, q) "
                      "は p と q の全ての組。件 × 点の数 × 次元 なら、件ごとに"
                      "計算する"},
    "chamfer": {"args": (2, 2), "options": (),
                "label": "点の集まりどうしの距離 (Chamfer distance)。件 × 点"
                         "の数 × 次元 なら、件ごとの距離の平均"},
    # よく使う loss
    "mse": {"args": (2, 2), "options": (),
            "label": "差の 2 乗の平均 (複素数なら差の大きさ)"},
    "mae": {"args": (2, 2), "options": (), "label": "差の絶対値の平均"},
    "huber": {"args": (2, 2), "options": (),
              "label": "Huber loss (大きな外れに強い)"},
    "ce": {"args": (2, 2), "options": (),
           "label": "cross entropy。ce(logits, 番号)"},
    "bce": {"args": (2, 2), "options": (),
            "label": "binary cross entropy。bce(logits, 0 か 1)"},
    "kl": {"args": (2, 3), "options": (),
           "label": "KL divergence。kl(手本の logits, モデルの logits)。"
                    "3 つ目に条件を書くと、成り立つ位置だけの平均"},
    "logp": {"args": (2, 2), "options": (),
             "label": "番号の列の log 確率の、1 件ごとの合計。logp(logits, "
                      "番号)。番号が -100 の位置は数えない"},
    "gauss_kl": {"args": (2, 2), "options": (),
                 "label": "KL divergence の要素ごとの平均。gauss_kl(平均, 分散の "
                          "log) の正規分布を、標準正規分布と比べる"},
    "nce": {"args": (2, 2), "options": ("temperature",),
            "label": "InfoNCE。同じ番号の行どうしを近づけ、他を遠ざける。"
                     "temperature は温度 (書かなければ 0.1)"},
    "cosine": {"args": (2, 2), "options": (),
               "label": "コサイン類似度"},
    # 学習の道具
    "stop": {"args": (1, 1), "options": (),
             "label": "ここから先へ勾配を流さない"},
    "noise": {"args": (1, 1), "options": (),
              "label": "同じ形の標準正規分布の乱数"},
    "uniform_noise": {"args": (1, 1), "options": (),
                      "label": "同じ形の、0 から 1 の一様な乱数"},
    "normal": {"args": (1, None), "options": (),
               "label": "標準正規分布の乱数。normal(256, 2) は 256 件 2 列"},
    "uniform": {"args": (1, None), "options": (),
                "label": "0 から 1 の一様な乱数。uniform(256, 2) は 256 件 "
                         "2 列"},
    "randint": {"args": (2, None), "options": (),
                "label": "整数の乱数。randint(10, 256) は 0 から 9 を 256 件"},
    "pick": {"args": (1, 1), "options": (),
             "label": "確率に従って、番号を 1 つ引く乱数。pick(logits) は最後"
                      "の軸から引く。勾配は流れない"},
}

# NumPy や PyTorch などでよく使われる名前で, 上の関数に無いものと, 同じ値になる
# 書き方. 書いた人に, 名前の後ろに続けて伝える
OTHER_NAMES = {name: text for names, text in (
    # 作る
    ("full", "((3, 2), 0.5) は 0.5 * ones(3, 2)"),
    ("zeros_like", "(x) は 0 * x"), ("ones_like", "(x) は 1 + 0 * x"),
    ("full_like", "(x, 0.5) は 0.5 + 0 * x"),
    ("logspace", "(0, 2, 5) は 10^linspace(0, 2, 5)"),
    ("rand", "(3, 2) は uniform(3, 2)"), ("randn", "(3, 2) は normal(3, 2)"),
    ("rand_like", "(x) は uniform_noise(x)"),
    ("randn_like", "(x) は noise(x)"),
    ("randperm", "(5) は argsort(uniform(5))"),
    ("bernoulli", "(p) は where(uniform_noise(p) < p, 1, 0)"),
    ("multinomial", "(p, 1) は pick(log(p))"),
    # 要素ごと
    ("ln", "(x) は log(x)"), ("log2", "(x) は log(x) / log(2)"),
    ("log10", "(x) は log(x) / log(10)"), ("log1p", "(x) は log(1 + x)"),
    ("expm1", "(x) は exp(x) - 1"), ("square", "(x) は x^2"),
    ("pow power", "(x, 3) は x^3"), ("add", "(x, y) は x + y"),
    ("subtract sub", "(x, y) は x - y"), ("multiply mul", "(x, y) は x * y"),
    ("divide div", "(x, y) は x / y"), ("reciprocal", "(x) は 1 / x"),
    ("floor_divide", "(x, 2) は floor(x / 2)"),
    ("mod remainder", "(x, 2) は x % 2"),
    ("fmod", "(x, 2) は x - 2 * int(x / 2)"),
    ("trunc", "(x) は int(x)"), ("clamp", "(x, 0, 1) は clip(x, 0, 1)"),
    ("maximum fmax", "(x, y) は max(x, y)"),
    ("minimum fmin", "(x, y) は min(x, y)"),
    ("asin arcsin", "(x) は atan2(x, sqrt(1 - x^2))"),
    ("acos arccos", "(x) は atan2(sqrt(1 - x^2), x)"),
    ("atan arctan", "(x) は atan2(x, 1)"),
    ("arctan2", "(y, x) は atan2(y, x)"),
    ("hypot", "(x, y) は sqrt(x^2 + y^2)"),
    ("deg2rad radians", "(x) は x * pi / 180"),
    ("gelu", "(x) は x * cdf(x)"), ("silu swish", "(x) は x * sigmoid(x)"),
    ("leaky_relu", "(x, 0.1) は max(x, 0.1 * x)"),
    ("elu", "(x) は where(x > 0, x, exp(x) - 1)"),
    ("logsigmoid", "(x) は -softplus(-x)"),
    ("erf", "(x) は 2 * cdf(sqrt(2) * x) - 1"),
    ("erfc", "(x) は 2 * cdf(-sqrt(2) * x)"),
    ("heaviside", "(x, 0) は where(x > 0, 1, 0)"),
    ("logical_and", "(x > 0, y > 0) は min(x > 0, y > 0)"),
    ("logical_or", "(x > 0, y > 0) は max(x > 0, y > 0)"),
    ("logical_not", "(x > 0) は x <= 0"),
    ("masked_fill", "(x, x > 0, 0) は where(x > 0, 0, x)"),
    # まとめる
    ("average", "(x) は mean(x)"), ("amax", "(A, dim=1) は max(A, dim=1)"),
    ("amin", "(A, dim=1) は min(A, dim=1)"),
    ("ptp", "(x) は max(x) - min(x)"),
    ("count_nonzero", "(x > 0) は count(x > 0)"),
    ("any", "(x > 0) は max(x > 0)"), ("all", "(x > 0) は min(x > 0)"),
    ("median", "(x) は、x が 5 個なら sort(x)[2]"),
    ("quantile", "(x, 0.25) は、x が 5 個なら sort(x)[1]"),
    ("topk", "(x, 2) は、値だけなら -sort(-x)[:2]、番号なら argsort(-x)[:2]"),
    ("bincount", "(i) は、番号が 0 から 3 なら sum(one_hot(i, 4), dim=0)"),
    ("segment_sum scatter_add", "(A, i, 4) は sum_at(A, i, 4)"),
    ("segment_min", "(A, i, 4) は min_at(A, i, 4)"),
    ("segment_max", "(A, i, 4) は max_at(A, i, 4)"),
    # 1 つも入らない番号は 0 / 0 にせず, PyTorch と同じ 0 になる書き方
    ("segment_mean scatter_mean", "(A, i, 4) は sum_at(A, i, 4) / "
                                  "max(1, sum_at(1 + 0 * A, i, 4))"),
    ("corrcoef", "(x, y) は cosine(x - mean(x), y - mean(y))"),
    # 軸と形
    ("view", "(A, 2, -1) は reshape(A, 2, -1)"),
    ("flatten ravel", "(A) は reshape(A, -1)"),
    ("unsqueeze expand_dims", "(x, 1) は stack(x, dim=1)"),
    ("squeeze", "(x, 1) は x[:, 0]"),
    ("permute", "(x, 2, 0, 1) は einsum('abc->cab', x)"),
    ("swapaxes", "(A, 0, 1) は、A が表なら transpose(A)"),
    ("concatenate concat", "((x, y)) は cat(x, y)"),
    ("hstack", "((A, B)) は、表なら cat(A, B, dim=1)、並びなら cat(A, B)"),
    ("vstack", "((A, B)) は、表なら cat(A, B)、並びなら stack(A, B)"),
    ("chunk split", "(i, 2) は、i が 4 個なら i[:2] と i[2:]"),
    ("tile", "(x, 2) は cat(x, x)"),
    ("repeat_interleave", "(x, 2) は、x が 5 個なら x[int(arange(10) / 2)]"),
    ("repeat", "(x, 2) は、全体を繰り返すなら cat(x, x)、1 つずつ繰り返すなら "
               "x[int(arange(10) / 2)] (x が 5 個のとき)"),
    ("expand", "(x, 3, 5) は x + zeros(3, 5)"),
    ("broadcast_to", "(x, (3, 5)) は x + zeros(3, 5)"),
    ("flip", "(x) は、x が 5 個なら x[4 - arange(5)]"),
    ("pad", "(x, (1, 2)) は cat(zeros(1), x, zeros(2))"),
    ("take", "(x, i) は x[i]"), ("index_select gather", "(x, 0, i) は x[i]"),
    ("diag", "(x) は、x が 5 個の並びなら x * eye(5)、表なら "
             "einsum('ii->i', x)"),
    ("diagonal", "(A) は einsum('ii->i', A)"),
    ("tril", "(A) は、A が 4 × 4 なら where(reshape(arange(4), 4, 1) >= "
             "reshape(arange(4), 1, 4), A, 0)"),
    ("triu", "(A) は、A が 4 × 4 なら where(reshape(arange(4), 4, 1) <= "
             "reshape(arange(4), 1, 4), A, 0)"),
    # 行列
    ("dot", "(x, y) は x @ y"), ("inner vdot", "(x, y) は sum(x * y)"),
    ("matmul mm bmm", "(A, B) は A @ B"),
    ("outer", "(x, y) は einsum('i,j->ij', x, y)"),
    ("kron", "(A, B) は、どちらも 4 × 4 なら "
             "reshape(einsum('ij,kl->ikjl', A, B), 16, 16)"),
    ("slogdet", "(A) の 2 つ目の値は log(abs(det(A)))"),
    ("pinv", "(A) は、A が 4 行なら lstsq(A, eye(4))"),
    ("matrix_exp", "(A) は expm(A)"), ("cdist", "(A, B) は dist(A, B)"),
    # 信号と画像
    ("rfft", "(x) は、x が 5 個なら sqrt(5) * fft(x)[:3]"),
    ("fftshift", "(x) は、x が 5 個なら roll(x, 2)"),
    ("conv1d conv2d conv3d correlate", "(x, w) は conv(x, w)"),
    ("convolve", "(x, w) は、w が 2 個なら conv(x, w[1 - arange(2)], pad=1)"),
    ("gaussian_blur", "(x, 9, 2) は blur(x, 2)"),
    ("gaussian_filter", "(x, 2) は blur(x, 2)"),
    ("interp", "(p, i, x) は、i が 0、1、2、… なら "
               "resample(x, stack(p, dim=1))"),
    ("interpolate", "(x, 9) は、x が 5 個なら "
                    "resample(x, stack(linspace(0, 4, 9), dim=1))"),
    ("grid_sample", "(A, p) は、p を A の縦と横の番号 (小数も可) にして "
                    "resample(A, p)"),
    ("trapz trapezoid", "(y) は sum((y[1:] + y[:-1]) / 2)"),
    # 確率, loss, 勾配
    ("cross_entropy", "(A, i) は ce(A, i)"),
    ("nll_loss", "(A, i) は、A が log 確率なら ce(A, i)"),
    ("mse_loss", "(x, y) は mse(x, y)"), ("l1_loss", "(x, y) は mae(x, y)"),
    ("rmse", "(x, y) は sqrt(mse(x, y))"),
    ("smooth_l1_loss huber_loss", "(x, y) は huber(x, y)"),
    ("binary_cross_entropy_with_logits", "(x, p) は bce(x, p)"),
    ("binary_cross_entropy", "(p, y) は "
                             "-mean(y * log(p) + (1 - y) * log(1 - p))"),
    ("kl_div", "(A, B) は、A がモデルの log 確率で B が手本の確率なら "
               "kl(log(B), A)"),
    ("cosine_similarity", "(A, B) は cosine(A, B)"),
    ("normalize", "(A, dim=1) は A / norm(A, dim=1, keepdim=True)"),
    ("dropout", "(x, 0.1) は where(uniform_noise(x) > 0.1, x / 0.9, 0)"),
    ("detach stop_gradient", "(x) は stop(x)"), ("grad", "(u, x) は d(u, x)")
) for name in names.split()}

# 乱数を引く関数
DRAWS = ("noise", "uniform_noise", "normal", "uniform", "randint", "pick")

# Python の決まった語のうち, 名前のつもりで書いたとはみなさないもの
OPERATOR_WORDS = ("and", "or", "not", "if", "else", "for", "is")

# 二項演算と単項演算の構文の種類
OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult,
             ast.Mod)
SIGNS = (ast.USub, ast.UAdd)


class FormulaError(ValueError):
    # 式の書き方と計算のエラー (文は画面にそのまま出すもの)
    pass


class List(ast.Call):
    # [2, 0] と書いた値. stack(2, 0) の呼び出しとして計算する. ast.unparse は
    # クラスの名前で書き方を選び, elts の中身を並べるので, この名前なら, 画面に
    # 出す文と分けた式も [2, 0] に戻る
    @property
    def elts(self) -> list[ast.expr]:
        """
        並べた値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        elts: list[ast.expr]
            [ ] の中の式
        """
        return self.args


class Lister(ast.NodeTransformer):
    # 構文木の [2, 0] を, stack(2, 0) と同じ計算に替えるもの
    def visit_List(self, node: ast.List) -> List:
        """
        [ ] で並べた値を, stack の呼び出しに替える関数

        Parameters
        ----------
        node: ast.List
            並べた値

        Returns
        ----------
        listed: List
            替えた値

        Raises
        ----------
        FormulaError
            中が空か, 行ごとの数がそろわない場合
        """
        items = [self.visit(item) for item in node.elts]
        listed = List(func=ast.Name("stack", ast.Load()), args=items,
                      keywords=[])
        if not items:
            raise FormulaError(
                "[ ] の中が空です。[2, 0] のように、並べる値を書いてください。"
            )

        # 名前や計算の値の大きさは, 計算するときに確かめる
        rows = [(index, listed_sizes(item))
                for index, item in enumerate(items, 1)
                if isinstance(item, List) or constant_number(item) is not None]
        first, sizes = rows[0] if rows else (1, [])
        for index, others in rows:
            known = min([part.index(None) for part in (sizes, others)
                         if None in part], default=None)
            if others[:known] != sizes[:known]:
                raise FormulaError(
                    f"「{ast.unparse(listed)}」は、行ごとの数がそろいません "
                    f"({first} 行目は {row_text(sizes)}、{index} 行目は "
                    f"{row_text(others)})。どの行にも同じ数だけ並べてください。"
                )

        return listed

    def visit_Subscript(self, node: ast.Subscript) -> ast.Subscript:
        """
        値を選ぶ [ ] は替えずに, 中の値だけを替える関数

        Parameters
        ----------
        node: ast.Subscript
            値を選ぶ式

        Returns
        ----------
        chosen: ast.Subscript
            替えた式 (x[[1, 2, 0]] のように, 選ぶ番号を並べて書いた所は, 値の並
            びと見分けにくいので替えない)
        """
        index = node.slice
        items = [item if isinstance(item, ast.List) else self.visit(item)
                 for item in (index.elts if isinstance(index, ast.Tuple)
                              else [index])]
        chosen = ast.Subscript(
            value=self.visit(node.value), ctx=node.ctx,
            slice=ast.Tuple(elts=items, ctx=ast.Load())
            if isinstance(index, ast.Tuple) else items[0]
        )

        return chosen


def listed_sizes(node: ast.AST) -> list[Optional[int]]:
    """
    [ ] で並べた値の, 軸ごとの数を返す関数

    Parameters
    ----------
    node: ast.AST
        行ごとの数がそろった, 並べた値

    Returns
    ----------
    sizes: list[Optional[int]]
        例: [[1, 0], [0, 1]] は [2, 2]. 1 つの数は空. 名前や計算の値を並べたと
        きは, その先の軸が分からないので, 終わりに None が付く
    """
    sizes: list[Optional[int]] = []
    while isinstance(node, List):
        sizes.append(len(node.args))
        node = next((item for item in node.args if isinstance(item, List)),
                    node.args[0])
    if constant_number(node) is None:
        sizes.append(None)

    return sizes


def row_text(sizes: list[Optional[int]]) -> str:
    """
    並べた値の 1 行の数を, 画面に出す文字にする関数

    Parameters
    ----------
    sizes: list[Optional[int]]
        軸ごとの数 (分からない軸は None)

    Returns
    ----------
    text: str
        例: 2 つ, 2 x 3, 1 つの数
    """
    counts = [str(size) for size in sizes if size is not None]
    text = " x ".join(counts) if len(counts) > 1 else (
        f"{counts[0]} つ" if counts else "1 つの数"
    )

    return text


def clean_text(text: str) -> str:
    """
    数式でよく使う記号を, 式の記号に読み替える関数

    Parameters
    ----------
    text: str
        書いた式

    Returns
    ----------
    cleaned: str
        読み替えた式 (前後の空白は除く)
    """
    cleaned = str(text)
    for old, new in REPLACEMENTS:
        cleaned = cleaned.replace(old, new)

    # 満たす式の「=」は「==」と同じ意味 (at(u, t=0) のような, 関数の括弧の
    # 中は除く)
    cleaned = equal_signs(cleaned.strip())

    return cleaned


def equal_signs(text: str) -> str:
    """
    1 つだけ書いた「=」を「==」に替える関数

    関数の括弧の中の「=」は, 引数の名前に付けるものなので替えない. 計算の順を
    決める括弧の中 (10 * (a = b) など) は替える

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    replaced: str
        替えた式
    """
    # 今いる括弧が, 計算の順を決める括弧かを積む
    plain = [True]
    replaced = []
    for index, letter in enumerate(text):
        if letter in "([":
            before = text[:index].rstrip()[-1:]
            plain.append(letter == "(" and not (
                before.isalnum() or before in ("_", ")", "]")
            ))
        elif letter in ")]" and len(plain) > 1:
            plain.pop()
        around = text[max(index - 1, 0):index] + text[index + 1:index + 2]
        single = letter == "=" and not re.search("[=<>!:]", around)
        replaced.append("==" if single and all(plain) else letter)

    return "".join(replaced)


def normal_name(name: str) -> str:
    """
    名前を, 構文木に出てくる字の形にそろえる関数

    式を読むと, 名前の中の「µ」(キーボードの記号) や全角の英字は, 見た目の同じ
    別の字に変わる. 付けた名前と比べる前に, 同じ形にそろえる

    Parameters
    ----------
    name: str
        付けた名前

    Returns
    ----------
    normal: str
        そろえた名前
    """
    normal = unicodedata.normalize("NFKC", str(name))

    return normal


def parse_formula(
    text: str, models: Iterable[str] = (), mixed: bool = False
) -> ast.expr:
    """
    式の文字を構文木にし, 使えない書き方を断る関数

    Parameters
    ----------
    text: str
        式. 例: mean((u - v)**2)
    models: Iterable[str] = ()
        関数のように u(x, t) と呼べるモデルの名前
    mixed: bool = False
        条件を 0 か 1 の値として計算に混ぜてよいか. 小さくする式では, 満たす
        条件の書き間違いと見分けられないので断る

    Returns
    ----------
    tree: ast.expr
        構文木 (使える書き方だけを含む)

    Raises
    ----------
    FormulaError
        空の式, 長すぎる式, 読めない式, 使えない書き方の場合
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise FormulaError("式が空です。")
    if len(cleaned) > MAX_LENGTH:
        raise FormulaError(
            f"式が長すぎます ({len(cleaned)} 文字)。{MAX_LENGTH} 文字までに"
            "してください。"
        )
    try:
        tree = ast.parse(cleaned, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        words = re.findall(r"[^\W\d]\w*", cleaned)
        reserved = [word for word in words if keyword.iskeyword(word)
                    and word not in OPERATOR_WORDS]
        raise FormulaError(
            f"{reserved[0]} は、式の中では名前に使えません。{reserved[0]}_ の"
            "ように、別の名前に替えてください。" if reserved else
            f"式「{cleaned}」を読めません。括弧の数と、掛け算の * の書き忘れ"
            "を確認してください。"
        ) from None

    # 大きさと深さは, 中身を見る前に確認 (再帰で読むため)
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES or (
        tree_depth(tree) > MAX_DEPTH
    ):
        raise FormulaError(
            "式が複雑すぎます。いくつかの式に分けて書いてください。"
        )
    tree = Lister().visit(tree)
    check_node(tree, tuple(models), True)
    if not mixed:
        check_conditions(tree)
    if nested_count(tree) > MAX_NESTED:
        raise FormulaError(
            f"微分と at を重ねすぎています。d の回数と at の数は、合わせて "
            f"{MAX_NESTED} 回までにしてください。"
        )

    return tree


def tree_depth(tree: ast.AST) -> int:
    """
    構文木の深さを, 再帰を使わずに数える関数

    Parameters
    ----------
    tree: ast.AST
        構文木

    Returns
    ----------
    depth: int
        深さ
    """
    depth = 0
    layer = [tree]
    while layer:
        depth += 1
        layer = [child for node in layer
                 for child in ast.iter_child_nodes(node)
                 if isinstance(child, (ast.expr, ast.keyword, ast.Slice))]

    return depth


def nested_count(node: ast.AST) -> int:
    """
    重ねた微分の回数と at の数の合計の, 最大を数える関数

    Parameters
    ----------
    node: ast.AST
        数える節

    Returns
    ----------
    count: int
        合計. 例: at(d(d(u, x), x), x=0) は 3
    """
    count = max(
        (nested_count(child) for child in ast.iter_child_nodes(node)),
        default=0
    )
    if isinstance(node, ast.Call) and node.func.id == "d":
        count += len(node.args) - 1
    elif isinstance(node, ast.Call) and node.func.id == "at":
        count += 1

    return count


def check_conditions(tree: ast.expr) -> None:
    """
    条件に掛けた数が, 分けて取り出せる重みだけであることを確かめる関数

    関数で囲まずに計算に混ぜた条件は, 0 か 1 の値になる. 破った量が分からず,
    勾配も無いので, 満たすように学習できない

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        条件に, 先頭の 1 つの正の数のほかの計算をしている場合
    """
    if isinstance(tree, ast.Compare) or weighted_condition(tree) is not None:
        return
    rest = [tree]
    while rest:
        node = rest.pop()
        if isinstance(node, ast.Compare):
            raise FormulaError(
                f"条件「{ast.unparse(node)}」に、他の計算を混ぜています。条件は "
                "1 行に 1 つずつ書いてください。重みは 10 * (a == b) のように、"
                "先頭に正の数を 1 つだけ書きます。成り立つものを数えるときは "
                "count( ) で囲んでください。"
            )
        if isinstance(node, ast.BinOp):
            rest.extend([node.left, node.right])
        elif isinstance(node, ast.UnaryOp):
            rest.append(node.operand)


def weighted_condition(tree: ast.expr) -> Optional[float]:
    """
    「10 * (a == b)」の形の式なら, 掛けた数を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    weight: Optional[float]
        先頭の正の数 (この形でなければ None)
    """
    weight = None
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult) and (
        isinstance(tree.right, ast.Compare)
    ):
        number = constant_number(tree.left)
        weight = float(number) if number is not None and number > 0 else None

    return weight


def check_node(
    node: ast.AST, models: tuple = (), top: bool = False
) -> None:
    """
    構文木に使えない書き方が無いことを確かめる関数

    Parameters
    ----------
    node: ast.AST
        確かめる節
    models: tuple = ()
        関数のように呼べるモデルの名前
    top: bool = False
        式の一番外側か (満たす式は一番外側だけに書ける)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない書き方の場合
    """
    if isinstance(node, ast.Constant):
        # 真偽の値は int の仲間なので, 種類そのものを見る
        if type(node.value) not in (int, float, complex):
            raise unusable(node)
        if abs(node.value) > MAX_NUMBER:
            raise FormulaError("数が大きすぎます。1e300 までにしてください。")
        children = []
    elif isinstance(node, ast.Name):
        children = []
    elif isinstance(node, ast.BinOp) and isinstance(node.op, OPERATORS):
        children = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, SIGNS):
        children = [node.operand]
    elif isinstance(node, ast.Compare):
        check_compare(node, top)
        children = [node.left, *node.comparators]
    elif isinstance(node, List):
        children = node.args
    elif isinstance(node, ast.Call):
        check_call(node, models)
        # keepdim の True と False は, check_call で確かめたもの
        children = [*node.args, *(
            item.value for item in node.keywords
            if item.arg != "keepdim" or node.func.id == "at"
        )]
        # 軸の名前の文字は, check_call で確かめたもの
        if node.func.id == "einsum" and "einsum" not in models:
            children = children[1:]
    elif isinstance(node, ast.Subscript):
        children = [node.value, *index_parts(node.slice)]
    else:
        raise unusable(node)

    for child in children:
        check_node(child, models)


def index_parts(index: ast.AST) -> list[ast.expr]:
    """
    添字の中の式を取り出す関数

    Parameters
    ----------
    index: ast.AST
        添字. 例: x[1:, 0] の 1:, 0

    Returns
    ----------
    parts: list[ast.expr]
        添字と範囲の端の式
    """
    items = index.elts if isinstance(index, ast.Tuple) else [index]
    parts = []
    for item in items:
        if isinstance(item, ast.Slice):
            ends = (item.lower, item.upper, item.step)
            parts.extend(end for end in ends if end is not None)
        else:
            parts.append(item)

    return parts


def check_compare(node: ast.Compare, top: bool) -> None:
    """
    比べる式の書き方を確かめる関数

    Parameters
    ----------
    node: ast.Compare
        比べる式
    top: bool
        式の一番外側か

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない記号か, 1 つの式に比べる記号が 2 つ以上ある場合
    """
    if any(type(item) not in RELATIONS for item in node.ops):
        raise FormulaError(
            f"「{ast.unparse(node)}」の比べ方は使えません。==、<、<=、>、>= "
            "のどれかで書いてください。"
        )
    if len(node.ops) > 1:
        raise FormulaError(
            f"「{ast.unparse(node)}」には、比べる記号が 2 つ以上あります。"
            + ("1 行に 1 つずつ、分けて書いてください。" if top else
               "(0 < x) * (x < 1) のように、分けて掛けてください。")
        )


def check_call(node: ast.Call, models: tuple = ()) -> None:
    """
    関数の名前と引数の書き方を確かめる関数

    Parameters
    ----------
    node: ast.Call
        関数の呼び出し
    models: tuple = ()
        関数のように呼べるモデルの名前

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない関数か, 引数の数や名前が合わない場合
    """
    if not isinstance(node.func, ast.Name):
        raise unusable(node)
    name = node.func.id
    if name in models:
        if node.keywords or not node.args:
            raise FormulaError(
                f"「{ast.unparse(node)}」の書き方は使えません。モデルは "
                f"{name}(x, t) のように、渡す値を順に並べて書いてください。"
            )
        return
    if name in OTHER_NAMES:
        raise FormulaError(f"{name} という関数は使えません。{name}"
                           f"{OTHER_NAMES[name]} と書きます。")
    if name not in FUNCTIONS:
        near = near_names(name, [*models, *FUNCTIONS])
        raise FormulaError(
            f"{name} という関数は使えません。"
            + (f"近い名前の関数: {'、'.join(near)}。" if near else "")
            + f"変数 {name} に掛けるなら {name} * (…) と書いてください。"
        )

    # [ ] か ( ) で囲んだ, つなぐ値と大きさ. cat([0, 0], x) の [0, 0] は値で,
    # cat([a, b], 1) の 1 は軸の番号
    start = SPREAD.get(name, len(node.args))
    listed, *others = node.args[start:] or [None]
    axes = [ast.keyword(arg="dim", value=item) for item in others
            if name in ("cat", "stack")
            and isinstance(constant_number(item), int)][:1]
    if isinstance(listed, (List, ast.Tuple)) and len(others) == len(axes):
        fixed = ast.Call(func=node.func, args=[
            *node.args[:start], *listed.elts
        ], keywords=node.keywords or axes)
        raise FormulaError(
            f"「{ast.unparse(node)}」の書き方は使えません。{name} に渡す値は、"
            f"[ ] や ( ) で囲まずに {ast.unparse(fixed)} と書いてください。"
        )

    # 並べて書く引数の数
    entry = FUNCTIONS[name]
    low, high = entry["args"]
    count = len(node.args)
    if count < low or (high is not None and count > high):
        wanted = f"{low} つ" if low == high else (
            f"{low} つ以上" if high is None else f"{low} つから {high} つ"
        )
        raise FormulaError(
            f"{name} の括弧の中の数が合いません ({count} つ)。{wanted}に"
            f"してください。{name}: {entry['label']}。"
        )

    # 名前を付けて書く引数. at は座標の名前なので, 1 つ以上あればよい
    given = [item.arg for item in node.keywords]
    if None in given or (name == "at" and not given):
        raise FormulaError(
            f"「{ast.unparse(node)}」の書き方は使えません。{name}: "
            f"{entry['label']}。"
        )
    if name == "at":
        return
    if name == "einsum":
        check_subscripts(node)
    unknown = [item for item in given if item not in entry["options"]]
    if unknown:
        usable = "、".join(entry["options"]) or "ありません"
        raise FormulaError(
            f"{name} に {unknown[0]}= は書けません。使えるもの: {usable}。"
        )
    for item in node.keywords:
        number = constant_number(item.value)
        whole = isinstance(number, int) or (
            number is not None and number.is_integer()
        )
        if item.arg == "dim" and not whole:
            raise FormulaError(f"{name} の dim= には整数を書いてください。")
        if item.arg == "keepdim" and not isinstance(
            option_value(item.value), bool
        ):
            raise FormulaError(
                f"{name} の keepdim= には True か False を書いてください。"
            )
        if item.arg in LEAST and not (whole and number >= LEAST[item.arg]):
            raise FormulaError(
                f"{name} の {item.arg}= には {LEAST[item.arg]} 以上の整数を"
                "書いてください。"
            )
        if item.arg == "temperature" and (number is None or number <= 0):
            raise FormulaError(
                f"{name} の temperature= には正の数を書いてください。"
            )


def check_subscripts(node: ast.Call) -> None:
    """
    einsum の 1 つ目に書いた, 軸の名前を確かめる関数

    Parameters
    ----------
    node: ast.Call
        einsum の呼び出し

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        書き方が違うか, 渡す値の数か残す軸が合わない場合
    """
    first = node.args[0]
    text = first.value if isinstance(first, ast.Constant) else None
    text = text.replace(" ", "") if isinstance(text, str) else ""
    if not SUBSCRIPTS.fullmatch(text):
        raise FormulaError(
            "einsum の 1 つ目には、値ごとの軸の名前と、残す軸の名前を "
            "'ij,jk->ik' のように書いてください。"
        )
    terms, kept = text.split("->")
    count = len(terms.split(","))
    if count != len(node.args) - 1:
        raise FormulaError(
            f"einsum の '{text}' は {count} つの値の書き方ですが、渡した値は "
            f"{len(node.args) - 1} つです。数をそろえてください。"
        )
    if len(set(kept)) < len(kept) or not set(kept) <= set(terms):
        raise FormulaError(
            f"einsum の '{text}' の -> の右には、左にある軸の名前を 1 回ずつ"
            "書いてください。"
        )


def constant_number(node: ast.AST) -> Optional[float]:
    """
    数だけの式の値を返す関数

    Parameters
    ----------
    node: ast.AST
        式

    Returns
    ----------
    number: Optional[float]
        符号の付いた 1 つの数 (それ以外の式なら None)
    """
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, SIGNS):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    plain = isinstance(node, ast.Constant) and type(node.value) in (int, float)
    number = sign * node.value if plain else None

    return number


def option_value(node: ast.AST) -> Union[float, bool, None]:
    """
    名前を付けて書いた引数の値を返す関数

    Parameters
    ----------
    node: ast.AST
        引数の式

    Returns
    ----------
    value: Union[float, bool, None]
        1 つの数か, True か False (それ以外の式なら None)
    """
    value = constant_number(node)
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        value = node.value

    return value


def unusable(node: ast.AST) -> FormulaError:
    """
    使えない書き方のエラーを作る関数

    Parameters
    ----------
    node: ast.AST
        使えない所

    Returns
    ----------
    error: FormulaError
        直し方の分かるエラー
    """
    hint = "数、名前、四則、比べる記号、決まった関数、添字だけで書いてください。"
    if isinstance(node, ast.Attribute):
        hint = "「.」でつなぐ書き方はできません。関数は abs(x) のように書きます。"
    elif isinstance(node, ast.BoolOp):
        hint = "and は (x > 0) * (x < 1) のように掛け算で書いてください。"
    elif isinstance(node, ast.IfExp):
        hint = "条件で選ぶときは where(条件, a, b) と書いてください。"
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv):
        hint = "a // b は floor(a / b) と書きます。"
    elif isinstance(node, ast.Tuple):
        hint = "並べた値は [2, 0] のように、[ ] で囲んでください。"
    elif isinstance(node, ast.List):
        hint = ("選ぶ番号の並びには名前を付けて、x[番号] のように書いてくださ"
                "い。")
    error = FormulaError(f"「{ast.unparse(node)}」の書き方は使えません。{hint}")

    return error


def near_names(name: str, names: Iterable[str]) -> list[str]:
    """
    つづりの近い名前を返す関数

    Parameters
    ----------
    name: str
        書いた名前
    names: Iterable[str]
        使える名前

    Returns
    ----------
    near: list[str]
        近い順に 3 つまで
    """
    # 使うときだけ読む (import の時間を増やさないため)
    import difflib

    near = difflib.get_close_matches(name, list(names), 3, 0.6)

    return near


def formula_names(tree: ast.expr) -> list[str]:
    """
    式が使う変数の名前を, 出てくる順に返す関数

    Parameters
    ----------
    tree: ast.expr
        parse_formula の結果

    Returns
    ----------
    names: list[str]
        重なりの無い名前 (関数といつでも使える数の名前は除く. at で値を
        決める座標は含む). 字の形は normal_name でそろえたもの
    """
    called = {id(node.func) for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in called:
            found.append(node.id)
        elif isinstance(node, ast.Call) and node.func.id == "at":
            found.extend(item.arg for item in node.keywords)
    names = [name for name in dict.fromkeys(found) if name not in CONSTANTS]

    return names


def formula_error(
    text: str, names: Iterable[str], coordinates: Iterable[str] = (),
    models: Iterable[str] = (), mixed: bool = False
) -> Optional[str]:
    """
    書いた式を計算の前に確かめ, 直す所があれば伝える文を返す関数

    Parameters
    ----------
    text: str
        書いた式
    names: Iterable[str]
        使える変数の名前
    coordinates: Iterable[str] = ()
        使える名前のうち, 微分と at で使える名前 (座標と, 求める変数)
    models: Iterable[str] = ()
        関数のように呼べるモデルの名前
    mixed: bool = False
        条件を 0 か 1 の値として計算に混ぜてよいか (parse_formula と同じ)

    Returns
    ----------
    message: Optional[str]
        直す所の文 (無ければ None)
    """
    try:
        tree = parse_formula(text, models, mixed)
    except FormulaError as error:
        return str(error)

    # 無い名前
    known = {normal_name(name): name for name in names}
    for name in formula_names(tree):
        if name not in known:
            near = near_names(name, known)
            listed = "、".join(
                [known[item] for item in near] or known.values()
            ) or "ありません"
            label = "近い名前" if near else "使える名前"
            return f"{name} という名前がありません。{label}: {listed}。"

    # 微分する名前と, 場所を決める名前
    places = {normal_name(name): name for name in coordinates}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.id not in ("d", "at"):
            continue
        if node.func.id == "d":
            texts = [ast.unparse(item) for item in node.args[1:]
                     if not isinstance(item, ast.Name)
                     or item.id not in places]
        else:
            texts = [item.arg for item in node.keywords
                     if item.arg not in places]
        if texts:
            usable = "、".join(places.values()) or "ありません"
            return (
                f"{node.func.id} で使えるのは、座標と求める変数の名前だけです "
                f"({texts[0]} は使えません)。使える名前: {usable}。"
            )

    return None


def relation_of(tree: ast.expr) -> Optional[str]:
    """
    満たす式なら, 比べる記号を返す関数

    Parameters
    ----------
    tree: ast.expr
        parse_formula の結果

    Returns
    ----------
    relation: Optional[str]
        ==, <=, >= のどれか (小さくする式なら None). < と > は, 等しい場合
        も満たすとみなして <= と >= にする (数の計算では区別できないため)
    """
    relation = (
        RELATIONS[type(tree.ops[0])] if isinstance(tree, ast.Compare)
        else None
    )

    return relation


def split_weight(
    text: str, models: Iterable[str] = ()
) -> tuple[float, str]:
    """
    式の先頭に掛けた数を, 重みとして分ける関数

    重みは config に出し, 実験ごとに変えられるようにする

    Parameters
    ----------
    text: str
        書いた式. 例: 10 * mean(u**2)
    models: Iterable[str] = ()
        関数のように呼べるモデルの名前

    Returns
    ----------
    weight: float
        重み (先頭に正の数が無ければ 1.0)
    formula: str
        残りの式

    Raises
    ----------
    FormulaError
        式を読めない場合
    """
    tree = parse_formula(text, models)
    weight = 1.0
    formula = clean_text(text)
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        # 「2 * a * b」の構文木は (2 * a) * b なので, 左端までたどる
        first = tree
        while isinstance(first.left, ast.BinOp) and isinstance(
            first.left.op, ast.Mult
        ):
            first = first.left
        number = constant_number(first.left)
        if number is not None and number > 0:
            weight = float(number)
            formula = ast.unparse(without_first(tree))

    return weight, formula


def without_first(tree: ast.BinOp) -> ast.expr:
    """
    掛け算の並びから, 左端の数を除いた構文木を返す関数

    Parameters
    ----------
    tree: ast.BinOp
        左端が数の, 掛け算の並び

    Returns
    ----------
    rest: ast.expr
        残りの構文木
    """
    if not isinstance(tree.left, ast.BinOp) or not isinstance(
        tree.left.op, ast.Mult
    ):
        rest = tree.right
    else:
        rest = ast.BinOp(without_first(tree.left), ast.Mult(), tree.right)

    return rest
