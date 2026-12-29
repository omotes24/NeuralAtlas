# コード

36種類の公開ネットワークの層に何が見えるかを測り、構造の違うネットワークから引いた標本で予測するコードです。Python 3.10 以上で動きます。特徴の取り出しには GPU が要ります。測定と標本には、メモリが 32 GB 以上要ります (GPU があれば速くなります)。

```bash
pip install -r requirements.txt
```

## 標本を引く

```python
import numpy as np
from layersample.measure import groupings
from layersample.networks import others
from layersample.sample import cut, sources
from layersample.store import Store

store, groups, rng = Store(), groupings(), np.random.default_rng(0)   # 手順 1 と 2 のあと
p, s = 768, 0.5                                                       # 予測したい層 (DINOv2 ViT-B のブロック 6) の幅と深さ
for layer in sources(store, others("hub:dinov2_vitb14"), p, s):       # 組も構造も違うネットワークの、深さが最も近い層
    x = cut(store.x[layer], p, rng)                                   # p 個の特徴を無作為に抜き出す
    log_d, right = groups["kinds"](x)                                 # 場所の種類の見分けやすさ ln d' と、正解率
    print(layer, round(right, 3))
```

## 手順

すべて、このフォルダで実行します。

| 順番 | コマンド | 内容 |
|:-:|:--|:--|
| 1 | `python scripts/1_pictures.py` | ADE20K の写真を 256×256 画素にし、写真の群を作る。ファイルの置き場所は、スクリプトの先頭に書いてある |
| 2 | `python scripts/2_features.py` | 36種類のネットワークの、すべてのブロックの特徴を取り出す (約 80 GB) |
| 3 | `python scripts/3_measure.py` | すべての層の見分けやすさ、正解率、性質が読める割合を測る |
| 4 | `python scripts/4_two_stage.py` | 標本で予測する (4.3節、5章)。予測するネットワークと構造が同じものは使わない。`--same-build` を付けると使う (7章)。`--any-depth` を付けると、深さを見ない (付録D) |
| 5 | `python scripts/5_mixed.py` | 多くのネットワークの特徴を混ぜる (6.1節)。`--narrow` を付けると、幅の狭い層だけから集める |
| 6 | `python scripts/6_rivals.py` | 同じ深さの層の平均と、幅と深さの回帰 (付録D)。使うネットワークは標本と同じ。`--same-build` も同じ |
| 7 | `python scripts/7_alike.py` | 2つの層がどれだけ似るか (6.2節) |
| 8 | `python scripts/8_siblings.py` | 幅の広いネットワークから特徴を抜き、幅の狭い兄弟と比べる (6.1節) |
| 9 | `python scripts/9_named.py` | 名前のついた性質 (6.3節、図1) |
| 10 | `python scripts/10_untrained.py` | 学習する前の、同じネットワーク (5.3節) |
| 11 | `python scripts/11_export.py` | 論文の図、表、本文に使う値を、`results/sample.npz` にまとめる。手順 4 と 6 は、`--same-build` を付けたものも必要 |

COCO の写真で同じことをするには、環境変数 `PICTURES=coco` を付けて、手順 1, 2, 3, 4, 6, 11 を実行します (11 は、ADE20K の 11 より先に)。

論文の主な数値は、`python scripts/recompute.py` で、測定した値(`results/sample.npz`)から計算し直せます。

## 中身

| ファイル | 内容 |
|:--|:--|
| `layersample/sample.py` | 標本を引く |
| `layersample/measure.py` | 写真の群の見分けやすさ $`d'`$、正解率、2つの層の似ている度合い、性質が読める割合 |
| `layersample/score.py` | 予測のよさ。層による違いのうち当てた割合 |
| `layersample/networks.py` | 36種類のネットワークと、ブロックの読み方。構造 (`BUILD`)、組 (`FOLD`)、予測に使うネットワーク (`others`) |
| `layersample/store.py` | 取り出した特徴を読む |
| `layersample/properties.py` | ADE20K で人が付けた名前と、画素から計算した見た目の性質 |
| `layersample/cues.py` | 色、質感、明暗の配置、輪郭を画素から計算する |
| `figures/` | 論文の図、表、本文の数値を `results/` から作る |

## 自分のネットワークを測る

`layersample/networks.py` の `load` は、timm の名前をそのまま受け取ります。`NETWORKS` に1行加えると、手順 2 から 4 までが、そのネットワークも扱います。
