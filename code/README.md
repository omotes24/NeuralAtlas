# コード

層に沿った可分性の軌跡を測定し、単峰率 $`\rho`$ を求めるコードです。Python 3.10 以上で動きます。`recompute.py` と `10_theorem.py` 以外は、GPU が1枚必要です。`11_exceptions.py imagegpt` には、PyTorch 2.6 以上も必要です。

```bash
pip install -r requirements.txt
```

## 自分の特徴で単峰率を測る

```python
import numpy as np
import torch
from unimodal.separability import Separability
from unimodal.ratio import rho

labels = {"places": places, "colour": colour}      # 画像の分類。1つでもよい。各要素は [画像] の整数の配列で、クラスのない画像は -1
measure = Separability(labels, device="cuda")      # 1つのクラスに、80枚以上の画像が必要
v = measure.trajectories(layers)                   # layers: 特徴 [画像, 層, 次元] の torch.Tensor
print(rho(v.astype(float), measure.ends))          # 単峰率と、分類ごとの単峰率
```

timm のネットワークは、名前を渡すだけで測れます。

```bash
python scripts/2_measure.py ade vit_base_patch16_clip_224.openai
```

## 新しい課題で、使う層を決める

```python
from unimodal.stopping import stop

chosen, computed = stop(rates, n)      # rates: 層1, 2, ... の正答率 (学習用画像 n 枚の一個抜き交差検証)
```

`rates` には、ブロックを1つずつ計算するジェネレータも渡せます。正答率が有意に低下すると、そこで止まり、それより後のブロックは計算されません。`chosen` の層までを残し、後のブロックを取り除きます。

## 手順

すべて、このフォルダで実行します。データの置き場所は、各スクリプトの先頭に書いてあります。

| コマンド | 内容 | 論文 |
|:--|:--|:--|
| `python scripts/1_images.py ade` | 測定に使う画像と、5種類の分類を作る (`coco` も同じ) | 3章、付録C |
| `python scripts/2_measure.py ade new big` | 公開ネットワーク62個の軌跡 (`coco new` も同じ) | 4.2節、表2 |
| `python scripts/3_vtab.py` | VTAB の16課題を用意する | 付録C |
| `python scripts/4_tasks.py eleven` | 16課題の軌跡と、全層の線形プローブ (`deep`, `large` は線形プローブだけ) | 4.3節、8章 |
| `python scripts/5_imagenet.py <フォルダ>` | 学習に使う ImageNet の画像を用意する | 付録F |
| `python scripts/6_train.py --out cut6 --cut 6` | 勾配の遮断、解除、維持。引数はスクリプトの先頭に書いてある | 6.1–6.3節、6.5節 |
| `python scripts/7_shrink.py --start nets/cut6/1.pt --out small6` | 出力を保って重みを縮小する | 6.4節 |
| `python scripts/8_trajectories.py nets/cut6/1.pt` | 学習させたネットワークの軌跡 | 表3 |
| `python scripts/9_demand.py nets/cut6/0.5.pt` | 各ブロックが受け取る需要 | 付録I |
| `python scripts/10_theorem.py` | 性質1、性質2、定理1の数値検証と、最小の例 | 5章、付録E |
| `python scripts/11_exceptions.py elevation` | 単峰性が成り立たない場合 (`imagegpt`, `stage <名前>` も同じ) | 7章、付録H |
| `python scripts/12_speed.py` | 残すブロックの数ごとの推論時間 | 8章、付録K |
| `python scripts/recompute.py` | 論文の表と主な数値を、`results/` の測定値から計算し直す | 表2–4 |

論文で使った画像の分類は、`results/ade_labels.npz` と `results/coco_labels.npz` にあります。$`k`$ 平均法の結果は計算環境によって変わるので、論文と同じ値を得るには、手順1の後に、この2つを `data/` にコピーします。

## 中身

| ファイル | 内容 |
|:--|:--|
| `unimodal/ratio.py` | 単峰率 (式3) と、測定雑音による偏りの補正 |
| `unimodal/separability.py` | 可分性 $`d'`$ (式2、式7) |
| `unimodal/cues.py` | 色、質感、配置、輪郭を画素から計算する |
| `unimodal/names.py`, `networks.py` | 測定したネットワークの一覧と、層の特徴の取り出し |
| `unimodal/models.py`, `tasks.py` | 介入実験のネットワークと、物体課題、色課題 |
| `unimodal/stopping.py` | 層の探索の打ち切り (式14) |
