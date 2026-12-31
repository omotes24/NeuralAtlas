# コード

層ごとの可分性を測定し、能力の変化のうち1つの山で説明できる割合 (単峰率 $`\rho`$) を求めるコードです。Python 3.10 以上で動きます。`recompute.py`、`between.py`、`10_theorem.py`、`19_equal_factors.py` 以外は GPU が1枚必要です。`11_exceptions.py imagegpt` には PyTorch 2.6 以上も必要です。

```bash
pip install -r requirements.txt
```

## 自分の特徴で測る

```python
import numpy as np
import torch
from unimodal.separability import Separability
from unimodal.ratio import rho

labels = {"places": places, "colour": colour}      # 画像の分類。1つでもよい。各要素は [画像] の整数の配列で、クラスのない画像は -1
measure = Separability(labels, device="cuda")      # 1つのクラスに80枚以上の画像が必要
v = measure.trajectories(layers)                   # layers: 特徴 [画像, 層, 次元] の torch.Tensor
print(rho(v.astype(float), measure.ends))          # 単峰率と、分類ごとの単峰率
```

timm のモデルは名前を渡すだけで測れます。

```bash
python scripts/2_measure.py ade vit_base_patch16_clip_224.openai
```

## 途中の層を最初の層と最後の層から予測する

```python
from unimodal.between import acceleration, common_origin, depths, free, layers, place

origin = common_origin([free(q, weight) for q in others], weight)      # 原点。others: 系統の異なるモデルの軌跡、weight: クラス対の重み (和は1)
k = acceleration(free(v, weight), origin, weight)                      # 加速度。モデルごとに1つの数
said, level = layers(v, origin, place(depths(v), k), weight)           # 全層の ln d' の予測と、原点の水準
```

## 新しい課題で使う層を決める

```python
from unimodal.stopping import stop

chosen, computed = stop(rates, n)      # rates: 層1, 2, ... の正答率 (学習用画像 n 枚の一個抜き交差検証)
```

`rates` にはブロックを1つずつ計算するジェネレータも渡せます。正答率が有意に低下するとそこで止まり、それより後のブロックは計算されません。`chosen` の層までを残し、後のブロックを取り除きます。

## 手順

すべてこのフォルダで実行します。データの置き場所は各スクリプトの先頭に書いてあります。

| コマンド | 内容 | 論文 |
|:--|:--|:--|
| **現象** | | |
| `python scripts/1_images.py ade` | 測定に使う画像と5種類の分類を作る (`coco` も同じ) | 3.2節、付録C |
| `python scripts/2_measure.py ade new big between` | 公開モデルの軌跡 (`coco new between`、`ade amount` も同じ) | 3.3節、表2、表6、表7 |
| `python scripts/3_vtab.py` | VTAB の16課題を用意する | 付録C |
| `python scripts/4_tasks.py eleven` | 16課題の軌跡と、全層の線形プローブ (`deep`, `large`, `later` は線形プローブだけ) | 3.4節、3.5節、5章 |
| `python scripts/26_imagenet_names.py images <フォルダ>`、`eleven` | ImageNet の1,000個の名称を見分ける能力の軌跡 | 3.5節 |
| `python scripts/13_region_labels.py ade` | 小領域の課題の画像と正解 (`coco`, `sun`, `vos`, `classes` も同じ) | 付録E |
| `python scripts/14_regions.py names eleven` | 小領域の可分性 (`boxes`, `looks`, `joints`, `depth`, `videos` も同じ)。`eleven` を `new big` に替えると、残りのモデルを測る | 3.4節、表9、表10 |
| `python scripts/16_other_training.py other` | 画像分類以外の課題で学習したモデルの軌跡 | 3.4節、表11 |
| `python scripts/11_exceptions.py elevation` | 単峰則が成り立たない場合 (`imagegpt`, `stage <名前>` も同じ) | 6章、付録O |
| **理由** | | |
| `python scripts/25_first_layer.py between` | 最初の層の特徴のうち、各層に残っている割合 (ラベルを用いない) | 4.4節、付録H |
| `python scripts/19_equal_factors.py` | 定理1、式7、命題2の数値検証 | 4.3節、付録I |
| `python scripts/10_theorem.py` | 定理3の数値検証と最小の例 | 付録I.4 |
| `python scripts/20_exchange.py <名前>` | 学習済みのブロックを交換したときと除いたときの変化 | 付録I.1 |
| `python scripts/23_value.py images`、`names`、`texts` | 公開モデルの各層における成分の価値 | 4.3節、表4、付録J |
| `python scripts/5_imagenet.py <フォルダ>` | 学習に使う ImageNet の画像を用意する | 付録P |
| `python scripts/22_go_on.py --net vit_tiny_patch16_224.augreg_in21k --out vit_ti` | 公開モデルに色課題を追加して学習を続ける。`--cut 9` でブロック1–9に勾配を伝えない | 4.3節、付録K |
| `python scripts/24_class_token.py --net <名前> --state nets/vit_ti.pt --out vit_ti` | 色の可分性と色の価値を、位置のトークンとクラストークンに分けて測る | 付録K |
| `python scripts/6_train.py --out cut6 --cut 6` | 畳み込みネットワークでの勾配の遮断、解除、維持。引数はスクリプトの先頭に書いてある | 付録O.2 |
| `python scripts/7_shrink.py --start nets/cut6/1.pt --out small6` | 出力を保って重みを縮小する | 付録O.2 |
| `python scripts/8_trajectories.py nets/cut6/1.pt` | 学習させたネットワークの軌跡 | 表20 |
| `python scripts/9_demand.py nets/cut6/0.5.pt` | 各ブロックが受け取る色の価値 | 表21 |
| **使い方** | | |
| `python scripts/12_speed.py` | 残すブロックの数ごとの推論時間 | 5章、付録N |
| `python scripts/15_heads.py detection eleven` | 各層の特徴を用いた物体検出とセグメンテーションの成績 (`segmentation` も同じ) | 5.1節、付録M.2 |
| **測定値からの再計算** | | |
| `python scripts/recompute.py` | 論文の表と主な数値を `results/` の測定値から計算し直す | 途中の層の式を除くすべての章 |
| `python scripts/between.py` | 途中の層の式の表と主な数値を `results/` の測定値から計算し直す | 4章、表3、表12、表13、付録H |

論文で使った画像の分類は `results/ade_labels.npz` と `results/coco_labels.npz` に、小領域のクラスは `results/region_classes.npz` にあります。$`k`$ 平均法の結果は計算環境によって変わります。論文と同じ値を得るには、手順1の後に最初の2つを `data/` にコピーし、`13_region_labels.py classes` の代わりに `region_classes.npz` を `data/regions/classes.npz` にコピーします。

## 中身

| ファイル | 内容 |
|:--|:--|
| `unimodal/separability.py` | 可分性 $`d'`$ (式1、式8) |
| `unimodal/ratio.py` | 単峰率 (式2) と、測定雑音による偏りの補正 |
| `unimodal/between.py` | 途中の層の式 (式3、式4): 原点、$`\kappa`$、途中の層の予測、増減の向きが変わる回数 (命題1) |
| `unimodal/stopping.py` | 層の探索の打ち切り (式29) |
| `unimodal/reach.py` | 課題の成績が最大になる層の範囲 (定理2) |
| `unimodal/universal.py` | 比較した方法: 共通の経路 (式23、式24) と予測の誤差 |
| `unimodal/reason.py` | 課題を追加したときの層の位置の倍率 |
| `unimodal/regions.py` | 小領域の可分性と、小領域のクラス |
| `unimodal/detection.py` | 1つの層の特徴を用いる物体検出の出力層と、平均適合率 |
| `unimodal/cues.py` | 色、質感、配置、輪郭を画素から計算する |
| `unimodal/names.py`, `networks.py` | 測定したモデルの一覧と、層の特徴の取り出し |
| `unimodal/models.py`, `tasks.py`, `feed.py` | 介入実験のネットワークと、物体課題、色課題、学習画像の読み込み |
| `results/rho.json` | 測定したすべてのモデルの名称と $`\rho`$ |
