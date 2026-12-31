# コード

層に沿った可分性の軌跡を測定し、共通の経路の上での層の位置と単峰率 $`\rho`$ を求めるコードです。Python 3.10 以上で動きます。`recompute.py`、`waypoint.py`、`10_theorem.py`、`19_equal_factors.py` 以外は GPU が1枚必要です。`11_exceptions.py imagegpt` には PyTorch 2.6 以上も必要です。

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

timm のネットワークは名前を渡すだけで測れます。

```bash
python scripts/2_measure.py ade vit_base_patch16_clip_224.openai
```

## 共通の経路の上での層の位置

```python
from unimodal.universal import Way, back

way = Way(others, depths, weight)                  # others: 他のネットワークの軌跡のリスト、depths: その層の相対的な深さ、weight: クラス対の重み (和は1)
level, places, _ = way.locate(v.mean(0))           # 水準と、各層の位置 (0 から 1)
print(back(places))                                # 後戻り。前へだけ進むネットワークでは 0
```

位置を求めるときに層の順序は使いません。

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
| `python scripts/1_images.py ade` | 測定に使う画像と5種類の分類を作る (`coco` も同じ) | 3章、付録D |
| `python scripts/2_measure.py ade new big` | 公開ネットワーク61個の軌跡 (`coco new`、`ade amount` も同じ) | 4.3–4.5節、表2–4 |
| `python scripts/3_vtab.py` | VTAB の16課題を用意する | 付録D |
| `python scripts/4_tasks.py eleven` | 16課題の軌跡と、全層の線形プローブ (`deep`, `large`, `later` は線形プローブだけ) | 4.6節、5章、9章 |
| `python scripts/13_region_labels.py ade` | 小領域の課題の画像と正解 (`coco`, `sun`, `vos`, `classes` も同じ) | 付録F |
| `python scripts/14_regions.py names eleven` | 小領域の可分性 (`boxes`, `looks`, `joints`, `depth`, `videos` も同じ)。`eleven` を `new big` に替えると、残りのトランスフォーマーを測る | 4.7節、表5、表15 |
| `python scripts/15_heads.py detection eleven` | 各層の特徴を用いた物体検出とセグメンテーションの成績 (`segmentation` も同じ) | 5.3節、表6、付録G |
| `python scripts/16_other_training.py other` | 画像分類以外の課題で学習したネットワークの軌跡 | 4.6節、表16 |
| `python scripts/1_images.py names` | ADE20K の画像の各位置に写る物の名称 | 付録L |
| `python scripts/17_two_ends.py features`、`measure` | 学習済みネットワークを用いずに、画像と名称から経路の両端を計算する | 6.4節、付録L |
| `python scripts/18_questions.py images <フォルダ>`、`train names`、`measure` | 同じ画像で学習の問いだけを替え、ネットワークが進む向きを測る。問いの一覧は `unimodal/questions.py` にある | 6.4節、付録M |
| `python scripts/21_questions_transformer.py names` | 同じ実験をトランスフォーマーで行う (`pairs`, `near`, `colour` も同じ)。軌跡は `8_trajectories.py nets/ask_names/1.pt` で測る | 6.4節、付録M |
| `python scripts/19_equal_factors.py` | 定理2と式9の数値検証 | 6.1–6.2節、付録J.1 |
| `python scripts/20_exchange.py <名前>` | 学習済みのブロックを交換したときと除いたときの変化 | 付録J.1 |
| `python scripts/5_imagenet.py <フォルダ>` | 学習に使う ImageNet の画像を用意する | 付録N |
| `python scripts/6_train.py --out cut6 --cut 6` | 勾配の遮断、解除、維持。引数はスクリプトの先頭に書いてある | 7.1–7.3節、付録Q |
| `python scripts/7_shrink.py --start nets/cut6/1.pt --out small6` | 出力を保って重みを縮小する | 7.4節 |
| `python scripts/8_trajectories.py nets/cut6/1.pt` | 学習させたネットワークの軌跡 | 表9 |
| `python scripts/9_demand.py nets/cut6/0.5.pt` | 各ブロックが受け取る色の価値 | 付録Q |
| `python scripts/22_go_on.py --net vit_tiny_patch16_224.augreg_in21k --out vit_ti` | 公開トランスフォーマーに色課題を追加して学習を続ける。`--cut 9` でブロック1–9に勾配を伝えない | 7.5節、表10、付録Q |
| `python scripts/23_value.py images`、`names`、`texts` | 公開トランスフォーマーの各層における成分の価値 | 6.5節、表8、付録Q |
| `python scripts/24_class_token.py --net <名前> --state nets/vit_ti.pt --out vit_ti` | 色の可分性と色の価値を、位置のトークンとクラストークンに分けて測る | 付録Q |
| `python scripts/10_theorem.py` | 性質1、性質2、定理3の数値検証と最小の例 | 付録J.3 |
| `python scripts/11_exceptions.py elevation` | 単峰性が成り立たない場合 (`imagegpt`, `stage <名前>` も同じ) | 8章、付録P |
| `python scripts/12_speed.py` | 残すブロックの数ごとの推論時間 | 9章、付録R |
| `python scripts/recompute.py` | 論文の表と主な数値を `results/` の測定値から計算し直す | 表2–6、表8–11、表15、表16、6章 |
| `python scripts/waypoint.py` | 経由点の法則の表と主な数値を `results/` の測定値から計算し直す | 6.3節、図8、表7、表17、付録K |

論文で使った画像の分類は `results/ade_labels.npz` と `results/coco_labels.npz` に、小領域のクラスは `results/region_classes.npz` にあります。$`k`$ 平均法の結果は計算環境によって変わります。論文と同じ値を得るには、手順1の後に最初の2つを `data/` にコピーし、`13_region_labels.py classes` の代わりに `region_classes.npz` を `data/regions/classes.npz` にコピーします。

## 中身

| ファイル | 内容 |
|:--|:--|
| `unimodal/universal.py` | 共通の経路 (式2)、位置、水準、予測の誤差 (式13)、後戻り |
| `unimodal/waypoint.py` | 経由点の法則 (式10): 自身の最初の層、経由点、自身の最後の層を結ぶ2本の直線、途中の層の予測、経由点との距離 |
| `unimodal/ratio.py` | 単峰率 (式3) と、測定雑音による偏りの補正 |
| `unimodal/reach.py` | 課題の成績が最大になる層の範囲 (定理1) |
| `unimodal/separability.py` | 可分性 $`d'`$ (式1、式11) |
| `unimodal/regions.py` | 小領域の可分性と、小領域のクラス |
| `unimodal/detection.py` | 1つの層の特徴を用いる物体検出の出力層と、平均適合率 |
| `unimodal/cues.py` | 色、質感、配置、輪郭を画素から計算する |
| `unimodal/names.py`, `networks.py` | 測定したネットワークの一覧と、層の特徴の取り出し |
| `unimodal/reason.py` | 経路が共通になる理由の検証: 共通の量を除いた直線、両端の間の経路 (式19)、進む向き、課題を追加したときの位置の倍率 |
| `unimodal/eye.py` | 画像に固定したフィルタをかけた応答 |
| `unimodal/questions.py` | 学習の問いと、問いを学習するネットワーク |
| `unimodal/models.py`, `tasks.py`, `feed.py` | 介入実験のネットワークと、物体課題、色課題、学習画像の読み込み |
| `unimodal/stopping.py` | 層の探索の打ち切り (式26) |
