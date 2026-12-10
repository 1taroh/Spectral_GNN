# Spectral_GNN

固定された無向グラフ上で、周波数ごとの複素重みを学習する Spectral GNN です。
畳み込み層と活性化関数を組み合わせてモデルを構成します。
現在の学習例は、ノイズ付きの LC ladder 電圧分布から単一電流源の位置を推定します。

## 環境と実行
### オンライン

[google colab](https://colab.research.google.com/drive/126N9d2vZeCD-yEbxzM6hQG4Vd4FQLDqh?usp=sharing)

### ローカル

uv と Python 3.14 以上を使用します。依存関係は `pyproject.toml`、固定された解決結果は `uv.lock` に記録しています。

```powershell
uv sync
uv run main.py
```

## 電流源位置の学習

```powershell
uv run main.py --epochs 100 --num-samples 4000 --batch-size 128 --snr-db 15
```
実行すると，損失関数の値や正答率が出力されます．

既定の回路・生成条件は次のとおりです。

| 項目 | 値 |
| --- | --- |
| ノード数 | 16（位置ラベルは 0〜15） |
| 直列インダクタンス L | 1 mH |
| 各ノードの接地容量 C | 0.01 μF |
| 周波数 | 50 kHz |
| 左右の接地抵抗 | 各 50 Ω |
| 電流源位置 | ノードから一様ランダムに選択 |
| 電流源振幅 | 0.5〜1.5 A の一様分布 |
| 電流源位相 | −π〜π rad の一様分布 |

生成したサンプルを学習 70%、検証 15%、テスト 15% にランダム分割します。
既定ではそれぞれ 2,800 / 600 / 600 件です。

モデルは次の順に処理します。

1. 各サンプルの観測電圧をノード全体の RMS で正規化
2. `SpectralConv(basis, bias=False)`
3. `ComplexTanh`
4. `SpectralConv(basis, bias=False)`
5. 複素出力の絶対値二乗を、各ノードの実数分類スコアに変換

各ノードの値は複素数 1 個で、各 conv 層の入出力形状は `(batch_size, node_num)` です。
分類スコアも同じ形状で、教師ラベルの形状は `(batch_size,)` です。
基底はパスグラフの `combinatorial` ラプラシアンから計算し、2 層で共有します。
データ生成は `complex128`、モデルの基底・重み・スペクトル演算は `complex64` です。
交差エントロピーと Adam で学習し、最大スコアのノードを予測位置とします。

| 学習引数 | 既定値 |
| --- | --- |
| `--epochs` | 100 |
| `--num-samples` | 4000 |
| `--batch-size` | 128 |
| `--lr` | 0.01 |
| `--seed` | 0 |
| `--frequency` | 50000 Hz |
| `--snr-db` | 15 dB |
| `--output` | `artifacts/source_location` |

損失と正解率は 5 epoch ごと、および最初と最後に表示します。
検証損失が最小のモデルを選び、最後にテストデータを評価します。
評価対象は同じ回路・周波数・ノイズ条件から生成した別サンプルです。

出力先には以下を保存します。同じ出力先で再実行すると上書きします。

- `model.pt`：基底を含むモデルの state_dict、回路値、seed、SNR、分割インデックス
- `metrics.json`：SNR、最良 epoch、テスト成績、全 epoch の学習・検証履歴

## LC ladder データセット

隣接ノード間に直列 L、全ノードから接地へ C、両端から接地へ抵抗を接続します。
接地を基準電位とし、接地ノードは特徴量に含めません。
電流源は選択した 1 ノードへ接地側から電流を注入します。

アドミタンス行列を

```text
Y = L_path / (iωL) + iωC I + diag(1/R_left, 0, ..., 0, 1/R_right)
```

で構築します。`L_path` はパスグラフのラプラシアンです。
`exp(iωt)` のフェーザ規約で `Y v = J` を解き、理想電圧を生成します。

```python
import math
from torch.utils.data import DataLoader
from spectral_gnn.dataset import LCLadder, LCLadderDataset

circuit = LCLadder(16, 50_000., 1e-3, 1e-8, 50., 50.)
dataset = LCLadderDataset(
    circuit, 4000, target="position", amplitude=(.5, 1.5),
    phase=(-math.pi, math.pi), seed=0, snr_db=15.,
)
voltage, position = next(iter(DataLoader(dataset, batch_size=32)))
# voltage: (32, 16), complex128
# position: (32,), int64
```

`target="current"` にすると、教師は形状 `(nodes,)` の複素電流ベクトルになります。
バッチ取得時の形状は `(batch_size, node_num)` です。データセット内では正規化しません。

| 属性 | 内容 |
| --- | --- |
| `voltages` | 観測電圧、形状 `(samples, nodes)` |
| `clean_voltages` | `Y v = J` を満たす理想電圧、形状 `(samples, nodes)` |
| `currents` | 単一ノードのみ非ゼロの真の電流、形状 `(samples, nodes)` |
| `positions` | 電流源位置、形状 `(samples,)` |
| `admittance` | アドミタンス行列 Y、形状 `(nodes, nodes)` |
| `circuit.graph` | 信号ノードからなる NetworkX のパスグラフ |

### 観測ノイズ

`snr_db` を指定すると、理想電圧に円対称な複素ガウスノイズを加えます。
各サンプルのノード平均信号電力を P とすると、各ノードの期待ノイズ電力は
`P / 10**(snr_db / 10)` です。実部と虚部は独立で、それぞれその半分の分散を持ちます。

SNR を下げるほどノイズは強くなります。有限サンプルの実現 SNR は指定値の周囲で変動します。
ノイズは生成時に seed で固定し、epoch ごとには再生成しません。
教師の位置・電流は変更せず、回路方程式は `clean_voltages` に対して成立します。

`LCLadderDataset` の API 既定値は `snr_db=None`（ノイズなし）です。
振幅・位相の API 既定値はそれぞれ `(1., 1.)`、`(0., 0.)` です。
学習・可視化コマンドでは、上記の振幅・位相分布と SNR 15 dB を指定しています。

### データ例の可視化

```powershell
uv run python -m spectral_gnn.dataset
uv run python -m spectral_gnn.dataset --no-show --snr-db 15
```

データセットの先頭 3 サンプルの電圧の実部・虚部・振幅と電流分布を描きます。
既定では 1,000 サンプルを生成し、`artifacts/lc_ladder_examples.png` に画像を保存して GUI を表示します。
`--no-show` では保存だけを行います。

可視化コマンドは学習用の引数とは別に、`--num-nodes`、`--inductance`、`--capacitance`、
`--resistance-left`、`--resistance-right`、`--amplitude MIN MAX`、
`--phase MIN MAX`、`--target` などを指定できます。

## 畳み込み層の使用

```python
import networkx as nx
import torch
from torch import nn
from spectral_gnn import SpectralBasis, SpectralConv, ComplexTanh

basis = SpectralBasis(nx.path_graph(16), dtype=torch.complex128)
model = nn.Sequential(
    SpectralConv(basis),
    ComplexTanh(),
    SpectralConv(basis, bias=False),
)
x = torch.randn(32, 16, dtype=torch.complex128)
y = model(x)  # (32, 16), complex128
y.abs().square().mean().backward()  # 損失は実数にする
```

各ノードで複素数 1 個を扱い、入力・出力とも `(..., nodes)` です。
通常のバッチは `(batch_size, node_num)`、単一サンプルは `(node_num,)` です。
バッチ内では同じグラフを共有します。特徴量のノード順序は `basis.nodes` に合わせます。
グラフを変更した場合は基底を再構築します。

### 基底とラプラシアン

`graph_laplacian(graph, kind)` は連結な `nx.Graph` を受け取り、
NetworkX で計算したラプラシアンを密な CPU Tensor として返します。
辺は `weight` 属性を使い、省略時は 1 です。重みは有限・実数・非負を想定します。

| kind | 定義 |
| --- | --- |
| `combinatorial` | $D − A$ |
| `symmetric_normalized`（API 既定） | $D^{-1/2} (D − A) D^{-1/2}$ |

連結性の判定には `nx.is_connected` を使います。
単一ノードのグラフではラプラシアンはゼロです。
自己ループを自動追加する処理はありません。

`SpectralBasis` はラプラシアンを指定 dtype に変換して `torch.linalg.eig` で分解し、
固有値の実部の昇順に並べます。固有ベクトル行列 V と明示的な逆行列 V⁻¹ を buffer に保存します。
各モード n で次の計算を行います。

```text
X_hat = X @ (V⁻¹).T
Y_hat = X_hat * weight
Y = Y_hat @ V.T + bias
```

ここでは入力の各行を 1 サンプルとします。`.T` は複素共役を伴わない転置です。
重みは各周波数に複素数 1 個を持ち、形状は `(nodes,)` です。
基底は学習せず、特徴量と conv のパラメータに勾配を流します。

| 基底作成時の dtype | 基底・重み・出力の dtype |
| --- | --- |
| `torch.float32`（API 既定） / `torch.complex64` | `torch.complex64` |
| `torch.float64` / `torch.complex128` | `torch.complex128` |

入力は基底の dtype・デバイスへ変換します。
精度は基底の構築時に指定してください。GPU を使う独自モデルでは、モデルを目的のデバイスへ移します。

### 活性化

- `ComplexReLU`：実部と虚部へ個別に ReLU を適用。
- `ComplexTanh`：`tanh(|z|) exp(i arg(z))`。

## 単体テスト

```powershell
uv run python -m unittest discover -s tests -v
```

ラプラシアンの定義、基底変換の往復、恒等フィルタ、複素数の勾配と学習、
回路のアドミタンス、`Y v = J`、教師ラベル、ノイズの電力・再現性を検証します。

## 参考文献

- Bruna, Joan, et al. "Spectral networks and locally connected networks on graphs." (2013). https://arxiv.org/abs/1312.6203
