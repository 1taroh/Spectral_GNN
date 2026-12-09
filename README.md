# Spectral_GNN

固定された無向グラフ上で、グラフ周波数ごとの複素重みを学習する PyTorch の畳み込み層です。
モデルは conv 層と任意の活性化関数を組み合わせて構成します。

## 実行

Python 3.11 以上と PyTorch が必要です。uv を使う場合:

```powershell
uv sync
uv run main.py
uv run python -m unittest discover -s tests -v
```

`main.py` は LC ladder の電圧分布から単一電流源の位置を学習する例です。

```powershell
uv run main.py --epochs 150 --num-samples 4000 --batch-size 128 --snr-db 20
```

既定の回路は N=16、L=1 mH、C=0.01 μF、f=50 kHz、両端抵抗各 50 Ω です。
サンプルを学習 70%、検証 15%、テスト 15% に分割します。
各サンプルの電圧をノード全体の RMS で正規化し、2 層の `SpectralConv` の間に
`ComplexTanh` を適用します。出力の絶対値二乗を各ノードの実数 logits として、
交差エントロピーで学習します。モデルの重み・演算は complex64、データ生成は complex128 です。
検証損失が最小のモデルでテストし、`artifacts/source_location/model.pt` と
`metrics.json`（学習履歴とテスト成績）を保存します。
チェックポイントには基底・回路値・分割インデックスを含みます。
観測電圧には既定で SNR 20 dB の複素ガウスノイズを加えます。
`--snr-db 10` のように小さくするとノイズが強くなります。
同じ固定回路・同じ SNR での評価であり、別の回路条件に対する評価は含みません。

## 使用例

```python
import torch
import networkx as nx
from torch import nn
from spectral_gnn import SpectralBasis, SpectralConv, ComplexReLU, ComplexTanh

graph = nx.Graph()
graph.add_weighted_edges_from([(0, 1, 1.), (1, 2, 2.)])
basis = SpectralBasis(graph, dtype=torch.complex128)
model = nn.Sequential(
    SpectralConv(2, 8, basis),
    ComplexTanh(),  # または ComplexReLU()
    SpectralConv(8, 1, basis, bias=False),
)
x = torch.randn(3, 2, dtype=torch.complex128)
y = model(x)  # shape: (3, 1), dtype: complex128
loss = y.abs().square().mean()  # 学習には実数の損失を使う
loss.backward()
```

入力形状は `(..., num_nodes, in_channels)`、出力は `(..., num_nodes, out_channels)` です。
同じ `SpectralBasis` インスタンスを複数の層で共有できます。
GPU を使う場合は、モデルと入力を同じデバイスに移してください。
精度は基底の構築時に指定します。構築後の `.float()` 等で複素数を実数に変換しないでください。

## スペクトル演算

`torch.linalg.eig` で `L = V diag(λ) V⁻¹` と分解し、`V` と明示的な逆行列 `V⁻¹` を前計算して buffer に保存します。
学習中はグラフを固定し、特徴量と畳み込みの重みに勾配を流します。

各モード n に対し `X_hat[n] = (V⁻¹ X)[n]`、`Y_hat[n] = X_hat[n] W[n]` とし、
`Y = V Y_hat + bias` を返します。重みの形状は `(num_nodes, in_channels, out_channels)`、
bias はノード間で共有する複素数の出力チャネルバイアスです。活性化と Dropout は conv に含みません。

| kind | ラプラシアン |
| --- | --- |
| `combinatorial` | `D - A` |
| `symmetric_normalized`（既定） | `I - D⁻¹/² A D⁻¹/²` |

グラフは `nx.Graph` で指定し、辺の `weight` 属性を使います（省略時は 1）。重みは有限・実数・非負とします。
`graph_laplacian` は NetworkX の関数で計算し、密な CPU Tensor を返します。固有分解の dtype は `SpectralBasis` で指定します。
連結性は `nx.is_connected` で確認し、非連結グラフはエラーにします。
特徴量の行順序は `basis.nodes` に合わせます。グラフ変更後は基底を再構築してください。
自己ループは許容し、次数に含めます。自己ループの自動追加はしません。
単一ノードのみのグラフは連結とし、そのラプラシアンはゼロとします。

| 指定 dtype | 基底・重み・出力 dtype |
| --- | --- |
| `torch.float32`（既定） / `torch.complex64` | `torch.complex64` |
| `torch.float64` / `torch.complex128` | `torch.complex128` |

実数 dtype 指定でも虚部は保持します。入力は基底のデバイスと複素数 dtype に変換します。

活性化は以下の独立したモジュールとして提供します。

- `ComplexReLU`: 実部と虚部に個別に ReLU を適用。実数入力では通常の ReLU。
- `ComplexTanh`: `tanh(|z|) exp(i arg(z))`。ゼロ近傍は級数を使い、ゼロでの出力は 0、微分は恒等写像とします。

密行列の固有分解と逆行列の計算には O(N³)、基底保存には O(N²) が必要です。
重みは周波数ごとに独立であり、初版は小規模な固定グラフを対象とします。
重複固有値に対応する基底は一意ではありません。学習済み重みを再利用する際は、
基底の buffer を含むモデル全体の `state_dict` を保存・復元してください。

## LC ladder データセット

隣接ノード間に直列 L、全ノードから接地へ C、両端から接地へ抵抗を接続します。
電流源はランダムに選んだ単一ノードへ注入します。`exp(i omega t)` のフェーザ規約で
`Y = L_path / (i omega L) + i omega C I + G_endpoints` とし、`Y v = J` を解きます。
接地ノードは特徴量に含めません。

```python
from spectral_gnn.dataset import LCLadder, LCLadderDataset
from torch.utils.data import DataLoader

circuit = LCLadder(
    num_nodes=16, frequency=50_000., inductance=1e-3, capacitance=1e-8,
    resistance_left=50., resistance_right=50.,
)
dataset = LCLadderDataset(
    circuit, 1000, target="position",  # "current" なら J を返す
    amplitude=(.5, 1.5), phase=(-3.141592653589793, 3.141592653589793), seed=0,
    snr_db=20.,
)
v, target = next(iter(DataLoader(dataset, batch_size=32)))
# v: (32, 16, 1) complex128
# position: (32,) int64、current: (32, 16, 1) complex128
```

位置ラベルは 0 始まりです。`dataset.voltages`、`dataset.currents`、`dataset.positions` に
両方の教師データを保持します。回路値・周波数はデータセット内で固定し、電圧・電流は正規化しません。
`clean_voltages` は `Y v = J` を満たす理想電圧、`voltages` はノイズ付き観測電圧です。
各サンプルのノード平均信号電力を P とし、実部・虚部が独立なゼロ平均ガウスノイズを
各ノードに加えます。期待ノイズ電力は `P / 10**(snr_db / 10)` です。
有限サンプルで実現される SNR は指定値の周囲で変動します。教師の位置・電流は変更しません。
ノイズは生成時に seed で固定され、epoch ごとには再生成しません。
`LCLadderDataset` で `snr_db=None`（既定）を指定すればノイズなしになります。
`circuit.graph` は conv 層の基底構築にも使えるパスグラフです。

```powershell
uv run python -m spectral_gnn.dataset
# GUI を表示せず画像を保存する場合
uv run python -m spectral_gnn.dataset --no-show --snr-db 20
```

`if __name__ == "__main__":` から電圧の実部・虚部・振幅と電流分布の例を描き、
`artifacts/lc_ladder_examples.png` に保存します。
既定値は N=16、L=1 mH、C=0.01 μF、f=50 kHz（omega=100000 pi rad/s）です。
未指定の両端抵抗は各 50 Ω、1,000 サンプル、振幅 0.5〜1.5 A、位相 −pi〜pi rad を例として使用します。
`--help` で変更可能な引数を確認できます。

## 参考文献

- Bruna, Joan, et al. "Spectral networks and locally connected networks on graphs." (2013). https://arxiv.org/abs/1312.6203
