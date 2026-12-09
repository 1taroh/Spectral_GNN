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

`main.py` は小さなグラフ上の複素信号を学習する例です。

## 使用例

```python
import torch
from torch import nn
from spectral_gnn import SpectralBasis, SpectralConv, ComplexReLU, ModTanh

adjacency = torch.tensor([[0., 1., 0.], [1., 0., 2.], [0., 2., 0.]])
basis = SpectralBasis(adjacency, kind="random_walk", dtype=torch.complex128)
model = nn.Sequential(
    SpectralConv(2, 8, basis),
    ModTanh(),  # または ComplexReLU()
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
| `random_walk` | `I - D⁻¹ A` |

隣接行列は有限・実数・非負・対称である必要があります。
自己ループは許容し、次数に含めます。自己ループの自動追加はしません。
孤立ノードのラプラシアンの行・列は、どの種類でもゼロとします。

| 指定 dtype | 基底・重み・出力 dtype |
| --- | --- |
| `torch.float32`（既定） / `torch.complex64` | `torch.complex64` |
| `torch.float64` / `torch.complex128` | `torch.complex128` |

実数 dtype 指定でも虚部は保持します。入力は基底のデバイスと複素数 dtype に変換します。

活性化は以下の独立したモジュールとして提供します。

- `ComplexReLU`: 実部と虚部に個別に ReLU を適用。実数入力では通常の ReLU。
- `ModTanh`: `tanh(|z|) exp(i arg(z))`。ゼロ近傍は級数を使い、ゼロでの出力は 0、微分は恒等写像とします。

密行列の固有分解と逆行列の計算には O(N³)、基底保存には O(N²) が必要です。
重みは周波数ごとに独立であり、初版は小規模な固定グラフを対象とします。
重複固有値に対応する基底は一意ではありません。学習済み重みを再利用する際は、
基底の buffer を含むモデル全体の `state_dict` を保存・復元してください。

## 参考文献

- Bruna, Joan, et al. "Spectral networks and locally connected networks on graphs." (2013). https://arxiv.org/abs/1312.6203
