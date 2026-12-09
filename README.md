# spconv on Blackwell (RTX 50 series / sm_120) — Windows, no CUDA Toolkit

[![Python](https://img.shields.io/badge/python-3.9-3776AB?logo=python&logoColor=white)](#requirements)
[![PyTorch](https://img.shields.io/badge/pytorch-2.8.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](#requirements)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

在 **RTX 50 系（sm_120 / Blackwell）** 的 Windows 机器上安装 [spconv](https://github.com/traveller59/spconv)，
**不需要安装 CUDA Toolkit（不需要 nvcc），不需要降级 PyTorch，不需要换 Python 版本**。

In short: spconv has no `cu128` wheel and its `cu126` kernels stop at sm_90. But PyTorch cu128 ships
**NVRTC 12.8**, which *can* compile `compute_120`. spconv compiles unknown architectures at runtime,
so the official `spconv-cu126` wheel works on sm_120 — it just JIT-compiles the kernels on first use.

```
+---------------------+     +----------------------+     +---------------------+
| spconv-cu126 2.3.8  | --> | no prebuilt sm_120   | --> | NVRTC 12.8 (torch)  |
| (official wheel)    |     | kernel found         |     | compiles compute_120|
+---------------------+     +----------------------+     +---------------------+
                                                                     |
                                                                     v
                                                            runs on RTX 50xx
```

## 环境实测

| 项目 | 值 |
| --- | --- |
| OS | Windows 11 |
| Python | 3.9.25 (conda) |
| PyTorch | 2.8.0+cu128 |
| GPU | RTX 5060 Ti，compute capability **12.0 (sm_120)** |
| Driver | 617.14 |
| 安装结果 | `spconv-cu126==2.3.8` + `cumm-cu126==0.8.2` |

## 快速开始

```powershell
git clone https://github.com/<you>/<repo>.git
cd <repo>

# 用装了 PyTorch 的那个环境的 python 来跑
& "C:\path\to\miniconda3\envs\dl\python.exe" install.py --env dl
```

`install.py` 只依赖标准库，可以用任意 Python 3.8+ 启动；`--env dl` 会通过 `conda env list`
找到目标环境，也可以用 `--python C:\...\python.exe` 直接指定。

脚本会依次：

1. 定位 conda 环境，检查 PyTorch 的 CUDA 版本和显卡算力；
2. 如果这个 Python 的 HTTPS 是坏的（见 [docs/troubleshooting.md](docs/troubleshooting.md#pip--requests-完全无法访问-https)），自动打上证书修复补丁；
3. 卸载冲突的 `cumm`，安装 `spconv-cu126==2.3.8` 和 `cumm-cu126==0.8.2`；
4. 跑一遍冒烟测试，确认前向/反向真的在 GPU 上跑通。

手动安装：

```powershell
$py = "C:\path\to\envs\dl\python.exe"
& $py -m pip uninstall -y cumm cumm-cu126 spconv-cu126
& $py -m pip install --no-deps spconv-cu126==2.3.8 cumm-cu126==0.8.2
```

## 使用

```python
import torch
import spconv.pytorch as spconv          # 2.x 一律从 spconv.pytorch 导入

indices = torch.tensor([[0, 0, 0, 0],    # [batch, z, y, x]
                        [0, 1, 1, 2],
                        [0, 2, 2, 3]], dtype=torch.int32, device="cuda")
features = torch.randn(3, 16, device="cuda")
x = spconv.SparseConvTensor(features, indices, [32, 32, 32], 1)

net = spconv.SparseSequential(
    spconv.SubMConv3d(16, 32, 3, padding=1, bias=False, indice_key="subm1"),
    spconv.SparseBatchNorm(32),
    torch.nn.ReLU(),
    spconv.SparseConv3d(32, 64, 3, stride=2, padding=1, bias=False, indice_key="down1"),
).cuda()

y = net(x)
y.features.sum().backward()
```

## 验证结果

`tests/extended_test.py` 在本机（RTX 5060 Ti）上的结果：

| 检查项 | 结果 |
| --- | --- |
| `SubMConv3d` 对比 float64 稠密卷积 | 最大绝对误差 **1.8e-07**，相对误差 **2.1e-07** |
| SubMConv3d + stride-2 SparseConv3d + BN + ReLU 前向/反向 | 通过 |
| `SparseConvTranspose3d`、`SparseMaxPool3d`、`ToDense` | 通过 |
| fp16（Tensor Core 路径）前向/反向 | 通过 |
| `import spconv` | 约 2.4 s |

## 注意事项

- **第一次遇到新的卷积形状会多花几秒**（NVRTC 现场编译内核，实测约 5 s），之后同形状走缓存。
  这是用未预编译架构的代价，换来的是不装 CUDA Toolkit。
- **spconv 只支持 fp32 / fp16**，传 `float64` 会报 `can't find suitable algorithm`。
- `pip check` 会警告 `spconv-cu126 2.3.8 requires cumm-cu126<0.8.0`：
  PyPI 上 `cumm-cu126` 只有 0.7.9 / 0.7.10 / 0.7.11 / 0.8.0 / 0.8.1 / 0.8.2，
  0.8.2 实测全功能正常，可以忽略。

## 适用范围

- 这套方法适用于 **任何 spconv 没有预编译内核、但 NVRTC 版本够新的架构**
  （sm_120、sm_121 等），不限于 RTX 5060 Ti。
- 前提是 **PyTorch 自带的 CUDA 运行时 ≥ 12.8**（`torch.version.cuda`）。
  cu126/cu121 的 PyTorch 根本跑不了 sm_120，必须先换成 cu128。
- 如果以后迁移到 **Python 3.11+**，[rathaROG/spconv-gpu](https://github.com/rathaROG/spconv-gpu)
  提供了带 `12.0+PTX` 的 `spconv_cu128` 轮子（但没有 cp39，所以 Python 3.9 用不了），
  可以省掉运行时编译。

## 仓库结构

```
install.py                  # 一键安装 + 验证（只用标准库）
scripts/sitecustomize.py    # 修复 Python 3.9 + OpenSSL 3.5 的 HTTPS 崩溃
tests/smoke_test.py         # 冒烟测试：SubMConv / 下采样 / 反向
tests/extended_test.py      # 完整验证：数值正确性、各算子、fp16
docs/troubleshooting.md     # 报错对照表与排查
```

## 相关项目

- [spconv](https://github.com/traveller59/spconv) — 稀疏卷积库（Apache-2.0，本仓库不包含其源码）
- [cumm](https://github.com/FindDefinition/cumm) — spconv 的 CUDA 模板库
- [rathaROG/spconv-gpu](https://github.com/rathaROG/spconv-gpu) — 提供 cu128 预编译轮子的分支（cp311+）

## License

本仓库的脚本与文档使用 [MIT](LICENSE)。spconv / cumm 本身遵循各自的上游许可（Apache-2.0 / MIT）。
