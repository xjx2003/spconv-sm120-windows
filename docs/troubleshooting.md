# 排查手册

## 报错对照表

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `RuntimeError: CUDA error: no kernel image is available for execution on the device` | 装的 spconv 版本不含你显卡架构的内核（sm_120 需要 12.0） | 按本文档安装 `spconv-cu126==2.3.8` + `cumm-cu126==0.8.2`，并确认 torch 是 cu128 |
| `RuntimeError: can't find suitable algorithm for ...` | 传了 `float64` 张量，spconv 只支持 fp32/fp16 | 用 `.float()` / `.half()` |
| `ImportError: cannot import name 'SparseConvTensor' from 'spconv'` | spconv 2.x 的入口是 `spconv.pytorch` | `from spconv.pytorch import SparseConvTensor` |
| `No matching distribution found for spconv-cu128` | PyPI 上没有 cu128 的 spconv | 用本文档的方案 |
| `pip check` 报 `cumm-cu126<0.8.0` 不满足 | spconv 2.3.8 的元数据要求旧版 cumm，但 PyPI 上只有 0.7.9–0.8.2 | 忽略；0.8.2 实测正常 |
| `assert "only support reuse subm indices"` | `SparseConvTranspose3d` 复用了普通卷积的 `indice_key` | 给转置卷积单独的 `indice_key` |
| 第一次调用某个形状特别慢（几秒） | NVRTC 现场编译内核 | 正常现象；同形状之后走缓存 |
| `Could not install packages due to an OSError: [WinError 5]` | 临时目录权限问题（常见于受限/沙箱环境） | 换普通终端，或把 `TMP`/`TEMP` 指到一个可写目录 |

## pip / requests 完全无法访问 HTTPS

现象：

```
SSLError: [ASN1: NOT_ENOUGH_DATA] not enough data (_ssl.c:4192)
SSLError(SSLCertVerificationError(1, '... unable to get local issuer certificate ...'))
```

根因：Python 3.9 的 `ssl.py` 把 Windows 根证书以 **DER** 交给
`load_verify_locations(cadata=...)`，而 **OpenSSL 3.5** 已不接受这条路径，于是
`ssl.create_default_context()` 对每张证书都抛 `ASN1: NOT_ENOUGH_DATA`。
pip、requests、urllib 全部跟着崩。

修复：把 [`scripts/sitecustomize.py`](../scripts/sitecustomize.py) 复制到

```
<env>\Lib\site-packages\sitecustomize.py
```

它会用 CPython 3.13 的逻辑先把 DER 转成 PEM 再加载，信任的仍是同一批 Windows 证书。
删除该文件即恢复原状。`install.ps1` 会自动检测并处理。

验证：

```powershell
& $python -c "import ssl; print(len(ssl.create_default_context().get_ca_certs()))"
& $python -m pip download six -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 如果还报证书错误

- 系统代理软件（Clash / v2ray 等）做 HTTPS 中间人时，它自己的根证书必须在 Windows
  「受信任的根证书颁发机构」里；
- 临时绕开代理：`pip --proxy "" --trusted-host pypi.org --trusted-host files.pythonhosted.org`；
- 或者直接关掉代理客户端再装。

## 为什么不用源码编译

源码编译（`pip install -e .`）需要：

- **CUDA Toolkit 12.8+**（提供 `nvcc`，约 3 GB）
- MSVC 的 C++ 生成工具，且 nvcc 要与 MSVC 版本匹配

本方案用 PyTorch 自带的 **NVRTC 12.8** 在运行时编译内核，省掉这整套工具链。
代价是首次遇到新形状要多等几秒。

如果机器上已经装好 CUDA 12.8 Toolkit，源码编译也可以，但**没有额外收益**，
而且 `cumm` 还需要用 `CUMM_CUDA_ARCH_LIST="12.0"` 重新构建。

## 需要预编译 sm_120 内核时

[spconv-gpu](https://github.com/rathaROG/spconv-gpu)（rathaROG 的 fork）发布了带
`12.0+PTX` 的 `spconv_cu128` 轮子，但目前**只覆盖 CPython 3.11–3.14**。
如果以后把环境升到 Python 3.11+，可以直接装它，省掉运行时编译：

```powershell
pip install spconv-cu128==2.4.1   # 注意：cp311+ 才有
```

> 该轮子不是 PyPI 官方包，安装前请自行确认来源与校验值。
