"""Smoke test: does spconv actually execute sparse convolutions on this GPU?

Checks a SubMConv3d + strided SparseConv3d chain with a backward pass.
Exit code 0 = pass, 1 = fail.
"""

import sys
import traceback

import torch

try:
    import spconv
    import spconv.pytorch as spconv_pytorch
except Exception:
    traceback.print_exc()
    sys.exit(1)


def main():
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    if not torch.cuda.is_available():
        print("CUDA is not available")
        return 1
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print("spconv", spconv.__version__)

    torch.manual_seed(0)
    batch = 1
    shape = (32, 64, 64)  # z, y, x
    n = 4000

    coords = torch.stack(
        [
            torch.randint(0, shape[0], (n,)),
            torch.randint(0, shape[1], (n,)),
            torch.randint(0, shape[2], (n,)),
            torch.zeros(n, dtype=torch.long),
        ],
        dim=1,
    ).int()
    coords = torch.unique(coords, dim=0).cuda()
    coords = coords[:, [3, 0, 1, 2]]  # batch, z, y, x
    n = coords.shape[0]
    print("points", n)

    feats = torch.randn(n, 16, device="cuda")
    x = spconv_pytorch.SparseConvTensor(feats, coords, list(shape), batch)
    net = spconv_pytorch.SparseSequential(
        spconv_pytorch.SubMConv3d(16, 32, 3, padding=1, bias=False, indice_key="subm1"),
        spconv_pytorch.SparseBatchNorm(32),
        torch.nn.ReLU(),
        spconv_pytorch.SparseConv3d(32, 64, 3, stride=2, padding=1, bias=False, indice_key="down1"),
        spconv_pytorch.SparseBatchNorm(64),
        torch.nn.ReLU(),
        spconv_pytorch.SubMConv3d(64, 64, 3, padding=1, bias=False, indice_key="subm2"),
    ).cuda()

    try:
        y = net(x)
        torch.cuda.synchronize()
        print("forward OK:", tuple(y.features.shape), "spatial", y.spatial_shape)

        y.features.square().mean().backward()
        torch.cuda.synchronize()
        grads = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
        print("backward OK: grad sum", grads)
    except Exception:
        traceback.print_exc()
        return 1

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
