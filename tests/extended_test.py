"""Full validation of spconv on this GPU.

1) numeric correctness of SubMConv3d against a float64 dense reference
2) SparseConv3d / SparseConvTranspose3d / SparseMaxPool3d / ToDense, forward+backward
3) fp16 (tensor-core) path

Exit code 0 = pass, 1 = fail.
"""

import sys
import traceback

import torch
import spconv.pytorch as spconv

torch.manual_seed(0)
DEV = "cuda"


def dense_subm_reference(feats, coords_zyx, spatial, weight):
    """Dense 3x3x3 conv (padding=1) on the full voxel grid, read back at occupied voxels.

    Computed in float64 so the comparison is not limited by fp32 rounding.
    spconv stores weights in KRSC layout: (out_ch, kD, kH, kW, in_ch).
    """
    n, in_ch = feats.shape
    dense = torch.zeros((1, in_ch, *spatial), device=DEV, dtype=feats.dtype)
    idx = tuple(coords_zyx.t().tolist())
    dense[0, :, idx[0], idx[1], idx[2]] = feats.t()
    ref = torch.nn.functional.conv3d(dense.double(), weight.permute(0, 4, 1, 2, 3).double(), padding=1)
    return ref[0, :, idx[0], idx[1], idx[2]].t().float()


def main():
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

    # ---------- 1) numeric check ----------
    spatial = (12, 12, 12)
    n = 150
    coords_zyx = torch.unique(
        torch.stack([torch.randint(0, s, (n,)) for s in spatial], dim=1).long(), dim=0
    ).to(DEV)
    n = coords_zyx.shape[0]
    in_ch, out_ch = 8, 16
    feats = torch.randn(n, in_ch, device=DEV, dtype=torch.float32)
    ind = torch.cat([torch.zeros(n, 1, dtype=torch.long, device=DEV), coords_zyx], dim=1).int()

    m = spconv.SubMConv3d(in_ch, out_ch, 3, padding=1, bias=False, indice_key="subm").to(DEV)
    x = spconv.SparseConvTensor(feats, ind, list(spatial), 1)
    y = m(x)

    ref = dense_subm_reference(feats, coords_zyx, spatial, m.weight)
    err = (y.features - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    print(f"SubMConv3d vs float64 dense reference: max abs err {err:.3e}, relative {rel:.3e}")
    if rel >= 1e-4:
        print("NUMERIC MISMATCH")
        return 1

    # ---------- 2) op coverage ----------
    x32 = spconv.SparseConvTensor(feats, ind, list(spatial), 1)
    net = spconv.SparseSequential(
        spconv.SubMConv3d(in_ch, 16, 3, padding=1, bias=False, indice_key="s1"),
        spconv.SparseBatchNorm(16),
        torch.nn.ReLU(),
        spconv.SparseConv3d(16, 24, 3, stride=2, padding=1, bias=False, indice_key="d1"),
        spconv.SparseBatchNorm(24),
        torch.nn.ReLU(),
        spconv.SparseConvTranspose3d(24, 16, 3, stride=2, padding=1, bias=False, indice_key="t1"),
        spconv.SparseBatchNorm(16),
        torch.nn.ReLU(),
        spconv.SparseMaxPool3d(2, indice_key="p1"),
        spconv.SubMConv3d(16, 8, 3, padding=1, bias=False, indice_key="s2"),
    ).cuda()

    out = net(x32)
    torch.cuda.synchronize()
    print("op chain OK, features", tuple(out.features.shape), "spatial", out.spatial_shape)
    out.features.square().mean().backward()
    torch.cuda.synchronize()
    print("op chain backward OK")

    dense_out = out.dense()
    print("ToDense OK", tuple(dense_out.shape), "nonzero", int((dense_out != 0).sum()))

    # ---------- 3) fp16 ----------
    try:
        xh = spconv.SparseConvTensor(feats.half(), ind, list(spatial), 1)
        mh = spconv.SubMConv3d(in_ch, 32, 3, padding=1, bias=False, indice_key="h1").half().cuda()
        oh = mh(xh)
        torch.cuda.synchronize()
        oh.features.float().square().mean().backward()
        torch.cuda.synchronize()
        print("fp16 OK", tuple(oh.features.shape))
    except Exception:
        traceback.print_exc()
        print("fp16 FAILED")
        return 1

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
