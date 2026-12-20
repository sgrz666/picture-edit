"""Only execute the verified, torch-only definitions from the pinned upstream blobs."""

import ast
import hashlib
import math
from pathlib import Path
import sys

import torch
from torch import nn

from third_party.faceid_v2.ip_face import ProjPlusModel
from third_party.faceid_v2.pulid import PerceiverAttentionCA
from third_party.faceid_v2.schedule import keep_step


def upstream(root, path, expected, symbols, ns):
    buf = (root / path).read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest()
    if actual != expected:
        raise ValueError(f"Unrecognized upstream Git blob {path}")
    tree = ast.parse(buf)
    tree.body = [node for node in tree.body if getattr(node, "name", None) in symbols]
    if {x.name for x in tree.body} != set(symbols):
        raise ValueError(path)
    exec(compile(tree, path, "exec"), ns)


def compare(original, port, dims, **kw):
    port.load_state_dict(original.state_dict(), strict=True)
    inputs = [torch.randn(*shape, requires_grad=True) for shape in dims]
    expected = original(*inputs, **kw)
    actual = port(*inputs, **kw)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn_like(expected)
    first = torch.autograd.grad(expected, inputs + list(original.parameters()), probe)
    second = torch.autograd.grad(actual, inputs + list(port.parameters()), probe)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    print(type(port).__name__, "exact outputs and gradients", len(first))


def main(root):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    ip = dict(torch=torch, nn=nn, math=math)
    pu = ip.copy()
    upstream(
        root,
        "IP-Adapter/ip_adapter/resampler.py",
        "24266671d02092438ae6576336a59659fef9c054",
        ["FeedForward", "reshape_tensor", "PerceiverAttention"],
        ip,
    )
    upstream(
        root,
        "IP-Adapter/ip_adapter/ip_adapter_faceid.py",
        "fe98ad540648d429a3a227733c8607626fe0784e",
        ["FacePerceiverResampler", "ProjPlusModel"],
        ip,
    )
    upstream(
        root,
        "PuLID/pulid/encoders_transformer.py",
        "afbdaf36e6cc90fd080c405ded56423f1eaeae11",
        ["reshape_tensor", "PerceiverAttentionCA"],
        pu,
    )
    args = (512, 512, 512, 16)
    compare(
        ip["ProjPlusModel"](*args), ProjPlusModel(*args), [(1, 512), (1, 49, 512)], shortcut=True, scale=0.5
    )
    cfg = dict(dim=512, kv_dim=512, heads=8, dim_head=64)
    compare(pu["PerceiverAttentionCA"](**cfg), PerceiverAttentionCA(**cfg), [(1, 16, 512), (1, 7, 512)])
    for i in range(40):
        if keep_step(i, 40, 0.25, 0.75) != float(10 <= i < 30):
            raise ValueError("interval gate")
    print("InfiniteYou single-branch interval: 40/40")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
