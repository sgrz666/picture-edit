"""CPU tests on real random Qwen 2.1 blocks and static conditioning."""

import pytest
import torch
from src.pose_control.faceid_v2.adapter import Config, StaticFaceID, StaticWriter
from src.pose_control.contact_hand_adapter.integration import _target_positions
from third_party.faceid_v2.schedule import keep_step


@pytest.fixture
def tiny():
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    before = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = (
        QwenImage21Transformer2DModel(
            num_layers=3,
            attention_head_dim=16,
            num_attention_heads=2,
            context_in_dim=32,
            axes_dims_rope=(2, 6, 8),
        )
        .eval()
        .requires_grad_(False)
    )
    cfg = Config(layers=(0, 1), base=32, width=64, tokens=4, rank=8, gains=(1.0, 0.5), sigma_max=0.9)
    net = StaticFaceID(cfg)
    values = dict(
        hidden_states=torch.randn(1, 12, 64),
        encoder_hidden_states=torch.randn(1, 5, 32),
        timestep=torch.tensor([0.3]),
        img_shapes=[[(1, 2, 2)] * 3],
        img_mask=torch.tensor([[False, True, False, True, False, True]]),
        return_dict=False,
    )
    face = (torch.randn(1, 512), torch.randn(1, 49, 512), torch.tensor([[0.0, 1.0, 0.5, 0.0]]), (2, 2))
    try:
        yield model, net, values, face
    finally:
        torch.set_num_threads(before)


def test_parity_real_qwen_and_two_backward_steps(tiny):
    model, net, v, face = tiny
    base = model(**v)[0]
    writer = StaticWriter(model, net.config)
    indices = _target_positions(model, v, (2, 2))
    assert all(not b.attn.norm_q._forward_hooks for b in model.transformer_blocks)
    with writer.bind(net(*face), indices, 0.3):
        result = model(**v)[0]
    assert torch.equal(base, result)
    result.square().sum().backward()
    assert all(h.up.weight.grad.norm() > 0 for h in net.heads)
    assert all(p.grad is not None and p.grad.norm() == 0 for p in net.fusion.parameters())
    torch.optim.AdamW(net.parameters(), lr=1e-3).step()
    with writer.bind(net(*face), indices, 0.3, 0):
        assert torch.equal(base, model(**v)[0])
    with writer.bind(net(*face), indices, 0.95):
        assert torch.equal(base, model(**v)[0])

    def step():
        net.zero_grad(set_to_none=True)
        with writer.bind(net(*face), indices, 0.3):
            pred = model(**v)[0]
        # Recompute after leaving the context.
        pred.square().sum().backward()
        assert torch.equal(pred[:, :8], base[:, :8]) and not torch.equal(pred, base)
        assert all(p.grad is None for p in model.parameters())
        assert net.fusion.proj[0].weight.grad.norm() > 0 and net.position[0].weight.grad.norm() > 0
        return torch.cat([p.grad.flatten() for p in net.parameters()])

    normal = step()
    model.enable_gradient_checkpointing(gradient_checkpointing_func=writer.checkpoint)
    torch.testing.assert_close(normal, step(), rtol=0, atol=0)
    with pytest.raises(ValueError):
        StaticWriter(model, net.config)


def test_input_independence_mask_and_identity(tiny):
    model, net, v, face = tiny
    for head in net.heads:
        torch.nn.init.normal_(head.up.weight)
    writer = StaticWriter(model, net.config)
    positions = _target_positions(model, v, (2, 2))
    w = net(*face)
    assert w.indices.tolist() == [1, 2]
    x = torch.randn(1, int(positions.max()) + 1, 32)
    with writer.bind(w, positions, 0.3):
        y = writer._inject(0, None, None, x)
        z = writer._inject(0, None, None, -x)
    torch.testing.assert_close(y - x, z + x, atol=1e-6, rtol=1e-5)
    diff = torch.where((y != x).any(-1))[1]
    assert torch.equal(diff, positions[[1, 2]])
    assert not torch.equal(w.deltas[0], net(-face[0], *face[1:]).deltas[0])
    assert not torch.equal(w.deltas[0], net(face[0], -face[1], *face[2:]).deltas[0])
    with pytest.raises(ValueError):
        net(*face[:2], torch.zeros(1, 4), face[-1])
    assert [keep_step(i, 4, 0.25, 0.75) for i in range(4)] == [0, 1, 1, 0]
