from pathlib import Path
import sys
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.prism_net import DecayAssociativeStateBlock, PRISMNet


def _make_synthetic_batch(attr_dims, batch_size: int = 2, max_len: int = 10, seed: int = 42, device: str = "cpu"):
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    lens = [max(4, max_len - 2 * i) for i in range(batch_size)]
    mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=device)
    xs_list = []
    for dim in attr_dims:
        x = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for batch_idx, trace_len in enumerate(lens):
            x[batch_idx, :trace_len] = torch.randint(1, dim + 1, (trace_len,), generator=rng, device=device)
            mask[batch_idx, :trace_len] = False
        xs_list.append(x)

    pos_indices = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, max_len).masked_fill(mask, 0)
    mult_counts = torch.randint(1, 5, (batch_size, max_len), generator=rng, device=device).masked_fill(mask, 0)
    bwd_mult_counts = torch.randint(1, 5, (batch_size, max_len), generator=rng, device=device).masked_fill(mask, 0)
    step_feats = torch.rand((batch_size, max_len, 4), generator=rng, device=device) * (~mask).unsqueeze(-1).float()
    bwd_step_feats = torch.rand((batch_size, max_len, 4), generator=rng, device=device) * (~mask).unsqueeze(-1).float()

    return {
        "xs_list": xs_list,
        "pos_indices": pos_indices,
        "mult_counts": mult_counts,
        "step_feats": step_feats,
        "mask": mask,
        "bwd_mult_counts": bwd_mult_counts,
        "bwd_step_feats": bwd_step_feats,
        "lens": lens,
    }


def verify_model_zero_leakage(model: nn.Module, attr_dims, tol: float = 1e-7, seed: int = 123):
    model.eval()
    device = next(model.parameters()).device
    batch = _make_synthetic_batch(attr_dims, batch_size=2, max_len=10, seed=seed, device=device)
    lens = batch.pop("lens")
    num_attrs = len(attr_dims)

    captured_embs = [None] * num_attrs
    hooks = []

    def make_hook(idx: int):
        def _hook(_mod, _inp, output):
            leaf = output.detach().clone().requires_grad_(True)
            captured_embs[idx] = leaf
            return leaf
        return _hook

    for i in range(num_attrs):
        hooks.append(model.embeddings[i].register_forward_hook(make_hook(i)))

    out = model(**batch)
    logits_fwd = out["logits_act_fwd"]
    logits_bwd = out["logits_act_bwd"]
    attr_logits = out["attr_logits"]

    max_fwd_leak = 0.0
    max_bwd_leak = 0.0
    max_attr_leak = 0.0
    max_ctx_grad = 0.0

    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 7)

    for batch_idx, trace_len in enumerate(lens):
        for t in range(1, trace_len):
            proj_vec_fwd = torch.randn(logits_fwd.shape[-1], generator=rng, device=device)
            scalar_fwd = (logits_fwd[batch_idx, t] * proj_vec_fwd).sum()
            grads_fwd = torch.autograd.grad(scalar_fwd, captured_embs, retain_graph=True, allow_unused=True)
            for j, grad in enumerate(grads_fwd):
                if grad is not None:
                    max_fwd_leak = max(max_fwd_leak, float(grad[batch_idx, t].abs().max().item()))
                    if t >= 2 and j == 0:
                        max_ctx_grad = max(max_ctx_grad, float(grad[batch_idx, :t].abs().max().item()))

            if t < trace_len - 1:
                proj_vec_bwd = torch.randn(logits_bwd.shape[-1], generator=rng, device=device)
                scalar_bwd = (logits_bwd[batch_idx, t] * proj_vec_bwd).sum()
                grads_bwd = torch.autograd.grad(scalar_bwd, captured_embs, retain_graph=True, allow_unused=True)
                for grad in grads_bwd:
                    if grad is not None:
                        max_bwd_leak = max(max_bwd_leak, float(grad[batch_idx, t].abs().max().item()))

            for i in range(1, num_attrs):
                proj_vec_attr = torch.randn(attr_logits[i].shape[-1], generator=rng, device=device)
                scalar_attr = (attr_logits[i][batch_idx, t] * proj_vec_attr).sum()
                grad_self = torch.autograd.grad(scalar_attr, captured_embs[i], retain_graph=True, allow_unused=True)[0]
                if grad_self is not None:
                    max_attr_leak = max(max_attr_leak, float(grad_self[batch_idx, t].abs().max().item()))

    for hook in hooks:
        hook.remove()

    assert max_fwd_leak < tol, f"Forward control-flow leakage: {max_fwd_leak:.3e} >= {tol}"
    assert max_bwd_leak < tol, f"Backward control-flow leakage: {max_bwd_leak:.3e} >= {tol}"
    assert max_attr_leak < tol, f"Auxiliary attribute leakage: {max_attr_leak:.3e} >= {tol}"
    assert max_ctx_grad > 1e-5, f"Non-target context gradient too small: {max_ctx_grad:.3e}"
    return max_fwd_leak, max_bwd_leak, max_attr_leak, max_ctx_grad


def test_prismnet_zero_leakage():
    torch.manual_seed(42)
    for attr_dims in ([15], [15, 10], [15, 10, 8], [15, 10, 8, 6, 5]):
        model = PRISMNet(attribute_dims=attr_dims, max_seq_len=16, hidden_dim=64, dropout=0.2)
        fwd_leak, bwd_leak, attr_leak, ctx_grad = verify_model_zero_leakage(model, attr_dims)
        print(f"[PASS] PRISMNet K={len(attr_dims)} | fwd={fwd_leak:.2e} bwd={bwd_leak:.2e} attr={attr_leak:.2e} ctx={ctx_grad:.2e}")

    cfg_variants = [
        ("no_assoc", dict(use_ssm=True, use_assoc_stream=False, use_clean_act_cond=True)),
        ("no_clean_act", dict(use_ssm=True, use_assoc_stream=True, use_clean_act_cond=False)),
        ("no_ssm", dict(use_ssm=False, use_assoc_stream=True, use_clean_act_cond=True)),
    ]
    for name, cfg in cfg_variants:
        model = PRISMNet(attribute_dims=[20, 12, 8], max_seq_len=16, hidden_dim=64, dropout=0.2, **cfg)
        fwd_leak, bwd_leak, attr_leak, ctx_grad = verify_model_zero_leakage(model, [20, 12, 8])
        print(f"[PASS] Variant {name:12s} | fwd={fwd_leak:.2e} bwd={bwd_leak:.2e} attr={attr_leak:.2e} ctx={ctx_grad:.2e}")


def test_padding_invariance():
    torch.manual_seed(42)
    attr_dims = [20, 12, 8]
    model = PRISMNet(attribute_dims=attr_dims, max_seq_len=32, hidden_dim=64, dropout=0.2)
    model.eval()

    batch_short = _make_synthetic_batch(attr_dims, batch_size=2, max_len=10, seed=99)
    batch_short.pop("lens")

    pad_extra = 14
    batch_long = {
        "xs_list": [torch.nn.functional.pad(x, (0, pad_extra), value=0) for x in batch_short["xs_list"]],
        "mask": torch.nn.functional.pad(batch_short["mask"], (0, pad_extra), value=True),
        "pos_indices": torch.nn.functional.pad(batch_short["pos_indices"], (0, pad_extra), value=0),
        "mult_counts": torch.nn.functional.pad(batch_short["mult_counts"], (0, pad_extra), value=0),
        "bwd_mult_counts": torch.nn.functional.pad(batch_short["bwd_mult_counts"], (0, pad_extra), value=0),
        "step_feats": torch.nn.functional.pad(batch_short["step_feats"], (0, 0, 0, pad_extra), value=0.0),
        "bwd_step_feats": torch.nn.functional.pad(batch_short["bwd_step_feats"], (0, 0, 0, pad_extra), value=0.0),
    }

    with torch.no_grad():
        out_short = model(**batch_short)
        out_long = model(**batch_long)

    valid = ~batch_short["mask"]
    diff_fwd = (out_short["logits_act_fwd"][valid] - out_long["logits_act_fwd"][:, :10][valid]).abs().max().item()
    diff_bwd = (out_short["logits_act_bwd"][valid] - out_long["logits_act_bwd"][:, :10][valid]).abs().max().item()
    diff_attr = max(
        (out_short["attr_logits"][i][valid] - out_long["attr_logits"][i][:, :10][valid]).abs().max().item()
        for i in range(1, len(attr_dims))
    )
    max_diff = max(diff_fwd, diff_bwd, diff_attr)
    assert max_diff < 1e-5, f"Padding invariance failed: max_diff={max_diff:.3e}"
    print(f"[PASS] Padding invariance | max_diff={max_diff:.2e}")


def test_chunked_ssd_equivalence():
    torch.manual_seed(42)
    batch_size, seq_len, hidden_dim = 4, 211, 64
    lens = torch.tensor([211, 165, 97, 35])
    valid_mask = torch.arange(seq_len).unsqueeze(0) < lens.unsqueeze(1)

    for is_bwd in (False, True):
        for use_assoc in (True, False):
            dense_block = DecayAssociativeStateBlock(
                hidden_dim, 32, dropout=0.0, is_backward=is_bwd, use_assoc_stream=use_assoc, dense_threshold=512
            )
            chunk_block = DecayAssociativeStateBlock(
                hidden_dim, 32, dropout=0.0, is_backward=is_bwd, use_assoc_stream=use_assoc, chunk_size=64, dense_threshold=0
            )
            chunk_block.load_state_dict(dense_block.state_dict())

            x_dense = (torch.randn(batch_size, seq_len, hidden_dim) * valid_mask.unsqueeze(-1)).detach().requires_grad_(True)
            feats_dense = (torch.rand(batch_size, seq_len, 4) * valid_mask.unsqueeze(-1)).detach().requires_grad_(True)
            x_chunk = x_dense.detach().clone().requires_grad_(True)
            feats_chunk = feats_dense.detach().clone().requires_grad_(True)

            out_dense = dense_block(x_dense, feats_dense, valid_mask)
            out_chunk = chunk_block(x_chunk, feats_chunk, valid_mask)
            fwd_err = (out_dense - out_chunk).abs().max().item()

            grad_out = torch.randn_like(out_dense)
            (out_dense * grad_out).sum().backward()
            (out_chunk * grad_out).sum().backward()
            dx_err = (x_dense.grad - x_chunk.grad).abs().max().item()
            dsf_err = (feats_dense.grad - feats_chunk.grad).abs().max().item()
            dp_err = max(
                (p1.grad - p2.grad).abs().max().item()
                for p1, p2 in zip(dense_block.parameters(), chunk_block.parameters())
            )

            assert fwd_err < 1e-5 and dx_err < 1e-5 and dsf_err < 1e-5 and dp_err < 1e-4
            print(f"[PASS] Chunked equiv (bwd={str(is_bwd):5s}, assoc={str(use_assoc):5s}) | fwd={fwd_err:.2e} dx={dx_err:.2e} dp={dp_err:.2e}")


def test_multi_chunk_zero_leakage():
    torch.manual_seed(42)
    attr_dims = [20, 12, 8]
    model = PRISMNet(attribute_dims=attr_dims, max_seq_len=160, hidden_dim=64, dropout=0.0)
    for mod in model.modules():
        if isinstance(mod, DecayAssociativeStateBlock):
            mod.dense_threshold = 0
            mod.chunk_size = 64
    model.eval()

    batch = _make_synthetic_batch(attr_dims, batch_size=2, max_len=150, seed=77)
    batch.pop("lens")
    batch["mask"][0, :] = False
    batch["mask"][1, :95] = False
    batch["mask"][1, 95:] = True

    captured_embs = [None] * len(attr_dims)
    hooks = []
    for i in range(len(attr_dims)):
        def make_hook(idx):
            def _hook(_mod, _inp, output):
                leaf = output.detach().clone().requires_grad_(True)
                captured_embs[idx] = leaf
                return leaf
            return _hook
        hooks.append(model.embeddings[i].register_forward_hook(make_hook(i)))

    out = model(**batch)
    max_leak = 0.0
    max_ctx = 0.0
    for t in (1, 31, 63, 64, 65, 127, 128, 148):
        for key in ("logits_act_fwd", "logits_act_bwd"):
            proj_vec = torch.randn_like(out[key][0, t])
            grads = torch.autograd.grad((out[key][0, t] * proj_vec).sum(), captured_embs, retain_graph=True, allow_unused=True)
            for j, grad in enumerate(grads):
                if grad is not None:
                    max_leak = max(max_leak, float(grad[0, t].abs().max().item()))
                    if key == "logits_act_fwd" and j == 0 and t > 1:
                        max_ctx = max(max_ctx, float(grad[0, :t].abs().max().item()))
        for i in (1, 2):
            proj_vec = torch.randn_like(out["attr_logits"][i][0, t])
            grad_self = torch.autograd.grad(
                (out["attr_logits"][i][0, t] * proj_vec).sum(), captured_embs[i], retain_graph=True, allow_unused=True
            )[0]
            if grad_self is not None:
                max_leak = max(max_leak, float(grad_self[0, t].abs().max().item()))

    for hook in hooks:
        hook.remove()

    assert max_leak < 1e-7, f"Multi-chunk target leakage detected: {max_leak:.3e}"
    assert max_ctx > 1e-5, f"Multi-chunk context gradient too small: {max_ctx:.3e}"
    print(f"[PASS] Multi-chunk zero-leakage (T=150, C=64) | max_leak={max_leak:.2e} ctx={max_ctx:.2e}")


if __name__ == "__main__":
    test_prismnet_zero_leakage()
    test_padding_invariance()
    test_chunked_ssd_equivalence()
    test_multi_chunk_zero_leakage()
    print("\nALL ZERO-LEAKAGE, CHUNKED-SSD, AND PADDING-INVARIANCE TESTS PASSED.")
