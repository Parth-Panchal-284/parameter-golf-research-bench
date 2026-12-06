#!/usr/bin/env python3
"""Apply the project custom alternating-local-attention feature to the pinned upstream checkout.

Idempotent by construction. The patch is intentionally small and stored as code so a fresh clone of
upstream commit 8418fc1 can be reproduced exactly.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / "_deps" / "DeepDataMiningLearning" / "DeepDataMiningLearning" / "llm" / "nanolm"
config = UP / "config.py"
gpt = UP / "models" / "gpt.py"
tests = UP / "tests" / "test_nanolm.py"

for p in (config, gpt, tests):
    if not p.exists():
        raise FileNotFoundError(f"missing upstream file: {p}")

# 1) Typed config key.
s = config.read_text()
if "alt_local_window:" not in s:
    old = "    attn_gate: bool = False              # per-head sigmoid gate on the attention output\n"
    new = old + "    alt_local_window: int = 0        # >0: even layers use this causal local-attention window\n"
    if old not in s:
        raise RuntimeError("config.py anchor changed")
    s = s.replace(old, new, 1)
    config.write_text(s)

# 2) Attention implementation. Even-numbered blocks are local, odd-numbered blocks remain global.
s = gpt.read_text()
if "alt_local_window" not in s:
    doc_anchor = "  attn_gate               per-head sigmoid gate on attention output                 records 04-19+\n"
    if doc_anchor in s:
        s = s.replace(doc_anchor, doc_anchor +
            "  alt_local_window        even layers use causal local attention; odd layers stay full      project custom\n", 1)

    init_anchor = "            self.gate._no_init = True\n"
    init_insert = init_anchor + (
        "        # project custom: hybrid local/full causal attention.  Local layers add no parameters;\n"
        "        # alternating full layers preserve a global information path through the network.\n"
        "        self.local_window = (cfg.alt_local_window if\n"
        "                             cfg.alt_local_window > 0 and layer % 2 == 0 else 0)\n"
    )
    if init_anchor not in s:
        raise RuntimeError("gpt.py init anchor changed")
    s = s.replace(init_anchor, init_insert, 1)

    attn_anchor = (
        "        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,\n"
        "                                           dropout_p=self.dropout if self.training else 0.0)\n"
    )
    attn_repl = (
        "        if self.local_window > 0 and T > self.local_window:\n"
        "            pos = torch.arange(T, device=q.device)\n"
        "            dist = pos[:, None] - pos[None, :]\n"
        "            local_mask = (dist >= 0) & (dist < self.local_window)\n"
        "            y = F.scaled_dot_product_attention(\n"
        "                q, k, v, attn_mask=local_mask, is_causal=False,\n"
        "                dropout_p=self.dropout if self.training else 0.0)\n"
        "        else:\n"
        "            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,\n"
        "                                               dropout_p=self.dropout if self.training else 0.0)\n"
    )
    if attn_anchor not in s:
        raise RuntimeError("gpt.py attention anchor changed")
    s = s.replace(attn_anchor, attn_repl, 1)
    gpt.write_text(s)

# 3) Register with the generic golf causality test and add an explicit regression test.
s = tests.read_text()
if '"alt_local_attention"' not in s:
    anchor = '    "attn_gate": dict(attn_gate=True),\n'
    if anchor not in s:
        raise RuntimeError("test_nanolm.py feature anchor changed")
    s = s.replace(anchor, anchor + '    "alt_local_attention": dict(alt_local_window=8),\n', 1)

if "def test_alt_local_attention_causality_and_pattern" not in s:
    anchor = (
        '    assert not torch.allclose(a[:, 15:], b[:, 15:]), f"{feature}: model ignores its input"\n\n'
    )
    test = r'''def test_alt_local_attention_causality_and_pattern():
    """Custom project key alternates local/global layers and never sees future tokens."""
    torch.manual_seed(11)
    model = build_model(small_cfg(alt_local_window=4)).eval()
    assert [b.attn.local_window for b in model.blocks] == [4, 0, 4, 0]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.randint(0, 97, (2, 24))
    x2 = x.clone()
    x2[:, 15:] = torch.randint(0, 97, (2, 9))
    with torch.no_grad():
        a, b = model(x), model(x2)
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-5)
    assert not torch.allclose(a[:, 15:], b[:, 15:])

'''
    if anchor not in s:
        raise RuntimeError("test_nanolm.py causality anchor changed")
    s = s.replace(anchor, anchor + test, 1)
    tests.write_text(s)

print("[patch] alternating local attention ready")
print("[patch] config:", config)
print("[patch] model :", gpt)
print("[patch] tests :", tests)
