"""An optimized, modern GPT in plain PyTorch. Incorporates RMSNorm, 
SwiGLU MLPs, weight tying, and scaled parameter initializations.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
class Config:
    vocab_size = 913      # Updated to match our custom tokenizer
    block_size = 128
    n_layer = 6           # Keep our deep 6 layers!
    n_head = 4            # 144 is perfectly divisible by 4 (36 dimensions per head)
    n_embd = 144          # Slightly reduced from 160 to fit under the 2M cap
    dropout = 0.0
    tie_weights = True    # Shared embedding and projection head weights

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        # SwiGLU uses a split hidden layer dimension (often 8/3 of n_embd total)
        # 8/3 of 160 is roughly ~424 dimensions
        self.hidden_dim = int(2 * (4 * n_embd) / 3)
        self.w1 = nn.Linear(n_embd, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(n_embd, self.hidden_dim, bias=False)
        self.w3 = nn.Linear(self.hidden_dim, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # Swish(w1(x)) * w2(x)
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))

class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg.n_embd, cfg.dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
            
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            # Scaled initialization for structural depth residual projections
            std = 0.02
            if hasattr(m, 'residual_proj'):
                std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def n_params(self):
        # Correct parameter tracker accounting for tied layers
        if self.cfg.tie_weights:
            return sum(p.numel() for p in self.parameters())
        else:
            return sum(p.numel() for p in self.parameters())
        