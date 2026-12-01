import torch
import torch.nn as nn
import torch.nn.functional as F

from basic_gpt.basic_gpt import MLP, ModelConfig
from transformers import PreTrainedModel


# Inherit from HF config base class, which requires defaults and kwargs plumbing
class ModelConfigMamba2(ModelConfig):
    model_type = "mamba2_gpt"
    
    def __init__(
        self,
        sc_kernel_size: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sc_kernel_size = sc_kernel_size


# Mamba-2 is just multi-head linear attention with a per-head scalar forget gate.
# Per-head decay affects the whole state; different from DeltaNet where the delta update only affects one row per state
class Mamba2(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_heads: int, sc_kernel_size: int):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.sc_kernel_size = sc_kernel_size

        # Projections
        self.queries = nn.Linear(input_dim, hidden_dim, bias=False)
        self.keys = nn.Linear(input_dim, hidden_dim, bias=False)
        self.values = nn.Linear(input_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(input_dim, hidden_dim, bias=False)
        self.delta_time = nn.Linear(input_dim, n_heads, bias=True) # bias acts as dt_bias

        # Short conv parameters
        self.q_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=sc_kernel_size,
            groups=hidden_dim,
            bias=False,    
        )
        self.k_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=sc_kernel_size,
            groups=hidden_dim,
            bias=False,    
        )
        self.v_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=sc_kernel_size,
            groups=hidden_dim,
            bias=False,    
        )

        # SSM parameters, one scalar per head
        self.decay_log = nn.Parameter(torch.zeros(n_heads)) # A controls per head decay rate, must always be negative
        self.skip = nn.Parameter(torch.ones(n_heads))      # D controls per head skip connection multiplier

        # Output
        self.out_norm = nn.RMSNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, input_dim, bias=False)

    # x is (B, S, input_dim)
    def forward(self, x: torch.Tensor):
        B, S = x.shape[0], x.shape[1]
        q = self.queries(x) # (B, S, D)
        k = self.keys(x)    # (B, S, D)
        v = self.values(x)  # (B, S, D)
        z = self.gate(x)    # (B, S, D)
        # softplus is log(1 + e^x) -> same properties as ELU(x)+1 but reduces to sigmoid
        dt = F.softplus(self.delta_time(x)) # (B, S, n_heads)

        # Short conv on time dimension
        padding = self.sc_kernel_size - 1
        q = self.q_conv(F.pad(q.transpose(-1, -2), (padding, 0))).transpose(-1, -2) # (B, S, D)
        k = self.k_conv(F.pad(k.transpose(-1, -2), (padding, 0))).transpose(-1, -2) # (B, S, D)
        v = self.v_conv(F.pad(v.transpose(-1, -2), (padding, 0))).transpose(-1, -2) # (B, S, D)
        q = F.silu(q)
        k = F.silu(k)
        v = F.silu(v)

        # Parallelize across heads
        q = q.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        k = k.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        v = v.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        dt = dt.transpose(-1, -2).unsqueeze(-1)                          # (B, n_heads, S, 1)
        
        # SSM scalars
        decay_rate = -torch.exp(self.decay_log).view(1, self.n_heads, 1, 1) # (1, n_heads, 1, 1)
        skip = self.skip.view(1, self.n_heads, 1, 1)                        # (1, n_heads, 1, 1)

        # lazily sequential compute states due to recurrence relation
        outputs = []
        state = q.new_zeros(B, self.n_heads, self.head_dim, self.head_dim) # (B, n_heads, head_dim, head_dim)
        for t in range(S):
            q_t = q[:, :, t:t+1, :]   # (B, n_heads, 1, head_dim)
            k_t = k[:, :, t:t+1, :]   # (B, n_heads, 1, head_dim)
            v_t = v[:, :, t:t+1, :]   # (B, n_heads, 1, head_dim)
            dt_t = dt[:, :, t:t+1, :] # (B, n_heads, 1, 1)

            # forget gate in (0, 1)
            decay_t = torch.exp(dt_t * decay_rate) # (B, n_heads, 1, 1)
            # decay old state + write new state, scaled by dt_t
            state = decay_t * state + dt_t * (k_t.transpose(-1, -2) @ v_t) # (B, n_heads, head_dim, head_dim)
            # read from state + skip connection
            outputs.append((q_t @ state) + skip * v_t) # (B, n_heads, 1, head_dim)

        attn = torch.cat(outputs, dim=2) # (B, n_heads, S, head_dim)
        attn = attn.transpose(1, 2).reshape(B, S, self.n_heads * self.head_dim) # (B, S, D)
        attn = self.out_norm(attn)
        out = self.out(attn) # (B, S, input_dim)
        return out


class Mamba2Block(nn.Module):
    def __init__(self, input_dim: int, attn_hidden_dim: int, mlp_hidden_dim: int, n_heads: int, sc_kernel_size: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(input_dim)
        self.attn = Mamba2(input_dim, attn_hidden_dim, n_heads, sc_kernel_size)
        self.norm2 = nn.RMSNorm(input_dim)
        self.mlp = MLP(input_dim, mlp_hidden_dim)

    # x is (B, S, input_dim)
    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# Mamba-2 from Dao & Gu 2024
class Mamba2GPT(PreTrainedModel):
    config_class = ModelConfigMamba2
    _tied_weights_keys = {
        "lm_head.weight": "embedding.weight",
    }

    def __init__(
        self,
        config: ModelConfigMamba2
    ):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.input_dim)
        # nn.Embedding init uses std 1, while nn.Linear init uses std based on Kaiming uniform
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        self.blocks = nn.ModuleList([
            Mamba2Block(
                config.input_dim,
                config.attn_hidden_dim,
                config.mlp_hidden_dim,
                config.n_heads,
                config.sc_kernel_size,
            ) for _ in range(config.n_blocks)
        ])
        self.norm = nn.RMSNorm(config.input_dim)
        self.lm_head = nn.Linear(config.input_dim, config.vocab_size, bias=False)
        # Tie weights for less params
        self.lm_head.weight = self.embedding.weight


    # x is (B, S)
    def forward(self, input_ids: torch.Tensor):
        x = self.embedding(input_ids) # (B, S, input_dim)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.lm_head(x) # (B, S, V)
        return logits
