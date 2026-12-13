import torch
import torch.nn as nn

from basic_gpt.basic_gpt import apply_rope, MLP, ModelConfig
from transformers import PreTrainedModel


# Inherit from HF config base class, which requires defaults and kwargs plumbing
class ModelConfigDsa(ModelConfig):
    model_type = "dsa_gpt"
    
    def __init__(
        self,
        indexer_hidden_dim: int,
        indexer_n_heads: int,
        indexer_top_k: int,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.indexer_hidden_dim = indexer_hidden_dim
        self.indexer_n_heads = indexer_n_heads
        self.indexer_top_k = indexer_top_k


# hidden_dim and n_heads here is << hidden_dim and n_heads in normal self attention
class LightningIndexer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_heads: int):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        self.queries = nn.Linear(input_dim, hidden_dim, bias=False)
        self.keys = nn.Linear(input_dim, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.head_weights = nn.Linear(input_dim, n_heads, bias=False)
        

    # x is (B, S, input_dim)
    def forward(self, x: torch.Tensor):
        B, S = x.shape[0], x.shape[1]
        q = self.queries(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        k = self.k_norm(self.keys(x).unsqueeze(1)) # (B, 1, S, head_dim)
        w = self.head_weights(x).transpose(-1, -2) # (B, n_heads, S)

        q = apply_rope(q)
        k = apply_rope(k)

        scores = q @ k.transpose(-1, -2) # (B, n_heads, S, S)
        scores = torch.relu(scores)
        index_scores = (scores * w.unsqueeze(-1)).sum(dim=1) # (B, S, S)

        causal_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=bool), diagonal=1)
        masked_scores = index_scores.masked_fill(causal_mask, float("-inf")) # (B, S, S)
        return masked_scores


class DeepSeekSparseAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_heads: int, indexer_hidden_dim: int, indexer_n_heads: int, indexer_top_k: int):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.top_k = indexer_top_k

        self.indexer = LightningIndexer(input_dim, indexer_hidden_dim, indexer_n_heads)
        self.queries = nn.Linear(input_dim, hidden_dim)
        self.keys = nn.Linear(input_dim, hidden_dim)
        self.values = nn.Linear(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, input_dim)

    # x is (B, S, input_dim)
    def forward(self, x: torch.Tensor):
        B, S = x.shape[0], x.shape[1]
        top_k = min(self.top_k, S)

        # Compute top-k indexes, detach for aux loss
        indexer_scores = self.indexer(x.detach()) # (B, S, S)

        # Compute normal self attention
        q = self.queries(x) # (B, S, hidden_dim)
        k = self.keys(x)    # (B, S, hidden_dim)
        v = self.values(x)  # (B, S, hidden_dim)
        
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # (B, n_heads, S, head_dim)

        q = apply_rope(q)
        k = apply_rope(k)

        # The actual chosen token positions for each query q
        topk_index = torch.topk(indexer_scores, k=top_k, dim=-1).indices # (B, S, top_k)
        # The topk_index reshaped to fit torch.gather() calls
        gather_index = topk_index.reshape(B, 1, S * top_k, 1).expand(B, self.n_heads, S * top_k, self.head_dim) # (B, n_heads, S * top_k, head_dim)
        
        k_chosen = torch.gather(k, dim=2, index=gather_index).view(B, self.n_heads, S, top_k, self.head_dim) # (B, n_heads, S, top_k, head_dim)
        v_chosen = torch.gather(v, dim=2, index=gather_index).view(B, self.n_heads, S, top_k, self.head_dim) # (B, n_heads, S, top_k, head_dim)

        # Self attention on top-k only
        q = q.unsqueeze(-2) # (B, n_heads, S, 1, head_dim)
        attn = q @ k_chosen.transpose(-1, -2)/ (self.head_dim ** 0.5) # (B, n_heads, S, 1, top_k)
        mask = topk_index > torch.arange(S, device=x.device).view(1, S, 1) # (B, S, top_k)
        attn = attn.masked_fill(mask[:, None, :, None, :], float("-inf"))
        attn_probs = torch.softmax(attn, dim=-1)

        # Aux KL loss: we need the probs from both self attention and indexer attention
        target_probs = attn_probs.squeeze(-2).mean(dim=1).detach() # (B, S, top_k)
        chosen_scores = torch.gather(indexer_scores, dim=-1, index=topk_index) # (B, S, top_k)
        chosen_scores = chosen_scores.masked_fill(mask, float("-inf"))
        log_index_probs = torch.log_softmax(chosen_scores, dim=-1).masked_fill(mask, 0.0) # (B, S, top_k)
        self.aux_loss = torch.nn.functional.kl_div(
            log_index_probs, target_probs, reduction="none"
        ).sum(dim=-1).mean()
        
        # Output
        attn = (attn_probs @ v_chosen).squeeze(-2) # (B, n_heads, S, head_dim)
        attn = attn.transpose(1, 2).reshape(B, S, self.n_heads * self.head_dim) # (B, S, hidden_dim)
        out = self.out(attn) # (B, S, input_dim)
        return out
        

class DsaBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        attn_hidden_dim: int,
        mlp_hidden_dim: int,
        n_heads: int,
        indexer_hidden_dim: int,
        indexer_n_heads: int,
        indexer_top_k: int,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(input_dim)
        self.attn = DeepSeekSparseAttention(
            input_dim,
            attn_hidden_dim,
            n_heads,
            indexer_hidden_dim,
            indexer_n_heads,
            indexer_top_k,
        )
        self.norm2 = nn.RMSNorm(input_dim)
        self.mlp = MLP(input_dim, mlp_hidden_dim)

    # x is (B, S, input_dim)
    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# Lightning indexer does Q @ K.T on a very low dimension to quickly index top-k
# Normal self attention then runs only on those top-k keys/values
# Since top-k is non-differentiable, indexer learns from the KL between its own top-k probs and self attn top-k probs
class DsaGPT(PreTrainedModel):
    config_class = ModelConfigDsa
    _tied_weights_keys = {
        "lm_head.weight": "embedding.weight",
    }

    def __init__(
        self,
        config: ModelConfigDsa
    ):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.input_dim)
        # nn.Embedding init uses std 1, while nn.Linear init uses std based on Kaiming uniform
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        self.blocks = nn.ModuleList([
            DsaBlock(
                config.input_dim,
                config.attn_hidden_dim,
                config.mlp_hidden_dim,
                config.n_heads,
                config.indexer_hidden_dim,
                config.indexer_n_heads,
                config.indexer_top_k,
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
