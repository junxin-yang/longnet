import torch
import torch.nn.functional as F
from einops import rearrange
from torch import einsum, nn

from longnet.attention import DilatedAttention


class SwiGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x
    

def FeedForward(dim, hidden_dim, dropout=0.0):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, dim),
        nn.Dropout(dropout),
    )


class ParallelTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        dim_head=64,
        dilation_rate: int = 2,
        segment_size: int = 64,
        heads=8,
        ff_mult=4,
        dropout=0.0,
        use_head_offsets: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        
        self.norm1 = nn.LayerNorm(dim)  # 预注意力归一化
        self.norm2 = nn.LayerNorm(dim)  # 预FFN归一化
        self.dropout_module = torch.nn.Dropout(dropout)
        
        attn_inner_dim = dim_head * heads
        ff_inner_dim = int(dim * ff_mult) 
        
        # 注意力机制
        self.attn = DilatedAttention(
            dim,
            heads,
            dilation_rate,
            segment_size,
            qk_norm=True,
            use_head_offsets=use_head_offsets,
            *args,
            **kwargs,
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_inner_dim, dim)
        )
        
        self.segment_size = segment_size
        self.dilation_rate = dilation_rate
    
    def residual_connection(self, x, residual):
        return residual + x * self.alpha  # 或使用固定的缩放因子
    
    def forward(self, x):
        _, seq_len, _ = x.shape
        padding_len = (self.segment_size - seq_len % self.segment_size) % self.segment_size
        if padding_len > 0:
            x = F.pad(x, (0, 0, 0, padding_len))
        
        residual = x
        
        x = self.norm1(x)
        attn_out = self.attn(x)
        
        x = self.residual_connection(attn_out, residual)
        
        residual = x
        x = self.norm2(x)
        ffn_out = self.ffn(x)
        
        x = self.residual_connection(ffn_out, residual)
        x = self.dropout_module(x)
        
        if padding_len > 0:
            x = x[:, :-padding_len, :]
            
        return x

class LongNetEncoder(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        ff_mult=4,
        dilation_rate: int = 2,
        segment_size: int = 64,
        use_head_offsets: bool = False,
        dropout=0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])

        self.feedforward = (FeedForward(dim, dim, dropout=0.1),)

        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        ParallelTransformerBlock(
                            dim = dim,
                            dim_head = dim_head,
                            dilation_rate = dilation_rate,
                            segment_size = segment_size,
                            heads = heads,
                            ff_mult = ff_mult,
                            dropout = dropout,
                            use_head_offsets = use_head_offsets
                        ),
                        FeedForward(dim, dim, dropout=0.1),
                    ]
                )
            )

    def forward(self, x):
        for block, ff in self.layers:
            x = block(x) + x
            x = ff(x) + x
        return x
