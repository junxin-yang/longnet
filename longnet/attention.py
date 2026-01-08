import torch
import torch.nn as nn
import torch.nn.functional as F

from longnet.utils import XPOS, RelativePositionBias
from einops import rearrange


# add alibi, qk layer norm, one write head, multihway,
class DilatedAttention(nn.Module):
    """
    Dilated Attention Module.

    Arguments:
        dim: The dimension of the attention layers.
        heads: The number of attention heads.
        dilation_rate: The dilation rate for dilated attention.
        segment_size: The segment size for dilated attention.
        dropout (optional): The dropout probability. Default: 0.0
        causal (optional): If set to True, the attention mechanism is causal. Default: False
        use_xpos (optional): If set to True, xpos is used for positional encoding. Default: False
        use_rel_pos_bias (optional): If set to True, relative position bias is used in the attention mechanism. Default: False

    Usage:
        The `DilatedAttention` class can be used as a module for neural networks and is especially suited for transformer architectures.

        Example:
            attention = DilatedAttention(dim=512, heads=8, dilation_rate=2, segment_size=64, use_xpos=True, use_rel_pos_bias=True)
            output = attention(input_tensor)

        This will return the output tensor after applying dilated attention. The `use_xpos` and `use_rel_pos_bias` parameters allow for switching on positional encoding and relative positional bias respectively.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dilation_rate: int,
        segment_size: int,
        dropout: float = 0.0,
        causal: bool = False,
        use_xpos: bool = False,
        use_rel_pos_bias: bool = False,
        use_head_offsets: bool = False,
        qk_norm: bool = False,
    ) -> None:
        super(DilatedAttention, self).__init__()
        self.dim = dim
        self.heads = heads
        self.dilation_rate = dilation_rate
        self.segment_size = segment_size
        self.dropout = nn.Dropout(dropout)
        self.causal = causal
        self.use_xpos = use_xpos
        self.use_rel_pos_bias = use_rel_pos_bias
        self.qk_norm = qk_norm
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        if use_xpos:
            self.xpos = XPOS(head_dim=dim // heads)
        if use_rel_pos_bias:
            self.relative_bias = RelativePositionBias(
                num_buckets=32, max_distance=128, n_heads=heads
            )

        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        self.norm = nn.LayerNorm(dim)

        # head offsets
        if use_head_offsets:
            self.head_offsets = torch.arange(0, self.heads) % dilation_rate
        else:
            self.head_offsets = None

        # Linear Projections
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)
        self.proj_out = nn.Linear(dim, dim)

    def get_mask(self, seq_len, device):
        """创建因果掩码"""
        mask = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool).triu(1)
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
    
    def normal_forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        device = x.device

        if self.use_xpos:
            x = self.xpos(x)

        # Split and sparsify
        x = x.view(batch_size, -1, self.segment_size, self.dim)
        x = x[:, :, :: self.dilation_rate, :]

        num_segments, sparse_seq_len = x.size(1), x.size(2)
        x = x.reshape(-1, sparse_seq_len, self.dim)
        batch_size_effective = x.size(0)

        # 计算 Q, K, V
        q = self.proj_q(x)
        k = self.proj_k(x)
        v = self.proj_v(x)

        q = rearrange(q, 'b l (h d) -> (b h) l d', h=self.heads)
        k = rearrange(k, 'b l (h d) -> (b h) l d', h=self.heads)
        v = rearrange(v, 'b l (h d) -> (b h) l d', h=self.heads)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Perform attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if self.use_rel_pos_bias:
            rel_pos_bias = self.relative_bias(
                batch_size_effective, 
                sparse_seq_len, 
                sparse_seq_len
            )
            attn_scores = attn_scores + rel_pos_bias
        
        # 应用因果掩码
        if self.causal:
            mask = self.get_mask(sparse_seq_len, device)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # [todo]
        logits_for_lse = rearrange(attn_scores, '(b h) t s -> b h t s', h=self.heads)
        lse = torch.logsumexp(logits_for_lse, dim=-1)  # [b, h, t]
        lse = lse.to(torch.float32) if lse.dtype == torch.float16 else lse

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_weights)  # 应用 dropout

        attn_output = torch.bmm(attn_probs, v)
        attn_output = rearrange(attn_output, '(b h) l d -> b l (h d)', h=self.heads)

        attn_output = self.proj_out(attn_output)
        attn_output = self.norm(attn_output)
        
        attn_output = attn_output.view(
            batch_size, num_segments, sparse_seq_len, self.dim
        )
        
        # 重新插入被跳过的位置（填充为0）
        output_shape = (batch_size, num_segments, self.segment_size, self.dim)
        full_output = torch.zeros(output_shape, device=device, dtype=x.dtype)
        full_output[:, :, ::self.dilation_rate, :] = attn_output
        
        attn_output = full_output.view(batch_size, -1, self.dim)
        
        return attn_output
    
    def create_segment_dilated_indices(self, segment_size: int, dilation_rate: int, 
                                    head_offset: int, device: torch.device):
        """为单个段创建扩张采样索引"""
        indices = torch.arange(head_offset, segment_size, dilation_rate, device=device)
        return indices[indices < segment_size]  # 确保不越界

    def offset_dilated_forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        batch_size, seq_len, _ = x.shape
        num_segments = seq_len // self.segment_size

        if self.use_xpos:
            x = self.xpos(x)
        
        x = x.view(batch_size, num_segments, self.segment_size, -1)
        x = x.reshape(-1, self.segment_size, self.dim)  # [batch_size * num_segments, segment_size, dim]
        
        q = self.proj_q(x)  # [batch_size * num_segments, segment_size, heads * head_dim]
        k = self.proj_k(x)
        v = self.proj_v(x)
        
        # [batch_size * num_segments, segment_size, heads, head_dim]
        q = q.view(-1, self.segment_size, self.heads, self.head_dim)
        k = k.view(-1, self.segment_size, self.heads, self.head_dim)
        v = v.view(-1, self.segment_size, self.heads, self.head_dim)
        
        # 为每个头创建稀疏索引
        sparse_indices_per_head = []
        for head_idx in range(self.heads):
            head_offset = self.head_offsets[head_idx].item()
            indices = self.create_segment_dilated_indices(
                self.segment_size, self.dilation_rate, head_offset, device
            )
            sparse_indices_per_head.append(indices)
        
        # 稀疏化所有头的 Q、K、V，保持头维度分离
        sparse_q_list, sparse_k_list, sparse_v_list = [], [], []
        
        # 计算最大稀疏长度
        sparse_lens = [len(indices) for indices in sparse_indices_per_head if len(indices) > 0]
        if not sparse_lens:
            output = torch.zeros(batch_size, seq_len, self.dim, device=device)
            return output
        max_sparse_len = max(sparse_lens)
        
        for head_idx in range(self.heads):
            indices = sparse_indices_per_head[head_idx]
            current_len = len(indices)
            
            if current_len == 0:
                sparse_q = torch.zeros(batch_size * num_segments, max_sparse_len, self.head_dim, device=device)
                sparse_k = torch.zeros(batch_size * num_segments, max_sparse_len, self.head_dim, device=device)
                sparse_v = torch.zeros(batch_size * num_segments, max_sparse_len, self.head_dim, device=device)
            else:
                # 获取当前头的 Q、K、V [batch_size * num_segments, segment_size, head_dim]
                head_q = q[:, :, head_idx, :]
                head_k = k[:, :, head_idx, :] 
                head_v = v[:, :, head_idx, :]
                
                # 稀疏化 [batch_size * num_segments, current_len, head_dim]
                sparse_q = head_q[:, indices, :]
                sparse_k = head_k[:, indices, :]
                sparse_v = head_v[:, indices, :]
                
                # 填充到最大长度
                if current_len < max_sparse_len:
                    pad_len = max_sparse_len - current_len
                    sparse_q = F.pad(sparse_q, (0, 0, 0, pad_len))
                    sparse_k = F.pad(sparse_k, (0, 0, 0, pad_len))
                    sparse_v = F.pad(sparse_v, (0, 0, 0, pad_len))
            
            sparse_q_list.append(sparse_q)
            sparse_k_list.append(sparse_k)
            sparse_v_list.append(sparse_v)
        
        # [batch_size * num_segments, heads, max_sparse_len, head_dim]
        sparse_q = torch.stack(sparse_q_list, dim=1)
        sparse_k = torch.stack(sparse_k_list, dim=1)
        sparse_v = torch.stack(sparse_v_list, dim=1)
        
        if self.qk_norm:
            sparse_q = self.q_norm(sparse_q)
            sparse_k = self.k_norm(sparse_k)
        
        # [batch_size * num_segments, heads, max_sparse_len, max_sparse_len]
        attn_scores = torch.matmul(sparse_q, sparse_k.transpose(-2, -1)) * self.scale
        
        mask = torch.ones(batch_size * num_segments, self.heads, max_sparse_len, max_sparse_len, device=device)
        for head_idx in range(self.heads):
            actual_len = len(sparse_indices_per_head[head_idx])
            if actual_len < max_sparse_len:
                mask[:, head_idx, :, actual_len:] = 0
                mask[:, head_idx, actual_len:, :] = 0
                attn_scores[:, head_idx, :, actual_len:] = float('-inf')
                attn_scores[:, head_idx, actual_len:, :] = float('-inf')
        
        if self.use_rel_pos_bias:
            rel_pos_bias = self.relative_bias(batch_size * num_segments, max_sparse_len, max_sparse_len)
            if rel_pos_bias.dim() == 3:
                rel_pos_bias = rel_pos_bias.unsqueeze(1)  # 添加头维度
            attn_scores = attn_scores + rel_pos_bias
        
        if self.causal:
            causal_mask = self.get_causal_mask(max_sparse_len, device)  # [max_sparse_len, max_sparse_len]
            attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        
        # [todo]
        lse = torch.logsumexp(attn_scores, dim=-1)  # [batch_size * num_segments, heads, max_sparse_len]
        lse = lse.to(torch.float32) if lse.dtype == torch.float16 else lse
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_weights)
        
        # [batch_size * num_segments, heads, max_sparse_len, head_dim]
        attn_output = torch.matmul(attn_probs, sparse_v)
        
        full_output = torch.zeros(
            batch_size, num_segments, self.segment_size, self.heads, self.head_dim,
            device=device, dtype=attn_output.dtype  # 保持dtype一致
        )

        # 对每个头，将稀疏输出填充到每个段内的对应位置
        for head_idx in range(self.heads):
            indices = sparse_indices_per_head[head_idx]
            actual_len = len(indices)
            if actual_len == 0:
                continue
            
            head_attn_output = attn_output[:, head_idx, :actual_len, :]
            head_attn_output = head_attn_output.view(batch_size, num_segments, actual_len, self.head_dim)
            
            full_output[:, :, indices, head_idx, :] = head_attn_output

        # [batch_size, seq_len, heads * head_dim]
        full_output = full_output.reshape(batch_size, seq_len, self.heads * self.head_dim)
        output = self.proj_out(full_output)
        output = self.norm(output)
        
        return output
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_offsets is not None:
            return self.offset_dilated_forward(x)
        else:
            return self.normal_forward(x)