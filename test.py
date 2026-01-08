import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# 简化版的 DilatedAttention 用于测试
class TestDilatedAttention(nn.Module):
    def __init__(self, dim=16, heads=4, dilation_rate=2, segment_size=8):
        super(TestDilatedAttention, self).__init__()
        self.dim = dim
        self.heads = heads
        self.dilation_rate = dilation_rate
        self.segment_size = segment_size
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        
        # 设置头偏移量
        self.head_offsets = torch.arange(0, self.heads) % dilation_rate
        
        # 简单的线性投影
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)
        self.proj_out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
    
    def create_segment_dilated_indices(self, segment_size, dilation_rate, head_offset, device):
        """为单个段创建扩张采样索引"""
        indices = torch.arange(head_offset, segment_size, dilation_rate, device=device)
        return indices[indices < segment_size]
    
    def offset_dilated_forward(self, x):
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        print(f"输入形状: {x.shape}")
        
        # 填充到 segment_size 的倍数
        padding_len = (self.segment_size - seq_len % self.segment_size) % self.segment_size
        if padding_len > 0:
            x = F.pad(x, (0, 0, 0, padding_len))
        padded_seq_len = seq_len + padding_len
        num_segments = padded_seq_len // self.segment_size
        
        print(f"填充后形状: {x.shape}, 段数: {num_segments}")
        
        # 分段并重塑
        x = x.view(batch_size, num_segments, self.segment_size, -1)
        x = x.reshape(-1, self.segment_size, self.dim)
        print(f"分段后形状: {x.shape}")
        
        # 计算 Q、K、V
        q = self.proj_q(x)
        k = self.proj_k(x)
        v = self.proj_v(x)
        
        # 重塑为多头格式
        q = q.view(-1, self.segment_size, self.heads, self.head_dim)
        k = k.view(-1, self.segment_size, self.heads, self.head_dim)
        v = v.view(-1, self.segment_size, self.heads, self.head_dim)
        
        print(f"Q/K/V 形状: {q.shape}")
        
        # 为每个头创建稀疏索引
        sparse_indices_per_head = []
        for head_idx in range(self.heads):
            head_offset = self.head_offsets[head_idx].item()
            indices = self.create_segment_dilated_indices(
                self.segment_size, self.dilation_rate, head_offset, device
            )
            sparse_indices_per_head.append(indices)
            print(f"头 {head_idx} 的稀疏索引 (偏移量 {head_offset}): {indices.tolist()}")
        
        # 稀疏化所有头的 Q、K、V
        sparse_q_list, sparse_k_list, sparse_v_list = [], [], []
        
        # 计算最大稀疏长度
        sparse_lens = [len(indices) for indices in sparse_indices_per_head if len(indices) > 0]
        max_sparse_len = max(sparse_lens) if sparse_lens else 0
        print(f"最大稀疏长度: {max_sparse_len}")
        
        for head_idx in range(self.heads):
            indices = sparse_indices_per_head[head_idx]
            current_len = len(indices)
            
            # 获取当前头的 Q、K、V
            head_q = q[:, :, head_idx, :]
            head_k = k[:, :, head_idx, :] 
            head_v = v[:, :, head_idx, :]
            
            # 稀疏化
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
        
        # 将每个头的稀疏张量堆叠在头维度
        sparse_q = torch.stack(sparse_q_list, dim=1)
        sparse_k = torch.stack(sparse_k_list, dim=1)
        sparse_v = torch.stack(sparse_v_list, dim=1)
        
        print(f"稀疏化后 Q 形状: {sparse_q.shape}")
        
        # 计算注意力分数
        attn_scores = torch.matmul(sparse_q, sparse_k.transpose(-2, -1)) * self.scale
        print(f"注意力分数形状: {attn_scores.shape}")
        
        # 创建填充掩码
        mask = torch.ones(sparse_q.shape[0], self.heads, max_sparse_len, max_sparse_len, device=device)
        for head_idx in range(self.heads):
            actual_len = len(sparse_indices_per_head[head_idx])
            if actual_len < max_sparse_len:
                mask[:, head_idx, :, actual_len:] = 0
                mask[:, head_idx, actual_len:, :] = 0
                attn_scores[:, head_idx, :, actual_len:] = float('-inf')
                attn_scores[:, head_idx, actual_len:, :] = float('-inf')
        
        # 计算注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, sparse_v)
        
        print(f"注意力输出形状: {attn_output.shape}")
        
        # 创建全零输出张量
        full_output = torch.zeros(batch_size, num_segments, self.segment_size, self.heads, self.head_dim, device=device)

        # 对每个头，将稀疏输出填充到每个段内的对应位置
        for head_idx in range(self.heads):
            indices = sparse_indices_per_head[head_idx]
            actual_len = len(indices)
            if actual_len == 0:
                continue
            
            # 提取当前头的输出 [batch_size * num_segments, actual_len, head_dim]
            # 重塑为 [batch_size, num_segments, actual_len, head_dim]
            head_attn_output = attn_output[:, head_idx, :actual_len, :]
            head_attn_output = head_attn_output.view(batch_size, num_segments, actual_len, self.head_dim)
            
            # 直接将稀疏输出填充到每个段内的对应位置
            full_output[:, :, indices, head_idx, :] = head_attn_output

        # 合并段和头维度 [batch_size, padded_seq_len, heads * head_dim]
        full_output = full_output.reshape(batch_size, padded_seq_len, self.heads * self.head_dim)
        output = self.proj_out(full_output)
        output = self.norm(output)

        # 移除填充
        if padding_len > 0:
            output = output[:, :seq_len, :]
        
        return output

# 测试函数
def test_dilated_attention():
    # 设置参数
    batch_size = 2
    seq_len = 9  # 故意不是 segment_size 的倍数
    dim = 16
    heads = 4
    dilation_rate = 2
    segment_size = 5
    
    print("=" * 60)
    print("DilatedAttention 模块验证")
    print("=" * 60)
    print(f"参数: batch_size={batch_size}, seq_len={seq_len}, dim={dim}, "
          f"heads={heads}, dilation_rate={dilation_rate}, segment_size={segment_size}")
    print()
    
    # 创建测试模块
    model = TestDilatedAttention(dim, heads, dilation_rate, segment_size)
    
    # 创建测试输入
    x = torch.randn(batch_size, seq_len, dim)
    print(f"创建输入张量: shape={x.shape}")
    print()
    
    # 运行前向传播
    with torch.no_grad():
        output = model.offset_dilated_forward(x)
    
    print()
    print("测试完成!")
    
    # 验证稀疏索引函数
    print()
    print("=" * 60)
    print("单独测试 create_segment_dilated_indices 函数")
    print("=" * 60)
    
    device = torch.device("cpu")
    for head_offset in range(dilation_rate):
        indices = model.create_segment_dilated_indices(segment_size, dilation_rate, head_offset, device)
        print(f"头偏移量 {head_offset}: 索引 {indices.tolist()}")
    
    return output

# 运行测试
if __name__ == "__main__":
    test_dilated_attention()