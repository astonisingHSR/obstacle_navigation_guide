#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：attn.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/8/19 下午8:39 
'''
import torch
import torch.nn as nn
import math


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k

    def forward(self, query, key, value, mask=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0

        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.d_k)

        self.linear_out = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # Linear projections
        q = self.linear_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (b, h, L, d_k)
        k = self.linear_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (b, h, L, d_k)
        v = self.linear_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (b, h, L, d_k)

        # Apply attention on all the projected vectors in batch.
        x, attn = self.attention(q, k, v, mask=mask)

        # Concat and apply a final linear layer.
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.linear_out(x), attn  # 注意这里返回两个值


class FixedLengthOutputModule(nn.Module):
    def __init__(self, d_model, num_heads: int = 1, output_dim: int = 128):
        super(FixedLengthOutputModule, self).__init__()
        self.multihead_attn = MultiHeadAttention(d_model, num_heads)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.linear_out = nn.Linear(d_model, output_dim)

    def forward(self, query, key, value, mask=None):
        # Apply multi-head attention
        x, _ = self.multihead_attn(query, key, value, mask)  # 解包第一个值

        # Pooling to get fixed length output
        x = x.permute(0, 2, 1)  # (batch_size, d_model, seq_len)
        x = self.pooling(x).squeeze(-1)  # (batch_size, d_model)

        # Linear layer for final output
        x = self.linear_out(x)
        return x


# 示例
if __name__ == '__main__':
    batch_size = 5
    sequence_length = 10
    embedding_dim = 6
    num_heads = 2
    output_dim = 128

    query = torch.randn(batch_size, sequence_length, embedding_dim)
    key = torch.randn(batch_size, sequence_length, embedding_dim)
    value = torch.randn(batch_size, sequence_length, embedding_dim)

    # 创建mask
    mask = torch.tril(torch.ones(sequence_length, sequence_length)).unsqueeze(0).unsqueeze(0).bool()

    fixed_length_output_module = FixedLengthOutputModule(embedding_dim, num_heads, output_dim)
    output = fixed_length_output_module(query, key, value)

    print("Output shape:", output.shape)  # 应该为 (batch_size, output_dim)