import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from collections.abc import Callable
from typing import Optional, Union, Tuple
from qwen3_config import Qwen3Config

class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3RMSNorm是基于T5LayerNorm的均方根归一化层
        
        Args:
            hidden_size (int): 隐藏层维度大小
            eps (float): 用于数值稳定性的小值，防止除零错误，默认为1e-6
        """
        super().__init__()
        # 可学习的缩放参数，初始化为全1向量
        self.weight = nn.Parameter(torch.ones(hidden_size))
        # 数值稳定性常数
        self.variance_epsilon = eps

    # 前向传播函数，对输入张量执行RMS归一化
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        执行RMS归一化操作
        
        Args:
            hidden_states (torch.Tensor): 输入张量，形状为(..., hidden_size)
            
        Returns:
            torch.Tensor: 归一化后的张量，与输入形状相同
        """
        # 保存原始数据类型
        input_dtype = hidden_states.dtype
        # 转换为float32以提高计算精度
        hidden_states = hidden_states.to(torch.float32)
        # 计算最后一个维度上的平方均值，保持维度不变
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # 使用均方根归一化公式：x / sqrt(E[x²] + ε)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        # 应用可学习的缩放参数并恢复原始数据类型
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        """
        返回模块的额外表示信息
        
        Returns:
            str: 包含权重形状和epsilon值的字符串
        """
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3Config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        rope_init_fn: Callable = self.compute_default_rope_parameters

        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = inv_freq

    @staticmethod
    def compute_default_rope_parameters(
        config: Optional[Qwen3Config] = None,
        device: Optional["torch.device"] = None,
    ) -> tuple["torch.Tensor", float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config :
                The model configuration.
            device (`torch.device`):
                The device to use for initialization of the inverse frequencies.
            seq_len (`int`, *optional*):
                The current sequence length. Unused for this type of RoPE.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_theta
        # GQA 或者 普通的MHA
        # 如果config中没有直接指定head_dim，则通过hidden_size和num_attention_heads计算得出
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # 注意力因子，在这种类型的RoPE中未使用

        # 计算逆频率值，用于RoPE位置编码
        # 根据论文，频率计算公式为: 1 / (base^(2i/dim))，其中i是维度索引
        # 这里生成的是偶数维度(0, 2, 4, ...)的逆频率值
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        print("RoPE dim:", dim )
        print("RoPE arange:", torch.arange(0, dim, 2, dtype=torch.int64) / dim )
        print("RoPE inv_freq shape:", inv_freq.shape)
        print("RoPE inv_freq:", inv_freq)
        return inv_freq, attention_factor

    @torch.no_grad()
    def forward(self, x:torch.Tensor, position_ids:torch.Tensor):
        """
        计算RoPE（Rotary Position Embedding）的cos和sin值
        
        Args:
            x: 输入张量，用于获取设备信息和数据类型
            position_ids: 位置ID张量，形状为[batch_size, seq_length]
            
        Returns:
            tuple: (cos, sin) 分别为余弦和正弦位置编码张量
        """
        # 扩展inv_freq张量以匹配position_ids的批次大小
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        # 扩展position_ids张量以支持矩阵运算
        position_ids_expanded = position_ids[:, None, :].float()

        # 确定设备类型，如果设备是MPS则使用CPU进行计算
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        # 使用自动混合精度，在禁用自动混合精度的情况下强制使用float32计算
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            # 通过矩阵乘法计算位置频率：
            # inv_freq_expanded.shape: [batch_size, head_dim//2, 1]
            # position_ids_expanded.shape: [batch_size, 1, seq_length]
            # 矩阵相乘后得到: [batch_size, head_dim//2, seq_length]
            # 转置后得到: [batch_size, seq_length, head_dim//2]
            # 这样每个位置的每个维度都有对应的位置编码频率
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            
            # 将频率值复制一份并拼接，形成完整的嵌入向量
            emb = torch.cat((freqs, freqs), dim=-1)
            # 计算余弦和正弦值，并乘以注意力缩放因子
            _cos = emb.cos() * self.attention_scaling
            _sin = emb.sin() * self.attention_scaling

        # 将结果转换为与输入张量相同的数据类型并返回
        return _cos.to(dtype=x.dtype), _sin.to(dtype=x.dtype)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    因为 repeat_interleave 会创建新的内存副本，而 expand + reshape 是一种更高效、内存友好的操作，在大多数情况下更快且节省显存。
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). 
    The hidden states go from (batch, num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """
    Args:
        module: 注意力模块
        query: 查询张量，形状为[batch_size, num_heads, seq_len, head_dim]
        key: 键张量，形状为[batch_size, num_key_value_heads, seq_len, head_dim]
        value: 值张量，形状为[batch_size, num_key_value_heads, seq_len, head_dim]
        attention_mask: 注意力掩码
        scaling: 缩放因子
        dropout: Dropout概率
        **kwargs: 其他参数
        
    Returns:
        tuple: (attn_output, attn_weights) 分别为注意力输出和注意力权重
    """
    
    # 通过repeat_kv扩展key和value以匹配query的头数
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    # 计算注意力权重: Q @ K^T / sqrt(dk)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    # 应用softmax并计算注意力输出: softmax(Q @ K^T / sqrt(dk)) @ V
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    # [bs, n_heads, seq_len, head_hidden] -> [bs, seq_len, n_heads, head_hidden]
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def cached_attention_forward(
    module: nn.Module,
    query: torch.Tensor,   # [B, H, q_new, D]
    key: torch.Tensor,     # [B, H_kv, q_new, D]  只传“新 token”的 K
    value: torch.Tensor,   # [B, H_kv, q_new, D]  只传“新 token”的 V
    attention_mask: Optional[torch.Tensor],  # 形如 [B, 1, q_new, past_len+q_new] 的加性掩码(可None)
    scaling: float,
    dropout: float = 0.0,
    past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    cache_position: Optional[torch.LongTensor] = None,
    use_sdpa: bool = True,
    return_attn_weights: bool = False,
    **kwargs,
):
    """
    解码阶段的多头注意力（带 KV cache）。
    关键点：
      - 只对“新来的 q_new 个 query token”计算注意力；
      - K/V 采用预分配缓存 + 原位写入（如有 cache_position），避免每步 torch.cat；
      - 尽量用 F.scaled_dot_product_attention（SDPA）以节省显存与加速。
    约定：
      - query/key/value 输入仅包含“新步”的长度 q_new；
      - past_key_value 若存在，应是缓存区（可比当前长度更长），我们只使用 [:, :, :cur_len] 有效部分。
    """
    B, H, q_new, D = query.shape
    _, H_kv, kv_new, _ = key.shape
    assert kv_new == q_new, "在自回归解码里，当前步的 K/V 长度应与当前步的 Q 一致"

    # 1) 维护/更新 KV 缓存（更推荐原位写入，而不是 cat）
    if past_key_value is None:
        # 若没有缓存，就以当前步作为“起始缓存”
        # 也可以在外部预分配 [B, H_kv, max_len, D]，并传入 cache_position 做原位写入
        k_cache = key
        v_cache = value
        cur_len = q_new
    else:
        k_cache, v_cache = past_key_value  # 期望是 [B, H_kv, max_len, D] 的“缓存区”
        if cache_position is None:
            # 回退方案：concat（简单但会有 O(L^2) 搬运，不推荐长序列）
            k_cache = torch.cat([k_cache, key], dim=2)
            v_cache = torch.cat([v_cache, value], dim=2)
            cur_len = k_cache.shape[2]
        else:
            # 原位写入（推荐）：将当前步 K/V 放到 cache 中相应位置
            # cache_position 形如 [q_new] 或 [B, q_new]，内容是要写入的绝对时间步索引
            # 这里我们假设 cache 已按最大长度预分配好
            # 支持跨 batch 的不同位置时，需要稍作扩展；下例为统一位置的常用情形
            pos = cache_position  # shape [q_new] 或 [B, q_new]
            if pos.dim() == 1:
                # 统一位置（例如 [past_len, past_len+1, ...]）
                k_cache[:, :, pos, :] = key
                v_cache[:, :, pos, :] = value
                cur_len = int(pos.max().item()) + 1
            else:
                # 每个样本位置不同的情形（一般推理里较少用），逐样本写入
                # pos: [B, q_new]
                for b in range(B):
                    k_cache[b, :, pos[b], :] = key[b]
                    v_cache[b, :, pos[b], :] = value[b]
                cur_len = int(pos.max().item()) + 1

    present_key_value = (k_cache, v_cache)

    # 2) 取出“当前有效长度”的 K/V，并做 GQA 的头复制
    k_eff = k_cache[:, :, :cur_len, :]                        # [B, H_kv, T, D]
    v_eff = v_cache[:, :, :cur_len, :]
    k_states = repeat_kv(k_eff, module.num_key_value_groups)  # [B, H, T, D]
    v_states = repeat_kv(v_eff, module.num_key_value_groups)  # [B, H, T, D]

    # 3) 用 SDPA（更省内存/可走 FlashAttention）或回退到显式 MatMul
    if use_sdpa and not return_attn_weights:
        # 注意：对解码步来说，q_new 通常很小（1），因此权重不会被物化成巨型张量
        # 如果没有显式掩码而且就是标准自回归，可以设 is_causal=True
        is_causal = attention_mask is None
        attn_out = F.scaled_dot_product_attention(
            query,              # [B, H, q_new, D]
            k_states,           # [B, H, T,    D]
            v_states,           # [B, H, T,    D]
            attn_mask=attention_mask,       # 形如 [B, 1, q_new, T] 的加性 mask 或 None
            dropout_p=dropout if module.training else 0.0,
            is_causal=is_causal
        )                       # [B, H, q_new, D]
        # 变回 [B, q_new, H, D]
        attn_output = attn_out.transpose(1, 2).contiguous()
        attn_weights = None
        return attn_output, attn_weights, present_key_value

    # 4) 回退路径：显式计算注意力（需要权重时走这里）
    #    仍然只对 q_new 个 query 计算，避免重复历史计算；但 softmax 的“列”仍是长度 T 的所有 key
    attn_scores = torch.matmul(query, k_states.transpose(2, 3)) * scaling  # [B, H, q_new, T]
    if attention_mask is not None:
        attn_scores = attn_scores + attention_mask  # 加性 mask（padding/causal/alibi等）

    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    ctx = torch.matmul(attn_weights, v_states)  # [B, H, q_new, D]
    attn_output = ctx.transpose(1, 2).contiguous()  # [B, q_new, H, D]
    return attn_output, attn_weights, present_key_value


class Qwen3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        注意力机制的前向传播函数
        
        Args:
            hidden_states: 输入的隐藏状态张量，形状为(batch_size, sequence_length, hidden_size)
            position_embeddings: 位置编码元组，包含(cos, sin)张量
            attention_mask: 注意力掩码，用于屏蔽无效位置
            past_key_values: 过去的key和value缓存，用于加速解码
            cache_position: 缓存位置信息
            **kwargs: 其他可选参数
            
        Returns:
            tuple: (attn_output, attn_weights) 分别为注意力输出和注意力权重
        """
        # 获取输入张量的形状信息（去除最后一个维度）
        input_shape = hidden_states.shape[:-1]
        # 计算隐藏状态的形状，将其重塑为(batch_size, sequence_length, num_heads, head_dim)
        hidden_shape = (*input_shape, -1, self.head_dim)

        # 通过线性投影计算query、key、value，并进行形状变换和转置
        # query_states形状变为(batch_size, num_heads, sequence_length, head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # 获取位置编码中的cos和sin分量
        cos, sin = position_embeddings
        # 应用RoPE（旋转位置编码）到query和key
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 如果存在过去的key/value缓存，则更新缓存（用于解码阶段）
        if past_key_values is not None:
            # sin和cos是RoPE模型特有的；cache_position是静态缓存所需的参数
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # 选择注意力计算接口（这里使用eager模式）
        attention_interface: Callable = eager_attention_forward
        # 执行注意力计算
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # 与Llama的不同之处
            **kwargs,
        )

        # 将注意力输出重塑为原始输入形状并进行连续化处理
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        # 通过输出投影层
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

class SiLUActivation(nn.Module):
    """
    See Gaussian Error Linear Units (Hendrycks et al., https://arxiv.org/abs/1606.08415) where the SiLU (Sigmoid Linear
    Unit) was originally introduced and coined, and see Sigmoid-Weighted Linear Units for Neural Network Function
    Approximation in Reinforcement Learning (Elfwing et al., https://arxiv.org/abs/1702.03118) and Swish: a Self-Gated
    Activation Function (Ramachandran et al., https://arxiv.org/abs/1710.05941v1) where the SiLU was experimented with
    later.
    """

    def forward(self, input: Tensor) -> Tensor:
        return nn.functional.silu(input)

class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = SiLUActivation()

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj

class Qwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


if __name__ == "__main__":
    # 简单的测试代码，验证Qwen3RMSNorm和Qwen3RotaryEmbedding的功能
    config = Qwen3Config()
    config.from_json("./Qwen3-0.6B/config.json")
    # rms_norm = Qwen3RMSNorm(hidden_size=512)
    rotary_emb = Qwen3RotaryEmbedding(config)

    x = torch.randn(2, 10, 512)  # 示例输入张量
    position_ids = torch.arange(10).unsqueeze(0).expand(2, -1)  # 示例位置ID

    print("Input x shape:", x.shape)
    print("Input position_ids shape:", position_ids.shape)
    print("position_ids:", position_ids)
    cos, sin = rotary_emb(x, position_ids)
    print("cos shape:", cos.shape)
    print("sin shape:", sin.shape)