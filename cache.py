import torch
from typing import Optional, Tuple

class KVCache:
    """
    简单的键值缓存类，用于存储和更新注意力机制中的键（Key）和值（Value）张量。
    """

    def __init__(self):
        # 使用字典存储每一层的缓存，键为层索引，值为 (key_cache, value_cache) 元组
        self.key_cache = {}
        self.value_cache = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        更新指定层的键值缓存。

        Args:
            key_states: 当前层的键张量，形状为 [batch_size, num_heads, seq_len, head_dim]
            value_states: 当前层的值张量，形状为 [batch_size, num_heads, seq_len, head_dim]
            layer_idx: 层索引
            cache_kwargs: 其他参数，例如 RoPE 的 sin/cos 和 cache_position

        Returns:
            tuple: 更新后的 (key_states, value_states)，包含了历史缓存
        """
        # 如果该层还没有缓存，则直接存储当前的 key 和 value
        if layer_idx not in self.key_cache:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # 否则将当前的 key 和 value 与历史缓存拼接（通常是在序列长度维度上）
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        self.cache_kw = cache_kwargs if cache_kwargs is not None else {}
        # 返回更新后的缓存
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_usable_length(self, new_seq_len: int, layer_idx: int) -> int:
        """
        获取可用于当前层的有效缓存长度。

        Args:
            new_seq_len: 新序列的长度
            layer_idx: 层索引

        Returns:
            int: 可用的缓存长度
        """
        # 如果该层没有缓存，则可用长度为0
        if layer_idx not in self.key_cache:
            return 0
        # 否则返回缓存的序列长度
        return self.key_cache[layer_idx].shape[2]

    def get_seq_length(self, layer_idx: int) -> int:
        """
        获取指定层缓存的序列长度。

        Args:
            layer_idx: 层索引

        Returns:
            int: 缓存的序列长度
        """
        if layer_idx not in self.key_cache:
            return 0
        return self.key_cache[layer_idx].shape[2]

    def reset(self):
        """
        重置所有缓存。
        """
        self.key_cache.clear()
        self.value_cache.clear()