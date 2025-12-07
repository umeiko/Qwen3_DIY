import json
from typing import Optional, Dict, Any


class Qwen3Config:
    """
    Configuration class for Qwen3 model.
    """

    model_type = "qwen3"

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        intermediate_size: int = 22016,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: Optional[int] = 32,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        rope_theta: float = 10000.0,
        rope_scaling: Optional[Dict[str, Any]] = None,
        attention_bias: bool = False,
        use_sliding_window: bool = False,
        sliding_window: Optional[int] = 4096,
        max_window_layers: int = 28,
        attention_dropout: float = 0.0,
        bos_token_id: int = 151643,
        eos_token_id: int = 151645,
        torch_dtype: str = "bfloat16",
        transformers_version: str = "4.51.0",
        **kwargs
    ):
        # Model architecture parameters
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.tie_word_embeddings = tie_word_embeddings

        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        
        self.attention_bias = attention_bias
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.max_window_layers = max_window_layers
        self.attention_dropout = attention_dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.torch_dtype = torch_dtype
        self.transformers_version = transformers_version
        self.layer_types = ["self_attention"] * num_hidden_layers

        # Handle additional kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def from_json(cls, json_file: str) -> "Qwen3Config":
        """
        Load configuration from a JSON file.
        
        Args:
            json_file (str): Path to the JSON configuration file.
            
        Returns:
            Qwen3Config: An instance of Qwen3Config with parameters loaded from JSON.
        """
        with open(json_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the configuration to a dictionary.
        
        Returns:
            Dict[str, Any]: Dictionary representation of the configuration.
        """
        return {key: value for key, value in self.__dict__.items() if not key.startswith("_")}

    def __repr__(self) -> str:
        """
        String representation of the configuration.
        """
        return f"{self.__class__.__name__}({', '.join(f'{k}={v}' for k, v in self.to_dict().items())})"