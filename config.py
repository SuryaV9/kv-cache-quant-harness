@"
from dataclasses import dataclass

@dataclass
class ExperimentConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    dtypes: list = None
    context_lengths: list = None
    batch_sizes: list = None
    max_new_tokens: int = 64
    cache_backend: str = "hqq"
    dry_run: bool = True

    def __post_init__(self):
        if self.dtypes is None:
            self.dtypes = ["bf16", "int8"]
        if self.context_lengths is None:
            self.context_lengths = [512, 2048]
        if self.batch_sizes is None:
            self.batch_sizes = [1]
"@ | Out-File -Encoding utf8 config.py