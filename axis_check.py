"""INT4 / INT8 with HQQ grouping axis 1, the setting the transformers docs
recommend for the HQQ backend. The harness itself uses the library default
(axis 0), which is what results/prompt_results.csv was measured with."""
import sys
import prompt_eval
from failure_prompts import get_local_failure_prompts
from runtime import load_model

model, tok = load_model(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-3B-Instruct")
prompts = prompt_eval.normalize_prompts(get_local_failure_prompts())

orig_generate = model.generate
def generate_axis1(*args, **kwargs):
    if "cache_config" in kwargs:
        kwargs["cache_config"] = {**kwargs["cache_config"], "axis_key": 1, "axis_value": 1}
    return orig_generate(*args, **kwargs)
model.generate = generate_axis1

rows = prompt_eval.evaluate_prompts(model, tok, prompts, dtypes=("bf16", "int8", "int4"))
scores = prompt_eval.save(rows, "results/axis1", "HQQ axis_key=axis_value=1")["by_dtype"]
print("\n=== HQQ axis 1 ===")
for dt in ("bf16", "int8", "int4"):
    s = scores[dt]
    print(f"{dt}: {s['correct']}/{s['scored']} correct"
          + (f", same output as bf16 on {s['same_output_as_bf16']}/{s['compared_with_bf16']}" if s["compared_with_bf16"] else ""))
