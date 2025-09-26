# TinyLlama Inference

Simple inference implementation for TinyLlama-1.1B-Chat-v1.0 model.

## 🚀 Google Colab Usage

Open this in Google Colab and run:

```python
!pip install transformers torch accelerate

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16
)

prompt = "[INST] How are you? [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 📱 Local Usage

```bash
pip install -r requirements.txt
python tinyllama_inference.py
```

## 👤 Author

- **GitHub**: [MeghanaShanthappa](https://github.com/MeghanaShanthappa)
- **LeetCode**: [meghanashanthappa](https://leetcode.com/u/meghanashanthappa/)
