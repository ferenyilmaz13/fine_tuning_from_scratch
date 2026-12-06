import math
import torch
import torch.nn as nn
from typing import List

from lora_from_scratch import LORALinear

"""
Bu kod dosyasının amacı, lora_from_scratch.py dosyası 
sadece tek bir katman için geçerliydi. Ancak şimdi bununla beraber 
istediğimiz katmana uyumlu bir şekilde aynı anda LoRA enjeksiyonu yapabileceğiz.
"""
class MiniTransformerBlock(nn.Module):
    # Temsili Transformer Attention + MLP bloğu.
    def __init__(self, d_model : int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # Self-Attention Projeksiyonları (Wq, Wk, Wv, Wo)
        # Wq (Query / Sorgu Projeksiyonu): Girdi vektörünü Query (Q) uzayına yansıtan matristir.
        # Wk (Key / Anahtar Projeksiyonu): Girdi vektörünü Key (K) uzayına yansıtan matristir.
        # Wv (Value / Değer Projeksiyonu): Girdi vektörünü Value (V) uzayına yansıtan matristir.
        # Wo (Output / Çıktı Projeksiyonu): Dikkat mekanizmasının ürettiği çıktıyı tekrar Transformer katmanının ana boyutuna yansıtan çıktı projeksiyon matrisidir.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Feed-Forward (MLP) Katmanları
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scores = (q @ k.transpose(-2, -1) / math.sqrt(self.d_model))
        attn = torch.softmax(scores, dim=-1) @ v
        x = x + self.o_proj(attn)

        h2 = self.ln2(x)
        x = x + self.o_proj(attn)
        return x

def inject_lora_to_model(model : nn.Module, target_modules: List[str], r : int = 8, lora_alpha : int = 16, lora_dropout: float = 0.05, freeze_base: bool = True):
    # Hedeflenen nn.Linear katmanlarını dinamik olarak LoRALinear ile değiştirir.
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and name in target_modules:
            lora_layer = LORALinear(base_layer=module, r = r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
            setattr(model, name, lora_layer)
        else:
            inject_lora_to_model(module, target_modules=target_modules, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, freeze_base=False)

def merge_lora_weights(model : nn.Module):
    # Modeldeki tüm LoRALinear katmanlarını ana ağırlıklarla birleştirir.
    for module in model.modules():
        if isinstance(module, LORALinear):
            module.merge()

def print_trainable_parameters(model : nn.Module, title : str):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"--- {title} ---") 
    print(f"Toplam Parametre: {total:,}") 
    print(f"Eğitilebilir Parametre: {trainable:,} (%{100 * trainable / total:.4f})\\n")

# Test Kodu

if __name__ == "__main__":
    torch.manual_seed(13)
    x = torch.randn(2, 10, 512)

    # 1. Full Fine-Tuning (LoRA Yok)
    model_full = MiniTransformerBlock(d_model=512)
    print_trainable_parameters(model_full, "1. Full Fine-Tuning (LoRA Yok)")

    # 2. Klasik LoRA (Sadece q_proj, v_proj)
    model_qv = MiniTransformerBlock(d_model=512) 
    inject_lora_to_model(model_qv, target_modules=["q_proj", "v_proj"], r=8, lora_alpha=16) 
    print_trainable_parameters(model_qv, "2. Klasik LoRA (Sadece q_proj, v_proj)")

    # 3. Tüm Lineer Katmanlar (Attention + MLP) 
    model_all = MiniTransformerBlock(d_model=512) 
    all_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"] 
    inject_lora_to_model(model_all, target_modules=all_targets, r=8, lora_alpha=16) 
    print_trainable_parameters(model_all, "3. Tüm Lineer Katmanlar (Attention + MLP)")

    # Merge Doğrulaması 
    model_all.eval() 
    out_before = model_all(x) 
    merge_lora_weights(model_all) 
    out_after = model_all(x)

    diff = torch.abs(out_before - out_after).max().item() 
    print(f"Model Geneli Merge Sonrası Maksimum Çıktı Farkı: {diff:.8f}")
