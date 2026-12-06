import math
import torch
import torch.nn as nn

class LORALinear(nn.Module):
    """
    Orjinal dondurulmuş nn.Linear katmanına 
    ek olarak düşük rütbeli A ve B matrisleri ekler.
    """
    def __init__(self, base_layer : nn.Linear, r: int = 8, lora_alpha :  int = 16, lora_dropout : float = 0.0):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.lora_alpha = lora_alpha

        # Orijinal katman parametrelerini donduruyoruz
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.scaling = lora_alpha / r  # Ölçekleme Katsayısı

        # LoRA Adaptör Matrisleri (A ve B)
        # A matrisi: (r, in_features) 
        # B matrisi: (out_features, r)
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        # Dropout katmanı
        self.dropout = nn.Dropout(p = lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # Birleştirilme (merge) durum takibi
        self.merged = False

        # Matrisleri ilklendirme (Initialization)
        self.register_parameters()

    def register_parameters(self):
        """
        LoRA Makalesi (2106.09685) İlklendirme Kuralı: 
- A matrisi Gauss / Kaiming dağılımı ile ilklendirilir. 
- B matrisi TAMAMEN SIFIR (0) yapılır. 
        ~ Böylece eğitimin başında B * A = 0 olur. 
        """

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        # Eğer matrisler ana ağırlıkla birleştirildiyse, doğrudan dondurulmuş katmandan geç
        if self.merged:
            return self.base_layer(x)

        # Ana yol : W0 * x (Dondurulmuş Ağırlıklar)
        result = self.base_layer(x)

        # Paralel LoRA yolu : girdiyi A ve B matrislerinden geçirmek -> (x @ A^T @ B^T) * (alpha / r)
        # PyTorch F.linear düzeni: y = x @ W^T
        # lora_A.T: (in_features, r) -> x @ lora_A.T => (batch_size, seq_len, r) 
        # lora_B.T: (r, out_features) -> (...) @ lora_B.T => (batch_size, seq_len, out_features)
        lora_out = self.dropout(x) @ self.lora_A.T @ self.lora_B.T

        # Toplam Çıktı: W0*x + (alpha/r) * B*A*x 
        return result + lora_out * self.scaling

    def merge(self):
        """
        Çıkarım (Inference) esnasında sıfır gecikme için 
        W_eff = W0 + (alpha/r)*(B @ A) toplamını yapar ve
        matrisleri tek bir katmanda birleştirir.
        """
        if not self.merged:
            # Delta W = B @ A (Boyut: out_features, in_features)
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            # Orijinal katman ağırlığına matris toplamı olarak ekle
            self.base_layer.weight.data += delta_w
            self.merged = True

    def unmerge(self):
        if self.merged:
            """Eğitime devam etmek istenirse birleştirilen Delta W matrisini çıkarır."""
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data -= delta_w
            self.merged = False

# Test Kodu

if __name__  == "__main__":
    torch.manual_seed(61)

    # Örnek Katman Boyutları (LLama/GPT boyutları gibi düşün)
    in_dim, out_dim = 4096, 4096
    batch_size, seq_len = 2, 16

    # Orijinal pyTorch Linear Katmanı
    original_linear = nn.Linear(in_dim, out_dim)

    # Katmanı LoRA ile Sarmalama (r = 8, alpha = 16)
    lora_layer = LORALinear(original_linear, r=8, lora_alpha=16)

    # Parametre İstatistiği Kontrolü
    trainable_params = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad) 
    frozen_params = sum(p.numel() for p in lora_layer.parameters() if not p.requires_grad)
    
    print("=== PARAMETRE ANALİZİ ===") 
    print(f"Dondurulan Parametre (W0): {frozen_params:,}") 
    print(f"Eğitilebilir Parametre (A+B): {trainable_params:,}") 
    print(f"Eğitilebilir Parametre Oranı: %{(trainable_params / frozen_params) * 100:.4f}")

    # İleri Besleme Testi
    x = torch.randn(batch_size, seq_len, in_dim)

    # Evaluation moduna alıyoruz (Dropout pasif olsun)
    lora_layer.eval()

    out_train = lora_layer(x)
    print("\n=== İLERİ BESLEME TESTİ ===") 
    print("Çıktı Tensör Boyutu:", out_train.shape)

    # 5. Merge (Ağırlık Birleştirme) Doğrulaması 
    lora_layer.merge()
    out_merged = lora_layer(x)

    # İki yol arasındaki matematiksel eşitlik kontrolü (Fark 0.0 olmalı) 
    diff = torch.abs(out_train - out_merged).max().item() 
    print(f"Merge Öncesi ve Sonrası Çıktı Farkı: {diff:.8f}") 
    if diff < 1e-5: 
        print("\n TEBRİKLER: LoRA katmanı matematiksel olarak %100 kusursuz çalışıyor!")