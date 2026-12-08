import math
import torch 
import torch.nn as nn
import torch.nn.functional as F

# QLoRA Makalesi (Ek E) içindeki kesin 4-bit NormalFloat (NF4) değerleri 
# Sıfır (0.0) değerini hatasız temsil etmek için asimetrik olarak tasarlanmıştır.
# Ağırlıklar bu değerlerden birisini alır
NF4_LEVELS = torch.tensor([ 
    -1.0, 
    -0.6961928009986877, 
    -0.5250730514526367,    
    -0.39491748809814453, 
    -0.28444138169288635, 
    -0.18477343022823334, 
    -0.09105003625154495, 
    0.0, 
    0.07958029955625534, 
    0.16093020141124725, 
    0.24611230194568634, 
    0.33791524171829224, 
    0.44070982933044434, 
    0.5626170039176941, 
    0.7229568362236023, 
    1.0
], dtype=torch.float32)
def quantize_nf4_dobule(weight: torch.Tensor, block_size_w : int = 64, block_size_c2 : int = 256):
    """ Ağırlık tensörünü önce 64'lü bloklarla 4-bit NF4'e, ardından oluşan FP32 ölçek sabitlerini (c2) 256'lı bloklarla 8-bit'e nicemler (Double Quantization). """
    orig_shape = weight.shape # Forward sırasında matrisi eski boyutlarını kullanmak için kaydediyoruz
    w_flat = weight.detach().to(torch.float32).flatten() # Ağırlıkları hesaplama grafiğinden (autograd) koparır
    assert w_flat.numel() % block_size_w == 0, (
        f"Toplam eleman sayısı ({w_flat.numel()} blok boyutuna {block_size_w}) tam bölünmelidir."
    )

    # Ağırlıkların 64'lü bloklarla NF4'e nicemlenmesi -> Tek ağırlıkları 64'lü bloklara böler
    w_blocks = w_flat.view(-1, block_size_w) # (num_blocks, 64)

    # Her blok için mutlak maksimum (absmax) ölçek sabiti: c2^FP32
    absmax_w = w_blocks.abs().amax(dim=-1, keepdim=True,).clamp(min = 1e-8)
    w_norm = w_blocks / absmax_w # Tüm değerleri, kendi maksimum değerlerine bölerek [-1, 1] aralığına çekilir

    # Her normalize ağırlığı en yakın NF4 seviyesinin indeksine (0..15) eşle
    levels = NF4_LEVELS.to(w_flat.device) # Sabit değerleri ağırlık tensörünün bulunduğu cihaza (CPU veya GPU) taşır
    distances = torch.abs(w_norm.unsqueeze(-1) - levels)  # w_norm tensörüne son bir boyut ekleyerek şeklini (blok_sayısı, 64, 1) yapar. Sonrasında levelstan çıkararak sonuç (num_blocks, 64, 16) olur.
    w_nf4_devices = torch.argmin(distances, dim = -1).to(torch.uint8) # 4-Bit endeksler # Son boyuttaki (16 seviye içindeki) en küçük farkın indeksini (0 ile 15 arası) seçer ve bellek tasarrufu için uint8 olarak kaydeder.

    # Double Quantization (c2 sabitlerinin 8-bit'e nicemlenmesi)
    c2_flat = absmax_w.squeeze(-1) # (num_blocks,)
    c2_mean = c2_flat.mean()
    c2_centered = c2_flat - c2_mean # Simetrik nicemleme için sıfır merkezleme, [-127,127] olarak geliyor değerler eksiler elenmiş oluyor.
    # Ondan dolayı 8-biti tam olarak verimli kullanmak için [0,255] şekline getirir değer aralığını 

    # 256'lı bloklara bölebilmek için eğer eleman sayısı 256'nın katı değilse sağdan pad ekle (0 doldur)
    pad_len = (block_size_c2 - (c2_centered.numel() % block_size_c2)) % block_size_c2
    if pad_len > 0:
        c2_padded = F.pad(c2_centered, (0, pad_len), value = 0.0) # 256'ya bölebilmek için 0 ekleme
    else:
        c2_padded = c2_centered

    c2_blocks = c2_padded.view(-1, block_size_c2) # 256'ya bölme
    # İkinci seviye ölçek sabiti: c1^FP32 (INT8 [-127, 127] aralığı için)
    c1_fp32 = c2_blocks.abs().amax(dim = -1, keepdim=True).clamp(min = 1e-8) / 127.0
    c2_8bit = torch.round(c2_blocks / c1_fp32).clamp(-127, 127).to(torch.int8) 

    return {
        "w_nf4" : w_nf4_devices,
        "c2_8bit" : c2_8bit,
        "c1_fp32" : c1_fp32,
        "c2_mean" : c2_mean,
        "num_c2" : c2_flat.numel(),
        "orig_shape" : orig_shape
    }


def double_dequant(q_state : dict, compute_dtype : torch.dtype = torch.bfloat16) -> torch.Tensor:
    """ QLoRA doubleDequant(c1^FP32, c2^8bit, W^NF4) işlemi: Önce c2 sabitlerini geri çözer, ardından NF4 ağırlıklarını compute_dtype (BF16) formatına açar.
        Geçen yaptığımız işlemlerin tersi şeklinde düşünülebilir. """
    # c2 sabitlerini geri çöz: c2 = (c2_8bit * c1_fp32) + c2_mean # Eski değerlerine geri dönerler ve tek boyutu olur.
    c2_reconstructed =  (q_state["c2_8bit"].to(torch.float32) * q_state["c1_fp32"]).flatten()
    c2_reconstructed = c2_reconstructed[:q_state["num_c2"]] + q_state["c2_mean"] # Fazlalık olan 0'lar kesilip atılır.
    c2_reconstructed = c2_reconstructed.unsqueeze(-1) # (num_blocks, 1) -> Bu sayede 64 ağırlığın tamamı kendi blok sabitiyle tek seferde çarpılabilir.

    # 2. NF4 indekslerini tabloya bakarak float değere çevir ve c2 ile ölçekle
    levels = NF4_LEVELS.to(q_state["w_nf4"].device) # 16 Elemanlı NF4 Referans tablosunu ağırlıkların bulunduğu cihaza (CPU/GPU) taşır.
    w_dequant = levels[q_state["w_nf4"].long()] * c2_reconstructed # Gerçek ondalık halleri ile yetiştirir.

    return w_dequant.view(q_state["orig_shape"]).to(compute_dtype)

class QLoRALinear(nn.Module):
    """ QLoRA Katmanı: 
    - Ana ağırlık bellekte 4-bit NF4 + Double Quantization ile saklanır (eğitilmez). 
    - Forward sırasında ağırlık anlık olarak 16-bit'e (compute_dtype) açılır. 
    - Yalnızca 16-bit LoRA adaptörleri (lora_A, lora_B) gradyan alır ve güncellenir. """
    def __init__(self, base_layer: nn.Linear, r: int = 8, lora_alpha: int = 16, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.scaling = lora_alpha / r
        self.compute_dtype = compute_dtype

        # Ana ağırlığı 4-bit NF4 + Double Quantization ile sıkıştır ve buffer olarak sakla
        q_state = quantize_nf4_dobule(base_layer.weight.data)
        self.register_buffer("w_nf4", q_state["w_nf4"])
        self.register_buffer("c2_8bit", q_state["c2_8bit"])
        self.register_buffer("c1_fp32", q_state["c1_fp32"])
        self.register_buffer("c2_mean", q_state["c2_mean"])
        self.num_c2 = q_state["num_c2"]
        self.orig_shape = q_state["orig_shape"]

        if base_layer.bias is not None: # Neden buffer olarak kaydediyoruz? ->  Buffer olarak kaydedilen tensörler model GPU'ya taşındığında (.to("cuda")) veya kaydedildiğinde (state_dict) modele eşlik eder, ancak gradyan hesaplamasına girmez ve optimizer tarafından güncellenmez (bellekte optimizer state tutmaz).
            self.register_buffer("bias", base_layer.bias.data.to(compute_dtype))
        else:
            self.bias = None

        # Eğitilebilir 16-bit LoRA adaptörleri (L1 ve L2)
        self.lora_A = nn.Parameter(torch.zeros((r, self.in_features), dtype=compute_dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=compute_dtype))

        nn.init.kaiming_uniform_(self.lora_A, a = math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cast = x.to(self.compute_dtype)

        # 1. Anlık doubleDequant ile W0'ı 16-bit hesaplama tipine aç
        q_state = { 
            "w_nf4": self.w_nf4, 
            "c2_8bit": self.c2_8bit, 
            "c1_fp32": self.c1_fp32, 
            "c2_mean": self.c2_mean, 
            "num_c2": self.num_c2, 
            "orig_shape": self.orig_shape, 
        }
        w_dequant = double_dequant(q_state, compute_dtype=self.compute_dtype)

        # Ana yol (16-bit matris çarpımı, W0 gradyan almaz)
        base_out = F.linear(x_cast, w_dequant, self.bias)

        # Paralel LoRA yolu: (x @ A^T @ B^T) \* (alpha / r)
        lora_out = (x_cast @ self.lora_A.T @ self.lora_B.T) * self.scaling

        return base_out + lora_out

# Test Kodu
if __name__ == "__main__":
    torch.manual_seed(13)
    in_dim, out_dim = 1024, 1024
    
    # Standart 16-bit Linear Katman
    linear_fp16 = nn.Linear(in_dim, out_dim, bias=False)
    orig_weight = linear_fp16.weight.data.clone()

    # Nicemleme Hatası (Quantization Error) Ölçümü
    q_state = quantize_nf4_dobule(orig_weight)
    reconstructed = double_dequant(q_state, compute_dtype=torch.float32)
    mse = F.mse_loss(reconstructed, orig_weight).item()

    # QLoRA Katmanı Oluşturma
    qlora_layer = QLoRALinear(linear_fp16, r=8, lora_alpha=16, compute_dtype=torch.bfloat16)

    # Gerçek 4-bit (paketlenmiş) + Double Quantization Bellek Hesabı
    num_weights = in_dim * out_dim
    fp16_bytes = num_weights * 2 # 16 bit = 2 byte
    nf4_bytes = num_weights * 0.5 # 4 bit = 0.5 byte 
    dq_overhead_bytes = (q_state["num_c2"] * 1) + (q_state["c1_fp32"].numel() * 4)
    qlora_base_bytes = nf4_bytes + dq_overhead_bytes

    print("=== BELLEK VE NİCEMLEME ANALİZİ ===") 
    print(f"Orijinal FP16 Ağırlık Boyutu: {fp16_bytes / 1024:.2f} KB") 
    print(f"NF4 + Double Quant Boyutu: {qlora_base_bytes / 1024:.2f} KB") 
    print(f"Bellek Tasarrufu Oranı: %{100 * (1 - qlora_base_bytes / fp16_bytes):.2f}") 
    print(f"NF4 + DQ Yeniden Oluşturma MSE Hatası: {mse:.6f}")

    # İleri ve Geri Besleme (Gradyan Akışı) Doğrulaması
    x = torch.randn(2, 8, in_dim, dtype=torch.bfloat16, requires_grad=True)
    out = qlora_layer(x)
    loss = out.sum()
    loss.backward()

    print("\\n=== GRADYAN AKIŞI DOĞRULAMASI ===") 
    print(f"Çıktı Veri Tipi: {out.dtype}") 
    print(f"lora_A Gradyan Normu: {qlora_layer.lora_A.grad.norm().item():.4f}") 
    print(f"lora_B Gradyan Normu: {qlora_layer.lora_B.grad.norm().item():.4f}") 
    print(f"Girdi x Gradyan Normu: {x.grad.norm().item():.4f}") 
    print("Ana ağırlık (w_nf4) requires_grad:", qlora_layer.w_nf4.requires_grad)
