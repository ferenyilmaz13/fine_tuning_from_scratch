import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyCasualLM(nn.Module): # DPO mekanizmasını test etmek için minimal otoregresif dil modeli
    def __init__(self, vocab_size: int = 50, d_model: int = 64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(64, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
    
        # Nedensel (Causal) Maske: Gelecek token'ları görmeyi engelle
        casual_mask = nn.Transformer.generate_square_subsequent_mask(t, device=input_ids.device)
        x = self.transformer(x, mask=casual_mask, is_causal=True)
        return self.lm_head(x)

def get_sequence_logps(logits : torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """ Otoregresif model çıktısından her dizi için log P(y | x) değerini hesaplar. 
        Prompt ve pad token'ları labels içinde -100 olarak maskelenmiştir. """

    # Next-token prediction için 1 adım kaydırma (shift)
    shift_logits = logits[:, :-1, :]        # (B, T-1, V)
    shift_labels = labels[:, 1:].clone()    # (B, T-1)

    # Maskeli olmayan (yalnızca yanıt) token'ları işaretle
    loss_mask = (shift_labels != -100)

    # Gather hatası almamak için -100 indekslerini geçici olarak 0 yap 
    shift_labels[shift_labels == -100] = 0

    # Tüm kelime hazinesi üzerinden log-softmax al ve gerçek token olasılıklarını çek 
    log_probs = F.log_softmax(shift_logits, dim=-1) 
    per_token_logps = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2) # (B, T-1)
    
    # Sadece yanıt token'larının log-olasılıklarını topla: log P(y | x) 
    return (per_token_logps * loss_mask).sum(dim=-1) # (B,)

def dpo_loss(pi_yw_logps: torch.Tensor, pi_yl_logps: torch.Tensor, ref_yw_logps: torch.Tensor, ref_yl_logps: torch.Tensor, beta: float = 0.1):
    """ DPO Makalesi (2305.18290) Denklem 7 ve Ek B referans PyTorch kayıp fonksiyonu. 
        - beta: Referans politikadan (pi_ref) sapmayı kontrol eden sıcaklık katsayısı. """
    # Politika ve referans modelin chosen (yw) vs rejected (yl) log-olasılık farkları
    pi_logratios = pi_yw_logps - pi_yl_logps 
    ref_logratios = ref_yw_logps - ref_yl_logps
    # L_DPO = -log(sigmoid(beta * (log(pi(yw)pi(yl)) - log(ref(yw)/ref(yl)))))
    logits = pi_logratios - ref_logratios
    losses = -F.logsigmoid(beta * logits)

    # Örtük ödüller (Implicit Rewards): r_hat(x, y) = beta * log(pi(y|x) / ref(y|x))
    chosen_rewards = beta * (pi_yw_logps - ref_yw_logps).detach()
    rejected_rewards = beta * (pi_yl_logps - ref_yl_logps).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()

# Test Kodu
if __name__ == "__main__":
    torch.manual_seed(13)

    # Başlangıç SFT Modeli ve Dondurulmuş Referans Modeli (pi_ref = pi_SFT)
    policy_model = TinyCasualLM(vocab_size=50, d_model=64) 
    ref_model = copy.deepcopy(policy_model) 
    ref_model.eval() 
    for param in ref_model.parameters(): param.requires_grad = False 
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=1e-3) 
    beta = 0.1 # Makaledeki varsayılan beta değeri

    # Örnek Tercih Verisi: (Prompt + y_w) ve (Prompt + y_l)
    # İlk 4 token prompt (labels'da -100), son 4 token yanıt
    prompt = torch.tensor([[6, 7, 8, 9], [10, 11, 12, 13]])
    yw_resp = torch.tensor([[10, 14, 15, 16], [10, 17, 18, 19]]) # Tercih edilen (chosen) 
    yl_resp = torch.tensor([[10, 20, 21, 22], [10, 23, 24, 25]]) # Tercih edilmeyen (rejected)

    yw_input_ids = torch.cat([prompt, yw_resp], dim=1)
    yl_input_ids = torch.cat([prompt, yl_resp], dim=1)

    prompt_mask = torch.full_like(prompt, -100)
    yw_labels = torch.cat([prompt_mask, yw_resp], dim=1)
    yl_labels = torch.cat([prompt_mask, yl_resp], dim=1)

    print("=== DPO HİZALAMA EĞİTİMİ BAŞLIYOR ===")

for step in range(1, 21):
    optimizer.zero_grad()

    # Politika modelinden (pi_theta) log-olasılıklar
    pi_yw_logps = get_sequence_logps(policy_model(yw_input_ids), yw_labels)
    pi_yl_logps = get_sequence_logps(policy_model(yl_input_ids), yl_labels)

    # Referans modelinden (pi_ref) gradyansız log-olasılıklar
    with torch.no_grad():
        ref_yw_logps = get_sequence_logps(ref_model(yw_input_ids), yw_labels)
        ref_yl_logps = get_sequence_logps(ref_model(yl_input_ids), yl_labels)

    # DPO kaybı ve örtük ödüller
    loss, r_chosen, r_rejected = dpo_loss(
        pi_yw_logps, pi_yl_logps, ref_yw_logps, ref_yl_logps, beta=beta
    )

    loss.backward()
    optimizer.step()

    if step == 1 or step % 5 == 0:
        margin = (r_chosen - r_rejected).item()
        print(
            f"Adım {step:02d} | Loss: {loss.item():.4f} | "
            f"Chosen Ödül: {r_chosen.item():+.4f} | "
            f"Rejected Ödül: {r_rejected.item():+.4f} | "
            f"Ödül Marjı: {margin:+.4f}"
        )