import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# 1. Model ve Veri Seti Yolu
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # GPU VRAM'inize göre 1.5B, 3B veya 7B seçebilirsiniz
DATA_PATH = "sft_data.jsonl"
OUTPUT_DIR = "./qlora_uzman_model"

# 2. QLoRA 4-bit NF4 + Double Quantization Yapılandırması
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# 3. Tokenizer ve 4-bit Temel Modeli Yükle
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

# 4. LoRA Yapılandırması (Tüm Lineer Katmanlar)
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

# 5. Veri Setini Yükle ve Prompt-Completion Formatına Getir
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

# 6. Eğitim Ayarları (Paged Optimizer + BF16)
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=1,
    bf16=torch.cuda.is_bf16_supported(),
    optim="paged_adamw_8bit",
    max_grad_norm=0.3,
    save_strategy="epoch",
)

# 7. Eğitimi Başlat
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

print("QLoRA SFT Eğitimi Başlıyor...")
trainer.train()

# Sadece küçük LoRA adaptör ağırlıklarını diske kaydet
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Eğitim tamamlandı! Adaptör ağırlıkları '{OUTPUT_DIR}' klasörüne kaydedildi.")