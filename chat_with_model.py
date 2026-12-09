import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "./qlora_uzman_model"

# 1. Temel modeli eğitimdeki gibi 4-bit olarak yükle
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

# 2. Eğittiğiniz LoRA adaptör ağırlıklarını temel modele bağla
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

print("Model hazır! Çıkmak için 'q' yazabilirsiniz.\n")

while True:
    user_input = input("Siz: ")
    if user_input.strip().lower() == "q":
        break

    # Girdiyi modelin sohbet şablonuna uygun hale getir
    messages = [{"role": "user", "content": user_input}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # Yanıt üret
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Sadece modelin yeni ürettiği yanıt token'larını metne çevir
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"Model: {response}\n")