import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict

class SimpleTokenizer: # Temsili bir tokenizer katmanı
    """
    Gerçek uygulamalarda Hugging Face `AutoTokenizer` (BPE/WordPiece) kullanılır. 
    Arka planda sayısal id dönüşümlerini doğrudan takip edebilmemiz için basit bir kelime hazinesi (`vocab`) tanımladık.
    """
    def __init__(self):
        self.pad_id = 0 # Hizalama (padding) yapmak için kullanılır
        self.bos_id = 1
        self.eos_id = 2 #  Cümlenin bittiğini belirten End-Of-Sequence token'ıdır.
        self.vocab = {"<pad>" : 0, "<bos>" : 1, "<eos>": 2, "User:" : 3, "Assistant:" : 4, "Ankara" : 5, "'dir.": 6, "Soru" : 7, "?" : 8}

    def encode(self, text: str) -> List[int]:
        tokens = text.split() # Metni boşluklara böler
        return [self.vocab.get(t, 9) for t in tokens] # Sözlükte otomatik olarak 9 değerini atar. Eşleşen kelimeleri uygun değerlerine eşleştirir.

class SFTDataset(Dataset):
    """
    Supervised Fine-Tuning (SFT) yöntemine özel dataset ayarlamak için kullanılır.
    """
    def __init__(self, data: List[Dict[str, str]], tokenizer: SimpleTokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    # Veri ve tokenizerı hafızaya kaydeder. __len__ fonksiyonu da toplam veri sayısını döner.

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item["prompt"]
        response = item["response"]
        # İlgili indexteki verileri alır. Verimiz `{"prompt": "...", "response": "..."}` yapısındadır.

        prompt_ids = self.tokenizer.encode(prompt)
        response_ids = self.tokenizer.encode(response) + [self.tokenizer.eos_id]
        # Promptu ve Asistan yanıtını (Response) verilerini ayrı ayrı tokenlara dönüştürür.
        # !!! Asistan yanıtının sonuna mutlaka eos_id (yani 2) eklenir. Bu sayede model yanıt bittiğinde durması gerektiğini öğrenir.

        input_ids = prompt_ids + response_ids # Modelin ileri beslemede (forward pass) bir bütün olarak gördüğü ham girdi dizisidir.

        labels = [-100] * len(prompt_ids) + response_ids
        # Causal Prompt Masking: `labels` dizisi modelin tahmin etmeye çalışacağı hedef değerlerdir.
        # Promptumuzun modele verilirken hata oranının hesaplanmaması gerekiyor. Daha iyi sonuç alabilmek için yoksa model kullanıcı sorularını da ezberliyor.
        # Bunun için burada -100 değerini kullanıyoruz (-100 indexini gördüğü zaman model onu yok sayıyor, nn.CrossEntropyLoss fonksiyonunun var saymama değeri -100'dür) 
        # prompt uzunluğumuz kadar -100 değeri ekledik sonrasında Asistan cevabını sonuna ekleyerek etiket olarak etiketlenir.
        
        return {
            "input_ids": torch.tensor(input_ids, dtype = torch.long),
            "labels" : torch.tensor(labels, dtype = torch.long)
        } # Diziler Pytorchun kabul ettiği torch.long (int64) tensör yapısına dönüştürür.

def sft_collate_fn(batch: List[Dict[str, torch.Tensor]], pad_value: int = 0) -> Dict[str, torch.Tensor]:
    """
    Bir yığın (batch) içindeki farklı uzunluktaki cümleleri aynı boyuta getirmek         için batch içindeki en uzun diziyi tespit eder (max_len).
    """
    max_len = max(len(x["input_ids"]) for x in batch)
        
    padded_inputs = []
    padded_labels = []

    for x in batch:
        input_ids = x["input_ids"]
        labels = x["labels"]
        pad_len = max_len - len(input_ids)

        padded_inputs.append(torch.cat([input_ids, torch.tensor([pad_value] * pad_len, dtype=torch.long)]))
        padded_labels.append(torch.cat([labels, torch.tensor([-100] * pad_len, dtype=torch.long)]))

        # input_ids dizisinin eksik kalan sağ tarafı `0` (`pad_value`) ile doldurulur.
        # labels dizisinin eksik kalan sağ tarafı yine **\-100** ile doldurulur. Böylece pad edilmiş alanlar da kayıp hesabına girmemiş olur.

    return {
        "input_ids": torch.stack(padded_inputs),
        "labels": torch.stack(padded_labels) 
    } # Liste halindeki tensörler torch.stack ile birlikte (batch_size, sequence_length) boyutunda tek bir matrise dönüştürülür.


sample_data = [
    {"prompt": "User: Soru ?", "response": "Assistant: Ankara 'dir."}
]

tokenizer = SimpleTokenizer()
dataset = SFTDataset(sample_data, tokenizer)
dataloader = DataLoader(dataset, batch_size = 1, collate_fn = sft_collate_fn)

for batch in dataloader: 
    print("Input IDs: ", batch["input_ids"]) 
    print("Labels: ", batch["labels"])
    
