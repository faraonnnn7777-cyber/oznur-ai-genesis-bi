# Öznur_ai TITAN — Native LLM

Sıfırdan NumPy ile geliştirilmiş decoder-only Transformer.

## Bileşenler

| Dosya | Görev |
|---|---|
| tokenizer.py | Türkçe sözcük tokenizer, encode/decode, kaydet/yükle |
| model.py | Token/pozisyon embedding, causal multi-head attention, LayerNorm, FFN, LM head, manuel backward |
| train.py | Dataset batching, Adam, gradient clipping, checkpoint, resume |
| generate.py | Otoregresif üretim, temperature, top-k, top-p |
| data/corpus.txt | 30 satırlık gerçek Türkçe eğitim metni |
| dataset_engine.py | Gerçek veri hattı, tekilleştirme, dil tespiti, sürümleme |
| build_dataset.py | Sürümlü veri kümesi üreten CLI |
| datasets/v1/ | Gerçek 24 train / 6 val Türkçe veri kümesi |
| native_llm/tokenizer/bpe.py | Byte-level BPE tokenizer |
| native_llm/tokenizer/bpe_v1.json | Gerçek eğitilmiş BPE vocabulary |
| genesis_model.py | GENESIS-BI 0.1: RMSNorm + RoPE + SwiGLU + tied embedding |
| configs/genesis_bi_0_1.json | Hedef mimari konfigürasyonu |
| native_engine/tensor.py | Saf Python Tensor + Autograd motoru |
| native_engine/benchmark.py | Matmul benchmark |
| native_engine/attention.py | Native çok kafalı nedensel dikkat |
| tests/ | 63 otomatik test |

## Gerçek eğitim

Komut:

```bash
python3 -c "from train import train; from pathlib import Path; train(Path('data/corpus.txt').read_text(encoding='utf-8').splitlines(), steps=200, d_model=24, n_heads=2, n_layers=1, block_size=12, checkpoint='checkpoint.npz')"
```

Gerçek kayıp eğrisi:

| Adım | Eğitim kaybı | Doğrulama kaybı |
|---|---|---|
| 1 | 5.6020 | 5.2113 |
| 50 | 1.5072 | 4.7438 |
| 100 | 0.5763 | 4.9214 |
| 150 | 0.3527 | 5.7679 |
| 200 | 0.0961 | 6.3104 |

Eğitim kaybı düştü; doğrulama kaybı yükseldi. Bu, küçük veri kümesinde aşırı öğrenmenin gerçek göstergesidir. Model genel amaçlı bir sohbet modeli değildir.

## Test

```bash
python3 -m pytest tests -q
```

Sonuç: **63 passed**.

Testler:

- Türkçe tokenizer roundtrip.
- Tokenizer kaydet/yükle.
- Forward çıktı boyutları.
- Causal mask geleceği sızdırmıyor.
- Analitik gradyan sayısal gradyanla eşleşiyor.
- Eğitim kaybı azalıyor.
- Checkpoint yükleme ve üretim.

## Sınırlar

- Model parametre sayısı küçüktür.
- Eğitim verisi 30 satırdır.
- Doğrulama kaybı yükselmektedir; model genelleme yapmaz.
- Termux/Android testi yapılmadı.
- GitHub Actions dosyası eklendi ancak GitHub üzerinde çalıştırılmadı.
- FastAPI servis katmanı eklenmedi.


## Veri hattı

```bash
python3 build_dataset.py --input data/corpus.txt --version v1 \
  --source project-original-corpus --license project-owned
```

Gerçek v1 sonucu:

- 30 giriş belgesi
- 30 temiz belge
- 24 train / 6 val
- 1.393 karakter
- 204 token
- 147 benzersiz token
- %100 Türkçe
- İçerik hash'i: `216b8ce5...`


## BPE Tokenizer

`native_llm/tokenizer/bpe.py` byte-level BPE uygular.

Gerçek eğitim:

- Eğitim dosyası: `datasets/v1/train.jsonl`
- 24 belge, 1.240 bayt
- Hedef vocab: 8.192
- Gerçek ulaşılan vocab: 426
- Eklenen merge: 166
- Train: 479 token, 2,59 bayt/token
- Validation: 170 token, 1,76 bayt/token

Hedef vocab dolmadı çünkü korpus küçük. Bu gerçek sonuçtur.


## GENESIS BPE eğitimi

- Checkpoint: `checkpoints/genesis_bpe_v2.npz`
- Model: 48 boyut, 4 başlık, 2 katman
- Vocab: 426
- Parametre: 98.730
- Blok: 16 token
- Train blok: 24
- Validation blok: 8
- Adım: 400
- Süre: 8,04 saniye
- Eğitim kaybı: 6,5945 → 0,6116
- Doğrulama kaybı: 6,5150 → 6,3795
- SHA-256: `9f2e668a...`

Doğrulama kaybı 50. adımdan sonra yükseldi. Model genel amaçlı değildir.

Not: `block=32` denemesinde yalnızca 1 eğitim bloğu oluştuğu için o checkpoint kullanılmadı.


## GENESIS-BI 0.1 mimarisi

- V=8.192, D=128, L=4, H=4, FF=384, context=256
- SwiGLU, RMSNorm, RoPE, tied token embedding/output
- FP32
- Gerçek parametre: **1.901.696**
- Ağırlık boyutu: 7,25 MB
- 1x64 forward: 0,006 saniye (CPU)

Bu mimari kuruldu ancak bu boyutta henüz eğitim yapılmadı. Rastgele başlatılmış ağırlıklar eğitilmiş model olarak sunulmaz.


## Native Tensor + Autograd

- Skaler, 1D ve 2D tensor desteği
- Şekil yönetimi ve yayınlama (broadcasting)
- Toplama, çıkarma, çarpma, bölme
- Matris çarpımı
- Transpose, reshape
- Sum, mean, ReLU, exp, log
- Otomatik ters yayılım ve topolojik grafik
- Yayınlama gradyanlarının doğru indirgenmesi

Gerçek matmul benchmark:

| Boyut | Native | NumPy | Maks. hata |
|---|---|---|---|
| 16x16 | 0,32 ms | 0,059 ms | 1,8e-15 |
| 32x32 | 2,90 ms | 0,017 ms | 5,3e-15 |
| 64x64 | 23,73 ms | 0,042 ms | 8,9e-15 |

Sayısal doğruluk yüksek; saf Python olduğu için NumPy'dan belirgin biçimde yavaş.


## Native operatörler: Softmax ve RMSNorm

- `Tensor.softmax()` — son eksende, maksimum çıkarımlı kararlı softmax; 1D/2D; autograd destekli.
- `Tensor.rmsnorm(gamma, eps)` — son eksende RMSNorm; x ve gamma için gradyan; 1D/2D.
- 3D ve üzeri tensörler `ValueError` ile reddedilir.

Gerçek ölçüm (NumPy referansına karşı maksimum hata):

| Şekil | Softmax | RMSNorm |
|---|---|---|
| 16x64 | 0,28 ms, 2,8e-17 | 0,27 ms, 1,8e-15 |
| 64x128 | 2,21 ms, 2,8e-17 | 1,94 ms, 1,8e-15 |
| 128x128 | 4,19 ms, 2,8e-17 | 3,93 ms, 1,8e-15 |


## Native çok kafalı dikkat

`native_engine/attention.py` — yalnızca proje sahipli Tensor/Autograd motoruyla çalışır.

- Q, K, V ve çıkış projeksiyonları (`Wq`, `Wk`, `Wv`, `Wo`)
- Başlıklara sütun dilimleme (`slice_cols`) ve birleştirme (`concat_cols`)
- Ölçekli nokta çarpımı, nedensel maske, softmax
- Her başlığın dikkat haritası `last_attention` içinde saklanır
- RoPE ve KV cache bu sürümde YOK

Gerçek ölçüm (saf Python, 1 çekirdek):

| T | D | Başlık | Parametre | İleri | Geri |
|---|---|---|---|---|---|
| 8 | 32 | 4 | 4.096 | 0,004 s | 0,009 s |
| 16 | 64 | 4 | 16.384 | 0,027 s | 0,065 s |
| 32 | 128 | 4 | 65.536 | 0,204 s | 0,502 s |


## GitHub

- Yerel Git deposu başlatıldı ve ilk commit oluşturuldu.
- `.github/workflows/tests.yml` her push/PR'de 63 testi çalıştırır.
- `.gitignore` ve `requirements.txt` eklendi.
- Uzak GitHub deposu ve push işlemi yapılmadı; depo adresi ve kimlik doğrulama gerekir.
