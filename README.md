# O'zbekcha sentiment tahlili — XLM-RoBERTa fine-tuning

O'zbek tilidagi real e-commerce sharhlarida uch sinfli sentiment tasnifi:
**salbiy · neytral · ijobiy**.

XLM-RoBERTa fine-tuning'i klassik TF-IDF baseline bilan solishtiriladi —
transformer bu masalada haqiqatan arziydimi degan savolga javob berish uchun.
Training loop qo'lda yozilgan: HuggingFace `Trainer` ishlatilmagan.

| Model | Test accuracy | Test macro-F1 | O'qitish |
|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.6758 | 0.6749 | 10 s, CPU |
| **XLM-RoBERTa fine-tuned** | **0.6975** | **0.6967** | 12.5 daq, RTX 3050 Ti |

Transformer baseline'dan **+2.2 protsent punkt** (macro-F1 bo'yicha +3.2%) yaxshiroq.

Bu farq kichik — va **nima uchun kichik ekani bu loyihaning eng qiziqarli
natijasi**. [Xato tahlili](#xato-tahlili-yorliqlar-modeldan-koproq-adashadi)
bo'limida ko'rasiz: ikkala modelning ham 0.70 atrofida to'xtashi model
sig'imi bilan emas, **yorliqlarning o'zi shovqinli** ekani bilan bog'liq.

![Solishtiruv](reports/xlm-roberta-base/comparison.png)

---

## Nima uchun o'zbek tili

Ingliz tilida sentiment tahlili hal qilingan masala — IMDB'da har qanday
model 0.93 beradi. O'zbek tili esa NLP'da kam o'rganilgan: tayyor
sentiment modeli yo'q, tokenizatorlar o'zbekcha morfologiyaga moslashmagan,
va matnlar ikki alifboda (lotin/kirill) hamda ruscha aralashmalar bilan keladi.

Bu shunchaki "boshqacha til" emas — bu boshqacha muhandislik muammosi:

```
"zo'r"        -> ijobiy
"zorr"        -> ijobiy   (imlo)
"zо'r"        -> ijobiy   (kirill 'о' lotin so'z ichida)
"yomon emas"  -> ijobiy   (inkor bilan)
"yomon ekan"  -> salbiy
```

---

## Dataset

Manba: [`risqaliyevds/uzbek-sentiment-analysis`](https://huggingface.co/datasets/risqaliyevds/uzbek-sentiment-analysis)
— o'zbek e-commerce platformalaridagi **352 151** ta real mahsulot sharhi,
har biriga yulduz reytingidan olingan daraja biriktirilgan.

### 5 daraja -> 3 sinf

| Manba reytingi | Soni | Bizning yorliq |
|---|---|---|
| `very poor` | 52 548 | negative |
| `poor` | 12 927 | negative |
| `fair` | 15 801 | **neutral** |
| `good` | 18 337 | positive |
| `excellent` | 252 538 | positive |

`fair` -> neytral eng bahsli qaror. O'rta reyting ko'pincha "yomon emas,
lekin..." degani, ya'ni u haqiqiy neytral emas, **yumshatilgan salbiy**
bo'lishi mumkin. Natijalar bo'limida ko'rasiz: aynan shu sinf ikkala model
uchun ham eng qiyin bo'lib chiqdi va bu tasodif emas.

### Tozalash

[`scripts/prepare_data.py`](scripts/prepare_data.py):

```
Xom qatorlar                 : 352 151
Uzunlik filtri (4-400 belgi) : 334 575
Dublikatlar olib tashlandi   : 234 243   <- 100 332 ta dublikat
```

**100 332 ta dublikat — bu datasetning eng jiddiy tuzog'i.** "zo'r", "yaxshi",
"rahmat" kabi qisqa sharhlar minglab marta takrorlanadi. Ular tozalanmasa,
bir xil matn ham train, ham test to'plamiga tushadi — bu **data leakage**,
va test accuracy sun'iy ravishda ko'tariladi.

Bu faraz emas: [`tests/test_pipeline.py`](tests/test_pipeline.py) dagi
`test_splits_have_no_text_overlap` har safar shu qoida buzilmaganini
tekshiradi.

### Balanslash

3 sinfli taqsimot dublikatlardan keyin ham juda notekis edi:

```
positive  167 880
negative   55 166
neutral    11 197      <- nisbat 15:1
```

Shunday holda o'qitilgan model hamma narsani "ijobiy" deb atab, **72%
accuracy** olishi mumkin — va butunlay foydasiz bo'lishi. Shuning uchun
har bir sinfdan teng miqdorda namuna olinadi:

| Split | negative | neutral | positive | Jami |
|---|---|---|---|---|
| train | 6 400 | 6 400 | 6 400 | 19 200 |
| val | 800 | 800 | 800 | 2 400 |
| test | 800 | 800 | 800 | 2 400 |

Balanslangan test to'plamida tasodifiy bashorat 33.3% beradi — ya'ni
accuracy raqami o'z-o'zidan ma'noli bo'ladi.

---

## Baseline: TF-IDF + Logistic Regression

278 million parametrli modelni fine-tune qilishdan **oldin** sodda yechim
qanchalik uzoqqa borishini bilish shart. Bu solishtiruvsiz "0.7 accuracy
oldim" degan gap hech narsa anglatmaydi.

[`src/baseline.py`](src/baseline.py) ikki xil belgidan foydalanadi:

```python
make_union(
    TfidfVectorizer(analyzer="word",    ngram_range=(1, 2)),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
)
```

**Belgi n-grammalari o'zbek tilida hal qiluvchi ahamiyatga ega.** Til
agglyutinativ: `yoqmadi`, `yoqmadimi`, `yoqmagan`, `yoqmaydi` — bitta o'zak,
to'rtta alohida "so'z". So'z darajasidagi TF-IDF ular orasidagi bog'liqlikni
umuman ko'rmaydi, `char_wb` (3-5) esa umumiy `yoqma` o'zagini ushlaydi.

```
TEST accuracy = 0.6758   macro-F1 = 0.6749   (9.7 s, CPU)

              precision    recall  f1-score
    negative     0.6789    0.6687    0.6738
     neutral     0.5591    0.5500    0.5545
    positive     0.7842    0.8087    0.7963
```

Neytral sinf allaqachon eng zaif — 0.55.

---

## Model: XLM-RoBERTa

[`xlm-roberta-base`](https://huggingface.co/xlm-roberta-base) — 100 tilda,
2.5 TB matnda oldindan o'qitilgan. O'zbek tili shu 100 talikning ichida,
ya'ni model o'zbekcha morfologiyani qandaydir darajada allaqachon biladi.

Yakuniy konfiguratsiya:

| | |
|---|---|
| Parametr (lug'at qisqartirilgandan keyin) | 98 400 003 |
| O'qitiladi | 71 471 619 (10 ta transformer bloki + tasniflagich) |
| Muzlatilgan | 26 928 384 (embedding + pastki 2 blok) |
| Batch | 8 x 4 accumulation = effektiv 32 |
| `max_length` | 64 (dinamik padding bilan) |
| Learning rate | 2.5e-5, linear warmup 6% -> linear decay |
| Epoxa | 5 |
| Aniqlik | fp16 (AMP) |
| O'qitish vaqti | 12.5 daqiqa |
| Checkpoint | 136 MB (delta, fp16) |

### Lug'atni qisqartirish — eng katta ta'sirli qaror

XLM-R'ning 278M parametridan **192M**'i embedding jadvali: 250 002 token
x 768. U xitoy iyeroglifi, arab yozuvi, dev nagari, tay alifbosini ham
qamrab oladi.

Butun 352 151 ta sharhni tokenizatsiya qilib ko'rdim
([`scripts/prune_vocab.py`](scripts/prune_vocab.py)):

```
Eski lug'at : 250 002 token
Yangi lug'at:  16 088 token (6.4%)
Embedding   : 192M -> 12M parametr (180M tejaldi, 685 MB fp32 da)
Model       : 278M -> 98M parametr
```

**Korpusdagi noyob tokenlar soni atigi 16 086 ta.** Qolgan 234 000
tokenning embeddinglari GPU'da joy egallardi, lekin hech qachon
ishlatilmasdi.

Tokenizator o'zgarishsiz qoladi (SentencePiece modelini qayta qurish
xatoga moyil) — buning o'rniga tokenizatsiyadan keyin `input_ids` kichik
lug'at indekslariga o'tkaziladi ([`src/vocab.py`](src/vocab.py)):

```
tokenizer -> eski id lar -> lookup jadval -> yangi id lar -> model
```

**Bu shunchaki xotira tejash emas.** Bo'shagan xotira hisobiga 12 ta
transformer blokidan **10 tasini** o'qitish imkoni tug'ildi. Qisqartirishsiz
xuddi shu kartada faqat 4 tasi sig'ardi:

| Konfiguratsiya | O'qitiladigan parametr | VRAM | Natija |
|---|---|---|---|
| Lug'at to'liq, 4 blok o'qitiladi | 29M | 1.73 GB | val macro-F1 0.688 |
| Lug'at to'liq, 6 blok o'qitiladi | 43M | 1.88 GB | Segmentation fault |
| **Lug'at qisqartirilgan, 10 blok** | **71M** | **1.71 GB** | **val macro-F1 0.710** |

### OOV: halol o'lchov

Lug'at butun 352k sharhli korpusdan qurilgani uchun test to'plamida OOV
darajasi **0.00%**. Lekin bu raqam optimistik: test sharhlari ham o'sha
korpus ichida edi.

Halol baho — lug'atni **faqat train split'idan** qurib, test'da o'lchash:

```
Faqat train'dan qurilgan lug'at : 7 944 token
Test to'plamidagi OOV           : 0.767% (354 / 46 178 token)
```

Ya'ni yangi, ko'rilmagan sharhlarda ham tokenlarning 99.2% dan ortig'i
lug'atda topiladi. Qisqartirish modelning yangi matnni o'qish qobiliyatini
amalda buzmaydi.

---

## 4 GB VRAM va 8 GB RAM'da XLM-R o'qitish

Bu bo'lim loyihaning eng ko'p vaqt olgan qismi. Birinchi urinish
`torch.OutOfMemoryError` bilan yiqildi, ikkinchisi `Segmentation fault`
bilan. Yakuniy konfiguratsiya beshta o'zgarishdan iborat.

### Muammoning ildizi

XLM-RoBERTa base — 278M parametr. To'liq fine-tuning uchun GPU'da kerak:

```
parametrlar (fp32)      278M x 4 bayt = 1.11 GB
gradientlar (fp32)      278M x 4 bayt = 1.11 GB
AdamW holati (2 moment) 278M x 8 bayt = 2.22 GB
                                        --------
                                         4.44 GB   <- 4 GB kartada sig'maydi
```

Ustiga Windows WDDM drayveri GPU ajratmalarini **tizim xotirasi bilan
qoplaydi** — ya'ni 2 GB VRAM egallash taxminan shuncha host commit ham
talab qiladi. 8 GB RAM'li mashinada bu ikkinchi chegara.

### Yakuniy konfiguratsiyaga olib kelgan o'zgarishlar

| # | O'zgarish | Ta'siri |
|---|---|---|
| 1 | **Lug'atni qisqartirish** | 250k -> 16k token; model 278M -> 98M. Eng katta ta'sir — [yuqorida](#lugatni-qisqartirish--eng-katta-tasirli-qaror) batafsil. |
| 2 | `--freeze-embeddings` | Embedding jadvali o'qitilmaydi. Qisqartirishdan keyin u atigi 12M, lekin baribir gradient va optimizer holatini kamaytiradi. |
| 3 | `--freeze-layers 2` | Pastki 2 blok muzlatiladi. Pastki bloklar sintaksis va morfologiyani ushlaydi, yuqorilari — vazifaga xos semantikani; sentiment yuqori darajali vazifa. |
| 4 | `AdamW(foreach=False)` | Sukut bo'yicha AdamW barcha parametrlarni bitta birlashtirilgan chaqiruvda yangilaydi va shu paytda yuzlab megabaytlik vaqtinchalik tenzor ajratadi. `foreach=False` navbatma-navbat ishlaydi: ~10% sekinroq, cho'qqi past. |
| 5 | Baholash ham AMP'da | Quyida alohida izohlangan. |
| 6 | Delta checkpoint | 1.1 GB o'rniga 136 MB — quyida. |
| 7 | O'qitish va test bahosi alohida jarayonlarda | Quyida. |

Natija: **71M parametr o'qitiladi**, VRAM cho'qqisi ~1.71 GB.

### Ishlamagan yechimlar ham qayd etilgan

Bu bo'lim halol bo'lishi uchun: quyidagi ikki usul odatda tavsiya
qilinadi, lekin **shu muhitda ishlamadi**.

- **`--gradient-checkpointing`** — nazariy jihatdan aktivatsiya xotirasini
  bir necha barobar kamaytiradi. Amalda esa `torch.utils.checkpoint`
  backward paytida forward'ni qayta bajaradi va bu qo'shimcha CUDA
  kernellarini yuklashni talab qiladi; xotirasi tor mashinada aynan shu
  jarayon segfault berdi. Bayroq kodda qoldirilgan — kuchliroq mashinada
  foydali.
- **`from_pretrained(..., device_map=...)`** (accelerate) — og'irliklarni
  host xotirani chetlab, to'g'ridan-to'g'ri GPU'ga oqizishi kerak edi.
  transformers 5.x + accelerate 1.14 + Windows kombinatsiyasida yuklash
  paytida jarayonni segmentation fault bilan o'ldirdi. Oddiy yuklashga
  qaytildi.

### `--freeze-embeddings` nima uchun xavfsiz emas, balki foydali

XLM-R embeddinglari 100 tilda, 2.5 TB matnda o'qitilgan. Bizning 19 200
namunali datasetimiz ularni yaxshilashga yetmaydi — faqat overfitting'ga
olib keladi. Transformer bloklari esa o'qitiladi, ya'ni model o'zbekcha
kontekstga moslashish imkonini yo'qotmaydi.

### `max_length=64` — o'lchovga asoslangan qaror

Sharh uzunligini taxmin qilish o'rniga o'lchadim:

```
p50:  14 token       max_length=32:  87.84% to'liq sig'adi
p75:  23 token       max_length=48:  95.64%
p90:  35 token       max_length=64:  98.33%   <- tanlandi
p95:  46 token       max_length=96:  99.71%
p99:  74 token       max_length=128: 99.99%
```

128 dan 64 ga tushish aktivatsiya xotirasini ikki barobar kamaytiradi va
sharhlarning atigi 1.67 foizini kesadi. Bundan tashqari collate funksiyasi
**dinamik padding** qiladi — batch ichidagi eng uzun namunagacha, har doim
64 gacha emas.

### Segmentation fault: baholash bosqichida

Uchinchi urinish epoxa oxirida, aynan validatsiyaga o'tishda segfault berdi.
Sabab: `evaluate()` fp32 forward bajarardi, o'qitish esa fp16 da ketardi.
fp32 forward **butunlay boshqa CUDA kernellarini** talab qiladi va ular
birinchi ishlatilganda yuklanadi — xotirasi tor mashinada aynan shu
yuklash jarayoni jarayonni o'ldirdi.

Yechim — baholashni ham autocast ichida bajarish
([`src/engine.py`](src/engine.py)):

```python
with torch.amp.autocast(device_type=device.type, enabled=use_amp):
    logits = model(**batch).logits
logits = logits.float()      # loss va softmax fp32 da
```

### Delta checkpoint: 1.1 GB o'rniga 136 MB

`model.save_pretrained()` butun state_dict'ni fp32 da host xotiraga
ko'chiradi va serializatsiya uchun yana bir nusxa oladi. Jarayon aynan
shu yerda ham bir necha marta o'ldi.

Lekin parametrlarning faqat bir qismi o'zgargan — muzlatilgan qismlar
ochiq `xlm-roberta-base` checkpointidagi bilan bayt-ma-bayt bir xil.
Ularni qayta saqlashning ma'nosi yo'q.

[`src/checkpoint.py`](src/checkpoint.py) faqat o'zgargan parametrlarni
fp16 da saqlaydi:

```
to'liq checkpoint : 1.1 GB   (278M x fp32)
delta checkpoint  : 136 MB   (71M x fp16)
```

Yuklashda asos model HuggingFace keshidan olinadi, embedding jadvali
`vocab_map.json` bo'yicha qisqartiriladi, so'ng ustiga delta qo'yiladi.
Bu LoRA adapterlari bilan bir xil g'oya, faqat past darajali yoyilma
o'rniga to'liq qatlamlar saqlanadi.

### Mustaqil checkpoint: inference uchun 2 GB emas, 400 MB

Delta yondashuvining bitta kamchiligi bor: yuklash uchun asos modelni
(1064 MB) xotiraga olish kerak. Xuddi o'sha kam xotirali mashinada bu
yana `Segmentation fault` berdi — ya'ni **model bor, lekin undan
foydalanib bo'lmaydi**.

[`scripts/export_standalone.py`](scripts/export_standalone.py) buni hal
qiladi: asos modelni xotiraga **umuman yuklamasdan**, `safetensors`
faylni tenzor-ma-tenzor (embedding jadvalini esa qator-ma-qator) o'qib,
bitta ixcham fayl yig'adi.

```bash
python scripts/export_standalone.py     --checkpoint reports/xlm-roberta-base/best     --out reports/xlm-roberta-base/standalone
```

```
Asos model : model.safetensors (1064 MB)
Lug'at     : 250,002 -> 16,088 token
  embedding qisqartirildi -> (16088, 768)
Jami parametr : 98,400,003
Fayl hajmi    : 188 MB (float16)
```

| | Yuklash uchun kerak | Xotira cho'qqisi |
|---|---|---|
| Delta checkpoint | asos model (1064 MB) + delta (136 MB) | ~2 GB |
| **Standalone** | **faqat 188 MB** | **~400 MB** |

Eksport paytidagi xotira cho'qqisi — bitta o'qish oynasi, ya'ni ~60 MB.
`load_checkpoint()` ikkala formatni ham avtomatik taniydi.

### O'qitish va test bahosi — alohida jarayonlar

Oxirgi tuzoq: o'qitish tugaganda test uchun eng yaxshi checkpointni
qaytadan yuklash kerak. Lekin o'sha paytda o'qitilgan model, optimizer
holati va CUDA konteksti hali xotirani band qilib turadi — ularning
ustiga asos modelni yuklash `OSError: The paging file is too small`
bilan yiqiladi.

Eng yomoni: bu xato **butun runing metrikalarini yo'q qiladi**, chunki
`summary.json` odatda test bahosidan keyin yoziladi.

Ikkita tuzatish:

1. `history.json` va `summary.json` **o'qitish tugashi bilanoq**
   yoziladi — test bahosidan oldin.
2. Test bahosi `src/train.py` da umuman bajarilmaydi; u
   `src/evaluate.py` ning ishi. Yangi jarayon toza xotiradan boshlaydi.

Bu shunchaki vaqtinchalik chora emas — o'qitish va baholashni ajratish
umuman ham to'g'ri amaliyot: baholashni bitta checkpoint ustida
istagancha, turli parametrlar bilan qayta ishga tushirish mumkin.

---

## Training loop qo'lda yozilgan

`Trainer` ishlaydi, lekin u warmup, gradient accumulation va scheduler
qadamini yashiradi — transformer fine-tuning'da esa aynan shu uch narsa
natijani hal qiladi. [`src/engine.py`](src/engine.py):

```python
with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
    logits = model(**batch).logits
    loss = nn.functional.cross_entropy(logits, labels)
    loss = loss / accumulation_steps          # <- bo'lish SHART

scaler.scale(loss).backward()

if (step + 1) % accumulation_steps == 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()                          # <- har QADAMDA, epoxada emas
```

Uchta nozik joy:

**1. `loss / accumulation_steps`** — gradientlar N ta batch bo'ylab
yig'iladi. Bo'linmasa, effektiv learning rate N barobar oshib ketadi va
model divergensiyaga uchraydi.

**2. `scheduler.step()` har qadamda** — transformer'da warmup **qadamlar**
bilan o'lchanadi (odatda birinchi 6-10% qadam), epoxalar bilan emas.
Epoxa oxirida chaqirilsa, warmup deyarli hech qachon tugamaydi.

**3. `scaler.unscale_()` clip'dan oldin** — fp16'da loss oldin
kattalashtiriladi. Gradientlarni haqiqiy masshtabga qaytarmasdan
`clip_grad_norm_` chaqirilsa, clip butunlay noto'g'ri chegarada ishlaydi.

Shuningdek: LayerNorm va bias'ga weight decay qo'llanmaydi (BERT
maqolasidan beri standart), eng yaxshi checkpoint **macro-F1** bo'yicha
tanlanadi — accuracy emas.

### Nima uchun macro-F1

Accuracy neytral sinfni butunlay e'tiborsiz qoldirgan modelni ham yaxshi
ko'rsatishi mumkin. [`tests/test_pipeline.py`](tests/test_pipeline.py) da
shuni ko'rsatadigan test bor:

```python
targets = [0]*10 + [1]*10 + [2]*10
preds   = [0]*10 + [0]*10 + [2]*10   # 1-sinf umuman bashorat qilinmaydi

accuracy = 0.667      # yaxshi ko'rinadi
macro_F1 < 0.6        # haqiqatni aytadi
```

---

## Natijalar

### Yakuniy metrikalar (test, 2400 ta sharh)

```
TEST accuracy = 0.6975   macro-F1 = 0.6967

              precision    recall  f1-score   support
    negative     0.7260    0.6525    0.6873       800
     neutral     0.5809    0.6012    0.5909       800
    positive     0.7866    0.8387    0.8119       800
```

| Sinf | TF-IDF baseline (F1) | XLM-RoBERTa (F1) | Farq |
|---|---|---|---|
| negative | 0.6738 | **0.6873** | +0.014 |
| neutral | 0.5545 | **0.5909** | +0.036 |
| positive | 0.7963 | **0.8119** | +0.016 |
| **macro** | 0.6749 | **0.6967** | **+0.022** |

Eng katta yutuq neytral sinfda (+0.036) — mantiqiy, chunki aynan u
kontekstni talab qiladi va TF-IDF uni ko'ra olmaydi.

| Confusion matrix | O'qitish jarayoni |
|---|---|
| ![cm](reports/xlm-roberta-base/confusion_matrix.png) | ![history](reports/xlm-roberta-base/history.png) |

### Model nozik holatlarni ajrata oladi

```
$ python scripts/predict.py

🟢 positive  (0.952)  juda zo'r mahsulot, rahmat sotuvchiga
🔴 negative  (0.967)  pul isrof, umuman tavsiya qilmayman
🟡 neutral   (0.806)  yomon emas, lekin narxiga arzimaydi
🟡 neutral   (0.806)  yetkazib berish kechikdi, lekin mahsulot yaxshi
🟡 neutral   (0.879)  sifati o'rtacha, kutganimdan pastroq
```

Oxirgi uchtasi muhim. "Yomon emas" — inkor bilan yasalgan ijobiy ibora,
lekin umumiy ohang neytral. "Yetkazib berish kechikdi, lekin mahsulot
yaxshi" — bitta gapda ikkita qarama-qarshi sentiment. TF-IDF bunday
holatlarda so'zlarni sanaydi va yiqiladi; transformer kontekstni ko'radi.

---

## Xato tahlili: yorliqlar modeldan ko'proq adashadi

Model test to'plamida 726 ta xato qildi. Eng ishonchli xatolarga qaraymiz
([`reports/xlm-roberta-base/errors.json`](reports/xlm-roberta-base/errors.json)):

| Haqiqiy yorliq (reyting) | Model bashorati | Sharh matni |
|---|---|---|
| neutral (`fair`) | **negative** 0.98 | "brak umuman tafsya bermiyman zaryadu 4soxatga yetadi 3kun tutdim afsuski" |
| neutral (`fair`) | **positive** 0.98 | "uzum marketga kottakon raxmat olgan pastelim juda zur sifatli ekan manga yokti" |
| negative (`very poor`) | **positive** 0.96 | "soat menga juda yokdi, kutganimdan xam alo, uzum marketga raxmat" |
| negative (`poor`) | **positive** 0.96 | "chiroyli va sifatli ekan yana buyurtma qilaman nasib qilsa" |
| neutral (`fair`) | **positive** 0.97 | "juda ham zur hudi uzidan ekan pijamami hammaga tafsiya etaman katta rahmat!" |

**Bu beshta holatda ham model to'g'ri, yorliq noto'g'ri.**

"Brak, umuman tavsiya bermayman" — bu aniq salbiy sharh, lekin foydalanuvchi
3 yulduz qo'ygan. "Soat menga juda yoqdi, kutganimdan ham a'lo" — aniq
ijobiy, lekin reyting 1 yulduz.

Sabab: **yulduz reytingi sentimentning shovqinli proksisi**. Foydalanuvchilar
reytingni matnga qarab emas, boshqa sabablarga ko'ra qo'yishadi — yetkazib
berish, narx, kayfiyat, yoki shunchaki tasodifiy bosish. `fair` (3 yulduz)
sinfi eng yomoni: unga ham maqtov, ham tanqid tushadi.

### Amaliy xulosa

1. **0.70 atrofidagi to'siq model sig'imida emas.** Ikkala model ham —
   TF-IDF ham, 71 million parametrli transformer ham — deyarli bir joyda
   to'xtadi. Bu yorliq shovqinining klassik alomati.
2. **Keyingi qadam kattaroq model emas, toza yorliq bo'lardi.** 1000 ta
   sharhni qo'lda belgilash bu yerda 4 barobar kattaroq modelni
   o'qitishdan ko'ra ko'proq foyda beradi.
3. **Neytral sinfni qayta o'ylash kerak.** `fair` -> neytral xaritalash
   noto'g'ri: 3 yulduzli sharhlarning katta qismi aslida qutbli.
   Muqobil variant — neytral sinfni tashlab, ikki sinfli masalaga o'tish.

Bu xulosalarni chiqarish uchun accuracy raqamining o'zi yetmaydi —
[`src/evaluate.py`](src/evaluate.py) aynan shu sababdan model eng ishonch
bilan adashgan namunalarni alohida chiqaradi.

---

## Qayta ishlab ko'rish

```bash
pip install -r requirements.txt
# GPU uchun:
# pip install torch --index-url https://download.pytorch.org/whl/cu124
```

```bash
# 1. Ma'lumot tayyorlash (HF'dan yuklanadi, ~1 daqiqa)
python scripts/prepare_data.py --per-class 8000

# 2. Lug'atni qisqartirish (250k -> 16k token, ~3 daqiqa)
python scripts/prune_vocab.py

# 3. Baseline (CPU, ~10 soniya)
python -m src.baseline

# 4. Fine-tuning (~12.5 daqiqa, RTX 3050 Ti)
python -m src.train --model xlm-roberta-base \
    --vocab-map data/vocab_map.json \
    --epochs 5 --batch-size 8 --accumulation-steps 4 \
    --max-length 64 --lr 2.5e-5 \
    --freeze-embeddings --freeze-layers 2

# 5. Mustaqil checkpoint (ixtiyoriy, lekin kam xotirali mashinada shart)
python scripts/export_standalone.py     --checkpoint reports/xlm-roberta-base/best     --out reports/xlm-roberta-base/standalone

# 6. Baholash: confusion matrix, hisobot, xato tahlili, solishtiruv
#    (ataylab alohida jarayon — yuqorida izohlangan)
#    --device cpu kam xotirali mashinada ishonchliroq
python -m src.evaluate --checkpoint reports/xlm-roberta-base/standalone --device cpu

# 7. Sinab ko'rish
python scripts/predict.py     --checkpoint reports/xlm-roberta-base/standalone --device cpu     --text "juda yoqdi rahmat" "pul isrof qildim"
```

Muhit: Windows 11, RTX 3050 Ti Laptop (4 GB VRAM), 8 GB RAM,
PyTorch 2.6.0 + CUDA 12.4, transformers 5.x.

---

## Testlar

```bash
pytest -q
# 11 passed
```

- `test_splits_have_no_text_overlap` — data leakage yo'qligini kafolatlaydi
- `test_macro_f1_punishes_ignored_class` — metrika tanlovini asoslaydi
- `test_warmup_starts_near_zero_and_peaks_at_one` — lr jadvali to'g'riligi
- `test_rating_to_label_mapping_holds` — yorliqlar reytingga mos kelishi
- `test_classes_are_balanced` — balanslash haqiqatan ishlaganini tekshiradi

---

## Loyiha tuzilishi

```
scripts/
  prepare_data.py    HF -> tozalash -> dedupe -> balanslash -> jsonl
  prune_vocab.py     korpus asosida lug'atni 250k -> 16k ga qisqartirish
  export_standalone.py  delta -> mustaqil checkpoint (oqim tarzida)
  predict.py         tayyor model bilan bashorat (CLI)
src/
  labels.py          yorliqlar va JSONL o'qish (torch'siz — baseline uchun)
  vocab.py           lug'at xaritasi, embedding qisqartirish, id remap
  data.py            Dataset + dinamik padding collate
  engine.py          qo'lda yozilgan train/eval tsikllari
  checkpoint.py      delta checkpoint saqlash/yuklash
  baseline.py        TF-IDF + LogisticRegression
  train.py           CLI: muzlatish, AMP, accumulation, warmup, macro-F1
  evaluate.py        confusion matrix, hisobot, xato tahlili, solishtiruv
tests/test_pipeline.py
reports/
  baseline/          TF-IDF natijalari
  xlm-roberta-base/  metrikalar, grafiklar, xato tahlili, delta checkpoint
```

---

## Bog'liq loyihalar

- [uzbek-food-classifier](https://github.com/xasanov8/uzbek-food-classifier) — PyTorch CV: noldan CNN vs ResNet18
- [food-classifier-api](https://github.com/xasanov8/food-classifier-api) — FastAPI + ONNX + Docker deployment
