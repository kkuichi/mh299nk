# mh299nk - Metódy extrahovania informácií z medicínskych dát

Príručka k diplomovej práci pre rozpoznávanie pomenovaných entít v medicínskych textoch. Repozitár obsahuje viacero prístupov k rovnakému problému: transformerové modely, transformer s CRF vrstvou, BiLSTM a experimenty s veľkými jazykovými modelmi.

## Dáta
Odkaz na hlavnú stránku [n2c2](https://n2c2.dbmi.hms.harvard.edu/data-sets). Priamy odkaz na použité dáta: [n2c2 2018 challenge](https://n2c2.dbmi.hms.harvard.edu/2018-challenge)

## Obsah repozitára

| Súbor | Účel |
| :---: | --- |
| `BERT.ipynb` | Tréning a vyhodnotenie transformerového modelu pre klasifikáciu tokenov. |
| `BERT-CRF.ipynb` | Transformerový model rozšírený o CRF vrstvu pre presnejšie sekvenčné štítkovanie. |
| `BiLSTM.ipynb` | Klasická BiLSTM sieť postavená na ručnom tokenizovaní a paddingu. |
| `LLM.ipynb` | Experimenty s veľkými jazykovými modelmi bez ladenia alebo s minimálnym zásahom. |
| `LLM-LORA.ipynb` | Parametricky efektívne ladenie LLM pomocou LoRA. |
| `data_preprocessing/preprocess_ann.py` | Načítanie a parsovanie anotácií z BRAT `.ann` súborov. |
| `data_preprocessing/preprocess_data.py` | Tokenizácia textov pre transformerové modely vrátane prekrývajúcich sa okien a posunov. |
| `data_preprocessing/create_dataset.py` | Spojenie textov a anotácií do dátovej množiny s BIO štítkami. |
| `data_preprocessing/save_datasets.py` | Export pripravených dátových množín do formátu JSONL. |
| `data_preprocessing/preprocess_data_lstm.py` | Predspracovanie dát špecifické pre BiLSTM model. |
| `labels.json` | Mapovanie BIO štítkov na číselné *id* a späť. |
| `environment.yml` | Definícia prostredia pre Conda. |
| `environment.lock.yml` | Zafixovaná verzia prostredia pre reprodukovateľné spustenie. |

## Dátový model

Projekt pracuje s anotáciami z medicínskych textov. V súbore `labels.json` sú entity:

- `Drug`
- `Form`
- `Strength`
- `Frequency`
- `Route`
- `Dosage`
- `Reason`
- `ADE`
- `Duration`

Každá entita je uložená v BIO schéme, teda ako `B-...` a `I-...`, zatiaľ čo pre ne-entity sa používa `O`.

## Dáta a vstupné súbory

Predspracovanie očakáva dokumenty vo dvojiciach:

- `.txt` súbor obsahuje surový text.
- `.ann` súbor obsahuje BRAT anotácie pre rovnaký dokument.

Skripty v `data_preprocessing/` predpokladajú, že pre každý dokument existuje zhodný názov súboru bez prípony, napríklad `123.txt` a `123.ann`.

## Prehľad predspracovania

1. `preprocess_ann.py` - načítanie anotácií z `.ann` súborov.
2. `preprocess_data.py` - tokenizácia textu a vytvorenie tokenových chunkov s posunmi.
3. `create_dataset.py` - spojenie tokenov s anotáciami a priradenie BIO štítkov.
4. `save_datasets.py` - uloženie výsledku do JSONL pre ďalšie spracovanie.
5. `preprocess_data_lstm.py` - poskytovanie samostatnej vetvy predspracovania pre BiLSTM model.
6. Notebooky potom používajú pripravené dáta na tréning a evaluáciu jednotlivých modelov.

## Popis skriptov

### `data_preprocessing/preprocess_ann.py`

Tento skript načítava BRAT anotácie z adresára a vracia slovník, kde kľúčom je názov dokumentu a hodnotou zoznam entít.

Čo robí:

- prechádza všetky `.ann` súbory v zadanom adresári,
- spracuje iba riadky začínajúce na `T`, teda textové entity,
- z každého riadku vyťaží typ entity, text entity a char offsety,
- podporuje aj viacsegmentové entity typu `start end; start end`,
- vracia štruktúru vhodnú na neskoršie priraďovanie tokenov k anotáciám.

Výstup je prehľadný slovník v tvare:

```python
{
	"doc_id": [
		{
			"id": "T1",
			"label": "Drug",
			"segments": [(10, 15)],
			"text": "aspirin"
		}
	]
}
```

### `data_preprocessing/preprocess_data.py`

Tento skript pripravuje texty pre transformerové modely pomocou Hugging Face tokenizerov.

Čo robí:

- načíta každý `.txt` súbor,
- tokenizuje text s `return_offsets_mapping=True`,
- používa dlhé vstupy rozdelené na prekrývajúce sa chunky,
- zachováva informáciu o char posunoch daných tokenov,
- špeciálne tokeny ako `CLS`, `SEP` alebo padding ponecháva ako `(0, 0)`,
- pre každý chunk uchová `input_ids`, `attention_mask`, `offset_mapping`, názov dokumentu a index chunku.

Toto je dôležité, pretože umožňuje mapovať entity späť na presné pozície v pôvodnom texte aj pri dlhších dokumentoch.

### `data_preprocessing/create_dataset.py`

Spája textové chunky a anotácie do hotovej dátovej množiny s číselnými labelmi.

Čo robí:

- zoskupí chunky podľa dokumentu,
- načíta entity pre daný dokument,
- zoradí entity tak, aby sa minimalizovalo prepisovanie štítkov,
- vytvorí globálne mapovanie tokenov na labely pre celý dokument,
- priradí `B-` a `I-` štítky podľa prekrytia tokenov s entity rozsahom,
- vráti `Dataset.from_list(...)` pre Hugging Face ekosystém.

Použitá logika je navrhnutá tak, aby zvládla aj prekrývajúce sa chunky z tokenizácie. Token sa najprv označí globálne a až potom sa výsledok premietne späť do jednotlivých chunkov.

Kľúčové funkcie:

- `spans_overlap(...)` kontroluje prekrytie tokenu a entity,
- `create_labels(...)` priraďuje BIO štítky,
- `create_dataset(...)` skladá celý tok dokopy.

### `data_preprocessing/save_datasets.py`

Tento skript slúži ako exportná utilita.

Čo robí:

- vytvorí tokenizer pre zvolený model,
- zavolá `create_dataset(...)` pre tréningové a testovacie dáta,
- uloží výsledok do JSONL formátu, kde jeden riadok predstavuje jeden záznam dátovej množiny,
- prevedie NumPy typy na bežné Python typy, aby bol výstup validný JSON.

Výstupné súbory majú názov odvodený od modelu, napríklad `FacebookAI_xlm-roberta-large_train.jsonl` a `FacebookAI_xlm-roberta-large_test.jsonl`.

### `data_preprocessing/preprocess_data_lstm.py`

Táto vetva slúži pre BiLSTM model a nepoužíva transformerové tokenizéry.

Čo robí:

- načíta surové texty z `.txt` súborov,
- rozdelí text na tokeny pomocou vlastnej whitespace a symbol-based logiky,
- zachová char posuny tokenov,
- špeciálne PHI bloky vo formáte `[** ... **]` drží ako jeden token,
- priraďuje BIO labely podľa prekrývania tokenov s anotáciami,
- rozdeľuje sekvencie na vety alebo kratšie bloky,
- normalizuje tokeny, napríklad čísla mapuje na `<NUM>` a PHI bloky na `<PHI>`,
- buduje slovník tokenov a label mapu,
- pripravuje sekvencie na padding a prechod do modelu.

Funkcie:

- `load_data(...)` - načíta dokumenty,
- `tokenize_texts(...)` - vytvorí tokeny s posunmi,
- `match_tokens(...)` - priradí BIO labely,
- `split_into_sentences(...)` - rozdelí dáta na kratšie sekvencie,
- `normalize_sequences(...)` - štandardizuje tokeny,
- `sliding_window(...)` - vytvorí prekrývajúce sa okná,
- `build_vocab(...)`, `build_word2idx(...)`, `build_label_map(...)`, `build_label2idx(...)` - vytvárajú mapovania,
- `prepare_dataset(...)` a `encode_and_pad(...)` - pripravia finálne vstupy pre tréning.

## Notebooky

### `BERT.ipynb`

Notebook je určený na tréning transformerového modelu pre klasifikáciu tokenov.

Obsahuje:

- inštaláciu závislostí,
- načítanie Hugging Face knižníc,
- načítanie dátovej množiny,
- vytvorenie modelu typu `AutoModelForTokenClassification` alebo `BertForTokenClassification`,
- tréning cez `Trainer`,
- evaluáciu pomocou `seqeval` a `nervaluate`.

Tento notebook reprezentuje základný benchmark bez CRF vrstvy.

### `BERT-CRF.ipynb`

Notebook rozširuje transformerový model o CRF vrstvu.

Prečo je to dôležité:

- CRF vie lepšie modelovať závislosti medzi susednými tagmi,
- pomáha znižovať nevalidné prechody v BIO schéme,
- býva užitočný pri komplikovanejších entity sekvenciách.

Tento notebook používa podobný dátový základ ako `BERT.ipynb`, ale mení hlavu modelu a spôsob dekódovania výstupov.

### `BiLSTM.ipynb`

Notebook implementuje klasický BiLSTM prístup v TensorFlow/Keras.

Čo rieši:

- načítanie dát cez vlastnú preprocessing vetvu,
- tokenizáciu a normalizáciu textov,
- vytvorenie embedding/sekvenčného modelu,
- tréning s `EarlyStopping`,
- vyhodnotenie výsledkov cez `nervaluate`.

Tento notebook bol použitý ako baseline bez transformerovej architektúry.

### `LLM.ipynb`

Notebook skúma použitie veľkých jazykových modelov pre NER bez plného ladenia alebo s minimálnym prispôsobením.

Zameranie je skôr na:

- prompting,
- porovnanie odpovedí modelu s ground truth,
- extrakciu entít z generovaného textu,
- hodnotenie pomocou NER metrík.

### `LLM-LORA.ipynb`

Notebook používa LoRA prístup na efektívny fine-tuning veľkého jazykového modelu.

Čo rieši:

- inštaláciu `unsloth` a súvisiacich balíkov,
- nastavenie parametricky efektívneho trainingu,
- prispôsobenie modelu doménovým dátam,
- následnú evaluáciu na NER úlohe.

## Ako na sebe skripty nadväzujú

Najpraktickejší tok práce je tento:

1. Pripravia sa zdrojové `.txt` a `.ann` súbory.
2. Skontroluje sa mapovanie štítkov v `labels.json`.
3. Pre transformerový prístup sa spustí logika z `save_datasets.py`.
4. Pre BiLSTM sa použijú funkcie z `preprocess_data_lstm.py`.
5. Tréning a evaluáciu sa vykoná v príslušnom notebooku.

## Spustenie prostredia

Pre reprodukovateľnú prácu je potrebné použiť Conda prostredie definované v `environment.yml` alebo `environment.lock.yml`.

Postup:

```bash
conda env create -f environment.yml
conda activate <nazov_prostredia>
```

Ak je prostredie už vytvorené a je potrebná len obnova do presnejšieho stavu, je vhodné použiť lock súbor podľa zvoleného workflowu.

## Poznámky k používaniu

- Skripty v `data_preprocessing/` predpokladajú určitý adresárový layout vstupných dát, preto je pri spúšťaní dôležité skontrolovať relatívne cesty.
- Transformerová vetva aj BiLSTM vetva pracujú s BIO štítkami, ale tokenizácia je odlišná.
- Pri dlhších dokumentoch je dôležité zachovať offset mapping, inak sa entity nebudú dať presne zarovnať s tokenmi.
- `labels.json` je zdroj pre číselné mapovanie štítkov. Ak sa zmení množina entít, treba upraviť aj tento súbor.
