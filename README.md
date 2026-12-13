# FinGraph AI

**Duboko učenje za otkrivanje složenih mreža finansijskih anomalija**  
Projekt iz predmeta *Metode primjene vještačke inteligencije (MPVI)*.

FinGraph AI istražuje detekciju nezakonitih Bitcoin transakcija primjenom mašinskog i dubokog učenja nad grafovskim podacima. Na Elliptic++ skupu podataka upoređuju se XGBoost, MLP, GraphSAGE, HeteroGraphSAGE i predloženi RATH-FinTrace model. Cilj je ispitati doprinos transakcijskih karakteristika, grafovske strukture, adresnih interakcija i vremenskog konteksta detekciji finansijskih anomalija.

Poseban fokus je **vremenska generalizacija** modela i prelazak s klasifikacije pojedinačnih transakcija na otkrivanje povezanih visokorizičnih mreža.

**Trenutni status:** završeno je sedam eksperimenata. RATH-FinTrace ostvaruje najveći prosječni testni PR-AUC među ispitanim modelima (0,5832), ali problem generalizacije nakon koraka 42 ostaje otvoren. Eksperiment 7 (otkrivanje i rangiranje povezanih visokorizičnih podgrafova) nije pokazao dosljednu korist mrežnog proširenja u odnosu na rangiranje po skoru pri jednakom budžetu pregleda.

## Dataset

Koristi se [Elliptic++](https://github.com/git-disl/EllipticPlusPlus), uključujući Transactions i, od šestog eksperimenta, Actors dio.

| Podatak | Vrijednost |
|---|---:|
| Transakcije | 203.769 |
| Transaction–Transaction veze | 234.355 |
| Transakcijske karakteristike | 182 |
| Vremenski koraci | 49 |
| Illicit / licit / unknown transakcije | 4.545 / 42.019 / 157.205 |
| Jedinstvene Bitcoin adrese | 822.942 |
| Actors zapisi | 1.268.260 |
| Address–Transaction veze | 477.117 |
| Transaction–Address veze | 837.124 |
| Address–Address redovi | 2.868.964 |
| Originalne numeričke karakteristike adresa | 55 |

Izvorne oznake `1 = illicit`, `2 = licit`, `3 = unknown` interno se mapiraju na `1`, `0` i `-1`. Unknown transakcije ne koriste se kao negativni primjeri, ali ostaju dio grafovskog konteksta.

Actors označava Bitcoin adrese, ne nužno osobe ili organizacije. U Eksperimentu 6 originalne adresne karakteristike i oznake adresa nisu ulazi modela zbog rizika vremenskog curenja informacija. Umjesto njih koriste se strukturni i historijski pokazatelji izvedeni iz grafovskih relacija.

### Vremenska podjela

| Skup | Koraci | Označene transakcije | Illicit |
|---|---|---:|---:|
| Trening | 1–34 | 29.894 | 3.462 |
| Validacija | 35–41 | 7.829 | 675 |
| Test | 42–49 | 8.841 | 408 |

U eksperimentima 4 i 5 korištene su dodatne razvojne podjele radi analize stabilnosti i optimizacije:

| Podjela | Trening | Validacija |
|---|---|---|
| A | 1–20 | 21–27 |
| B | 1–27 | 28–34 |
| C | 1–34 | 35–41 |

Eksperiment 6 koristi osnovnu zajedničku hronološku podjelu, bez ponavljanja svih razvojnih podjela. Transformacije podataka prilagođavaju se isključivo trening periodu; najbolja epoha i klasifikacijski prag biraju se na validaciji.

**Napomena:** testni period 42–49 već je analiziran u prethodnim eksperimentima. Poređenja predstavljaju retrospektivnu evaluaciju na zajedničkom historijskom benchmarku, a ne potpuno nezavisnu potvrdu generalizacije.

### Priprema podataka

Originalne CSV datoteke preuzeti iz [foldera autora Elliptic++ skupa](https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l?usp=sharing) i smjestiti u `data/raw/`:

```text
data/raw/
├── txs_features.csv
├── txs_classes.csv
├── txs_edgelist.csv
├── actors/
├──── wallets_features.csv
├──── wallets_classes.csv
├──── AddrAddr_edgelist.csv
├──── AddrTx_edgelist.csv
└──── TxAddr_edgelist.csv
```

Prve tri datoteke dovoljne su za eksperimente 1–5; Eksperiment 6 zahtijeva svih osam. Sirovi podaci nisu uključeni u Git repozitorij.

## Implementacija

Projekat je organizovan kao Python paket `fingraph` u direktoriju `src/`.

| Komponenta | Opis |
|---|---|
| `data.py`, `audit.py` | Učitavanje, integritet i eksplorativni pregled |
| `splits.py` | Hronološke podjele i vremensko filtriranje veza |
| `baseline.py`, `gnn.py`, `mlp.py` | XGBoost, GraphSAGE i MLP |
| `metrics.py`, `temporal.py` | Klasifikacijske metrike, top-k i vremenska evaluacija |
| `phase05.py`, `phase05_stage_C.py` | Ablacije, predobrada, stabilnost i tuning |
| `hetero_data.py` | Audit i povezivanje Transactions/Actors podataka |
| `hetero_temporal.py` | Heterogeni snapshotovi i historijski pokazatelji |
| `hetero_models.py` | GraphSAGE, HeteroGraphSAGE i RATH-FinTrace |
| `hetero_training.py`, `hetero_evaluation.py` | Zajednički trening, checkpointi i evaluacija |
| `hetero_final.py` | Tuning, ablacija memorije, seedovi, finalni test i izvoz |
| `network_data.py`, `network_discovery.py`, `network_fintrace.py` | Eksperiment 7: audit izvoza, score-only i Leiden, FinTrace otkrivanje podgrafova |
| `network_evaluation.py`, `network_synthetic.py`, `network_report.py` | Eksperiment 7: metrike pod budžetom, sintetički benchmark, tabele i vizuelizacija |

Eksperimenti se izvode u Google Colabu koristeći Python, PyTorch, PyTorch Geometric, scikit-learn, XGBoost i DuckDB.

### Notebookovi

| Notebook (`notebooks/`) | Sadržaj |
|---|---|
| `00_colab_quickstart.ipynb` | Početno okruženje |
| `01_colab_quickstart.ipynb` | Audit i početni XGBoost/GraphSAGE |
| `01_eda_and_results_analysis.ipynb` | EDA i analiza početnih rezultata |
| `02_temporal_evaluation_and_baselines.ipynb` | MLP i vremenska evaluacija |
| `03_phase04_diagnostics.ipynb` | Dijagnostika i dodatne hronološke podjele |
| `04_phase05_ablation_preprocessing_tuning.ipynb` | Ablacija, predobrada, tuning i finalni test |
| `05_phase06_actors_audit.ipynb` | Audit i detaljna analiza Actors podataka |
| `05b_phase06_models_training_evaluation.ipynb` | Heterogeni graf, tri modela, trening i završna evaluacija |
| `06_phase07_network_discovery.ipynb` | Eksperiment 7: audit izvoza, baseline, FinTrace podgrafovi i finalna evaluacija |

## Pregled eksperimenata

### Eksperiment 1 — početni modeli

Implementirani su XGBoost i GraphSAGE na istoj hronološkoj podjeli. XGBoost koristi numeričke karakteristike, dok GraphSAGE dodatno agregira informacije susjednih transakcija. Testni PR-AUC iznosio je 0,5675 za XGBoost i 0,3891 za GraphSAGE.

### Eksperiment 2 — eksplorativna analiza

Analizirane su raspodjele klasa, nedostajuće vrijednosti, karakteristike i grafovska struktura. Utvrđene su izražena klasna neravnoteža i vremenske promjene. Svih 234.355 transakcijskih veza nalazi se unutar pojedinačnih vremenskih koraka, bez direktnih veza između različitih perioda.

### Eksperiment 3 — MLP i vremenska evaluacija

Uveden je MLP kao neuronska referenca bez eksplicitne propagacije kroz graf. Poređenje sva tri modela pokazalo je da najveći dio uspješnih detekcija potiče iz koraka 42, dok uspješnost u koracima 43–49 naglo opada.

### Eksperiment 4 — dijagnostika vremenske generalizacije

Analizirani su distribucijski pomaci, skorovi, pragovi, kalibracija, top-k metrike, lokalni visokorizični podgrafovi i dodatne hronološke podjele. Kod nezakonitih transakcija 150 od 182 karakteristike ima Kolmogorov–Smirnov statistiku iznad 0,2 između trening perioda i koraka 43–49. Ovaj nalaz ukazuje na promjene distribucija, ali ne utvrđuje njihov uzročni doprinos padu performansi.

[Detalji Eksperimenta 4](docs/README_EXPERIMENT_04.md)

### Eksperiment 5 — ablacija, predobrada i optimizacija

| Faza | Aktivnosti |
|---|---|
| A | Šest skupova karakteristika (sve, bez agregiranih, lokalne, agregirane, imenovane, PCA 95%); 54 treninga |
| B | StandardScaler, RobustScaler, logaritamska/robust predobrada, QuantileTransformer i Yeo–Johnson; 36 novih treninga |
| C | Kombinovanje karakteristika i predobrade (81 trening) te ciljani tuning (108 treninga) na tri podjele i tri seeda |
| C.4 | Završna evaluacija četiri konfiguracije kroz tri seeda (12 treninga) |

Kvantilska transformacija značajno je poboljšala prosječni razvojni PR-AUC MLP-a (0,6960 → 0,9030) i GraphSAGE-a (0,6673 → 0,8587). PCA nije poboljšala rezultate. Najuspješnija neuronska konfiguracija koristi svih 182 karakteristike uz kvantilsku transformaciju. MLP je dodatno poboljšan dužim treningom i smanjenim ponderom pozitivne klase, dok je za GraphSAGE zadržana dvoslojna arhitektura s treningom do 120 epoha.

| Model | Konačna razvojna konfiguracija | Prosječni razvojni PR-AUC |
|---|---|---:|
| XGBoost | Sve karakteristike, standardna predobrada, početni hiperparametri | 0,9277 |
| MLP | Sve karakteristike, quantile, manji klasni ponder i duži trening | 0,9102 |
| GraphSAGE | Sve karakteristike, quantile, dva sloja i duži trening | 0,8982 |
| GraphSAGE (alternativa) | Tri sloja i duži trening | 0,8993 |

Vrijednosti su prosjeci razvojnih podjela i seedova. Dvoslojni GraphSAGE zadržan je zbog jednostavnije arhitekture i dosljednijeg poboljšanja.

[Detalji Eksperimenta 5](docs/README_EXPERIMENT_05.md)

### Eksperiment 6 — heterogeno i temporalno modeliranje

Proširena je grafovska reprezentacija Bitcoin adresama i incidencijskim vezama, uz očuvanje odvojenih ulaznih i izlaznih uloga. Audit je pokazao da najmanje jedna originalna Actors karakteristika sadrži buduće informacije, pa su originalni adresni profili isključeni iz modela.

Upoređena su tri modela: optimizovani GraphSAGE (homogena referenca), HeteroGraphSAGE (adresni kontekst) i RATH-FinTrace (Role-Aware Temporal Hypergraph Transformer). RATH kombinuje grupno modeliranje adresnih skupova, pažnju i GRU memoriju adresa kroz vremenske snapshotove.

Izvršeni su početni treninzi, ciljani tuning RATH-a, ablacija prenosa memorije, ponovljeni treninzi sa seedovima 42, 123 i 2026 te završna hronološka evaluacija. Tuning nije nadmašio početnu konfiguraciju prema validacijskom PR-AUC. Ablacija je pokazala mali, neujednačen doprinos naučene memorije. RATH-FinTrace ostvario je najbolje prosječno validacijsko i testno rangiranje među tri grafovska modela.

[Detalji Eksperimenta 6](docs/README_EXPERIMENT_06.md)

### Eksperiment 7 — otkrivanje povezanih visokorizičnih podgrafova

Bez novog treniranja: iz izvezenih skorova, embeddinga i grafova Eksperimenta 6 upoređena su tri pristupa odabiru transakcija za pregled pri jednakom budžetu (100, 500, 1000): rangiranje po skoru, Leiden detekcija zajednica i FinTrace risk-aware proširenje podgrafova. Parametri su birani na koracima 35–41 i zaključani prije evaluacije na 42–49.

FinTrace rekonstruiše kontrolisane sintetičke obrasce bolje od rangiranja po skoru i, uz šum, bolje od Leidena. Na stvarnim podacima, međutim, pri jednakom budžetu ne nadmašuje score-only po koracima i ne rješava korake 43–49 (5 poznatih illicit pri B = 1000, na nivou slučajnog izbora). Strukturni Leiden je u koracima 43–49 jedini pristup s signalom (32 poznata illicit pri B = 1000), ali je taj nalaz istraživački i nedosljedan kroz modele. Test je retrospektivan, jedan seed, bez testa značajnosti.

[Detalji Eksperimenta 7](docs/README_EXPERIMENT_07.md)

## Rezultati modela

### Početni i optimizovani rezultati (Eksperiment 5)

| Model | Početni testni PR-AUC | Nakon optimizacije | Promjena |
|---|---:|---:|---:|
| XGBoost | 0,5675 | 0,5634 | −0,0041 |
| MLP | 0,3707 | 0,5500 | +0,1793 |
| GraphSAGE (2 sloja) | 0,3891 | 0,5368 | +0,1477 |
| GraphSAGE (3 sloja) | 0,3891 | 0,5352 | +0,1461 |

Početne vrijednosti potiču iz pojedinačnih treninga, dok optimizovane predstavljaju prosjek tri seeda. MLP i dvoslojni GraphSAGE ostvarili su relativno poboljšanje PR-AUC od 48,4% i 38,0%.

### Završno poređenje na testu 42–49

Prosjeci tri seeda (42, 123, 2026); standardne metrike računaju se nad 8.841 označenom transakcijom.

| Model | Eksperiment | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| XGBoost | 5 | 0,5634 | 0,8887 | 0,4730 | **0,6173** |
| MLP | 5 | 0,5500 | **0,9051** | 0,4641 | 0,6134 |
| GraphSAGE (2 sloja) | 5 | 0,5368 | 0,7952 | 0,4616 | 0,5840 |
| GraphSAGE (3 sloja) | 5 | 0,5352 | 0,7789 | 0,4542 | 0,5737 |
| GraphSAGE | 6 | 0,5359 | 0,7883 | 0,4657 | 0,5853 |
| HeteroGraphSAGE | 6 | 0,5359 | 0,7573 | 0,4649 | 0,5758 |
| RATH-FinTrace | 6 | **0,5832** | 0,7085 | **0,4755** | 0,5687 |

RATH-FinTrace ostvaruje najveći prosječni PR-AUC među prikazanim modelima, uz poboljšanje od 4,74 procentna poena u odnosu na homogenu referencu iz Eksperimenta 6. XGBoost zadržava najveći F1, a MLP najveći precision. Bolje rangiranje ne podrazumijeva poboljšanje svih klasifikacijskih metrika.

### Vremenska generalizacija

| Model | Eksperiment | PR-AUC, korak 42 | PR-AUC, koraci 43–49 |
|---|---:|---:|---:|
| XGBoost | 5 | 0,8966 | 0,0516 |
| MLP | 5 | 0,8868 | 0,0416 |
| GraphSAGE (2 sloja) | 5 | 0,8828 | 0,0358 |
| GraphSAGE (3 sloja) | 5 | 0,8912 | 0,0360 |
| GraphSAGE | 6 | 0,8822 | 0,0355 |
| HeteroGraphSAGE | 6 | 0,8687 | 0,0344 |
| RATH-FinTrace | 6 | 0,8897 | **0,0629** |

RATH poboljšava rangiranje kasnijih transakcija, ali pri validacijskom pragu u koracima 43–49 prosječno otkriva samo dvije od 169 poznatih illicit transakcija (recall 1,18%). Dodatno, među prvih 1.000 kandidata RATH-a iz kompletnog kasnog testnog perioda nema poznatih illicit transakcija. Unknown kandidati nisu potvrđeno licit, pa ovaj nalaz ukazuje na ograničenje evaluacije i rangiranja kompletnog grafa, a ne na dokaz da su svi kandidati pogrešni.

## Pokretanje

Preporučeno okruženje je Google Colab s GPU runtimeom za neuronske grafovske modele. Završna faza Eksperimenta 6 zahtijeva CUDA GPU. Kopirati ili klonirati repozitorij na Google Drive, povezati Drive i otvoriti korijen projekta koji sadrži `pyproject.toml`:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/fingraph-ai/FinGraph_AI_MPVI_Starter
%pip install -e ".[gnn]"
%pip install duckdb pytest
```

Prikazana putanja odgovara postavkama notebookova. Ako je repozitorij na drugom mjestu, prilagoditi `%cd` i sve definicije `PROJECT_ROOT` u notebookovima. Osnovne zavisnosti definisane su u `pyproject.toml`, dok se DuckDB (analiza Actors podataka) i pytest (testovi) instaliraju dodatno.

Osnovne komande iz korijena projekta:

```bash
python -m fingraph.audit --data-dir data/raw
python -m fingraph.baseline --data-dir data/raw
python -m fingraph.gnn --data-dir data/raw --epochs 60 --hidden-dim 64
python -m fingraph.mlp --data-dir data/raw
```

Za reprodukciju eksperimenata pokrenuti odgovarajuće notebookove redom. Eksperimenti 4 i 5 imaju detaljne upute u zasebnim README dokumentima.

### Eksperiment 6

Pokrenuti [Actors audit](notebooks/05_phase06_actors_audit.ipynb), a zatim [konstrukciju grafa, trening i evaluaciju](notebooks/05b_phase06_models_training_evaluation.ipynb). U drugom notebooku prvo izvršiti pripremu grafa i tehničke provjere, zatim probne i kompletne treninge, pa tuning, ablaciju memorije, dodatne seedove i završni test. Završne faze zahtijevaju kompletne rezultate i `best.pt` checkpointove sva tri početna modela sa seedom 42. Nastavak nedovršenog treninga moguć je iz `last.pt` uz kompatibilnu konfiguraciju, podatke i okruženje.

Više detalja: [README Eksperimenta 6](docs/README_EXPERIMENT_06.md).

### Izlazni direktoriji

| Direktorij | Sadržaj |
|---|---|
| `outputs/xgboost/`, `outputs/graphsage/`, `outputs/mlp_v1/` | Početni rezultati |
| `outputs/eda/`, `outputs/phase02/` | EDA i vremenske evaluacije |
| `outputs/phase04_diagnostics/` | Dijagnostika i hronološke podjele |
| `outputs/phase05/` | Ablacije, predobrada i tuning |
| `outputs/phase05/phaseC_final_test/` | Završni test Eksperimenta 5 |
| `outputs/phase06/audit/`, `outputs/phase06/audit_detailed/` | Analiza Actors podataka |
| `outputs/phase06/graph_and_models/` | Tehnička validacija grafova i modela |
| `outputs/phase06/training/` | Trening i checkpointi |
| `outputs/phase06/final_C6_C9/` | Završna optimizacija, ablacija i evaluacija |
| `outputs/phase06/final_C6_C9/exp07_exports/` | Grafovi, skorovi, embeddings i checkpointi za Eksperiment 7 |
| `outputs/phase07/` | Eksperiment 7: audit, baseline, zaključani protokol i finalni rezultati |

Veliki checkpointi, `.npz` reprezentacije i sirovi podaci ostaju na Driveu; ne uključuju se u Git repozitorij. Izlazni direktoriji predstavljaju lokalne rezultate izvršavanja.

## Testovi

```bash
python -m unittest discover -s tests -v
python -m pytest -q tests/test_phase06_audit.py tests/test_phase06_models.py tests/test_phase06_training.py tests/test_phase06_final.py
python -m pytest -q tests/test_phase07.py   # zahtijeva .[network]
```

Testovi pokrivaju integritet podataka, oznake, hronološke podjele, poravnanje predikcija, osnovni trening i evaluaciju na sintetičkim podacima, vremensku konzistentnost snapshotova, ablaciju memorije i izvoz reprezentacija.

### Eksperiment 7

Pokrenuti [notebook za Eksperiment 7](notebooks/06_phase07_network_discovery.ipynb) redom (faze A–D). Potrebni su samo izvezeni podaci iz Eksperimenta 6 (`exp07_exports`), instalacija `pip install -e ".[network]"` i nije potreban GPU. Više detalja: [README Eksperimenta 7](docs/README_EXPERIMENT_07.md).

## Daljnji rad

Najzanimljiviji trag iz Eksperimenta 7 je zapažanje da strukturno grupisanje u koracima 43–49 pronalazi illicit transakcije koje rangiranje po skoru ne vidi. Nastavak može provjeriti taj nalaz na više seedova i modela, dopustiti proširenje preko adresa u ranije korake uz uračunavanje konteksta u budžet te ispitati polunadzirano korištenje unknown transakcija. Elliptic++ ne pruža potvrđene granice kriminalnih mreža, pa se pronađene povezane aktivnosti ne mogu smatrati dokazom kriminala, a vremenska dostupnost svih anonimnih transakcijskih karakteristika nije nezavisno potvrđena.

## Reference

- [Elliptic++ — dataset i izvorni kod](https://github.com/git-disl/EllipticPlusPlus)
- [Elmougy i Liu (2023), Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics](https://doi.org/10.1145/3580305.3599803)
- [Weber et al. (2019), Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591)
