# Eksperiment 6 — Heterogeni i temporalni grafovi

[← Globalni README](../README.md)

## Cilj

Ispitati može li uključivanje Bitcoin adresa, grupnih transakcijskih interakcija i vremenskog konteksta unaprijediti detekciju nezakonitih transakcija, posebno u koracima 43–49, gdje su prethodni modeli imali slabe rezultate. Eksperiment predstavlja pripremu za otkrivanje povezanih visokorizičnih mreža u Eksperimentu 7.

## Podaci i grafovska reprezentacija

Koriste se Transactions i Actors dijelovi [Elliptic++ dataseta](https://github.com/git-disl/EllipticPlusPlus): 203.769 transakcija, 822.942 jedinstvene Bitcoin adrese, 234.355 transaction–transaction, 477.117 address–transaction i 837.124 transaction–address veza.

Audit je pokazao da originalna karakteristika `num_timesteps_appeared_in` sadrži informacije iz budućih koraka. Zato su svih 55 originalnih adresnih karakteristika i klasne oznake adresa isključene iz ulaza modela. Adrese se predstavljaju pomoću četiri strukturna pokazatelja trenutne aktivnosti, a temporalni model koristi i šest historijskih pokazatelja izvedenih isključivo iz prethodnih koraka.

Graf je organizovan u 49 snapshotova sa stabilnim identifikatorima transakcija i adresa. Ulazne i izlazne uloge adresa ostaju odvojene. Address–address veze nisu zasebno materijalizovane jer se mogu rekonstruisati iz incidencijskih relacija. Zadržane su sve transakcije, uključujući 965 bez adresnog konteksta. Unknown transakcije učestvuju u grafu, ali ne u nadziranoj funkciji gubitka.

## Modeli i protokol

| Model | Opis | Parametri |
|---|---|---:|
| M0 — GraphSAGE | Optimizovana homogena referenca iz Eksperimenta 5 | 23.618 |
| M1 — HeteroGraphSAGE | Transakcijski i adresni čvorovi, relacijski specifična agregacija | 70.209 |
| M2 — RATH-FinTrace (`RATH-Temporal`) | Role-Aware Temporal Hypergraph Transformer: pažnja, grupno modeliranje ulaznih/izlaznih adresa i GRU memorija | 179.137 |

Svi modeli koriste 182 transakcijske karakteristike, medijansku imputaciju i kvantilsku transformaciju prilagođenu trening podacima. Trening obuhvata korake 1–34, validacija 35–41, a test 42–49. Snapshotovi se obrađuju hronološki, uz akumulaciju gradijenata i jedno ažuriranje parametara po epohi. Memorija RATH-a resetuje se na početku epohe, a pri evaluaciji ponovo se formira zamrznutim težinama. Gradijenti se ne propagiraju kroz kompletnu vremensku historiju.

Osnovne postavke: hidden dimenzija 64, dropout 0,3, Adam, learning rate 0,001, weight decay 0,0001, maksimalno 120 epoha, early stopping patience 20 i ponderisani klasifikacijski gubitak. RATH koristi četiri attention glave i četiri sažimajuća vektora po adresnoj ulozi.

## Tok eksperimenta

- **Analiza i tehnička validacija:** audit podataka, konstrukcija grafa, provjera vremenske konzistentnosti, forward/backward testovi i probni trening od tri epohe.
- **Početno treniranje:** sva tri modela sa seedom 42.
- **C6 — tuning:** ispitani dropout 0,4, weight decay 0,001 i learning rate 0,0005, pojedinačno. Zadržana je početna konfiguracija prema validacijskom PR-AUC (0,9151).
- **C7 — ablacija:** RATH bez prenosa naučenih stanja, uz zadržane historijske pokazatelje i GRU blok. Testni PR-AUC s memorijom iznosi 0,5781, a bez nje 0,5758 (seed 42).
- **C8–C9 — stabilnost i test:** dodatni seedovi 123 i 2026 za sva tri glavna modela, fiksiranje checkpointa i završna evaluacija bez podešavanja na testu.

## Rezultati

Prosjek ± standardna devijacija kroz tri seeda (42, 123, 2026). Metrike se računaju nad poznato označenim transakcijama.

| Metrika | GraphSAGE | HeteroGraphSAGE | RATH-FinTrace |
|---|---:|---:|---:|
| Validacijski PR-AUC | 0,9075 ± 0,0044 | 0,9096 ± 0,0119 | **0,9197 ± 0,0042** |
| Testni PR-AUC | 0,5359 ± 0,0042 | 0,5359 ± 0,0387 | **0,5832 ± 0,0052** |
| Testni ROC-AUC | 0,8360 | 0,7822 | **0,8781** |
| Testni precision | **0,7883** | 0,7573 | 0,7085 |
| Testni recall | 0,4657 | 0,4649 | **0,4755** |
| Testni F1 | **0,5853** | 0,5758 | 0,5687 |
| PR-AUC, korak 42 | 0,8822 | 0,8687 | **0,8897** |
| PR-AUC, koraci 43–49 | 0,0355 | 0,0344 | **0,0629** |

RATH-FinTrace nadmašuje obje reference prema ukupnom testnom PR-AUC pri sva tri seeda. U odnosu na GraphSAGE ostvaruje poboljšanje od 4,74 procentna poena, ali ne i najbolji F1. Ablacija pokazuje mali i neujednačen doprinos memorije; poboljšanje se ne može pripisati samo GRU mehanizmu.

U koracima 43–49 rangiranje je poboljšano, ali recall ostaje oko 1,18%. Među 1.000 najviše rangiranih transakcija kompletnog kasnog testnog skupa RATH nema poznatih illicit primjera, iako dobro rangira označeni podskup. Unknown primjeri nisu potvrđeni negativni primjeri. Ovi nalazi motivišu korištenje mrežnog konteksta uz individualne skorove u Eksperimentu 7.

## Pokretanje i implementacija

Koristiti Google Colab s GPU runtimeom (CUDA je obavezna za završne faze). Kopirati ili klonirati repozitorij na Google Drive, povezati Drive i otvoriti korijen projekta:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/fingraph-ai/FinGraph_AI_MPVI_Starter
%pip install -e ".[gnn]"
%pip install duckdb pytest
```

Prikazana putanja odgovara postavkama notebookova. Ako je repozitorij na drugom mjestu, prilagoditi `%cd` i sve definicije `PROJECT_ROOT` u notebookovima. Osnovne zavisnosti definisane su u `pyproject.toml`, dok se DuckDB (analiza Actors podataka) i pytest (testovi) instaliraju dodatno.

Svih osam CSV datoteka (navedenih u [globalnom README-u](../README.md#priprema-podataka)) smjestiti u `data/raw/`. Pokrenuti notebookove redom:

1. [05_phase06_actors_audit.ipynb](../notebooks/05_phase06_actors_audit.ipynb) — audit, detaljna analiza Actors podataka i analiza prikladnosti za temporalni hipergraf.
2. [05b_phase06_models_training_evaluation.ipynb](../notebooks/05b_phase06_models_training_evaluation.ipynb) — priprema snapshotova, tehničke provjere i probni treninzi, kompletni treninzi sva tri modela sa seedom 42, zatim tuning, ablacija, dodatni seedovi i završni test.

Za reprodukciju od početka izvršiti ove faze redom. Ako su kompletni početni treninzi već sačuvani, pripremiti isto okruženje i razvojne snapshotove, provjeriti postojeće rezultate, pa nastaviti sa završnim fazama. Izbor RATH konfiguracije vrši se prema validaciji prije finalne evaluacije.

| Modul u `src/fingraph/` | Namjena |
|---|---|
| `hetero_data.py` | Audit i identifikatori Actors podataka |
| `hetero_temporal.py` | Snapshotovi, predobrada, historijski pokazatelji |
| `hetero_models.py` | Tri glavne arhitekture i kontrolna RATH varijanta |
| `hetero_training.py`, `hetero_evaluation.py` | Trening, checkpointi i evaluacija |
| `hetero_final.py` | C6–C9, završni izvještaji i izvoz za Eksperiment 7 |

```bash
python -m pytest -q tests/test_phase06_audit.py tests/test_phase06_models.py tests/test_phase06_training.py tests/test_phase06_final.py
```

Završne faze zahtijevaju kompletne rezultate i `best.pt` checkpointove sva tri modela sa seedom 42 iz `outputs/phase06/training/fold_C/seed_42/full/`. Oznaka `fold_C` je tehnička oznaka za trening 1–34 i validaciju 35–41. Nedovršeni treninzi mogu se nastaviti iz `last.pt` uz kompatibilne metapodatke, iste podatke i okruženje; postojeće rezultate ne treba brisati.

## Izlazni podaci

- `outputs/phase06/audit/` i `outputs/phase06/audit_detailed/` — audit i detaljna analiza.
- `outputs/phase06/graph_and_models/` — tehnička validacija grafova i modela.
- `outputs/phase06/training/` — konfiguracije, historije, predikcije i checkpointi.
- `outputs/phase06/final_C6_C9/` — `C6_tuning.csv`, `C6_choice.json`, `C7_ablation.csv`, `C8_validation_summary.csv` i `C9_locked_runs.json`; poddirektorij `C9/` sadrži `test_summary.csv`, `test_runs.csv`, `test_by_step.csv`, `test_history_groups.csv` i `test_rank_budgets.csv`.
- `outputs/phase06/final_C6_C9/exp07_exports/` — grafovski snapshotovi, stabilni identifikatori, skorovi i 64-dimenzionalne reprezentacije (seed 42), checkpointi i manifest. Adresne reprezentacije dostupne su za M1 i M2.

Veliki checkpointi i `.npz` reprezentacije ostaju na Driveu i ne uključuju se u Git repozitorij.

## Ograničenja i nastavak

Test 42–49 je već analizirani historijski benchmark, ne potpuno nezavisan test. Evaluacija se vrši na kraju vremenskog koraka, a potpuna vremenska dostupnost svih originalnih anonimnih transakcijskih karakteristika nije nezavisno potvrđena. Tri seeda ne predstavljaju tri nezavisna vremenska testa.

Eksperiment 7 koristi fiksirane reprezentacije i skorove za otkrivanje i rangiranje povezanih podgrafova, uz RATH-FinTrace kao glavni pristup i GraphSAGE/HeteroGraphSAGE kao reference. Trening reprezentacije nisu nezavisni evaluacijski primjeri. Budući da dataset nema potvrđene granice kriminalnih mreža, mrežna evaluacija mora razlikovati dostupne oznake transakcija od stvarnog članstva u kriminalnoj mreži.
