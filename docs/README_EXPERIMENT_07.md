# Eksperiment 7 — Otkrivanje i rangiranje povezanih visokorizičnih podgrafova

[← Globalni README](../README.md)

## Cilj

Ispitati da li kombinovanje individualnih skorova rizika, naučenih reprezentacija i grafovskih relacija (direktne veze između transakcija i zajedničke adrese) povećava broj poznatih illicit transakcija obuhvaćenih pri **jednakom budžetu pregleda**, u odnosu na rangiranje pojedinačnih transakcija. Posebno se ispituje da li mrežni pristup može ublažiti slabu detekciju u koracima 43–49 i da li bolje rekonstruiše kontrolisane strukturne obrasce (lanac, fan-in, fan-out, ciklus).

Eksperiment **ne trenira nijedan model**. Koristi izvezene skorove, 64-dimenzionalne reprezentacije i grafove (seed 42) iz Eksperimenta 6.

## Ulazni podaci

Izvoz iz Eksperimenta 6 (`outputs/phase06/final_C6_C9/exp07_exports/`): 49 grafovskih snapshotova (`tt`, `inp`, `out` s lokalnim indeksima), po model (GraphSAGE, HeteroGraphSAGE, RATH-Temporal) logiti, skorovi i embeddings po koraku, `all_scores.csv`, oznake za evaluaciju, `best.pt` i `manifest.json`. Oznake se čitaju isključivo u evaluacijskom koraku, nakon što su kandidati zamrznuti. Unknown transakcije nisu licit i nikada se ne računaju kao lažno pozitivne.

## Metode

Sve metode rade s istim budžetom B ∈ {100, 500, 1000} jedinstvenih pregledanih transakcija. Rangiranje je po **logitu** (ne po zasićenom sigmoid skoru), uz determinističko razrješavanje izjednačenja po `tx_global`.

| Metoda | Opis |
|---|---|
| **Score-only (global)** | Top-B transakcija po logitu iz cijelog perioda. Jedan zajednički skup. |
| **Score-only (per step)** | Budžet podijeljen po koracima (minimum 5 po koraku, ostatak proporcionalno broju transakcija u koraku), top po logitu unutar koraka. |
| **Leiden** | Standardna detekcija zajednica (modularity, igraph) nad projekcijom jednog koraka: TT veze (težina 1) i zajedničke adrese (težina 1/(d−1)); adrese s više od 30 transakcija se preskaču (kontrola hubova). Smjer i ulogu input/output projekcija gubi. Zajednice se rangiraju prema srednjoj vrijednosti pet najviših logita (praznine popunjene medijanom koraka), a posljednja zajednica se skraćuje po logitu. |
| **FinTrace risk-aware discovery** | Seedovi su transakcije s najvišim logitom po koraku (broj seedova = ⌈seed_fraction · budžet koraka⌉). Seed koji je već unutar ranijeg podgrafa preskače se. Podgraf raste najboljim-prvo proširivanjem preko direktnih TT veza i preko zajedničkih adresa (TX→adresa→TX), najviše 2 koraka (hop = jedan TX-to-TX prelaz), najviše 50 kandidata po proširenom čvoru, svaka transakcija u najviše jednom podgrafu. Prioritet kandidata: `w_risk · percentil rizika + w_sim · (cos sličnost embeddinga sa seedom + 1)/2 + w_link · bonus veze` (direktna TT = 1,0; samo zajednička adresa = 0,5). Podgrafovi se rangiraju mrežnim skorom (prosjek tri najviša logita člana, popunjeno medijanom, pa veličina sama ne pobjeđuje); manjak do budžeta popunjava se sljedećim transakcijama po logitu i označava `source = fill`. |

Ekspanzija ostaje unutar jednog koraka (TT veze ne prelaze korake), pa nema konteksta iz ranijih koraka (`earlier_context_share = 0`), a vremenska blizina bi bila konstantna i izostavljena je iz formule. Obilazak je neusmjeren; obrnuti obilazak nije dokaz obrnutog toka novca. Originalne usmjerene relacije i uloge (input/output) čuvaju se u izlaznim tabelama i vizuelizaciji.

## Protokol

| Faza | Šta je urađeno | Izlaz |
|---|---|---|
| **A** | Audit izvoza (bez treniranja): 36 provjera | `phase07_A_export_audit.zip` |
| **B** | Score-only i Leiden na razvojnim koracima 35–41 | `outputs/phase07/B_baselines/` |
| **C** | Četiri unaprijed registrovane FinTrace konfiguracije na 35–41, pravilo izbora određeno prije evaluacije, zaključavanje | `outputs/phase07/C_fintrace/locked_protocol.json` |
| **D** | Jedna finalna evaluacija na 42–49, 42 i 43–49 zasebno; sintetički test; tabele i vizuelizacija | `phase07_final_results.zip` |

Za svaki ciljni period (42–49, 42, 43–49) selekcija se gradi **zasebno** s budžetom koji pripada tom periodu. Selekcije se spremaju prije učitavanja oznaka testnog skupa. Nakon pregleda testnih rezultata nisu mijenjani parametri.

### Audit izvoza (faza A)

Sve 36 provjere su prošle: 203.769 transakcija i 822.942 adrese, ukupno 234.355 / 477.117 / 837.124 veza, 965 transakcija bez Actors veza, `prefix_check = passed`, SHA-256 checkpointa se poklapa s manifestom, poravnanje graf/embedding i 64 dimenzije, sve vrijednosti konačne, `all_scores.csv` jednak NPZ datotekama. Regresijska provjera: testni AP RATH-a (seed 42) iznosi 0,578133, jednako kao u Eksperimentu 6. Isti postupak daje 0,5398 (GraphSAGE) i 0,5650 (HeteroGraphSAGE) za seed 42; prosjeci tri seeda u Eksperimentu 6 su zasebne vrijednosti.

### Razvoj i zaključavanje (faze B i C)

Na koracima 35–41 (675 poznatih illicit, osnovna stopa među označenim 8,6%), RATH, poznato illicit pri B = 100 / 500 / 1000:

| Metoda | 100 | 500 | 1000 |
|---|---:|---:|---:|
| Score-only (global) | 60 | 236 | 400 |
| Score-only (per step) | 47 | 204 | 370 |
| Leiden | 49 | 135 | 187 |
| FinTrace F3 (izabrana) | 49 | 205 | 329 |

Četiri konfiguracije (F1–F4) razlikuju se u veličini podgrafa (5 ili 10), udjelu seedova (20% ili 10%) i težinama prioriteta. Pravilo izbora, upisano u `configs.json` prije evaluacije: najveći ukupan broj poznatih illicit kroz tri budžeta na koracima 35–41. Zbirovi: F1 545, F2 573, **F3 583**, F4 552, pa je zaključana konfiguracija F3 (`seed_fraction` 0,2; `max_size` 10; težine rizik/sličnost/veza = 0,3/0,5/0,2). Razlike među konfiguracijama su male (≈7%) i ne treba ih pretjerano tumačiti. Koraci 35–41 su razdoblje u kojem su skorovi jaki (i dio su selekcije checkpointa), pa ova faza provjerava ispravnost metode, ne njenu korist u kasnijem periodu.

## Rezultati na testu 42–49 (RATH, seed 42)

Poznato illicit među pregledanim transakcijama (nepoznate nisu računate kao greške):

| Period (poznatih illicit) | Metoda | B = 100 | B = 500 | B = 1000 |
|---|---|---:|---:|---:|
| 42–49 (408) | Score-only (global) | 49 | 153 | 187 |
| | Score-only (per step) | 8 | 54 | 106 |
| | Leiden | 12 | 52 | 67 |
| | FinTrace F3 | 9 | 62 | 109 |
| 42 (239) | Score-only | 57 | 188 | 197 |
| | Leiden | 44 | 56 | 132 |
| | FinTrace F3 | 64 | 164 | 193 |
| 43–49 (169) | Score-only (global i per step) | 0 | 0 | 0 |
| | Leiden | 0 | 11 | 32 |
| | FinTrace F3 | 0 | 0 | 5 |

Za orijentaciju: slučajan izbor B transakcija iz perioda 43–49 (29.684 transakcija, 169 poznatih illicit) u prosjeku daje oko 0,6 / 2,8 / 5,7 poznatih illicit za B = 100 / 500 / 1000.

### Nalazi

1. **FinTrace ne nadmašuje score-only pri jednakom budžetu.** Naspram score-only po koracima (jednaka raspodjela budžeta) razlika u periodu 42–49 je mala (+1, +8, +3), a broj jedinstvenih dodatnih illicit transakcija je sličan u oba smjera (pri B = 500: 21 samo FinTrace, 13 samo baseline). Jedan seed, bez testa značajnosti: tumačiti kao izjednačenost. Naspram globalnog score-only FinTrace je jasno slabiji, ali globalna lista pri B = 500 svih svojih 153 poznatih illicit ima u koraku 42, a kada se budžet troši samo na korake 43–49 ne otkriva ništa, pa ne pokazuje sposobnost kasnije detekcije. Za GraphSAGE i HeteroGraphSAGE FinTrace nije bolji ni od score-only po koracima (6 / 43 / 97 naspram 12 / 53 / 97, odnosno 9 / 51 / 81 naspram 11 / 62 / 113).
2. **FinTrace ne rješava korake 43–49.** Poznato illicit pri B = 1000 (5) je na nivou slučajnog izbora (≈5,7). Rangiranje po skoru, kao i u Eksperimentu 6, ne daje nijednu poznatu illicit transakciju u prvih 1000 kasnog perioda; prvih 100 su sve unknown.
3. **Strukturna referenca (Leiden) je jedini pristup sa signalom u kasnom periodu** (11 pri B = 500, 32 pri B = 1000, odnosno ≈4× i ≈5,6× slučajno očekivanje, uz 81 i 177 poznatih licit u listi). Ovo je istraživački nalaz, ne potvrda: temelji se na malom broju transakcija, nije konzistentan kroz modele (GraphSAGE 0, HeteroGraphSAGE 12, RATH 32 pri B = 1000), a Leiden je bio najslabiji na razvojnim koracima i lošiji od score-only u koraku 42.
4. **FinTrace pri većim budžetima uvlači više poznatih licit transakcija** (npr. 49 pri B = 500 u periodu 42–49, naspram 0–4 kod score-only).
5. **Dijagnostika (samo označene transakcije, nije realan postupak):** rangiranje po RATH logitu ograničeno na označene transakcije perioda 43–49 daje 2 / 30 / 75 poznatih illicit pri B = 100 / 500 / 1000 (osnovna stopa 2,5%, oko 3× iznad slučajnog pri B = 1000). Skor, dakle, nosi signal među označenim kasnim transakcijama; rangiranje cijelog grafa kvare unknown transakcije s najvišim skorovima. Da li su one neotkriveni illicit ili posljedica distribucijskog pomaka, ne može se utvrditi bez oznaka.

Potpuni rezultati za GraphSAGE i HeteroGraphSAGE (sve četiri metode, svi periodi i pojedinačni koraci) nalaze se u `budget_metrics.csv`. Izvedba modela bitno ne mijenja zaključak da mrežno proširenje ne donosi dosljednu korist u odnosu na score-only.

## Sintetički strukturni benchmark

Odvojen od Elliptic++ i bez treniranja. U slučajnu rijetku pozadinu (3.000 čvorova) umetnuto je po tri motiva svakog tipa (lanac, fan-in, fan-out, ciklus; 8 čvorova), članovima je podignut logit (udio članova sa signalom 0,3 / 0,6 / 1,0), uz opcioni šum (veze motiva prema pozadini). Svi embeddings su identični, pa je član sličnosti u FinTrace formuli konstantan; ne izmišljaju se naučeni vektori. Budžet je 1,5 × broj čvorova motiva, 5 ponavljanja po postavci. Kandidatne grupe su povezane komponente izabranih čvorova (isti kriterij za sve metode); svaki motiv se poredi s najboljom komponentom po IoU; motiv je "pronađen" ako je ≥ 80% čvorova izabrano.

| Signal / šum veza | Metoda | Stopa pronalaska motiva | IoU | Suvišni čvorovi |
|---|---|---:|---:|---:|
| 1,0 / bez | Score-only | 0,08 | 0,44 | 0 |
| | Leiden | 0,68 | 0,68 | 0 |
| | FinTrace | 0,67 | 0,83 | 0 |
| 1,0 / 0,3 | Score-only | 0,08 | 0,44 | 0,05 |
| | Leiden | 0,20 | 0,11 | 67,5 |
| | FinTrace | 0,62 | 0,61 | 5,5 |
| 0,6 / bez | Score-only | 0,00 | 0,25 | 0 |
| | Leiden | 0,15 | 0,15 | 0 |
| | FinTrace | 0,47 | 0,68 | 0 |
| 0,3 / bez | Score-only | 0,00 | 0,13 | 0 |
| | Leiden | 0,00 | 0,00 | — |
| | FinTrace | 0,20 | 0,24 | 0 |

FinTrace rekonstruiše poznate strukture bolje od rangiranja po skoru svugdje gdje postoji signal, a uz šum veza znatno bolje od Leidena (Leidenove grupe sadrže u prosjeku ≈70 suvišnih čvorova). Pri slabom signalu (30% članova) sve metode uglavnom ne uspijevaju. Motivi su po konstrukciji zasnovani na susjedstvu, što favorizuje metode koje prate veze, a rezultat se ne smije tumačiti kao dokaz o stvarnim kriminalnim obrascima.

## Pokretanje i implementacija

Okruženje je Google Colab (GPU nije potreban). Veza prema notebooku i modulima:

```python
from google.colab import drive
drive.mount("/content/drive")
# Korijenski direktorij projekta na Driveu (prečica ako je folder dijeljen):
# /content/drive/MyDrive/FinGraph_AI_MPVI_Starter
%pip install -e ".[network]" pytest matplotlib
```

Notebook [`06_phase07_network_discovery.ipynb`](../notebooks/06_phase07_network_discovery.ipynb) izvršava faze A → D redom (Drive mount i kloniranje, audit, baseline, FinTrace razvoj i zaključavanje, finalna evaluacija). Eksperiment koristi samo izvezene datoteke iz Eksperimenta 6; ne zahtijeva sirove CSV datoteke ni CUDA.

| Modul u `src/fingraph/` | Namjena |
|---|---|
| `network_data.py` | Loader izvoza, mapiranje lokalnih u globalne indekse, audit i ZIP izvještaj |
| `network_discovery.py` | Score-only, alokacija budžeta, projekcija koraka i Leiden |
| `network_fintrace.py` | FinTrace risk-aware ekspanzija i selekcija |
| `network_evaluation.py` | Metrike pod budžetom (jedino mjesto gdje se koriste oznake) |
| `network_synthetic.py` | Sintetički strukturni benchmark |
| `network_report.py` | Tabele članova i veza (uz očuvan smjer i ulogu) i vizuelizacija |

```bash
python -m pytest -q tests/test_phase07.py
```

Testovi pokrivaju mapiranje lokalnih/globalnih indeksa i smjer, audit (hash, granice indeksa, poravnanje, nekonačne vrijednosti, nedostajuće datoteke), budžet i jedinstvene transakcije, determinizam, hub kontrolu, ograničenje broja hopova, preskakanje seedova, unknown u evaluaciji, popunjavanje budžeta i sintetički oporavak motiva.

## Izlazni podaci

`outputs/phase07/` na Driveu:

- `A_audit/` — `phase07_A_export_audit.zip`.
- `B_baselines/` — `config.json`, `selections.csv`, `budget_metrics.csv`, `leiden_partition_stats.csv`.
- `C_fintrace/` — `configs.json`, `selections_C.csv`, `dev_comparison.csv`, `locked_protocol.json`.
- `D_final/` — `locked_protocol_used.json`, `selections_D.csv` (rangirane liste za reprodukciju), `budget_metrics.csv`, `extra_unique_illicit.csv`, `diagnostic_labeled_only.csv`, `synthetic_metrics.csv`, `candidate_networks.csv`, `network_members.csv`, `network_edges.csv`, `network_panels.png`, `runtime.csv`, `final_summary.json`; sve u `phase07_final_results.zip`.

## Vizuelizacija

`network_panels.png` prikazuje mreže odabrane fiksnim pravilom, ne po uspješnosti: dvije s najvišim mrežnim skorom, medijalna, ona s najnižim skorom, ona s najviše poznatih illicit i neuspješni slučaj (samo poznate licit). Oblik i boja označavaju oznaku (illicit romb, licit krug, unknown kvadrat); adrese su trouglovi; ispunjena strelica je TX→TX veza, isprekidana je ulazna/izlazna uloga adrese. Mreža s najvišim skorom (korak 42) sastoji se uglavnom od poznatih illicit transakcija oko zajedničke adrese. Mreže srednjeg i najnižeg skora (koraci 46 i 48) sadrže samo unknown transakcije, pa se ne mogu ocijeniti. Samo 8 od 79 mreža sadrži bar jednu poznatu illicit transakciju, a 30 sadrži poznate licit bez ijedne illicit.

## Ograničenja

- Test 42–49 je već analiziran: retrospektivni benchmark, ne nezavisna provjera. Rezultati dolaze iz jednog seeda (42); nema testa statističke značajnosti, a razlike od nekoliko transakcija nisu pouzdane.
- Oznake transakcija nisu dokaz da povezane aktivnosti pripadaju istoj kriminalnoj mreži. Mjeri se proxy (broj poznatih illicit u izabranom skupu), ne tačnost rekonstrukcije mreže. Veliki udio rezultata (unknown) ostaje neprocjenjiv.
- FinTrace ekspanzija ostaje unutar jednog koraka i ne koristi vezu preko adresa prema ranijim koracima; to je moguće proširenje (uz uračunavanje konteksta u budžet).
- Konfiguracija je izabrana na koracima 35–41 gdje su skorovi jaki, pa ti koraci ne pokazuju korist u kasnijem periodu. Razlike među četiri konfiguracije su male.
- Leiden projekcija odbacuje smjer i ulogu; nalaz o kasnom periodu je istraživački i ovisan o modelu.
- Sintetički motivi favorizuju metode koje prate susjedstvo, a embedding član je neaktivan. Povezanost i sličnost embeddinga nisu dokaz prijenosa iznosa, identiteta osobe ili pranja novca.
- Vremenska dostupnost svih anonimnih transakcijskih karakteristika nije nezavisno potvrđena.

## Moguć nastavak

Najzanimljiviji istraživački trag je zapažanje da strukturno grupisanje u kasnom periodu pronalazi illicit transakcije koje rangiranje po skoru ne vidi. Nastavak bi mogao provjeriti taj nalaz na više seedova i modela, kombinovati strukturne grupe s rizikom na drugačiji način, dopustiti ekspanziju preko adresa u ranije korake uz računanje konteksta u budžet, te ispitati nenadzirano ili polunadzirano korištenje unknown transakcija.
