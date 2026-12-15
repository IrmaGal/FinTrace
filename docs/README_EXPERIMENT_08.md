# Eksperiment 8 — Učenje reprezentacije kandidatskih grupa transakcija

[← Globalni README](../README.md)

## Cilj

Eksperiment 7 je tražio povezane grupe visokorizičnih transakcija pri jednakom budžetu pregleda. Eksperiment 8 pita: **može li model koji gleda cijelu grupu (njenu strukturu i sastav) bolje procijeniti rizik grupe i pronaći više poznatih illicit transakcija nego jednostavno agregiranje skorova pojedinačnih transakcija?**

Ovo su istraživačka pitanja, ne potvrđene hipoteze. Eksperiment ne tvrdi da identifikuje stvarne kriminalne mreže. Povezanost transakcija, zajednička adresa ili visok skor nisu dokaz identiteta osobe niti krivičnog djela.

## Šta se razlikuje od plana (handoff) i zašto

Plan za Eksperiment 8 je pisan prije nego što su rezultati Eksperimenta 7 bili poznati. Odstupanja su svjesna i dokumentovana:

| Plan | Šta je urađeno | Razlog |
|---|---|---|
| FinTrace risk-aware kandidati | **Samo Leiden zajednice** na svih 49 koraka | FinTrace u Exp7 nije nadmašio score-only, a Leiden ne ovisi o skorovima (na koracima 1–34 su skorovi RATH-a učeni na tim oznakama). |
| S4 (FSA) i S5 (kontrastivni gubitak) | **Preskočeno** | Oko 100 pozitivnih grupa ne daje osnov da složen model nadmaši jednostavne; test ima samo 6 pozitivnih grupa. |
| P2 (novi bazni encoder na koracima 1–20) | **Nije rađeno** | Skup, a faza B je pokazala premalo podataka da bi se isplatilo. |
| Ulazi: TX karakteristike ili embeddingi | **Samo strukturni ulazi** (P1) | Vremenska dostupnost sirovih karakteristika nije potvrđena (`feature_provenance` nije rađen). |
| S3 = PyG SAGEConv | GraphSAGE u **običnom PyTorchu** (odvojeno prosjeci ulaznih i izlaznih susjeda) | Manje zavisnosti u Colabu; smjer TT veza ostaje sačuvan. |
| Granica 3–100 TX po grupi | **Bez gornje granice** (do 710 TX) | 60% transakcija je u grupama većim od 100; ništa nije odbačeno, rezultati se prikazuju po veličinskim pojasevima. |
| Sintetika iz Exp7 | **Nova sintetika** (samo zadatak A) | Exp7 generator ima nemoguć ciklus transakcija i simetrizuje veze (gubi smjer). |

## Protokol

| Faza | Šta je urađeno | Izlaz |
|---|---|---|
| **A** | Provjera da su izvoz iz Exp6 i izlazi Exp7 prisutni i nepromijenjeni; Leiden iz Exp7 se ponavlja; brojevi oznaka po periodima | `phase08_A_input_audit.zip` |
| **B1** | Leiden na svih 49 koraka (postavke iz Exp7), 2.559 grupa od ≥3 TX | `phase08_B1_candidates.zip` |
| **B2** | Preklapanje adresa, skoro-duplikati, pomoćne oznake, izbor pravila, go/no-go; zaključavanje pravila i **jedno** brojanje na testu | `phase08_B2_analysis.zip`, `phase08_B2_final.zip` |
| **C1** | Strukturne osobine grupa, čvorova i veza (bez oznaka i skorova) | `phase08_C1_features.zip` |
| **C2** | Modeli na koracima 1–41, vremenska unakrsna provjera, bootstrap | `phase08_C_baselines.zip` |
| **E** | Zaključavanje, trening na 1–41, jedna finalna evaluacija na 42–49 | `phase08_E_final_results.zip` |
| **F** | Mala kontrolisana sintetika | `phase08_F_synthetic.zip` |

Redoslijed u fazi E nameće sam kod: prvo se upiše `locked_protocol.json`, zatim se modeli treniraju i ocjene test grupa spreme na disk, i tek tada se čitaju test oznake. Završena evaluacija se ne može ponoviti.

## Kandidatske grupe

Leiden (modularity, rezolucija 1, seed 42, projekcija jednog koraka: TT veze plus zajedničke adrese sa težinom 1/(d−1), hub adrese preko 30 TX preskočene) je pušten na svih 49 koraka. Faza A je potvrdila da se projekcija grafa (broj TX, veza i preskočenih hub adresa) na koracima 35–41 tačno poklapa s Exp7.

| Split | Grupe (≥3 TX) | Od toga > 100 TX |
|---|---:|---:|
| train (1–34) | 1.690 | 459 |
| val (35–41) | 441 | 102 |
| test (42–49) | 428 | 123 |

Singletona praktično nema (jedna grupa od 2 TX u koraku 22). Najveća zajednica ima 710 TX, a oko 60% transakcija je u grupama većim od 100. Kandidatski skup pokriva **sve** transakcije test perioda (36.824), pa je „candidate ceiling" 100% (408/408 poznatih illicit u 42–49).

Preklapanje adresa među splitovima je malo: 3,7% adresa validacije se pojavljuje u treningu, a 4,9% adresa testa u train+val. Skoro-duplikata (Jaccard adresa ≥ 0,8) nema.

## Pomoćne oznake (proxy)

Za grupu nema „prave" oznake mreže. Iz poznatih oznaka članova se izvodi **pomoćna oznaka**: I = poznato illicit, L = poznato licit, U = unknown, K = I + L, c = K/(I+L+U), r = I/K. Unknown se nikada ne računa kao licit.

Testirano je 16 pravila (K ∈ {3,5}, c ∈ {0,25; 0,5}, I ≥ {1,2}, r ∈ {0,2; 0,3}) isključivo na koracima 1–41. Kriterij izbora je određen unaprijed: najstrože pravilo koje daje bar 30 pozitivnih i 30 negativnih grupa u treningu i 10 u validaciji. Izabrano je **`K5_c25_I2_r30`**: pozitivna grupa ima bar 5 poznatih TX, poznato je bar 25% grupe, među poznatima su bar 2 illicit i bar 30% poznatih je illicit; negativna ima bar 5 poznatih TX i nijedna nije illicit.

| Split | pozitivne | negativne | mixed | insufficient |
|---|---:|---:|---:|---:|
| train | 85 | 277 | 113 | 1.215 |
| val | 16 | 88 | 53 | 284 |
| test, korak 42 | 3 | 7 | 13 | 40 |
| test, koraci 43–49 | 3 | 97 | 10 | 255 |

Oko 72% trening grupa je „insufficient" jer je označeno samo ~22% transakcija. Test je prebrojan tek nakon zaključavanja pravila (`proxy_rule_locked.json`), jednom, bez prava izmjene. **Test ima samo 6 pozitivnih grupa**, pa AP na testu ne podržava nikakvo poređenje modela.

Provjera da veličina ne objašnjava oznaku: u treningu je AUC veličine 0,49 (broj adresa 0,43), u validaciji 0,72 (0,76), pa veza veličine i oznake nije stabilna i modeli se uvijek porede s kontrolom veličine.

## Ulazi i modeli

Ulazi su 27 strukturnih osobina grupe (broj TX i adresa, unutrašnje i vanjske TT veze, gustina, ulazni i izlazni stepeni, udio grananja i spajanja, povezane komponente, zajedničke i hub adrese, udio adresa viđenih u ranijim koracima i dr.). Korak nije ulaz. Osobine ne koriste oznake ni skorove.

| Model | Opis |
|---|---|
| Kontrola veličine | Logistička regresija na broju TX i adresa |
| **S0** | Bez učenja: prosjek tri najveća RATH logita u grupi (skorovi su učeni na koracima ≤34, pa je S0 pristrasan van validacije) |
| **S1** | XGBoost (350 stabala, dubina 4, lr 0,05) na 27 osobina |
| S1 bez historije | Isto, bez udjela ranije viđenih adresa |
| **S2** | MLP (64–32) na istim osobinama |
| **S3** | GraphSAGE (2 sloja, 64 jedinice, mean i max čitanje) na stvarnom grafu TX→TX grupe plus veličina grupe |

Neuronski modeli se treniraju s tri seeda (42, 123, 2026) i prosjekom vjerovatnoća; rano zaustavljanje koristi najnovije korake trening skupa. Ništa nije optimizovano (postavke su iz plana).

## Rezultati na pomoćnom zadatku (koraci 1–41)

AP po grupama; slučajan izbor daje prevalenciju. Interval je bootstrap (1000 ponavljanja).

| Evaluacija | Preval. | Kontrola veličine | S0 | S1 | S2 | S3 |
|---|---:|---:|---:|---:|---:|---:|
| Validacija 35–41 (16 poz.) | 0,154 | 0,105 | **0,927**¹ | 0,494 | 0,519 | 0,556 |
| Vremenski „pooled" (92 poz.) | 0,273 | 0,265 | 0,900² | 0,551 | 0,509 | 0,575 |

¹ Koraci 35–41 su korišteni za izbor checkpointa u Exp6. ² Pristrasno: RATH je na koracima ≤34 učio.

Razlika AP naspram kontrole veličine u „pooled" evaluaciji: S1 +0,28 [0,18; 0,37], S2 +0,25 [0,16; 0,34], S3 +0,31 [0,21; 0,41]. Na validaciji su razlike +0,40, +0,43 i +0,46. Intervali ni u jednom krugu ne dodiruju nulu. S1, S2 i S3 se međusobno **ne mogu razlikovati** (intervali AP se potpuno preklapaju; S3 je brojčano najbolji u svih pet evaluacija). S1 bez historije adresa je slabiji na validaciji (0,34), a jednak u „pooled" evaluaciji (0,54), pa doprinos historije nije pouzdan.

S0 je daleko iznad modela koji vide samo strukturu. To poređenje nije pošteno: pomoćna oznaka je pozitivna kad grupa ima bar 2 poznate illicit TX, a RATH je učen upravo na takvim oznakama, pa S0 gotovo „čita" oznaku.

## Rezultati na testu (koraci 42–49): poznate illicit TX u budžetu

Budžet B = 100 / 500 / 1000 jedinstvenih transakcija; cijele grupe po rangu modela, posljednja skraćena; unutar grupe TX po RATH logitu. Nepoznate transakcije nisu ni pogodak ni greška. „Nasumično" je prosjek 200 nasumičnih poredaka grupa; „očekivano" je B × udio illicit.

| Period (poznatih illicit) | Metoda | B = 100 | B = 500 | B = 1000 |
|---|---|---:|---:|---:|
| **42–49 (408)** | Score-only (global) | 49 | 153 | 187 |
| | Score-only (po koraku) | 8 | 54 | 106 |
| | Grupe po S0 | 4 | 38 | 71 |
| | Grupe po S1 | 0 | 3 | 11 |
| | Grupe po S2 | 0 | 0 | 0 |
| | Grupe po S3 | 58 | 117 | 128 |
| | Grupe po kontroli veličine | 0 | 0 | 0 |
| | Nasumične grupe | 1,3 | 5,1 | 10,3 |
| | Očekivano (nasumične TX) | 1,1 | 5,5 | 11,1 |
| **42 (239)** | Score-only | 57 | 188 | 197 |
| | Grupe po S0 | 4 | 38 | 71 |
| | Grupe po S1 | 7 | 65 | 76 |
| | Grupe po S2 | 4 | 12 | 60 |
| | Grupe po S3 | 58 | 117 | 147 |
| | Grupe po kontroli veličine | 4 | 67 | 87 |
| | Nasumične grupe | 4,2 | 17,0 | 31,8 |
| **43–49 (169)** | Score-only (global i po koraku) | 0 | 0 | 0 |
| | Grupe po S0 | 1 | 1 | 1 |
| | Grupe po S1 | 0 | 3 | 5 |
| | Grupe po S2 | 0 | 0 | 0 |
| | Grupe po S3 | 0 | 0 | 4 |
| | Nasumične grupe | 0,7 | 2,6 | 5,2 |
| | Očekivano (nasumične TX) | 0,6 | 2,8 | 5,7 |

Reprodukcija score-only brojeva iz Eksperimenta 7 je tačna (49 / 153 / 187, 8 / 54 / 106, 57 / 188 / 197, 0 / 0 / 0), što potvrđuje ispravnost mjerenja.

### Nalazi

1. **Naučeni modeli grupa ne donose korist iznad score-only.** S3 izgleda dobro u 42–49 (58 / 117 / 128 naspram 8 / 54 / 106 po koraku), ali cijeli budžet troši na jednu veliku grupu iz koraka 42. U samom koraku 42 score-only je jednak S3 pri B = 100 (57 naspram 58), a bolji pri 500 i 1000 (188 naspram 117, 197 naspram 147). Naspram globalnog score-only S3 pobjeđuje samo pri B = 100. Pogoci dolaze iz redoslijeda unutar grupe po RATH logitu, ne iz strukture.
2. **Kasni period 43–49 ostaje nerješen.** Sve metode su na nivou slučajnog izbora (najviše 5 pogodaka pri B = 1000, očekivano 5,7).
3. **Signal Leidena iz Eksperimenta 7 nije reproduciran.** U Exp7 je Leiden imao 11 / 32 pogotka pri B = 500 / 1000 u 43–49, a ovdje S0 nad istim grupama ima 1 / 1. Moguće objašnjenje (nije provjereno, jer bi zahtijevalo naknadnu izmjenu protokola na testu) je razlika u rangiranju: Exp7 je birao najbolju zajednicu **po koraku** s prosjekom top-5, a ovdje se grupe rangiraju globalno s top-3. Raniji kasni signal treba smatrati osjetljivim na način rangiranja.
4. **Pomoćne oznake na testu (opisno).** Za korak 42 S0 stavlja tri pozitivne grupe na mjesta 3, 8 i 15 od 63, a S3 na 2, 5 i 37. U 43–49 su svi modeli oko slučajnog (npr. S0: 20, 195 i 271 od 365).

## Sintetički test

Odvojen od Elliptic++ i od svih stvarnih oznaka. Četiri **usmjerena aciklična** obrasca (lanac, fan-in, fan-out, „dijamant" koji se grana pa spaja) umetnuta su u šumovite grupe (dodatne TX, odbačene i dodatne veze). Veličine i šum su jednako raspoređeni po klasama, pa veličina sama ne rješava zadatak; train, validacija i test koriste različite seedove generatora, a „veliki" test koristi veličine 21–40 koje se u treningu ne pojavljuju. Modeli: kontrola veličine, S1 (usmjerene osobine), S1 samo s osobinama bez smjera i S3. Slučajna tačnost je 25%. Zadatak B (rekonstrukcija granica) i pretraga sličnih grupa **nisu rađeni**.

Ovaj test pokazuje šta modeli mogu prepoznati u kontrolisanim uslovima; ne govori ništa o stvarnim obrascima pranja novca.

Tačnost prepoznavanja tipa obrasca (400 grupa po klasi u treningu, po 100 u testu; tri seeda za S1 i S3):

| Model | Test (veličine 6–20) | Test, velike grupe (21–40) |
|---|---:|---:|
| Kontrola veličine | 0,237 | 0,250 |
| S1 bez osobina koje zavise od smjera | 0,550 | 0,595 |
| S1 (osobine sa smjerom) | 0,980 | 1,000 |
| S3 (GraphSAGE sa smjerom) | 0,990 | 1,000 |

Po nivou šuma (test, tačnost): bez šuma S1 0,987, S3 0,987; šum 0,3 S1 0,992, S3 1,000; šum 0,6 S1 0,957, S3 0,983. Matrica konfuzije za S1 bez smjera pokazuje da on skoro uvijek prepoznaje „dijamant" (96 od 100), ali lanac, fan-in i fan-out miješa međusobno (npr. 39 grupa fan-in proglasi lancem i 31 fan-outom). To je očekivano: bez smjera su ti obrasci iste zvijezde ili puta.

Šta test pokazuje i šta ne pokazuje:

- **Smjer veza je presudan.** Model bez osobina koje zavise od smjera ostaje na ~55–60%, a kontrola veličine na slučajnih 25%. Zato Exp7 sintetika, koja je gubila smjer, nije mogla razlikovati lanac, fan-in i fan-out.
- **S1 i S3 se ne mogu razlikovati.** Oba prepoznaju obrasce gotovo savršeno, uključujući veličine koje nisu viđene u treningu. Zadatak je dakle prelagan da bi razdvojio tabelarni model od GraphSAGE-a, a šum 0,6 ga nije bitno otežao. To je u skladu sa stvarnim podacima, gdje S1, S2 i S3 također nisu razdvojivi.
- Rezultat pokazuje da modeli **mogu** čitati poznatu usmjerenu strukturu. Ne dokazuje da stvarni signal u Elliptic++ ima takav čist strukturni oblik; slabost na stvarnim podacima vjerovatno ne potiče od nemogućnosti čitanja strukture, ali ovaj test to ne dokazuje.

## Pokretanje i implementacija

Okruženje je Google Colab (GPU nije potreban). Notebook [`07_phase08_subgraph_learning.ipynb`](../notebooks/07_phase08_subgraph_learning.ipynb) izvršava faze A → F redom. Repo se klonira sa grane `v8`.

| Modul u `src/fingraph/` | Namjena |
|---|---|
| `subgraph_data.py` | Faza A: provjera ulaza i otiska fajlova, reprodukcija Leidena |
| `subgraph_candidates.py` | Faza B1: Leiden grupe za svih 49 koraka |
| `subgraph_audit.py` | Adrese po grupi, preklapanje među splitovima, skoro-duplikati |
| `subgraph_proxy.py` | Faza B2: pomoćne oznake, mreža pravila, izbor, go/no-go, zaključavanje, test brojanje |
| `subgraph_features.py` | Faza C1: strukturne osobine grupa, čvorova i veza |
| `subgraph_models.py` | Kontrola veličine, XGBoost, MLP, GraphSAGE u PyTorchu |
| `subgraph_training.py` | Faza C2: evaluacije, vremenska unakrsna provjera, bootstrap |
| `subgraph_evaluation.py`, `subgraph_final.py` | Faza E: budžet, redoslijed zaključavanja |
| `subgraph_synthetic.py` | Faza F: sintetički test |

```bash
python -m pytest -q tests/test_phase08.py tests/test_phase08_b1.py tests/test_phase08_b2.py \
  tests/test_phase08_c1.py tests/test_phase08_c2.py tests/test_phase08_e.py tests/test_phase08_f.py
```

Testovi pokrivaju provjeru ulaza i otiska, klase veličina i pokrivanje svake transakcije tačno jednom, rubne vrijednosti pragova pomoćnih oznaka (unknown nije licit), redoslijed „lock prije čitanja test oznaka", ručno izračunate osobine na malom grafu, permutacijsku invarijantnost GraphSAGE čitanja, jedinstvene TX u budžetu, odsustvo ciklusa u sintetici i činjenicu da osobine bez smjera ne razlikuju fan-in od fan-outa.

## Izlazni podaci

`outputs/phase08/` na Driveu:

- `A_audit/` — `input_audit.json`, `checks.csv`, `phase08_A_input_audit.zip`.
- `B_dataset/` — `candidates.csv`, `members.csv`, `size_stats_by_step.csv`, `address_overlap.csv`, `rule_table.csv`, `rule_summary.csv`, `proxy_rule_locked.json`, `proxy_targets_{train,val,test}.csv`, `test_count_summary.csv`, `group_features.csv`, `node_features.csv`, `group_tt_edges.csv`, `c2_metrics.csv`, `c2_metrics_by_band.csv`, `c2_predictions.csv` i pripadajući zip-ovi.
- `B_dataset/E_final/` — `locked_protocol.json`, `test_group_scores.csv`, `budget_metrics.csv`, `extra_unique_illicit.csv`, `test_proxy_metrics.csv`, `test_proxy_ranks.csv`, `ranked_review_transactions.csv`, `checks_E.csv`, `final_summary.json`, `phase08_E_final_results.zip`.
- `F_synthetic/` — `synthetic_metrics.csv`, `synthetic_confusion.csv`, `synthetic_config.json`, `phase08_F_synthetic.zip`.

## Ograničenja

- Test 42–49 je već analiziran u ranijim eksperimentima: ovo je retrospektivni benchmark, ne nezavisna provjera. Seedovi nisu nezavisni vremenski testovi.
- Test ima samo **6 pozitivnih grupa** (3 u koraku 42, 3 u 43–49), a validacija 16. AP i rangovi na tim skupovima su opisni.
- Pomoćna oznaka je zamjena, ne pravna ni stvarna oznaka mreže. Dio rezultata ostaje neprocjenjiv zbog unknown transakcija (oko 77%).
- S0 i pomoćna oznaka su djelimično kružni (RATH je učen na istim oznakama); S0 je pristrasan na koracima ≤34, a koraci 35–41 su korišteni za izbor checkpointa u Exp6.
- Skorovi i embeddingi iz Exp6 nasljeđuju rizik originalnih karakteristika (Šafář i saradnici, 2026). Strukturni modeli ovdje ne koriste sirove karakteristike transakcija.
- Samo jedan generator kandidata (Leiden, rezolucija 1, grupe do 710 TX). Velike grupe troše budžet; nije ispitano dijeljenje velikih grupa.
- Nema testa statističke značajnosti na testu; bootstrap intervali na validaciji i vremenskoj provjeri pretpostavljaju nezavisne grupe, a susjedni koraci dijele adrese.
- Sintetika pokriva samo prepoznavanje tipa obrasca; motivi favorizuju metode koje gledaju strukturu susjedstva, a zadatak je prelagan da razdvoji S1 od S3.

## Zaključak

Na pomoćnom zadatku struktura grupe nosi stvaran, ali umjeren signal (AP oko 3,5 puta iznad slučajnog i jasno iznad veličine grupe), pri čemu jednostavniji XGBoost i MLP ne zaostaju za GraphSAGE-om. Taj signal se **ne pretvara u više pronađenih poznatih illicit transakcija pri istom budžetu**: score-only je jednak ili bolji, a u kasnim koracima 43–49 nijedna metoda ne nadmašuje slučajan izbor. Na kontrolisanom sintetičkom zadatku modeli (S1 i S3) prepoznaju usmjerene obrasce gotovo savršeno, a bez smjera ne mogu razlikovati lanac, fan-in i fan-out. Eksperiment je time odgovorio na postavljeno pitanje negativno, uz dokumentovana ograničenja.

## Moguć nastavak

- Provjeriti da li je kasni signal Leidena iz Exp7 posljedica per-step alokacije budžeta i prosjeka top-5, na novom, unaprijed zaključanom protokolu i po mogućnosti na drugom periodu ili skupu podataka.
- Podijeliti velike zajednice (ponovni Leiden s višom rezolucijom) i ispitati da li manje grupe bolje koriste budžet.
- Dodati sirove karakteristike transakcija uz prethodnu provjeru njihove vremenske dostupnosti, i novi bazni encoder (P2).
- Elliptic2 kao zaseban benchmark s označenim podgrafovima.
