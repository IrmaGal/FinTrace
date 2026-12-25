# FinTrace Investigator

Projekat iz predmeta Metode primjene vještačke inteligencije (MPVI): duboko učenje za otkrivanje složenih mreža finansijskih anomalija.

FinTrace istražuje kako karakteristike Bitcoin transakcija, grafovske veze, adrese i vremenski kontekst pomažu pri rangiranju potencijalno rizičnih transakcija. Završna lokalna aplikacija omogućava pregled rezultata osam istraživačkih eksperimenata kroz historijske podatke i interaktivni laboratorij. Nije sistem za dokazivanje kriminala niti alat za praćenje Bitcoin mreže uživo.

## Pokretanje na Windowsu

Nakon instalacije pokrenuti `start.bat` dvostrukim klikom ili otvoriti postojeću prečicu u Start meniju. Lokalni server i preglednik pokreću se automatski. Terminal ostaviti otvoren tokom korištenja aplikacije. Ako se preglednik ne otvori automatski, otvoriti http://127.0.0.1:8501. Za zaustavljanje servera pritisnuti Ctrl+C u terminalu.

### Prva instalacija

Potrebni su Python 3.10 ili noviji (preporučena verzija 3.11), Git Bash i izlazni podaci s modelima. Klonirati repozitorij naredbom `git clone <URL>`. U Git Bashu otvoriti korijenski direktorij projekta (direktorij koji sadrži `pyproject.toml`) i izvršiti sljedeće naredbe:

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
python -m pip install torch
```

Ako virtualno okruženje `.venv` već postoji, preskočiti njegovo kreiranje i izvršiti aktivaciju. Aplikacija se pokreće naredbom `python app/app.py`. GPU nije potreban za uobičajeno korištenje aplikacije. Internet je potreban za početnu instalaciju i preuzimanje podataka, ne za lokalnu analizu nakon pripreme.

### Obavezni izlazni podaci

```text
outputs/
  app_data/
    graph/                       # labels_evaluation_only.csv, step_42.npz … step_49.npz
    GraphSAGE/                   # all_scores.csv i snapshotovi 42–49
    HeteroGraphSAGE/              # isto
    RATH-Temporal/               # isto (u interfejsu RATH-FinTrace)
    phase08/                     # members.csv, test_group_scores.csv (opcionalno)
    manifest.json                # originalni pragovi, ako je dostupan
  lab_models/
    manifest.json
    s1_directed.json
    s1_undirected.json
    s3_graphsage.pt
```

Veliki izlazni artefakti nisu dio izvornog koda u repozitoriju. Korisnici koji ne žele samostalno pokretati istraživačke eksperimente mogu preuzeti već pripremljene izlazne podatke za aplikaciju (`app_data/`) putem [Google Drive linka](https://drive.google.com/drive/folders/1e8sjv5l2OAvJtswX0Rjq-DXLod9HZpF8?usp=drive_link) i smjestiti ih u odgovarajući direktorij prema prikazanoj strukturi. Na ovaj način moguće je pokrenuti aplikaciju i pregledati dostupne rezultate bez ponovnog treniranja modela. Korisnici koji žele samostalno generisati izlazne artefakte trebaju ih pripremiti pokretanjem odgovarajućih eksperimenata. Bez historijskih izvoza historijska analiza nije dostupna. Ako nedostaju samo sintetički modeli, mogu se ponovo trenirati komandom `python app/lab_models.py` iz aktivnog okruženja. To ne trenira historijske Bitcoin modele.

Nakon pripreme izlaznih podataka pokrenuti aplikaciju iz aktivnog virtualnog okruženja:

```bash
python app/app.py
```

Ako `start.bat` nije dostupan, nakon instalacije kreirati fajl `start.bat` u korijenu projekta sa sljedećim sadržajem:

```bat
@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" app\app.py
pause
```

## Funkcionalnosti

| Dio | Namjena |
|---|---|
| Historijski podaci / Pregled | Odabir modela, perioda i budžeta te poređenje metoda rangiranja |
| Transakcije | Lista odabranih transakcija, pretraga, poznate oznake i CSV izvoz |
| Mreže | Lokalno susjedstvo transakcija u izdvojenim grupama |
| Poređenje | Učinak metoda pri istom budžetu |
| Testiranje modela | Retrospektivna evaluacija klasifikacije i uticaja praga |
| Laboratorij / Prepoznavanje obrazaca | Četiri sintetička obrasca, smjer veza i otpornost na šum |
| Laboratorij / Otkrivanje mreža | Poređenje Score-only, Leiden i FinTrace F3 na kontrolisanim primjerima |
| Serijsko testiranje | Poređenje metoda na 100 sintetičkih grafova |

## Struktura projekta

- `app/`: lokalni server, analitika i laboratorijski eksperimenti. `app/web/` sadrži korisnički interfejs.
- `src/fingraph/`: istraživački Python paket za obradu podataka, treniranje modela, izračun metrika i analizu mreža i podgrafova.
- `notebooks/`: istraživački eksperimenti u Google Colabu.
- `docs/`: dokumentacija pojedinačnih eksperimenata.
- `tests/`: automatizovani testovi istraživačkog koda.
- `outputs/`: generisani rezultati, predikcije i modeli koji se pripremaju odvojeno od izvornog koda.

## Dalje čitanje

- [Detaljna dokumentacija](DOCUMENTATION.md): pojmovi, način rada, interpretacija, arhitektura i istraživački rezultati.
- [Izvori podataka](docs/DATASET_I_IZVORI.md) i [Elliptic++](https://github.com/git-disl/EllipticPlusPlus).
- Eksperimenti [4](docs/README_EXPERIMENT_04.md), [5](docs/README_EXPERIMENT_05.md), [6](docs/README_EXPERIMENT_06.md), [7](docs/README_EXPERIMENT_07.md), [8](docs/README_EXPERIMENT_08.md).

## Najvažniji zaključak

RATH-FinTrace ostvaruje najbolji prosječni testni AP među tri grafovska modela Eksperimenta 6 (0,5832), ali vremenska generalizacija ostaje slaba nakon koraka 42. Mrežne metode nisu dosljedno nadmašile jednostavno rangiranje na historijskim podacima. Sintetički eksperimenti pokazuju sposobnost prepoznavanja strukture, ne dokaz uspješne detekcije pranja novca.
