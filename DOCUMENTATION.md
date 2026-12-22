# FinTrace: detaljna dokumentacija

## 1. Svrha projekta

FinTrace (istraživački paket ranije nazvan FinGraph AI) nastao je u okviru predmeta MPVI. Istražuje tri odvojena zadatka: procjenu rizika pojedinačnih Bitcoin transakcija, izbor povezanih transakcija za pregled uz ograničen budžet i prepoznavanje strukture sintetičkih grafova. Aplikacija je lokalni demonstrator rezultata istraživanja, a ne novi trening svih modela pri svakom pokretanju.

Upute za instalaciju i pokretanje nalaze se u [README.md](README.md), a redoslijed demonstracije u [DEMO.md](DEMO.md). Dokumentacija obuhvata teorijske osnove, istraživačke eksperimente, funkcionalnosti aplikacije i interpretaciju rezultata.

## 2. Osnovni pojmovi

Bitcoin je decentralizovana mreža u kojoj se transakcije zapisuju u blockchain. Transakcija troši prethodne izlaze i stvara nove izlaze. Adresa je identifikator povezan s uslovima trošenja sredstava, a ne pouzdan identitet fizičke osobe. Jedna osoba može koristiti više adresa, a jednu adresu može koristiti servis za više korisnika.

Finansijska anomalija je neuobičajena ili potencijalno rizična aktivnost. Nije nužno nezakonita. Model u ovom projektu uči razlikovati dostupne oznake illicit i licit, što je nadzirana klasifikacija, a ne univerzalna detekcija svih anomalija. AML (anti-money laundering) označava postupke sprečavanja pranja novca. Analitičar može koristiti rangiranje za određivanje prioriteta pregleda, ali zaključak zahtijeva dodatne dokaze.

Graf je skup čvorova i veza. U transakcijskom grafu čvor je transakcija, a usmjerena veza označava odnos prethodne i naredne transakcije. Dolazni stepen je broj veza koje ulaze u čvor, odlazni broj veza koje izlaze. Stepen nije novčani iznos. Susjedstvo je skup povezanih čvorova. Hop je broj koraka po vezama od početnog čvora. Podgraf je izdvojeni dio grafa. Zajednica je grupa čvorova s relativno snažnom međusobnom povezanošću. Nije automatski kriminalna mreža.

Homogeni graf ima jednu vrstu čvorova (transakcije). Heterogeni graf uključuje i adrese i različite vrste relacija. Hipergraf omogućava predstavljanje grupne interakcije više čvorova, umjesto samo parova. Snapshot je graf za jedan vremenski korak. Projekcija je pretvaranje složenijeg grafa u jednostavniji, npr. povezivanje dvije transakcije koje dijele adresu. Projekcija može izgubiti smjer i uloge adresa.

## 3. Podaci: Elliptic++

Koristi se javni istraživački skup [Elliptic++](https://github.com/git-disl/EllipticPlusPlus), s dijelovima Transactions i Actors. Nije riječ o živom pristupu blockchainu. Vremenski koraci su indeksi iz dataseta, ne kalendarski datumi.

| Stavka | Broj |
|---|---:|
| Transakcije | 203.769 |
| Direktne TX–TX veze | 234.355 |
| Numeričke transakcijske karakteristike | 182 |
| Vremenski koraci | 49 |
| Illicit | 4.545 |
| Licit | 42.019 |
| Unknown | 157.205 |
| Jedinstvene adrese | 822.942 |
| Actors zapisi | 1.268.260 |
| Address–Transaction veze | 477.117 |
| Transaction–Address veze | 837.124 |
| Address–Address redovi | 2.868.964 |

TX je skraćenica za transakciju. Karakteristika (feature) je numerički opis primjera. Label je poznata oznaka primjera. Originalne oznake 1, 2 i 3 interno postaju 1 (illicit), 0 (licit) i −1 (unknown). Unknown znači da dataset ne daje poznatu klasnu oznaku. Nije isto što i licit. Unknown čvorovi ostaju u grafu i mogu dobiti skor, ali nisu negativni primjeri pri nadziranom treningu niti lažno pozitivni pri evaluaciji.

### Vremenska podjela

| Skup | Koraci | Poznate oznake | Illicit |
|---|---|---:|---:|
| Trening | 1–34 | 29.894 | 3.462 |
| Validacija | 35–41 | 7.829 | 675 |
| Test | 42–49 | 8.841 | 408 |

Trening služi učenju parametara, validacija izboru konfiguracije, epohe i praga, a test procjeni rada na kasnijim podacima. Nasumična podjela može prikriti vremenske promjene i omogućiti curenje informacija. Test je više puta retrospektivno analiziran kroz istraživanje, pa nije potpuno nezavisan novi benchmark.

U aplikaciji je rani test korak 42 (7.140 transakcija, 239 poznatih illicit), a kasni 43–49 (29.684 transakcije, 169 poznatih illicit). Ukupno 36.824 transakcije, od kojih 27.983 unknown. Izražen pad performansi poslije 42 motivisao je kasnije eksperimente.

### Predobrada i curenje informacija

Imputacija zamjenjuje nedostajuće vrijednosti, npr. medijanom trening skupa. Standardizacija mijenja skalu osobina. Robustna transformacija koristi statistike manje osjetljive na ekstremne vrijednosti. Kvantilska transformacija preslikava vrijednosti prema njihovoj empirijskoj raspodjeli. PCA sažima osobine u manji broj komponenti. Transformacije se prilagođavaju treningu, a zatim primjenjuju na kasnije podatke.

Data leakage znači da model pri učenju ili pripremi dobije informacije koje u trenutku predikcije ne bi bile dostupne. Audit Actors podataka otkrio je buduće informacije u `num_timesteps_appeared_in`. Zato Eksperiment 6 isključuje svih 55 originalnih adresnih karakteristika i oznake adresa. Koristi četiri trenutna strukturna i, kod temporalnog modela, šest historijskih pokazatelja. To umanjuje konkretan rizik curenja, ali ne dokazuje vremensku dostupnost svake originalne transakcijske osobine. Snapshotovi se obrađuju hronološki.

## 4. Modeli i način učenja

Model je funkcija koja iz ulaza proizvodi predikciju. Trening prilagođava parametre minimiziranjem funkcije gubitka. Epoha je prolaz kroz trening podatke. Learning rate određuje veličinu ažuriranja parametara. Dropout i weight decay služe regularizaciji. Early stopping zaustavlja trening kada validacija prestane napredovati. Checkpoint je sačuvano stanje modela. Seed je početno stanje generatora slučajnosti, a ponavljanje s više seedova pomaže procjeni stabilnosti. Klasna neravnoteža znači da je jedna klasa mnogo rjeđa. Ponderisani gubitak povećava doprinos rijetke klase.

| Model | Kako radi | Uloga |
|---|---|---|
| XGBoost | Ansambl stabala koja sekvencijalno ispravljaju greške prethodnih stabala | Tabelarna referenca, eksperimenti 1–5 i grupni/sintetički S1 |
| MLP | Višeslojna neuronska mreža nad vektorom karakteristika | Neuronska referenca bez eksplicitnog grafa. Grupni S2 |
| GraphSAGE | Agregira informacije susjednih čvorova i kombinuje ih s vlastitim karakteristikama | Homogena transakcijska referenca |
| HeteroGraphSAGE | Različite agregacije za transakcijske i adresne relacije | Ispituje dodatni adresni kontekst |
| RATH-FinTrace | Role-Aware Temporal Hypergraph Transformer. Pažnja, grupne adresne interakcije i GRU memorija | Predloženi temporalni model |

GraphSAGE stvara embedding (naučeni numerički vektor) čvora. Embedding sažima informacije koje model koristi. Embedding nije objašnjenje identiteta niti direktna mjera krivice. Sličnost embeddinga može pomoći pri izboru povezanih transakcija. Attention (pažnja) uči težine kojima se kombinuju informacije. GRU je rekurentna neuronska jedinica koja ažurira memoriju. U RATH-u memorija prati adresni kontekst kroz snapshotove. Ulazne i izlazne uloge adresa ostaju odvojene. Ablacija uklanja komponentu radi ispitivanja njenog doprinosa. Tuning je izbor hiperparametara na razvojnim podacima.

RATH-FinTrace je naziv modela, dok je FinTrace F3 algoritam odabira mreža. To nisu ista stvar. `RATH-Temporal` je tehnički naziv izvoza modela. Historijski GraphSAGE klasifikuje transakcije. Sintetički S3 GraphSAGE klasifikuje cijele grafove i koristi zasebne težine.

## 5. Skor, rangiranje i klasifikacija

Logit je sirovi izlaz binarnog modela. Sigmoid ga preslikava u skor između 0 i 1: score = 1/(1+exp(−logit)). Logit 0 daje skor 0,5. Viši skor znači veći prioritet prema modelu, ali 0,9 nije nužno kalibrisana vjerovatnoća od 90%. Kalibracija bi zahtijevala zasebnu provjeru odnosa skorova i stvarnih učestalosti.

Rangiranje sortira primjere prema skoru. Klasifikacija ih dijeli prema pragu. Budžet od 100 bira do 100 transakcija bez obzira na prag. Prag 0,5 označava sve transakcije sa skorom najmanje 0,5, bez obzira na broj. Promjena praga ne mijenja težine modela niti redoslijed skorova. Percentil skora opisuje relativni položaj u skupu, a nije isto što i skor.

## 6. Historijski podaci: praktična upotreba

Otvoriti karticu Historijski podaci. U postavkama odabrati GraphSAGE, HeteroGraphSAGE ili RATH-FinTrace, period (42–49, 42 ili 43–49) i budžet (100, 500 ili 1.000 transakcija). Odabrati Pokreni analizu. Backend učitava sačuvane skorove, grafovske podatke i embeddinge, izračunava selekcije i tek zatim koristi poznate oznake za evaluaciju. Metodu je moguće mijenjati nakon analize. Promjena modela, perioda ili budžeta zahtijeva novu analizu.

### Pregled

Kartice i raspodjela prikazuju sastav odabira: koliko je jedinstvenih transakcija izdvojeno, koliko je poznato illicit, licit i unknown. Grafikon poređenja prikazuje broj poznatih illicit za svaku metodu. Tabela je pregled odabranih transakcija, ne lista potvrđenih kriminalaca.

Primjer: budžet 100, odabrano 100, od toga 20 illicit, 10 licit i 70 unknown. Udio poznatih illicit među svim odabranim je 20%, a precision među označenim je 20/30 = 66,7%. Ako period ima 200 poznatih illicit, pokrivenost je 20/200 = 10%. Ne smije se tvrditi da je 80% odabira pogrešno: status 70 primjera nije poznat.

### Transakcije

Otvoriti karticu Transakcije ili odabrati Otvori listu. Za pronalaženje transakcije koristiti pretragu prema ID-u, za navigaciju prethodnu ili sljedeću stranicu, a po potrebi uključiti prikaz poznatih oznaka. `txId` je identifikator iz dataseta, `tx_global` interni stabilni indeks, `step` vremenski korak, `rank` redoslijed odabira, `score` i `logit` izlazi modela. Dodatna polja mogu opisivati grupu, izvor odabira i hop. Rang može biti lokalni za vremenski korak. CSV izvoz omogućava pregled u drugim programima. Ne predstavlja novi trening niti novu analizu.

### Mreže

Odabrati metodu koja formira grupe, zatim grupu i fokusnu transakciju. Graf prikazuje ograničeno lokalno susjedstvo radi preglednosti. Direktne veze i veze preko zajedničkih adresa imaju različito značenje. Povezanost preko adrese ne znači da je dokazan direktan prijenos između dvije transakcije. Score-only ne formira grupe, pa je prazan prikaz mreža za tu metodu očekivan. Prikaz nije nužno cijela grupa niti potpuni tok novca.

### Poređenje

Odabrati metriku za poređenje: broj poznatih illicit transakcija, pokrivenost poznatih illicit transakcija ili sastav odabira. Metode porediti pri istom modelu, periodu i budžetu. Veći broj pogodaka znači bolji rezultat prema dostupnim oznakama, ne nužno bolje otkrivanje stvarnih neoznačenih anomalija. Budžet je gornja granica, a stvarni broj odabranih može biti manji. Duplikati se ne broje više puta.

## 7. Metode odabira transakcija

| Metoda | Princip |
|---|---|
| Score-only global | Jedna rang-lista za cijeli odabrani period, najveći logiti prvi |
| Score-only temporal | Budžet raspoređuje po koracima i rangira unutar svakog koraka |
| Leiden | Pronalazi zajednice u grafu, rangira ih i popunjava budžet |
| FinTrace F3 | Od visokorangiranih početnih čvorova gradi podgrafove koristeći rizik, sličnost i veze |
| Groups S0–S3 | Opcionalno rangiranje prethodno generisanih grupa iz Eksperimenta 8, uz RATH izvoz |

Temporalni budžet zavisi od veličine koraka i koristi minimalnu alokaciju (5 gdje je izvodljivo). Globalno rangiranje može potrošiti gotovo sav budžet u jednom koraku. Temporalno osigurava raspodjelu pregleda, ali ne garantuje više pogodaka.

Leiden je algoritam detekcije zajednica. Koristi neusmjerenu ponderisanu projekciju jednog koraka: direktna TX veza ima težinu 1, a zajednička adresa koja povezuje d transakcija doprinosi 1/(d−1). Adrese s više od 30 povezanih transakcija preskaču se radi ograničavanja gustine projekcije. Rezolucija je 1, seed 42. Zajednice se rangiraju prema top-5 logitima članova. Odabir grupe može uključiti i članove nižeg individualnog skora.

FinTrace F3 počinje od čvorova visokog logita (seed ovdje znači početni čvor, ne slučajni broj). Pohlepno proširuje podgraf prema susjedima. Prioritet = 0,3 × percentil rizika + 0,5 × transformisana sličnost embeddinga + 0,2 × bonus veze. Koristi direktne i adresne veze. Direktne imaju povoljniji bonus. Konfiguracija aplikacije koristi seed_fraction 0,2 i maksimalno 10 članova po podgrafu. Podgrafovi se rangiraju prema prosjeku tri najveća logita, uz dopunu medijanom koraka ako nedostaje članova. Posljednja grupa može biti skraćena radi budžeta. Oznake nisu ulaz algoritma.

Groups S0 rangira grupe prosjekom tri najveća RATH logita. S1 je XGBoost na strukturnim osobinama, S2 MLP na istim osobinama, S3 GraphSAGE na usmjerenom grafu grupe. Historijski kandidati su Leiden zajednice. Unutar rangiranih grupa transakcije se biraju po RATH logitu. Ove opcije zavise od prisustva `phase08` izvoza. Nisu obavezne za osnovnu aplikaciju. Nisu isto što i sintetički modeli laboratorija.

## 8. Testiranje modela: klasifikacijska evaluacija

Otvoriti Testiranje modela u navigaciji. Odabrati model i period. Originalni pragovi koriste sačuvane predikcije i, kada je dostupan manifest, originalni prag iz validacije. Ako originalni prag nije dostupan, njegova brojčana vrijednost se ne prikazuje. Ručni prag omogućava pomjeranje klizača od 0 do 1. Aplikacija ponovo računa klasifikaciju iz sačuvanih skorova. Ne trenira modele.

| Ishod | Značenje |
|---|---|
| TP | Poznato illicit i označeno kao rizično |
| FP | Poznato licit, ali označeno kao rizično |
| FN | Poznato illicit, ali nije označeno |
| TN | Poznato licit i nije označeno |
| Unknown flagged | Nepoznata oznaka, ali skor prelazi prag. Odvojeno od FP |

Matrica konfuzije grupiše TP, FP, FN i TN. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2 × precision × recall/(precision+recall), accuracy = (TP+TN)/(TP+FP+FN+TN). Kada je nazivnik nula, metrika nije definisana. Accuracy može zavarati: ako je samo 1% primjera pozitivno, model koji sve proglasi negativnim ima 99% accuracy, ali recall 0.

AP (average precision, u izvještajima označen i kao PR-AUC) sažima precision–recall rangiranje preko pragova. U aplikaciji se koristi `average_precision_score` iz scikit-learn, ne trapezna integracija krive. AP se računa samo na poznatim oznakama i ne mijenja se pomjeranjem ručnog praga. ROC-AUC mjeri sposobnost rangiranja pozitivnih iznad negativnih. Kod rijetke pozitivne klase AP je naročito koristan. Osnovna stopa je udio pozitivnih među poznatim oznakama i služi kao referenca za slučajno rangiranje.

Za ispitivanje uticaja praga smanjiti njegovu vrijednost i pratiti promjenu broja označenih transakcija. Recall obično raste ili ostaje isti, ali FP također može rasti. Precision ne mora monotono opadati. Povećanje praga radi suprotno. Uporediti rani i kasni period. Konačni prag potrebno je odrediti na validacijskom skupu. Prag izabran na testnom skupu nije nezavisno validiran.

Primjer evaluacije sačuvanih predikcija za GraphSAGE na kompletnom testnom periodu: originalne predikcije daju TP 188, FP 40, FN 220, TN 8.393. Precision 82,46%, recall 46,08%. Ručni prag 0,50 daje TP 206, FP 588, FN 202, TN 7.845. Precision 25,94%, recall 50,49%. AP ostaje približno 0,5398. To je primjer jednog izvoza, ne prosjek tri treninga. U kasnom periodu AP istog izvoza pada na približno 0,0382.

## 9. Laboratorij: prepoznavanje obrazaca

Laboratorij koristi generisane, sintetičke transakcije. Njihove oznake predstavljaju oblik grafa, a ne zakonitost. Osnovni graf u interfejsu ima osam čvorova. Generator iz Eksperimenta 8 stvara usmjerene aciklične grafove (DAG): ne postoji put koji slijedeći smjer veza vraća čvor samom sebi.

### Lekcija 1: Struktura mreže

| Obrazac | Primjer | Šta posmatrati |
|---|---|---|
| Chain | A → B → C → D | Lanac, unutrašnji čvorovi imaju po jednu dolaznu i odlaznu vezu |
| Fan-in | A → D, B → D, C → D | Prikupljanje, centralni čvor ima mnogo dolaznih veza |
| Fan-out | A → B, A → C, A → D | Raspodjela, centralni čvor ima mnogo odlaznih veza |
| Diamond | A → B, A → C, B → D, C → D | Grananje pa spajanje |

Odabrati obrazac, zatim čvor za prikaz broja dolaznih i odlaznih veza. Strelice prikazuju smjer, a animacija Prati veze služi vizuelnom praćenju. Nije simulacija iznosa novca ni unutrašnjeg izračuna neuronske mreže. Položaj čvorova na ekranu služi preglednosti.

### Lekcija 2: Uticaj smjera veza

Uporediti obrasce Fan-in i Fan-out. Raspored čvorova ostaje isti, ali se smjer mijenja. Bez smjera oba izgledaju kao ista zvijezda. Prikazati odluke modela i uporediti predviđene klase i skorove. S1 bez smjera nema ključnu informaciju za pouzdano razlikovanje ovih klasa. Sakrivanje strelica, ako je kontrola dostupna, mijenja samo prikaz, ne ulaz modela.

### Lekcija 3: Otpornost na šum

Odabrati obrazac, zatim nivo šuma (0%, 30% ili 60%). Generator dodaje čvorove u odnosu na osnovnu veličinu i može ukloniti/dodati pojedine veze (kod koristi parametre drop i extra 0,1 kada postoji šum). Porede se čisti i izmijenjeni graf iz istog seeda. Novi primjer mijenja seed. Uporediti predviđene klase i skorove prije i nakon dodavanja šuma. Šum ne označava kriminalnu aktivnost niti procenat pogrešnih predikcija.

### Tri sintetička modela

S1 XGBoost sa smjerom zasniva predikciju na strukturnim karakteristikama koje uključuju orijentaciju veza. S1 bez smjera zasniva predikciju na osobinama nezavisnim od orijentacije veza. S3 GraphSAGE odvojeno agregira dolazna i odlazna susjedstva, zatim objedinjuje informacije čvorova u reprezentaciju cijelog grafa. Pooling je to objedinjavanje, npr. prosjek i maksimum. Model bira jednu od četiri klase. Prikazani skor je skor predviđene klase za taj primjer, ne ukupna tačnost. Četiri uravnotežene klase daju slučajnu referencu od 25%.

Modeli laboratorija učitavaju se iz `outputs/lab_models/`. Njihove predikcije su stvarni lokalni izračuni na generisanim grafovima. Rezultati originalnog Eksperimenta 8 i lokalno istreniranih laboratorijskih artefakata mogu se razlikovati. Manifest lokalnih modela je referenca za njihovu testnu tačnost.

## 10. Laboratorij: otkrivanje mreža

Ovo je drugačiji zadatak: ne klasifikuje oblik cijelog grafa, nego bira transakcije pod budžetom. Sintetički primjer ima 30 čvorova: 12 pozadinskih i tri referentne mreže po šest članova (Chain, Fan-in, Fan-out). Postoji 18 ciljnih članova i 15 originalnih unutrašnjih veza. Graf uključuje i pozadinske veze, veze prema pozadini te simulirane zajedničke adrese. Projekcija algoritama je neusmjerena. Nazivi motiva opisuju generator, ne dokaz da algoritam razlikuje smjer.

Odabrati Score-only, Leiden ili FinTrace F3, budžet 6, 12 ili 18 i pojačani signal za 2, 4 ili 6 članova po referentnoj mreži. Generator dodjeljuje slučajne logite iz normalne raspodjele i povećava logit odabranim članovima za 2. To ne garantuje da će svaki takav čvor biti najviše rangiran. Embeddingi su jednaki za sve čvorove, tako da sličnost ne daje dodatnu diskriminativnu informaciju. Ne koriste se stvarne Bitcoin predikcije niti se ovdje trenira model.

Za ravnopravno poređenje mijenjati samo metodu, uz isti seed, signal i budžet. Odabrati čvor za prikaz detalja. Legenda razlikuje odabrane članove, referentne mreže i vrste veza. Novi primjer generiše drugi graf. Referentne mreže su poznate generatoru i koriste se za mjerenje uspjeha, ne kao ulaz selekcije.

Pokrivenost članova = broj odabranih referentnih članova / 18. Pokrivenost veza = broj originalnih referentnih veza čija su oba kraja odabrana / 15. Primjer: 12 članova i 5 veza daju 66,7% i 33,3%. Razlika nastaje kada su odabrani pojedinačni čvorovi, ali ne i oba kraja većeg broja referentnih veza. Sa budžetom 6 maksimalna pokrivenost članova je 33,3%, sa 12 je 66,7%, sa 18 je 100%. Pozadinski čvorovi troše budžet, ali nisu ciljni pogoci.

Dodatne istraživačke metrike: recovery rate je udio motiva koji dostižu kriterij oporavka (najmanje 80% članova u originalnom benchmarku). IoU (intersection over union) je presjek odabrane komponente i referentnog motiva podijeljen njihovom unijom. Visok IoU znači dobro poklapanje granica. Te metrike nisu nužno sve prikazane u korisničkom interfejsu.

## 11. Serijsko testiranje

Otvoriti Serijsko testiranje u dijelu Otkrivanje mreža. Odabrati budžet i signal te pokrenuti test. Backend izvršava iste tri metode na 100 grafova, seedovi 1000–1099. Sve metode dobijaju isti primjer i isti budžet za svaki seed. Prosječna pokrivenost članova i veza sažima rezultate. SD je populacijska standardna devijacija pokrivenosti veza, prikazana u procentnim poenima. Ako je prosjek 50% i SD 10 pp, rezultati tipično variraju oko prosjeka, ali to nije interval pouzdanosti.

Prvo mjesto (wins) broji grafove na kojima je metoda jedina imala najveću pokrivenost veza. Izjednačenja (ties) broje grafove na kojima dijeli najveću vrijednost. Ukupan broj pobjeda svih metoda može biti manji od 100. Ukupan broj izjednačenja može biti veći od broja izjednačenih grafova jer se isti graf računa svakoj izjednačenoj metodi. Najviše pobjeda ne mora značiti najveći prosjek. Pri interpretaciji uzeti u obzir obje metrike pokrivenosti, stabilnost i budžet.

Ovo je mali kontrolisani benchmark aplikacije, ne identičan velikom sintetičkom benchmarku Eksperimenta 7. Rezultati se ne mogu direktno generalizovati na Elliptic++.

## 12. Istraživački eksperimenti

### Eksperiment 1: Početni modeli

XGBoost i GraphSAGE poređeni su na hronološkoj podjeli. Prvi koristi tabelarne osobine, drugi i graf. Testni AP bio je 0,5675 i 0,3891. Grafovska arhitektura sama po sebi nije garancija boljeg rezultata.

### Eksperiment 2: Eksplorativna analiza (EDA)

Provjereni su integritet podataka, raspodjele klasa, nedostajuće vrijednosti i struktura grafa. Sve direktne TX–TX veze u datasetu nalaze se unutar pojedinačnih vremenskih koraka. Utvrđene su klasna neravnoteža i vremenske promjene. EDA služi razumijevanju podataka prije izbora modela.

### Eksperiment 3: MLP i vremenska evaluacija

Dodan je MLP kao neuronska referenca bez propagacije kroz graf. Rezultati su razloženi po vremenskim koracima. Najveći dio pogodaka dolazi iz koraka 42. Prosjek preko cijelog testa skriva slabost u kasnijim koracima.

### Eksperiment 4: Dijagnostika generalizacije

Ispitani su distribucijski pomaci, skorovi, kalibracija, pragovi i top-k rezultati. KS (Kolmogorov–Smirnov) statistika mjeri najveću razliku empirijskih kumulativnih raspodjela. Kod illicit primjera 150 od 182 osobine ima KS > 0,2 između treninga i kasnog testa. To je pokazatelj pomaka, ne dokaz njegovog uzročnog uticaja. Dodatne razvojne podjele obuhvataju trening na koracima 1–20 uz validaciju na 21–27, trening na 1–27 uz validaciju na 28–34 i trening na 1–34 uz validaciju na 35–41.

### Eksperiment 5: Ablacije, predobrada i tuning

Ispitani su skupovi karakteristika, PCA, standardna i robustna predobrada, logaritamske, kvantilske i Yeo–Johnson transformacije te hiperparametri. Kvantilska transformacija poboljšala je prosječni razvojni AP MLP-a s 0,6960 na 0,9030, GraphSAGE-a s 0,6673 na 0,8587. Konačni razvojni AP konfiguracija: XGBoost 0,9277, MLP 0,9102, dvoslojni GraphSAGE 0,8982. To nisu testne vrijednosti. Dvoslojni model zadržan je zbog jednostavnosti i stabilnosti.

### Eksperiment 6: Heterogeni i temporalni modeli

Dodane su adrese, relacijske agregacije i RATH. Trening koristi 182 TX osobine, medijansku imputaciju i kvantilsku transformaciju. Osnovna konfiguracija: hidden dimenzija 64, dropout 0,3, Adam, learning rate 0,001, weight decay 0,0001, do 120 epoha, patience 20. Adam je optimizator. Hidden dimenzija je veličina unutrašnje reprezentacije. RATH koristi četiri attention glave i četiri sažimajuća vektora po adresnoj ulozi. Memorija se resetuje na početku epohe i pri evaluaciji ponovo formira zamrznutim težinama. Gradijenti se ne propagiraju kroz kompletnu historiju.

| Metrika (prosjek seedova 42, 123, 2026) | GraphSAGE | HeteroGraphSAGE | RATH-FinTrace |
|---|---:|---:|---:|
| Validacijski AP | 0,9075 | 0,9096 | 0,9197 |
| Testni AP | 0,5359 | 0,5359 | 0,5832 |
| Testni ROC-AUC | 0,8360 | 0,7822 | 0,8781 |
| Precision | 0,7883 | 0,7573 | 0,7085 |
| Recall | 0,4657 | 0,4649 | 0,4755 |
| F1 | 0,5853 | 0,5758 | 0,5687 |
| AP korak 42 | 0,8822 | 0,8687 | 0,8897 |
| AP koraci 43–49 | 0,0355 | 0,0344 | 0,0629 |

RATH je najbolji po AP među ove tri reference, ne po svakoj metrici. Ablacija memorije (seed 42) dala je testni AP 0,5781 s memorijom i 0,5758 bez nje. Doprinos memorije je mali i neujednačen. Kasni recall ostaje oko 1,18%. Aplikacija koristi pojedinačni izvoz seed 42, pa njene vrijednosti ne moraju biti identične tabeli prosjeka.

### Eksperiment 7: Otkrivanje povezanih podgrafova

Upoređeni su globalni i temporalni Score-only, Leiden i FinTrace F3. Cilj je bio pronaći više poznatih illicit pri jednakom budžetu, bez korištenja oznaka pri odabiru. FinTrace nije dosljedno nadmašio score-only. U kasnom periodu Leiden je u jednom protokolu imao 11 i 32 pogotka pri budžetima 500 i 1.000, ali taj signal nije potvrđen u drugačijem rangiranju Eksperimenta 8. Veliki sintetički benchmark imao je 3.000 pozadinskih čvorova, umetnute motive i identične embeddinge. Pokazao je da mrežno proširenje može pomoći pri rekonstrukciji poznatih struktura u kontrolisanim uslovima. Mali laboratorij demonstrira isti princip, ali koristi drugačiju veličinu i postavke.

### Eksperiment 8: Učenje reprezentacija grupa

Leiden je formirao 2.559 kandidatskih grupa od najmanje tri TX kroz 49 koraka. Prave oznake kriminalnih mreža ne postoje, pa se koriste proxy (pomoćne) oznake. Pozitivna grupa mora imati najmanje pet poznatih članova, najmanje 25% poznatih, najmanje dva illicit i najmanje 30% illicit među poznatim. Negativna ima najmanje pet poznatih i nijedan illicit. Ostale su mixed ili insufficient. Pravilo je zaključano na razvojnim podacima. Test ima samo šest pozitivnih grupa, premalo za pouzdano poređenje grupnog AP-a.

S1 i S2 koriste 27 strukturnih osobina (veličina, gustina, stepeni, grananje, komponente, adrese i drugo), S3 usmjereni graf, S0 postojeće RATH logite. Kontrola veličine je logistička regresija samo nad brojem TX i adresa. S0 nije poštena nezavisna referenca na trening periodu jer RATH već uči iz oznaka članova. Bootstrap ponovnim uzorkovanjem procjenjuje varijabilnost. Preklapanje intervala i mali uzorak ne daju osnov za tvrdnju o superiornosti S3 nad S1/S2.

| Metoda, kompletan test 42–49 | B=100 | B=500 | B=1000 |
|---|---:|---:|---:|
| Score-only global | 49 | 153 | 187 |
| Score-only temporal | 8 | 54 | 106 |
| Groups S0 | 4 | 38 | 71 |
| Groups S1 | 0 | 3 | 11 |
| Groups S2 | 0 | 0 | 0 |
| Groups S3 | 58 | 117 | 128 |

Brojevi su poznate illicit transakcije. S3 nadmašuje globalni score-only samo pri B=100, a kasni period ostaje neriješen. Sintetički zadatak prepoznavanja četiri usmjerena obrasca u originalnom eksperimentu dao je testnu tačnost 23,7% za kontrolu veličine, 55% za S1 bez smjera, 98% za S1 sa smjerom i 99% za S3. Na većim grafovima (21–40) S1 i S3 ostvarili su 100%. To pokazuje da je zadatak prelagan da razdvoji dva snažnija modela, a ne da je problem stvarnog AML-a riješen. Zasebni zadatak rekonstrukcije granica i pretraga sličnih grupa nisu implementirani u Eksperimentu 8.

## 13. Tehnička arhitektura aplikacije

Preglednik prikazuje HTML, CSS i JavaScript. JavaScript šalje HTTP zahtjeve lokalnom Python serveru, koji vraća JSON ili podatke za graf. Server sluša na 127.0.0.1:8501 (loopback, samo lokalni računar). Nema obaveznog cloud servisa, baze podataka niti autentikacije za ovu lokalnu demonstraciju. Server je namijenjen lokalnoj demonstraciji. Javno izlaganje zahtijevalo bi dodatne sigurnosne mehanizme.

| Fajl | Odgovornost |
|---|---|
| `app/app.py` | Ulazna tačka, HTTP server, otvaranje preglednika i dodatni API-ji |
| `app/server.py` | Osnovni API, validacija zahtjeva, privremeni rezultati analiza |
| `app/analysis.py` | Historijske selekcije i metrike |
| `app/visualization.py` | Grafovi lokalnog susjedstva (NetworkX/Plotly) |
| `app/model_evaluation.py` | Usklađivanje skorova i oznaka, AP i klasifikacijski ishodi |
| `app/synthetic_lab.py` | Generisanje usmjerenih sintetičkih grafova |
| `app/lab_models.py` | Trening, učitavanje i predikcije sintetičkih modela |
| `app/network_lab.py` | Mali sintetički primjer odabira mreža |
| `app/network_benchmark.py` | Ponavljanje na 100 seedova i agregiranje metrika |
| `app/web/index.html` | Osnovni raspored i završne vizuelne prilagodbe |
| `app/web/style.css`, `lab.css` | Stilovi |
| `app/web/app.js`, `lab.js` | Historijski prikazi i prepoznavanje obrazaca |
| `app/web/network_lab.js`, `network_benchmark.js`, `model_evaluation.js` | Dodatni interaktivni prikazi |

API rute: GET `/api/options`, `/api/details`, `/api/model-evaluation`. POST `/api/analyze`, `/api/network`, `/api/lab/generate`, `/api/lab/network`, `/api/lab/benchmark`. GET uglavnom čita podatke, POST šalje postavke izračuna. `app.py` dodaje skripte mrežnog laboratorija, benchmarka i evaluacije pri isporuci početne stranice. Aplikaciju pokretati putem Python servera, a ne direktnim otvaranjem `index.html` iz upravitelja fajlova, jer tada API nije dostupan.

Tok historijske analize: odabir postavki → API → učitavanje izvoza → alokacija budžeta → metode selekcije → evaluacija oznakama → JSON → tabele i grafovi. Tok sintetičke klasifikacije: obrazac/šum/seed → generator → izračun osobina i graf → lokalni modeli → klasa i skor → prikaz. Tok mrežnog laboratorija: seed/signal/budžet → generisanje grafa i logita → tri algoritma → poređenje s referentnim motivima → prikaz. Serijsko testiranje ponavlja posljednji tok 100 puta.

## 14. Istraživački kod, artefakti i reprodukcija

`src/fingraph/` je Python paket. Moduli `data`, `audit`, `splits` pripremaju podatke. `baseline`, `mlp`, `gnn`, `metrics`, `temporal` implementiraju početne modele i evaluaciju. Moduli `phase05*` obuhvataju ablacije i podešavanje hiperparametara, `hetero_*` heterogene grafove, trening i izvoz, a `network_*` projekcije, selekcije i mrežne metrike. Moduli `subgraph_*` obuhvataju kandidatske grupe, pomoćne oznake, osobine, modele i sintetičke podatke. `tests/` sadrži testove po fazama. Za izvršavanje testova instalirati pytest i odgovarajuće istraživačke zavisnosti, pripremiti potrebne podatke i pokrenuti `python -m pytest -q`.

CSV je tekstualna tabela, NPZ kompresovana zbirka NumPy nizova, JSON strukturirani metapodaci, PT PyTorch artefakt. `all_scores.csv` čuva skorove i identifikatore. `labels_evaluation_only.csv` čuva oznake za evaluaciju. Snapshotovi čuvaju grafovske podatke i reprezentacije. `manifest.json` može sadržavati pragove, seedove i metapodatke. Modeli laboratorija imaju zaseban manifest. Koristiti međusobno usklađene izvoze iste verzije i istog seeda.

Za reprodukciju istraživanja preuzeti originalne CSV fajlove prema uputama u `docs/DATASET_I_IZVORI.md`. Smjestiti `txs_features.csv`, `txs_classes.csv`, `txs_edgelist.csv` u `data/raw/`. Smjestiti CSV fajlove skupa Actors (`wallets_features.csv`, `wallets_classes.csv`, `AddrAddr_edgelist.csv`, `AddrTx_edgelist.csv`, `TxAddr_edgelist.csv`) u `data/raw/actors/`. U Colabu povezati Drive, postaviti korijen projekta i instalirati zavisnosti naredbama `pip install -e '.[gnn,network]'` i `pip install duckdb pytest`. Prilagoditi putanje u notebookovima. Za završne faze Eksperimenta 6 koristiti GPU prema uputama eksperimenta.

| Notebook | Sadržaj |
|---|---|
| `00_colab_quickstart.ipynb` | Okruženje |
| `01_colab_quickstart.ipynb` | Audit i početni modeli |
| `01_eda_and_results_analysis.ipynb` | EDA |
| `02_temporal_evaluation_and_baselines.ipynb` | MLP i vremenska evaluacija |
| `03_phase04_diagnostics.ipynb` | Dijagnostika |
| `04_phase05_ablation_preprocessing_tuning.ipynb` | Predobrada i tuning |
| `05_phase06_actors_audit.ipynb` | Actors audit |
| `05b_phase06_models_training_evaluation.ipynb` | Heterogeni i temporalni modeli |
| `06_phase07_network_discovery.ipynb` | Mrežno rangiranje |
| `07_phase08_subgraph_learning.ipynb` | Učenje grupa i sintetički test |

Detaljne faze, zaključani protokoli, putanje izlaza i uslovi nastavka treninga nalaze se u originalnim dokumentima [4](docs/README_EXPERIMENT_04.md), [5](docs/README_EXPERIMENT_05.md), [6](docs/README_EXPERIMENT_06.md), [7](docs/README_EXPERIMENT_07.md), [8](docs/README_EXPERIMENT_08.md). Zaključanu završnu evaluaciju ne ponavljati radi podešavanja modela prema testnim rezultatima. Za korištenje aplikacije nije potrebno ponavljati notebookove ako su izvozi već dostupni.

## 15. Rješavanje problema

| Problem | Rješenje |
|---|---|
| Aplikacija se ne otvara | Pokrenuti `python app/app.py` iz aktivnog `.venv`. Provjeriti terminal i lokalnu adresu |
| ModuleNotFoundError | Aktivirati ispravno okruženje i instalirati zavisnosti prema uputama za instalaciju |
| Port 8501 zauzet | Zaustaviti prethodni FinTrace ili Streamlit server, zatim ponovo pokrenuti aplikaciju |
| Nedostaje all_scores ili labels | Smjestiti kompletan historijski izvoz u `outputs/app_data/` |
| Nedostaju sintetičke predikcije | Provjeriti `outputs/lab_models/`, PyTorch i XGBoost. Po potrebi trenirati modele naredbom `python app/lab_models.py` |
| Originalni prag nema broj | Manifest može nedostajati. Sačuvane predikcije mogu i dalje biti dostupne |
| Groups S0–S3 nisu dostupni | Odabrati RATH-FinTrace i provjeriti oba CSV fajla u `phase08` |
| Nema mreže | Score-only ne formira grupe. Odabrati Leiden ili F3 |
| Stari izgled nakon izmjene | Ctrl+Shift+R u pregledniku |
| Serijsko testiranje traje | Sačekati izvršavanje 100 primjera. U slučaju greške provjeriti terminal |

## 16. Ograničenja i zaključak

Najvažniji rezultat nije tvrdnja da složeniji model uvijek pobjeđuje. RATH poboljšava ukupno rangiranje u odnosu na dvije grafovske reference, ali ne rješava vremenski pomak. Mrežno proširenje nije dosljedno bolje od individualnog rangiranja na stvarnim podacima. Sintetika potvrđuje da modeli mogu čitati usmjerene strukture i da mrežne metode mogu rekonstruisati povezane članove u kontrolisanim uslovima, ali ne potvrđuje stvarne kriminalne mreže. Unknown oznake, mali broj pozitivnih grupa, retrospektivna upotreba testa i nepotpuno potvrđena vremenska dostupnost osobina ograničavaju zaključke. Nema stvarnih identiteta, živog blockchain praćenja ni dokaza krivičnih djela.

Istraživački prosjeci odnose se na rezultate navedene u izvještajima pojedinačnih eksperimenata. Primjeri evaluacije sačuvanih predikcija predstavljaju retrospektivnu analizu, a ne rezultate novog treninga. Za reprodukciju rezultata potrebni su odgovarajući izlazni artefakti i usklađene verzije zavisnosti. Koraci pripreme navedeni su u uputama za instalaciju i dokumentaciji eksperimenata.
