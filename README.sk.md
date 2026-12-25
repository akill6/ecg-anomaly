# Vyhľadávanie anomálií v EKG (ECG Anomaly Search)

[English](README.md) | **Slovenčina**

Vyhľadávanie netypických úderov a nepravidelného rytmu v dlhých jednozvodových záznamoch EKG bez
ručne označených dát. Autorka: **Anzhelika Nikolaieva**. Projekt nadväzuje na bakalársku prácu
[signal-sparsity-dot](https://github.com/akill6/signal-sparsity-dot) (MATLAB, riedkosť EKG
v doménach DFT / DCT / DWT), teraz v Pythone.

> **Ide o výskumný projekt, nie o zdravotnícku pomôcku.** Poskytuje upozornenia pre odborníka, nie
> diagnózu. Mnohé supraventrikulárne údery prehliadne: „nič sa nenašlo“ neznamená „zdravý“.

- [Ako je aplikácia postavená](docs/architecture.sk.md)
- [Experimenty: čo sa prijalo a čo nie](docs/experiments.sk.md)

## Čo aplikácia robí

- Načíta záznamy CSV, TXT alebo `.npy` a ukáže, ako súbor pochopila.
- Označí zhluky netypických úderov a úseky nepravidelného rytmu, najsilnejšie ako prvé.
- Zobrazí EKG okolo každého nálezu; hodnotiteľ ho potvrdí alebo zamietne.
- Upozorní, kde signál chýba alebo môže byť nečitateľný.
- Exportuje poplašné epizódy (CSV) a PDF správu.

Rozhranie aplikácie je v angličtine.

## Snímky obrazovky

### Úvodná obrazovka (režim verejnej stránky)
![Úvodná obrazovka](docs/img/01_start.png)

### Vybraný ukážkový záznam: verdikt
![Verdikt](docs/img/02_demo_verdict.png)

### Nálezy a EKG okolo nich
![Nálezy a EKG](docs/img/03_findings_and_ecg.png)

### Celý záznam
![Prehľad](docs/img/04_whole_recording.png)

### Tabuľka epizód a správa
![Tabuľka a správa](docs/img/05_table_and_report.png)

### Rozšírené nastavenia
<img src="docs/img/06_advanced_settings.png" alt="Rozšírené nastavenia" width="300">

### Nepravidelný rytmus (AFDB 04015)
![Verdikt, nepravidelný rytmus](docs/img/07_irregular_rhythm.png)
![EKG, nepravidelný rytmus](docs/img/08_irregular_ecg.png)
![Prehľad, nepravidelný rytmus](docs/img/09_irregular_overview.png)

### Zdravý človek (NSRDB 16265)
![Bez významných nálezov](docs/img/10_healthy.png)

### Nahraný vlastný súbor
![Nahraný súbor](docs/img/11_own_file.png)

### Ďalšie časti rozhrania

**Ukážkové záznamy**

<img src="docs/img/15_demo_list.png" alt="Ukážkové záznamy" width="280">

**Výber metódy (báza riedkosti)**

<img src="docs/img/16_method_list.png" alt="Výber metódy (báza riedkosti)" width="280">

**Ako čítať čiarku**

<img src="docs/img/17_comma_list.png" alt="Ako čítať čiarku" width="280">

**Výber stĺpca s EKG; vzorkovacia frekvencia zo stĺpca s časom**

![Výber stĺpca s EKG; vzorkovacia frekvencia zo stĺpca s časom](docs/img/18_columns_and_rate.png)

**Pri nejednoznačnej čiarke sa aplikácia opýta**

![Pri nejednoznačnej čiarke sa aplikácia opýta](docs/img/19_comma_question.png)

**Súbor bez EKG sa odmietne**

![Súbor bez EKG sa odmietne](docs/img/20_error.png)

**Chýbajúci signál sa vypíše a neanalyzuje**

![Chýbajúci signál sa vypíše a neanalyzuje](docs/img/21_missing_signal.png)
![Chýbajúci signál sa vypíše a neanalyzuje](docs/img/22_missing_overview.png)

**Upozornenie na možný šum v signáli**

![Upozornenie na možný šum v signáli](docs/img/23_noisy.png)

**Značky hodnotenia: potvrdené a nevýznamné**

![Značky hodnotenia: potvrdené a nevýznamné](docs/img/24_review_marks.png)

**10 s okno**

![10 s okno](docs/img/25_window_10s.png)

### PDF správa
<img src="docs/img/12_report_page1.png" alt="Správa, prvá strana" width="500">

![Správa, EKG nálezov](docs/img/13_report_overview.png)
![Správa, ďalšia strana](docs/img/14_report_finding.png)

## Spustenie

Potrebný je Python 3.12.

```bash
git clone https://github.com/akill6/ecg-anomaly.git
cd ecg-anomaly
pip install -r requirements.txt
pip install -e . --no-deps
streamlit run scripts/app.py --server.address localhost
```

- **Windows:** po inštalácii stačí dvakrát kliknúť na `start.bat`.
- **Docker:** `docker compose up --build`, potom otvorte http://localhost:8501. Obraz si detektory natrénuje sám,
  preto musí najprv existovať `data/processed` (pozri [zostavenie](docs/architecture.sk.md#zostavenie-a-testovanie)).
- **Verejná stránka:** nasadzuje sa `public_app.py` (súhlas, prísna kontrola súborov, limity).

**Súbory:** jeden stĺpec EKG (stĺpce s časom alebo počítadlom sa rozpoznajú), predvolená
vzorkovacia frekvencia 250 Hz. Na verejnej stránke najviac 30 MB a 2 hodiny.

## Hlavné výsledky

Detektor bez učiteľa použitý v aplikácii, na pacientoch, na ktorých sa netrénoval (prah nastavený
na 10 falošných poplachov za hodinu na vývojových dátach):

| Databáza | AUROC (údery) | Citlivosť na epizódy | Skutočné falošné poplachy za hodinu |
|---|---|---|---|
| MIT-BIH DS2 | 0,885 | 0,71 | 13,1 |
| SVDB | 0,886 | 0,55 | 6,5 |
| LTDB (vyhodnotené raz) | - | 0,70 | 5,4 |

Referenčný model s učiteľom je na DS2 výrazne lepší (citlivosť na epizódy 0,89 oproti 0,53 pri
rovnakom počte falošných poplachov): to je cena za prácu bez označených dát.
Viac, vrátane slabých miest, v [docs/experiments.sk.md](docs/experiments.sk.md).

## Obmedzenia

- Mnohé supraventrikulárne (S) údery sa nenájdu.
- Celkový verdikt odporúča kontrolu príliš často: na LTDB citlivosť 0,95, ale špecificita iba 0,25.
- Rytmus trvajúci celý záznam je pre model úderov „normou“ pacienta; nájde ho len samostatné
  pravidlo nepravidelného rytmu.
- Nepravidelný rytmus nie je to isté ako fibrilácia predsiení.
- Overené len na verejných výskumných databázach, nikdy klinicky.

## Súkromie a bezpečnosť

Pri lokálnom behu nič neopúšťa počítač. Verejná stránka analyzuje súbor v pamäti a vlastným kódom ho
neukladá, súbor však putuje na server tretej strany (USA): nahrávajte len anonymizované dáta.
Prijímajú sa iba jednoduché číselné tabuľky. Ochrana proti hromadným požiadavkám nie je.

## Štruktúra projektu

```
public_app.py   vstup verejnej stránky
scripts/        app.py (aplikácia), build_detector.py, vyhodnocovacie skripty phase*.py, check_fit.py
src/ecg_anomaly data, preprocessing, beats, sparsity, features, models, stream, deep, demo, evaluation
models/         natrénované detektory (DCT, DFT, Haar, db2)
demo_data/      päť ukážkových záznamov
tests/          automatické testy (pytest)
```

## Licencia

Kód a dokumentácia: [MIT](LICENSE). EKG dáta a z nich odvodený materiál:
[DATA_LICENSES.md](DATA_LICENSES.md) (PhysioNet, ODC-By 1.0).
