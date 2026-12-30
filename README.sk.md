# ECG Anomaly Search

[![tests](https://github.com/akill6/ecg-anomaly/actions/workflows/tests.yml/badge.svg)](https://github.com/akill6/ecg-anomaly/actions/workflows/tests.yml)

[English](README.md) | **Slovenčina**

Vyhľadávanie netypických úderov srdca a nepravidelného rytmu v dlhých jednozvodových záznamoch EKG,
naučené **bez anotácií**. Webová aplikácia, verejné API a lokálna aplikácia v Pythone.

**Živá ukážka:** https://ecg-anomaly.vercel.app · **Autor:** Anzhelika Nikolaieva

> **Výskumný projekt, nie zdravotnícka pomôcka.** Ukazuje odborníkovi miesta, ktoré stojí za to prečítať.
> Väčšinu supraventrikulárnych úderov nezachytí: „nič sa nenašlo“ neznamená „zdravý“.

## Hlavné výsledky

Učené bez anotovaných anomálií a overené na pacientoch, z ktorých sa modely neučili:

- **AUROC 0,975** (Isolation Forest) a **0,955** (autoenkodér) na European ST-T, 90 záznamov otvorených raz,
  až po všetkých rozhodnutiach.
- **AUROC 0,97** (Isolation Forest) na dlhodobej databáze LTDB pri 1,4 falošnej alarmovej epizóde za hodinu.
- Autoenkodér, trénovaný len na zdravých ľuďoch, nájde **83 % netypických epizód** u testovacích pacientov
  MIT-BIH (pri 18,7 falošných epizódach za hodinu).
- Funkčná webová stránka, REST API, aplikácia v Streamlite a správa v PDF.

![Verdikt a nálezy](docs/img/02_verdict.png)

## Technické prednosti

- **Od signálu po web:** spracovanie signálu, strojové učenie, REST API, webové rozhranie a PDF správy v
  jednom projekte v Pythone.
- **Dva detektory** na tom istom EKG: Isolation Forest a 1D-CNN autoenkodér v PyTorch, v prevádzke len s
  NumPy.
- **Nasadenie:** FastAPI na Verceli, Streamlit v Dockeri, spustenie jedným klikom vo Windows.
- **Bezpečné nahrávanie:** kontroluje sa typ, veľkosť a obsah súboru; záznamy sa neukladajú.
- **Reprodukovateľné vyhodnotenie:** nastavenia zvolené na vývojových pacientoch, záverečná databáza
  otvorená raz, skripty a výstupy sú v repozitári.
- **Testované:** viac ako 270 automatických testov, dokumentácia v angličtine a slovenčine.

## Obsah

[Čo robí](#čo-robí) · [Metóda](#metóda) · [Výsledky](#výsledky) ·
[Snímky obrazovky](#snímky-obrazovky) ·
[Spustenie](#spustenie) · [Obmedzenia](#obmedzenia) · [Ďalšia práca](#ďalšia-práca)

## Čo robí

- Prečíta CSV, TXT alebo `.npy` a uvedie, ako súboru porozumela.
- Dá verdikt: odporúča sa kontrola, alebo žiadne výrazné nálezy.
- Vypíše zhluky netypických úderov a úseky nepravidelného rytmu od najsilnejších.
- Ukáže EKG okolo každého nálezu; čitateľ ho potvrdí alebo zamietne.
- Upozorní, kde signál chýba alebo je možno nečitateľný.
- Vyexportuje alarmové epizódy (CSV) a PDF správu.
- Umožní porovnať dva detektory na tom istom EKG: Isolation Forest a 1D-CNN autoenkodér.

Projekt nadväzuje na bakalársku prácu
[signal-sparsity-dot](https://github.com/akill6/signal-sparsity-dot) (MATLAB: riedkosť EKG v oblastiach
DFT, DCT a DWT).

Rozhranie aplikácie je v angličtine.

## Metóda

```mermaid
flowchart LR
  A[Súbor EKG] --> B[Kontroly, medzery,<br/>250 Hz] --> C[Filtre SciPy<br/>0,5-40 Hz] --> D[R vrcholy]
  D --> E[29 príznakov<br/>na úder] --> F[Isolation Forest]
  D --> G[Okná úderov] --> H[1D-CNN<br/>autoenkodéry]
  E --> H
  F --> I[Alarmové epizódy,<br/>rytmus, verdikt, PDF]
  H --> I
```

| Krok | Čo sa používa |
|---|---|
| Čistenie | Butterworthove filtre zo SciPy s nulovou fázou: horná priepust 0,5 Hz, dolná 40 Hz |
| Údery | Detektor R vrcholov v štýle Pan-Tompkins so spätným hľadaním |
| Spektrálna analýza | Riedkosť každého úderu v DCT, DFT, DWT Haar alebo DWT db2 (voliteľné) |
| Hlavný detektor | Päť lesov Isolation Forest na 29 príznakoch rytmu, tvaru, riedkosti a šablóny |
| Výskumný detektor | 1D-CNN autoenkodéry v PyTorch trénované len na normálnych úderoch zdravých ľudí; skóre je rekonštrukčná chyba |
| Nepravidelný rytmus | Variabilita RR intervalov v 30 s oknách |

**Čo tu znamená „bez anotácií“.** Ani jeden detektor sa neučí z anotácií netypických úderov.
Autoenkodéry sa učia z úderov označených ako normálne u zdravých osôb. Anotácie vývojových pacientov
(DS1) sa použili na výber nastavení, prahu alarmu a pravidla verdiktu.

Podrobnosti: [docs/architecture.sk.md](docs/architecture.sk.md).

## Výsledky

Oba detektory sú zmrazené a používajú prah vopred nastavený na 10 falošných alarmových epizód za hodinu
na vývojových pacientoch. F = Isolation Forest, AE = autoenkodér.

| Databáza (záznamy) | AUPRC F / AE | AUROC F / AE | Nájdené netypické epizódy F / AE | Falošné epizódy za hodinu F / AE |
|---|---|---|---|---|
| MIT-BIH DS2 (22) | 0,590 / 0,610 | 0,887 / 0,833 | 0,70 / 0,83 | 13,1 / 18,7 |
| SVDB (78) | 0,587 / 0,540 | 0,891 / 0,852 | 0,54 / 0,67 | 6,2 / 10,4 |
| LTDB (7, prvé 4 h) | 0,857 / 0,824 | 0,971 / 0,959 | 0,60 / 0,68 | 1,4 / 26,1 |
| European ST-T (90) | 0,323 / 0,478 | 0,975 / 0,955 | 0,78 / 0,78 | 28,3 / 25,1 |

DS2 a SVDB sa počas vývoja pozerali viackrát. **European ST-T sa nepoužila na žiadne rozhodnutie a bola
otvorená raz**, preto je to najčistejšie overenie.

### Silné stránky autoenkodéra

Učil sa len na zdravých ľuďoch, bez jedinej anotovanej anomálie:

- **Nájde viac netypických epizód** než Isolation Forest pri pevnom prahu: 0,83 oproti 0,70 na DS2, 0,67
  oproti 0,54 na SVDB, 0,68 oproti 0,60 na LTDB, rovnako (0,78) na European ST-T. Na prvých troch za cenu
  viacerých falošných alarmov.
- **Silný na ventrikulárnych úderoch:** na DS2 nájde 0,79 (les 0,46), na European ST-T 0,88.
- **Vedie na nedotknutej databáze:** na European ST-T AUPRC 0,48 oproti 0,32 a vyššia senzitivita pri 5,
  10 aj 20 falošných alarmoch za hodinu.

### Pri rovnakom počte falošných alarmov

![Senzitivita pri rovnakom počte falošných alarmov](docs/img/fig_equal_alarms.png)

Pri 10 falošných epizódach za hodinu nájde autoenkodér viac netypických úderov na DS2 (0,37 oproti 0,19)
a European ST-T (0,48 oproti 0,26). Na SVDB a LTDB nie (0,35 oproti 0,39, 0,57 oproti 0,60).

### Závery

- Hľadanie bez anotácií funguje obzvlášť dobre pri ventrikulárnych úderoch a ukazuje, kam sa pozrieť.
- Hlavným detektorom je Isolation Forest: vyššie AUROC na všetkých štyroch databázach a vysvetliteľné
  príznaky.
- Autoenkodér pridáva citlivosť: na troch zo štyroch databáz nájde viac netypických epizód.

Úplné tabuľky, ďalšie grafy, overenie sietí a porovnané alternatívy:
[docs/experiments.sk.md](docs/experiments.sk.md).

## Snímky obrazovky

**Úvodná stránka**
![Úvodná stránka](docs/img/01_start.png)

**Nálezy a EKG okolo nich**
![Nálezy](docs/img/03_review.png)

**Celý záznam**
![Celý záznam](docs/img/04_recording.png)

**Porovnanie dvoch detektorov (záznam 119)**
![Porovnanie](docs/img/05_compare.png)

**Nepravidelný rytmus (AFDB 04015)**
![Nepravidelný rytmus](docs/img/06_irregular.png)

**Zdravá osoba (NSRDB 16265)**
![Žiadne výrazné nálezy](docs/img/07_healthy.png)

**Nahraný súbor**
![Nahraný súbor](docs/img/08_own_file.png)

**PDF správa**

<img src="docs/img/09_report_summary.png" alt="Zhrnutie správy" width="400"> <img src="docs/img/10_report_ecg.png" alt="EKG v správe" width="400">

## Spustenie

Python 3.12.

```bash
git clone https://github.com/akill6/ecg-anomaly.git
cd ecg-anomaly
pip install -r requirements.txt -r requirements-api.txt
pip install -e . --no-deps
python -m uvicorn ecg_anomaly.web.api:app --app-dir src     # web a API: http://127.0.0.1:8000
streamlit run scripts/app.py --server.address localhost     # lokálna aplikácia, väčšie súbory
```

Docker, Windows a Vercel: [docs/deployment.sk.md](docs/deployment.sk.md). API: [docs/api.sk.md](docs/api.sk.md).

**Vstup:** jeden stĺpec EKG (stĺpce času a počítadla sa rozpoznajú), 250 Hz ak nie je uvedené inak,
najmenej 20 s, najviac 2 h. Veľkosť súboru: 4 MB na verejnej stránke, lokálne štandardne 30 MB.

## Obmedzenia

- Výskumný nástroj bez klinickej validácie; jeden zvod EKG.
- Supraventrikulárne údery sa zachytávajú oveľa menej spoľahlivo než ventrikulárne.
- Počet falošných alarmov sa medzi záznamami líši (1,4 až 28,3 epizódy za hodinu medzi databázami).
- Predpokladá sa, že vstupom je čitateľné EKG.

## Ďalšia práca

- Lepšia detekcia supraventrikulárnych úderov pomocou analýzy vlny P.
- Prah alarmu prispôsobený každému záznamu.
- Kontrola kvality signálu a autoenkodéry trénované na väčšom počte zdravých ľudí.
- Vyhodnotenie na súčasných holterovských a nositeľných záznamoch s kardiológom.

## Súkromie

Pri lokálnom spustení nič neopustí počítač. Verejná stránka posiela súbor na server (Vercel, Frankfurt),
analyzuje ho v pamäti a neukladá: nahrávajte len anonymizované záznamy.

## Štruktúra projektu

```
src/ecg_anomaly/     knižnica: preprocessing, beats, features, stream, deep, demo, web (API a stránka)
scripts/             app.py, nástroje na zostavenie a nasadenie
scripts/research/    experimenty za každým číslom v docs/experiments.sk.md
models/              natrénované detektory
demo_data/           päť ukážkových záznamov
docs/                dokumentácia, grafy, súbory s výsledkami
tests/               pytest
```

## Licencia

Kód a dokumentácia: [MIT](LICENSE). Údaje EKG a materiál z nich odvodený:
[DATA_LICENSES.md](DATA_LICENSES.md) (PhysioNet, ODC-By 1.0).
