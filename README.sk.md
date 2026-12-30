# ECG Anomaly Search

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

## Obsah

[Čo robí](#čo-robí) · [Metóda](#metóda) · [Výsledky](#výsledky) ·
[Vyskúšané a neprijaté](#vyskúšané-a-neprijaté) · [Snímky obrazovky](#snímky-obrazovky) ·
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

### Prah sa neprenáša

![Pevný prah na každej databáze](docs/img/fig_app_threshold.png)

Jeden pevný prah dal od 1,4 do 28,3 falošných epizód za hodinu. Aplikácia preto alarmy každého záznamu
počíta a ich frekvenciu nesľubuje.

### Podľa typu úderu

![Podiel nájdených úderov podľa typu](docs/img/fig_beat_types.png)

Ventrikulárne údery sa nájdu oveľa častejšie než supraventrikulárne.

### Overenie modelu

Autoenkodéry boli overené krivkami učenia, 4 foldmi po osobách a tréningom na menšom počte osôb. Ani jeden
nie je horší než lineárny model a príznaková sieť sa dobre prenáša na nových ľudí. Dvom sieťam pre krivku
EKG by pomohlo viac zdravých osôb. Celá štúdia:
[docs/experiments.sk.md](docs/experiments.sk.md#pretrénovanie-a-nedotrénovanie).

### Závery

- Hľadanie bez anotácií funguje najlepšie na ventrikulárne údery a na ukázanie miest, ktoré treba pozrieť.
- Žiadny detektor nie je lepší všade. Hlavným ostáva Isolation Forest: vyššie AUROC na všetkých štyroch
  databázach, stabilný na LTDB a jeho príznaky sa dajú vysvetliť.
- Autoenkodér spĺňa pôvodné zadanie (1D-CNN, len normálne údery, rekonštrukčná chyba) a dosahuje silné
  výsledky, najmä na ventrikulárnych úderoch a na nedotknutej databáze European ST-T.
- Na porovnanie: model učený **s** anotáciami nájde na DS2 0,89 epizód oproti 0,53 bez nich pri rovnakom
  počte falošných alarmov (skorší experiment). To je cena za prácu bez anotácií.

Úplné tabuľky: [docs/experiments.sk.md](docs/experiments.sk.md), surové výstupy v [docs/results](docs/results).

## Vyskúšané a neprijaté

| Vyskúšané | Výsledok |
|---|---|
| Prvý autoenkodér, rekonštrukčná chyba okien úderov | AUPRC 0,22-0,31 oproti 0,79 (krížová validácia DS1) |
| Autoenkodér na zdravých so vstupom signál, DFT, Haar alebo db2 | AUPRC na DS2 0,35-0,42, pod lesom |
| Kódy autoenkodéra ako vstup Isolation Forest | lepšie na DS2, horšie na SVDB a LTDB |
| Priemer lesa a autoenkodéra | malý zisk, nie na každej databáze |
| Pravidlo pre predčasné údery | nižšia senzitivita na vývojových dátach |
| Prah z prvých minút záznamu | oveľa horšie |
| Automatické vyradenie zašumených okien a okien bez EKG | nesplnilo vopred dané kritériá |

![Zlepšovanie autoenkodéra na DS2](docs/img/fig_autoencoder_progress.png)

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

- Väčšina supraventrikulárnych úderov sa nezachytí (nájde sa 0,02-0,17).
- Počet falošných alarmov sa medzi záznamami a databázami veľmi líši.
- Verdikt žiada kontrolu príliš často: na LTDB senzitivita 0,95, špecificita 0,25.
- Čistý šum alebo sínusovka môžu dostať „odporúča sa kontrola“: rozpoznávač EKG chýba.
- Rytmus trvajúci celý záznam vyzerá pre model úderov ako vlastná norma pacienta.
- Nepravidelný rytmus nie je to isté ako fibrilácia predsiení.
- Siete pre krivku EKG sa učili z malého počtu zdravých osôb: na nových ľuďoch je ich rekonštrukčná chyba
  vyššia.
- Jeden zvod, len verejné výskumné databázy, bez klinickej validácie.

## Ďalšia práca

- Lepšie zachytávanie supraventrikulárnych úderov, napríklad analýzou vlny P.
- Prah alarmu, ktorý sa prispôsobí záznamu bez anotácií a neosvojí si jeho anomálie.
- Spoľahlivá kontrola, že signál je čitateľné EKG.
- Natrénovať autoenkodéry na väčšom počte zdravých osôb, s výberom a kontrolou na vývojových dátach.
- Overenie na záznamoch zo súčasných Holterov alebo nositeľných zariadení s posúdením kardiológa.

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
