# Ako je aplikácia postavená

[English](architecture.md) | **Slovenčina**

## Tok dát

```mermaid
flowchart TD
  A[CSV / TXT / npy] --> B[Kontrola a čítanie súboru<br/>upload_check.py, io.py]
  B --> C[Výpadky a rovná čiara<br/>gaps.py] --> D[Prevzorkovanie na 250 Hz]
  D --> E[Filter 0,5-40 Hz] --> F[R-vrcholy] --> G[29 príznakov na úder]
  G --> H[Škálovanie podľa pacienta<br/>predošlých 300 úderov] --> I[5 lesov Isolation Forest<br/>priemerné skóre]
  I --> J[Prah -> poplašné epizódy]
  F --> K[Nepravidelný rytmus<br/>30 s okná RR]
  D --> L[Upozornenie na kvalitu signálu]
  J --> M[Zhrnutie a verdikt<br/>summary.py]
  K --> M
  L --> M
  M --> N[Obrazovka Streamlit, CSV, PDF]
```

## Kroky

1. **Čítanie** (`demo/io.py`): zistí oddeľovač, desatinnú čiarku, hlavičku a časové stĺpce; pýta sa
   iba vtedy, keď má čiarka dva možné významy.
2. **Výpadky** (`stream/gaps.py`): do 0,02 s sa interpolujú; chýbajúce vzorky alebo rovná čiara od
   1 s sa neanalyzujú (s rezervou 2 s) a aplikácia ich vypíše.
3. **Filtrácia** (`preprocessing/filters.py`): horný priepust 0,5 Hz, dolný 40 Hz, bez fázového posunu.
4. **R-vrcholy** (`beats/rpeaks.py`): postup typu Pan-Tompkins so spätným hľadaním. Na MIT-BIH (bez
   stimulovaných záznamov) vynechal 324 zo 100 733 anotovaných úderov.
5. **Údery**: okno od 0,25 s pred R-vrcholom po 0,45 s za ním.
6. **Príznaky** (29): 11 rytmických (RR intervaly), 8 tvarových, 3 riedkostné (zvolená báza: DCT, DFT,
   Haar alebo db2), 2 pre P-vlnu, 5 porovnaní s vlastnou šablónou pacienta.
7. **Škálovanie**: amplitúdové príznaky sa škálujú podľa predošlých 300 úderov pacienta, takže funguje
   aj na živom signáli. Model sa na zázname používateľa nikdy nedotrénuje.
8. **Model**: päť lesov Isolation Forest (200 stromov, rôzne semienka), skóre sa spriemeruje.
   Natrénované bez anotácií na 51 477 úderoch z MIT-BIH DS1. Prah zodpovedá zvolenému počtu falošných
   poplašných epizód za hodinu, meranému mimo trénovacej časti.
9. **Nepravidelný rytmus** (`stream/af.py`): okná 30 s s krokom 5 s; nepravidelné, ak normalizovaný
   MAD rozdielov susedných RR prekročí 0,084.
10. **Verdikt** (`demo/summary.py`): „Review recommended“, ak aspoň 5 poplašných úderov tvorí zhluk
    (medzery do 30 s) alebo je nepravidelných aspoň 20 % analyzovaného času. Zašumené údery sa nerátajú.
11. **Upozornenie na signál** (`stream/noise_warning.py`): 10 s okná so špicatosťou < 6 a koreláciou
    úderov < 0,90; 10-minútový úsek sa hlási pri viac ako 30 % takých okien. Výsledky nemení.

## Aplikácia a ochrana

- `scripts/app.py` je rozhranie v Streamlit; výpočty sú v `src/ecg_anomaly` a majú testy.
- `public_app.py` zapína verejný režim: súhlas pred nahraním; iba `.csv`, `.txt`, `.npy` s číslami;
  30 MB, 2 h, limit veľkosti tabuľky; naraz jeden náročný výpočet; výsledky návštevníkov nejdú do
  spoločnej pamäte; vnútorné chyby sú skryté; text zo súboru sa zobrazuje len ako obyčajný text.
- Súbory detektorov sú pickle; aplikácia načíta iba vlastné súbory projektu.

## Zostavenie a testovanie

```bash
python scripts/download_data.py --db mitdb --dest data/raw/mitdb
python scripts/phase2_build_features.py
python scripts/build_detector.py --features data/processed --out models
pip install pytest && pytest
python scripts/e2e_app.py     # test v prehliadači, vyžaduje playwright
```
