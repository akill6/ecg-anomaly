# Architektúra

[English](architecture.md) | **Slovenčina**

## Tok údajov

```mermaid
flowchart TD
  A[CSV / TXT / npy] --> B[Kontrola a čítanie súboru] --> C[Medzery, prevzorkovanie na 250 Hz]
  C --> D[Filter 0,5-40 Hz] --> E[R vrcholy] --> F[29 príznakov na úder]
  F --> G[Škálovanie podľa 300 predošlých úderov] --> H[5 lesov Isolation Forest]
  E --> I[Ansámbel autoenkodérov]
  H --> J[Alarmové epizódy]
  I --> J
  E --> K[Nepravidelný rytmus]
  J --> L[Zhrnutie a verdikt]
  K --> L
  L --> M[Web / API / Streamlit, CSV, PDF]
```

## Kroky

1. **Čítanie** (`demo/io.py`, `demo/upload_check.py`): len číselné tabuľky; rozpozná oddeľovač, desatinnú
   čiarku, hlavičku a časové stĺpce.
2. **Medzery** (`stream/gaps.py`): výpadky do 0,02 s sa interpolujú; chýbajúce vzorky alebo rovná čiara
   od 1 s sa neanalyzujú a oznámia sa.
3. **Filtrácia** (`preprocessing/filters.py`): horná priepust 0,5 Hz, dolná 40 Hz, nulová fáza.
4. **R vrcholy** (`beats/rpeaks.py`): štýl Pan-Tompkins so spätným hľadaním. Na MIT-BIH bez záznamov so
   stimulátorom vynechal 324 zo 100 733 anotovaných úderov.
5. **Príznaky** (29): 11 rytmu, 8 tvaru, 3 riedkosti (DCT, DFT, Haar alebo db2), 2 vlny P, 5 porovnaní
   s vlastnou šablónou pacienta. Amplitúdové príznaky sa škálujú kauzálne podľa 300 predošlých úderov.
6. **Isolation Forest** (hlavný): päť lesov po 200 stromov, priemerné skóre, natrénované na 51 477 úderoch
   MIT-BIH DS1 bez anotácií.
7. **Autoenkodéry** (výskumný režim, `demo/deep.py`): trénované v PyTorch na normálnych úderoch zdravých
   ľudí (MIT-BIH Normal Sinus Rhythm; záznam 16265 je vyhradený pre ukážku). Skóre =
   log(široký) + 0,5 log(maskovaný) + 0,5 log(príznaky): chyba stredného úderu videného v 2,4 s kontexte;
   chyba úderu obnoveného len zo susedov; chyba na 29 príznakoch. Na vyhodnotenie stačí NumPy.
8. **Prah alarmu**: pevný, nastavený na 10 falošných epizód za hodinu na DS1.
9. **Nepravidelný rytmus** (`stream/af.py`): 30 s okná s krokom 5 s; nepravidelné, keď normalizovaná
   mediánová absolútna odchýlka rozdielov RR prekročí 0,084.
10. **Verdikt** (`demo/summary.py`): kontrola, ak aspoň 5 alarmových úderov tvorí zhluk alebo aspoň 20 %
    analyzovaného času je nepravidelných. Zašumené údery sa nepočítajú. Pravidlo bolo kalibrované len pre
    les.

## Rozhrania

| Rozhranie | Vstupný bod | Použitie |
|---|---|---|
| Web a API | `src/ecg_anomaly/web/api.py` | verejná stránka, integrácia |
| Streamlit | `scripts/app.py` | lokálne použitie, väčšie súbory |

Kód analýzy je spoločný.

## Ochrana verejnej stránky

- Súhlas pred nahraním; len `.csv`, `.txt`, `.npy` s číslami.
- Limity na veľkosť súboru, tabuľky a dĺžku záznamu; vždy jedna analýza.
- Program neukladá nahrané súbory ani výsledky; chybové hlásenia neobsahujú vnútorné údaje.
- Bezpečnostné hlavičky, žiadny cross-origin prístup, žiadne kľúče ani tajomstvá.
- Limit počtu požiadaviek vo firewalle hostingu.
- Súbory detektorov sú pickle alebo obyčajné polia vytvorené týmto projektom; nahrané súbory sa nikdy
  nedeserializujú.
