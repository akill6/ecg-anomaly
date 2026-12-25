# Experimenty

[English](experiments.md) | **Slovenčina**

Anotácie sa nikdy nepoužili na trénovanie detektora bez učiteľa, iba na meranie (a na nastavenie
pravidla verdiktu). DS1 = vývojoví pacienti, DS2 = testovací (rozdelenie de Chazal). DS2 a SVDB sa
počas projektu vyhodnocovali viackrát, nie sú teda nedotknuté; jednorazové overenia sú označené.
Čísla pochádzajú z behov `scripts/phase*.py`; súbory s výsledkami nie sú v repozitári.

## Prijaté

| Otázka | Výsledok | Rozhodnutie |
|---|---|---|
| Škálovať príznaky podľa pacienta? | DS2 AUPRC 0,33 -> 0,43 (skorá sada príznakov) | áno |
| Ktorá báza riedkosti? (krížová validácia na DS1, AUPRC) | DCT 0,787, Haar 0,771, db2 0,767, DFT 0,763 | DCT predvolená, voliteľné všetky štyri |
| Iba riedkostné príznaky? | AUPRC najviac 0,55 | len spolu s ostatnými |
| Jeden les alebo päť, prah mimo trénovacej časti? | päť lesov: vyššia citlivosť ako jeden pri podobnom prenose falošných poplachov | päť, mimo trénovacej časti |
| Fibrilácia predsiení: les alebo jedno číslo z RR? | DS2: les našiel 9 z 24 intervalov AF, pravidlo RR 24 z 24 | jednoduché pravidlo RR |
| Pravidlo RR na AFDB (jednorazovo) | citlivosť na okná 0,95, AUROC 0,96, 224 z 226 intervalov | ponechané |
| Nepravidelný rytmus ako kritérium verdiktu | AFDB citlivosť 0,96, špecificita 0,82; NSRDB špecificita 0,97 | ponechané |
| Detektor na LTDB (jednorazovo) | citlivosť na epizódy 0,70 (V 0,73, S 0,39), 5,4 falošných poplachov/h | uvedené |

## Neprijaté a prečo

| Vyskúšané | Výsledok | Prečo nie |
|---|---|---|
| Samostatné detektory pre skupiny príznakov; kalibrácia skóre na pacienta | AUPRC 0,66 a 0,58 oproti 0,79 | zreteľne horšie |
| 1D-CNN autoenkóder **namiesto** príznakov (DS1) | AUPRC 0,22-0,31 (PCA 0,29-0,31) oproti 0,79 | oveľa horšie |
| Kód autoenkódera **pridaný** k príznakom | DS2 AUPRC 0,54 -> 0,57 (interval spoľahlivosti rozdielu obsahuje 0), AUROC 0,880 -> 0,868; SVDB 0,55 -> 0,58 | malý, neistý prínos; vyžaduje PyTorch |
| Viac neoznačených pacientov a viac semienok pre autoenkóder | bez jasného zlepšenia | drahšie, rovnaký výsledok |
| Prah z prvých minút každého záznamu | citlivosť na epizódy na DS2 0,20 | oveľa horšie |
| Potlačenie poplachov v zašumených úsekoch | na vývojových dátach nebolo žiadne pravidlo lepšie ako žiadne | nepoužité; zašumené údery sa len označia a nerátajú do verdiktu |
| Frekvencia poplachov ako kritérium verdiktu | spúšťala sa takmer vždy | zobrazuje sa len ako poznámka |
| Vysvetlenie nepravidelného rytmu predčasnými údermi | žiadne nastavenie nebolo bezpečné pre fibriláciu (chyby nad limitom 2 %) | zamietnuté |
| Vylúčenie okien bez EKG (špicatosť, korelácia) | nesplnilo vopred určené pravidlo | zamietnuté |
| Kombinovaný klasifikátor kvality | zachytil iba 34 % šumu z pohybu elektród (93 % svalového; požadovaných bolo aspoň 90 %); jeho varovná verzia zachytila 1 z 3 druhov šumu | zamietnuté; pridané len textové upozornenie |
| Ďalšia práca na supraventrikulárnych úderoch | bez užitočného zlepšenia | vrátené späť |

## S anotáciami (iba na porovnanie)

Gradient boosting na rovnakých príznakoch, 10 falošných poplachov/h na DS2: citlivosť na epizódy 0,89
oproti 0,53 (V: 1,00 oproti 0,58; S: 0,54 oproti 0,36). Aplikácia zostáva bez učiteľa: to je cieľ projektu.

## Slabý výsledok pravidla verdiktu

Nastavené na DS1, potom zmrazené a raz použité na LTDB (10-minútové jednotky): citlivosť 0,95,
špecificita 0,25, „review“ pre 90 % jednotiek. „Vždy skontrolovať“ by malo citlivosť 1,0. Verdikt je
preto len slabý filter.

## Pretrénovanie a nedotrénovanie

Čo vieme o Isolation Forest (rovnaké škálovanie v oboch stĺpcoch):

| | Krížová validácia DS1 | DS2 (noví pacienti) |
|---|---|---|
| AUROC | 0,965 | 0,880 |
| AUPRC | 0,787 | 0,541 |

Kvalita na nových pacientoch je zreteľne nižšia ako na vývojových dátach. Časť rozdielu spôsobil výber
konfigurácie na DS1 a časť iní pacienti; z týchto čísel ich nemožno oddeliť. SVDB (AUROC 0,87-0,89)
je blízko DS2.

### 1D-CNN autoenkóder

`scripts/check_fit.py`, iba DS1, 4 skupiny rozdelené podľa pacientov, priemer zo skupín:

| | Trénovací pacienti | Noví pacienti |
|---|---|---|
| Chyba rekonštrukcie (PCA so 16 číslami: 0,031 na nových) | 0,023 | 0,045 |
| AUPRC, autoenkóder | 0,29 | 0,24 |
| AUPRC, Isolation Forest | 0,69 | 0,72 |

![Krivky učenia](img/26_check_fit.png)

- **Zle zovšeobecňuje:** chyba na nových pacientoch je približne dvojnásobná.
- **Je aj slabý:** na nových pacientoch rekonštruuje horšie ako obyčajná PCA.
- AUPRC sa medzi skupinami veľmi líši (0,09 až 0,49 na nových pacientoch), takže malý rozdiel
  v AUPRC sám veľa nehovorí.
- Viac pacientov znižuje chybu, ale nezvyšuje AUPRC. Možný dôvod (neoverený): sieť sa naučí
  rekonštruovať aj netypické údery, ktoré sú v neoznačených dátach.
- Isolation Forest takýto rozdiel v rámci DS1 nemá.

Autoenkóder nie je súčasťou aplikácie, výsledky aplikácie sa teda nemenia.
