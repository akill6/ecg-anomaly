# Experimenty

[English](experiments.md) | **Slovenčina**

DS1 = vývojoví pacienti, DS2 = testovací (delenie de Chazal). Nastavenia sa vyberali na DS1. DS2 a SVDB sa
pozerali viackrát, takže to nie sú nedotknuté testovacie množiny. Skripty sú v
[scripts/research](../scripts/research), uložené výstupy v [results](results).

## Záverečné vyhodnotenie (`phase33_final.py`)

Prah pevne nastavený na 10 falošných epizód za hodinu na DS1. F = Isolation Forest, AE = autoenkodér.

| | DS2 F | DS2 AE | SVDB F | SVDB AE | LTDB F | LTDB AE | ST-T F | ST-T AE |
|---|---|---|---|---|---|---|---|---|
| Senzitivita (údery) | 0,296 | 0,498 | 0,279 | 0,361 | 0,471 | 0,681 | 0,715 | 0,699 |
| Špecificita | 0,986 | 0,977 | 0,986 | 0,976 | 0,995 | 0,978 | 0,984 | 0,990 |
| Presnosť | 0,727 | 0,722 | 0,738 | 0,670 | 0,943 | 0,832 | 0,220 | 0,308 |
| F1 | 0,421 | 0,590 | 0,405 | 0,469 | 0,628 | 0,749 | 0,337 | 0,428 |
| Zachytené S | 0,065 | 0,056 | 0,120 | 0,150 | 0,022 | 0,172 | 0,149 | 0,085 |
| Zachytené V | 0,461 | 0,789 | 0,475 | 0,622 | 0,495 | 0,703 | 0,881 | 0,880 |
| Zachytené F | 0,034 | 0,203 | 0,087 | 0,174 | 0,182 | 0,525 | 0,729 | 0,693 |
| Nájdené epizódy | 0,702 | 0,826 | 0,544 | 0,669 | 0,603 | 0,679 | 0,776 | 0,778 |
| Falošné epizódy za hodinu | 13,1 | 18,7 | 6,2 | 10,4 | 1,4 | 26,1 | 28,3 | 25,1 |
| AUROC | 0,887 | 0,833 | 0,891 | 0,852 | 0,971 | 0,959 | 0,975 | 0,955 |
| AUPRC | 0,590 | 0,610 | 0,587 | 0,540 | 0,857 | 0,824 | 0,323 | 0,478 |

Senzitivita pri rovnakom počte falošných epizód, F / AE, s 95 % intervalom rozdielu AE - F
(prevzorkovanie záznamov; LTDB má 7 záznamov, jej intervaly sú nespoľahlivé):

| Počet | DS2 | SVDB | LTDB | European ST-T |
|---|---|---|---|---|
| 5/h | 0,121 / 0,220 [-0,017; +0,279] | 0,209 / 0,221 [-0,037; +0,062] | 0,559 / 0,499 [-0,521; +0,225] | 0,125 / 0,329 [+0,054; +0,424] |
| 10/h | 0,189 / 0,372 [+0,038; +0,344] | 0,386 / 0,353 [-0,099; +0,027] | 0,602 / 0,566 [-0,506; +0,274] | 0,260 / 0,475 [+0,073; +0,410] |
| 20/h | 0,501 / 0,505 [-0,081; +0,079] | 0,588 / 0,518 [-0,134; -0,009] | 0,661 / 0,644 [-0,489; +0,307] | 0,548 / 0,652 [+0,026; +0,188] |

European ST-T: zvod MLIII, ak je, inak prvý; určené pred otvorením dát.

## Grafy

![Pevný prah na každej databáze](img/fig_app_threshold.png)

![Podiel nájdených úderov podľa typu](img/fig_beat_types.png)

![Zlepšovanie autoenkodéra na DS2](img/fig_autoencoder_progress.png)

## Prijaté pre Isolation Forest

| Otázka | Výsledok | Rozhodnutie |
|---|---|---|
| Škálovať príznaky podľa pacienta? | AUPRC na DS2 z 0,33 na 0,43 (skorá sada príznakov) | áno |
| Báza pre riedkosť (krížová validácia DS1, AUPRC) | DCT 0,787, Haar 0,771, db2 0,767, DFT 0,763 | predvolená DCT, voliteľné všetky štyri |
| Stačia samotné príznaky riedkosti? | AUPRC najviac 0,55 | len spolu s ostatnými |
| Fibrilácia predsiení: les, alebo jedno číslo z RR? | nájdené intervaly na DS2: 9 z 24 oproti 24 z 24 | pravidlo z RR |
| Pravidlo RR na AFDB (jeden pohľad) | senzitivita okien 0,95, AUROC 0,96, 224 z 226 intervalov | ponechané |
| Nepravidelný rytmus vo verdikte | AFDB senzitivita 0,96, špecificita 0,82; NSRDB špecificita 0,97 | ponechané |

## Vývoj autoenkodéra

| Krok | AUPRC na DS2 | Poznámka |
|---|---|---|
| Len zdraví, vstup signál / DFT / Haar / db2 | 0,346 / 0,348 / 0,418 / 0,403 | výstup z konzoly, nie je v `results` |
| Najlepší samostatný autoenkodér (`phase25`) | 0,438 | vybraný na DS1 |
| Autoenkodéry tvaru a príznakov (`phase26`) | 0,554 | |
| Široký, maskovaný a príznakový (`phase28`) | 0,609 | použitý v aplikácii; les v tom istom behu 0,584 |

## Neprijaté

| Vyskúšané | Výsledok | Prečo nie |
|---|---|---|
| Detektory po skupinách príznakov; kalibrácia skóre podľa pacienta | AUPRC 0,66 a 0,58 oproti 0,79 | zreteľne horšie |
| Prvý autoenkodér, rekonštrukčná chyba (krížová validácia DS1) | AUPRC 0,22-0,31 (PCA 0,29-0,31) oproti 0,79 | oveľa horšie |
| Kód prvého autoenkodéra plus les | AUPRC na DS1 0,70-0,72 oproti 0,79 | nižšie |
| Kódy finálnych autoenkodérov plus les (`phase32`), senzitivita pri 10/h | DS2 z 0,18 na 0,31, SVDB z 0,40 na 0,33, LTDB z 0,61 na 0,46 | nesplnilo vopred dané pravidlo |
| Priemer lesa a autoenkodéra (`phase30`), senzitivita pri 10/h | DS2 0,34, SVDB 0,37, LTDB 0,62 (les 0,19, 0,39, 0,60) | zisk nie je konzistentný |
| Pravidlo predčasných úderov (`phase31`), senzitivita na DS1 pri 10/h | 0,47 bez neho, najviac 0,33 s ním | horšie |
| Prah z prvých minút každého záznamu | nájdené epizódy na DS2 0,20 | oveľa horšie |
| Odstránenie alarmov v zašumených úsekoch | žiadny filter neprekonal „žiadny“ na vývojových dátach | zašumené údery sa len označia |
| Vyradenie okien bez EKG; kombinovaný klasifikátor kvality | zachytil 34 % šumu pohybu elektród, požadovalo sa 90 % | pridané len textové upozornenie |
| Posuvník „falošné alarmy za hodinu“ | skutočný počet sa líši od nastaveného | odstránený; aplikácia alarmy počíta |

## Porovnanie s učením s anotáciami

Gradient boosting na tých istých príznakoch, 10 falošných epizód za hodinu na DS2: nájdené epizódy 0,89
oproti 0,53 (V 1,00 oproti 0,58, S 0,54 oproti 0,36). Projekt ostáva zámerne bez anotácií.

## Pravidlo verdiktu

Kalibrované na DS1, zmrazené, raz použité na LTDB (10-minútové úseky): senzitivita 0,95, špecificita 0,25,
„kontrola“ pri 90 % úsekov. Je to len slabý filter.

## Pretrénovanie a nedotrénovanie

| Isolation Forest | Krížová validácia DS1 | DS2 |
|---|---|---|
| AUROC | 0,965 | 0,880 |
| AUPRC | 0,787 | 0,541 |

(Verzia detektora v čase kontroly.) Na nových pacientoch je kvalita zreteľne nižšia; z týchto čísel sa nedá
oddeliť vplyv výberu nastavení na DS1 od rozdielov medzi pacientmi.

### Autoenkodéry použité v aplikácii (`scripts/check_deep_fit.py`)

Všetky tri siete sa natrénovali znova s nastaveniami, seedmi a delením ako v aplikácii; široká a
maskovaná presne zopakovali validačnú chybu dodávaných váh, príznaková takmer (0,0377 oproti 0,0372).
Hranice pre pomer chyby na odložených a trénovacích osobách boli určené pred behom: do 1,2 bez výrazného
pretrénovania, do 1,5 mierne, nad tým pretrénovanie.

![Kontrola autoenkodérov z aplikácie](img/fig_autoencoder_fit.png)

Štyri foldy po osobách, každá zdravá osoba je raz odložená (trénovacia strata, priemer foldov):

| Sieť | Trénovacie | Odložené | Lineárny model | Odložené / trénovacie (rozpätie foldov) | Záver |
|---|---|---|---|---|---|
| Široká | 0,0260 | 0,1078 | 0,4522 | 4,44 (1,6-8,9) | pretrénovaná |
| Maskovaná | 0,0475 | 0,2827 | 0,3875 | 6,09 (1,6-16,0) | pretrénovaná |
| Príznaková | 0,0345 | 0,0374 | 0,0388 | 1,10 (0,8-1,5) | bez výrazného pretrénovania |

- Ani jedna sieť nie je v žiadnom folde nedotrénovaná voči lineárnemu modelu (PCA alebo hrebeňová regresia).
- Priemer maskovanej siete dvíha jeden fold (odložené 0,74, ostatné tri 0,09-0,17); bez neho je rozdiel
  menší, ale stále nad hranicou.
- Široká sieť sa na hranici 40 epoch ešte zlepšovala, takže jej validačná chyba by mohla ďalej klesnúť;
  dlhší tréning sa neskúšal.

Dodávané váhy, chyba na normálnych úderoch (medián cez osoby; široká a maskovaná: chyba stredného úderu):

| Skupina | Osoby | Široká | Maskovaná | Príznaková |
|---|---|---|---|---|
| Zdraví, na ktorých sa učila | 14 | 0,020 | 0,037 | 0,067 |
| Zdraví, odložení (validácia) | 3 | 0,072 | 0,125 | 0,088 |
| Zdravý, nikdy nepoužitý (16265) | 1 | 0,034 | 0,057 | 0,096 |
| MIT-BIH DS1 | 22 | 0,168 | 0,316 | 0,133 |
| MIT-BIH DS2 | 22 | 0,258 | 0,436 | 0,140 |
| SVDB | 78 | 0,293 | 0,508 | 0,186 |

Na iných databázach je chyba ešte vyššia: pacienti aj podmienky záznamu sa líšia od zdravých osôb z tréningu.

Tréning na menšom počte osôb (odložený fold 1; po jednom behu):

| Osoby v tréningu | Široká, odložené | Maskovaná, odložené | Príznaková, odložené | DS1 AUPRC spoločného skóre |
|---|---|---|---|---|
| 2 | 0,183 | 0,204 | 0,042 | 0,764 |
| 4 | 0,159 | 0,183 | 0,042 | 0,708 |
| 7 | 0,097 | 0,129 | 0,038 | 0,717 |
| 10 | 0,084 | 0,130 | 0,038 | 0,737 |

Viac osôb znižuje rekonštrukčnú chybu na nových ľuďoch (široká sieť sa ešte neustálila), ale DS1 AUPRC
s tým nerástlo. Pravdepodobný dôvod, samostatne neoverený: skóre delí chybu krivky mediánom 300
predošlých úderov toho istého záznamu, čím odstráni veľkú časť osobnej úrovne chyby.

### Viac zdravých osôb (`scripts/research/phase34_more_healthy.py`)

Tie isté tri siete sa natrénovali znova s 24 zdravými osobami z databázy Fantasia navyše (38 osôb v
tréningu namiesto 14). Pravidlo bolo určené pred behom: model sa vymení, len ak DS1 AUPRC stúpne aspoň o
0,01 a nenájde sa menej epizód.

Chyba na odložených osobách / trénovacia chyba (1 = bez rozdielu):

| Sieť | Odložení NSRDB: starý, nový | Test Fantasia (8 osôb): starý, nový |
|---|---|---|
| Široká | 3,81, 3,26 | 6,90, 2,67 |
| Maskovaná | 2,91, 3,01 | 7,05, 5,12 |
| Príznaková | 1,20, 1,06 | 1,33, 1,12 |

| DS1 | AUPRC | AUROC | Nájdené epizódy | Falošné epizódy za hodinu |
|---|---|---|---|---|
| Model v aplikácii | 0,735 | 0,942 | 0,732 | 10,0 |
| S Fantasiou | 0,728 | 0,929 | 0,686 | 9,0 |

AUPRC sa zmenilo o -0,007 (95 % interval cez záznamy -0,041 až +0,017), preto ostal model z aplikácie.
Rozdiel sa zmenšil najmä na Fantasii, kde porovnanie zvýhodňuje nový model, lebo sa učil z tej istej
databázy. Na osobách z NSRDB sa zmenil málo. Viac zdravých osôb tu detekciu nezlepšilo.
Celý výstup: [results/phase34.txt](results/phase34.txt).
