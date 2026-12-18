# TUI 01 – Predikcia energetickej náročnosti budov

**Oleksandr Kitik a Stanislav Chorny**  
Technická univerzita v Košiciach, Strojnícka fakulta  
Priemyselná mechatronika, 1. ročník inžinierskeho štúdia  
Predmet Techniky umelej inteligencie

Z ôsmich parametrov budovy odhadujeme tepelnú záťaž Y1. Stĺpec Y2 sa nenačítava. Všetky modely sú implementované v PyTorch. Súčasťou projektu sú už natrénované váhy, dáta aj výsledky.

[Správa (PDF)](docs/TUI01_Sprava.pdf) · [Prezentácia (PDF)](docs/TUI01_Obhajoba.pdf) · [Výsledky testu](results/random/test.csv)

## Spustenie

Použite Python 3.12 a terminál v adresári s týmto README.

```bash
python -m venv .venv
```

V Linuxe alebo macOS aktivujte prostredie príkazom `source .venv/bin/activate`. V prostredí Windows PowerShell použite `.\.venv\Scripts\Activate.ps1`.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py --row 17
```

Demo načíta uložené modely, overí predikcie proti CSV a zobrazí vybraný riadok pôvodného zošita (2 až 769). Pre riadok 17 dostaneme Y1 = 15,98 a odhady LR ≈ 23,361, MLP1 ≈ 16,637, MLP2 ≈ 17,372. Druhé rozdelenie vyskúšajte cez `python demo.py --split shapes --row 18`.

## Zopakovanie experimentov

```bash
python train.py
python plots.py
```

Trénovanie prepíše výsledky oboch experimentov. Grafy sa vytvárajú z nových CSV. Internet je potrebný iba na inštaláciu balíkov. Pri iných verziách knižníc alebo inom procesore sa môžu výsledky mierne líšiť.

- `results/random` obsahuje náhodné rozdelenie 538/115/115. Generátor NumPy aj PyTorch používajú semeno 42.
- `results/shapes` obsahuje oddelené tvary 512/128/128. X1 = 0,86 a 0,69 slúžia na validáciu, X1 = 0,79 a 0,66 na test.
- `validation.csv` uvádza počty parametrov, najlepšie epochy, dĺžku tréningu a RMSE. Pri LR sa epochy neuplatňujú. `curve_*.csv` zachytávajú RMSE po epochách.
- `test.csv` obsahuje finálne metriky. `predictions.csv` priraďuje vzorky do množín a obsahuje predikcie v pôvodnej mierke. Súbory PT uchovávajú vybrané váhy aj štatistiky škálovania.
- V priečinku `docs` je správa a prezentácia. HTML otvorte lokálne v prehliadači. Šípky menia snímku. Na siedmej snímke možno vybrať ktorýkoľvek testovací prípad z hlavného experimentu. Ide o uložené výstupy. Výpočet zo samotných váh predvediete cez demo.py.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LR | 1,972 | 2,812 | 0,9243 |
| MLP1 (16) | 0,483 | 0,630 | 0,9962 |
| MLP2 (16, 8) | 0,367 | 0,482 | 0,9978 |

Tabuľka platí pre náhodné rozdelenie. Pri dvoch vynechaných tvaroch vyšla najnižšia MAE 5,389 pre MLP1. Ide o simulácie a jednu konkrétnu voľbu tvarov.

![Porovnanie MAE pri známych a nových tvaroch budov](results/compare.png)

## Dáta a literatúra

1. A. Tsanas a A. Xifara (2012). [Energy Efficiency, UCI 242](https://archive.ics.uci.edu/dataset/242/energy+efficiency). [DOI](https://doi.org/10.24432/C51307). Pôvodný nezmenený súbor `data/ENB2012_data.xlsx` je priložený pod licenciou [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vlastné úpravy v odvodených súboroch zahŕňajú výber a pomenovanie stĺpcov, rozdelenie, predikcie a vizualizácie.
2. A. Tsanas a A. Xifara (2012). [Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools](https://doi.org/10.1016/j.enbuild.2012.03.003). Energy and Buildings, 49, 560–567.
3. D. P. Kingma a J. Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR.
