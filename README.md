# American Put Option Pricing — Methods, Calibration, and Report

This repository contains a **notebook-first** workflow and a small **Python package (`src/`)** for pricing **American put options with discrete dividends**, plus a **C++ penalty solver** for speed. It also includes **volatility surface calibration** (SVI & ML) and **yield curve construction**. A write-up is provided in `report/report.pdf`.

> **Key methods:** Finite-Difference (VI/LCP with PSOR), Penalty method, Longstaff–Schwartz Monte Carlo.  
> **Calibration:** SVI & ML vol surfaces, Monotone Convex vs Hagan–West yield curves.

---

## 📂 Repository Layout

```
.
├── cpp/                         # C++ implementations (penalty solver, dividends, interpolation)
│   ├── main.cpp
│   ├── penalty_solver.cpp /.hpp
│   ├── dividend_utils.cpp /.hpp
│   ├── interpolation.cpp /.hpp
│   └── test
│
├── data/                        # Market data, benchmarks, and saved params
│   ├── spy_american_put_mid_price.csv
│   ├── spx_option_chain_2025-07-22.csv
│   ├── daily_treasury_par_rates.csv
│   ├── american_put_pricing_clean.csv
│   ├── american_option_penalty_m100.csv
│   ├── american_option_penalty_m500.csv
│   ├── american_option_penalty_mflex.csv
│   └── svi_params_2025-07-22.pkl
│
├── notebooks/                   # Reproducible research notebooks (run top-to-bottom)
│   ├── 1_finite_difference_methods.ipynb
│   ├── 2_longstaff_schwartz_monte_carlo.ipynb
│   ├── 3_penalty_method_with_dividends.ipynb
│   ├── 4_volatility_calibration_ml.ipynb
│   ├── 5_volatility_calibration_svi.ipynb
│   └── 6_yield_curve_fitting.ipynb
│
├── src/                         # Lightweight Python package (editable install)
│   ├── pricing/                 # FD (VI/PSOR), penalty, LSMC
│   │   ├── finite_difference_div.py
│   │   ├── penalty.py
│   │   └── monte_carlo.py
│   ├── vol/                     # SVI models & fitting
│   │   ├── svi.py
│   │   └── svi_fit.py
│   └── curves/                  # Curve building
│       ├── hagan_west.py
│       ├── hagan_west_parbuilder.py
│       └── yield_curve_calibration.py
│
├── report/
│   └── report.pdf               # Project write-up
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

**Python (3.10+)**

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# optional: install package in editable mode so notebooks can import from src/
pip install -e .
```

**Optional ML extras** (for `4_volatility_calibration_ml.ipynb`):
```bash
pip install -r requirements-ml.txt
```

**C++ (C++17)**

```bash
cd cpp
g++ -O3 -std=c++17 main.cpp penalty_solver.cpp dividend_utils.cpp interpolation.cpp -o penalty_solver
./penalty_solver ../data/american_put_pricing_clean.csv
```

---

## 📚 Notebooks (run in order)

1. **1_finite_difference_methods.ipynb** — American Put with **discrete dividends** using **Crank–Nicolson** and **LCP/PSOR** projection.  
2. **2_longstaff_schwartz_monte_carlo.ipynb** — **LSMC** with dividends applied on paths; regression-based continuation values.  
3. **3_penalty_method_with_dividends.ipynb** — Penalty formulation for early exercise with discrete dividends.  
4. **4_volatility_calibration_ml.ipynb** — ML-based vol surface calibration (scikit-learn / TensorFlow-Keras).  
5. **5_volatility_calibration_svi.ipynb** — **SVI** parameterization & calibration; persists `svi_params_*.pkl`.  
6. **6_yield_curve_fitting.ipynb** — **Monotone Convex** vs **Hagan–West** curve construction from par rates.

> The notebooks expect CSVs under `./data`. Column schemas are documented inline where `pd.read_csv(...)` is called.

---

## 📚 Notebooks (run in order)

1. **Finite Difference (LCP/PSOR)**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/1_finite_difference_methods.ipynb)

2. **Monte Carlo (Longstaff–Schwartz)**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/2_longstaff_schwartz_monte_carlo.ipynb)

3. **Penalty Method with Dividends**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/3_penalty_method_with_dividends.ipynb)

4. **Volatility Calibration (ML)**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/4_volatility_calibration_ml.ipynb)

5. **Volatility Calibration (SVI)**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/5_volatility_calibration_svi.ipynb)

6. **Yield Curve Fitting (Monotone Convex vs Hagan–West)**  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ptrairata/american_option_pricing/blob/main/notebooks/6_yield_curve_fitting.ipynb)


---

## 🧩 Using the Python package

After `pip install -e .`, typical usage looks like:

```python
import numpy as np
from pricing.finite_difference_div import price_american_put_fd
from pricing.penalty import penalty_american_put
from pricing.monte_carlo import longstaff_schwartz
from vol.svi import total_variance_svi
from curves.hagan_west import interpolate_curve

# Example FD call (API may differ slightly based on your module):
price = price_american_put_fd(K=50, T=1.0, r=0.05, sigma=0.25,
                              S_max=150, M=200, N=2000,
                              dividends=[(0.5, 2.0)])
print(price)
```

---

## 💻 C++ penalty solver

- `penalty_solver.*` implements the penalty method (Crank–Nicolson time stepping) with **discrete cash dividends** and interpolation utilities.
- `main.cpp` provides a simple CLI that reads an input CSV (e.g., `american_put_pricing_clean.csv`) and writes model outputs.

```bash
cd cpp
g++ -O3 -std=c++17 main.cpp penalty_solver.cpp dividend_utils.cpp interpolation.cpp -o penalty_solver
./penalty_solver ../data/american_put_pricing_clean.csv
```

---

## 📊 Data overview

- `spy_american_put_mid_price.csv` — SPY American puts **mid** prices for comparison/calibration.
- `spx_option_chain_2025-07-22.csv` — SPX snapshot used for vol calibration.
- `daily_treasury_par_rates.csv` — par rates with `Date` column for curve building.
- `american_option_penalty_m100.csv`, `american_option_penalty_m500.csv`, `american_option_penalty_mflex.csv` — benchmark penalty runs.
- `svi_params_2025-07-22.pkl` — saved SVI parameters.

---

## ✅ Reproducibility

- Notebooks are deterministic where possible (Monte Carlo seeds set).
- Early-exercise constraints are enforced via PSOR (FD) or penalty formulation.
- Discrete dividends are handled explicitly (jump/shift on ex-dates).

---

## 📖 References

- Brennan & Schwartz (1977) — *Valuation of American Put Options*  
- Longstaff & Schwartz (2001) — *Valuing American Options by Simulation*  
- Hagan & West (2008) — *Interpolation Methods for Curve Construction* (Monotone Convex / Hagan–West)  
- Gatheral (2004) — *SVI*  
- Hull — *Options, Futures, and Other Derivatives*

---

## 📜 License

MIT (unless specified otherwise).