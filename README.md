# Samsung Lions FA Valuation & 2027 Monte Carlo Simulation (2023–2026 KBO)

**English** | [한국어](README.ko.md)

> **The Scoreboard Is Lying About Won Tae-in and Gu Ja-wook in Opposite Directions** — Decomposing Samsung Lions' twin free-agency dilemma using **882,837 3D tracked pitches**, **226,819 plate appearances**, process expected stats (`xERA` / Empirical-Bayes `xwOBA`), **8D/10D skill PCA embeddings (`72.1%` / `69.9%` 2D variance)**, KBO-wide **ABS Elevator** proof (`p = 0.00003`), and a **10,000-run 2027 Monte Carlo simulation**.

![Hero — Daegu Samsung Lions Park](magazine/hero_대표사진_16x9.jpg)

---

## Executive Findings

After an 83-win (2nd place) 2026 campaign, the Samsung Lions face a defining front-office crossroads: the potential simultaneous departure of franchise pillars **Won Tae-in** (`7–9, ERA 4.52, WAR 3.36`) and **Gu Ja-wook** (`AVG .371, OPS 1.039, wOBA .448, WAR 5.60`). Separating high-repeatability skill from single-season noise flips the surface narrative completely:

### 1. Mirror-Image Market Mispricing (`2026` Surface vs. Underlying Skill)

| Player | 2026 Surface | 2026 Expected Process | 2026 Actual WAR | 2026 Skill `xWAR` | 2027 Projected `xWAR` | Valuation Takeaway |
|---|---|---|---:|---:|---:|---|
| **Won Tae-in** (Age 27 in 2027) | `ERA 4.52` · `BABIP .347` (#4/41) | **`xERA 3.56`** · **`FIP 3.46`** (4-yr best) | 3.36 | **4.31** | **4.61** | Severe bad-luck underpricing (`+0.96` gap, #5 unluckiest); **7 core 3D/process metrics hit 4-yr highs** |
| **Gu Ja-wook** (Age 34 in 2027) | `wOBA .448` · `BABIP .415` (#1/95) | **`xwOBA .412`** · `BB% 13.3%` (career high) | 5.60 | **4.33** | **4.58** | Real plate-discipline gain (`Chase% 33.2% → 26.3%`) plus `+65p` BABIP overheat (`+36p wOBA` bubble) |

- **YoY Repeatability Proof (2023–2026 KBO)**: Pitcher `ERA (r = 0.335)` and `BABIP (r = 0.304)` and Batter `BABIP (r = 0.232)` are noisy; Pitcher velocity (`0.933`), `BB% (0.764)`, `Location+ (0.752)`, `Pitching+ (0.731)`, `Whiff% (0.720)` and Batter `Whiff% (0.877)`, `K% (0.819)`, `Chase% (0.807)`, `HR% (0.746)` persist.
- **Won Tae-in's Honest Archetype**: `Location+ 111.67` (4 straight years `111+`), `Pitching+ 111.20`, `FF v50 144.93 km/h`, `iVB 10.71"`, `Edge% 36.5%`, `Whiff% 21.0%`, `CH Whiff% 32.5%`, `K% 18.5%`, `HR% 0.95%` (down 3× from `2.97%`), while pure `Stuff+` ticked from `104.27 → 99.35` — confirming an elite precision/tunneling starter rather than a pure power thrower.

![FIG 01 — Surface vs Underlying Mispricing](magazine/charts/fig1_surface_vs_underlying_mispricing.png)

### 2. High-Dimensional Skill Embeddings & Clone Search (`2024–2026` ABS Era)

All `3-NN` uniqueness ranks and nearest-clone distances are computed in the **full 8D/10D standardized spaces (`100%` variance)**; 2D PCA projections preserve pairwise distances with `r = 0.92` (batters) and `r = 0.93` (starters).

- **Gu Ja-wook (`8D Repeatable Skill Batters, N = 125`, excluding noisy `BABIP`; `2D PCA = 72.1%`)**: **Uniqueness `#21 / 125` (Top 16.8%**, `3-NN = 1.79` vs. median `1.26`). Closest clones are all rival superstars/foreign sluggers (**Rojas `1.53`**, **Diaz `1.84`**, **Song Sung-mun `2.00`**, **Austin `2.08`**, **Choi Hyoung-woo `2.64`**), and he is park-neutral (`LaPak .422 vs. Away .421`). Practically irreplaceable 1-for-1 in domestic FA.
- **Won Tae-in (`10D Pitching Skill & Command Starters, N = 68`, excluding extreme submarine outlier Ko Young-pyo; `2D PCA = 69.9%`, `PC1–3 = 80.7%`)**: Rank `#50 / 68` (`3-NN = 1.60` vs. median `1.93`), yet **5 of his 7 closest clones are foreign starters** (**Reyes `1.47`**, **Kelly `1.65`**, **Logan `1.73`**, **Jurado `1.87`**, **Tolhurst `1.92`**); the ONLY domestic clones are **Ryu Hyun-jin (`1.68`)** and **Koo Chang-mo (`1.85`)**. Combined with **3.47 cm FF–offspeed release tunneling (#4 KBO)** and **LaPak immunity (`LaPak wOBA .302 < Away .320`)**, he functions as a foreign-caliber ace on a domestic slot.

![FIG 02 — High-Dimensional Vector Embedding & Uniqueness](magazine/charts/fig2_vector_embedding_uniqueness.png)

### 3. Hidden Externalities: KBO-Unique "ABS Elevator" (`p = 0.00003`) & Teammate Spillover

- **ABS Elevator (`2024–2026`)**: Across all KBO same-pitcher consecutive PAs (pitches 1–2), when ABS zone ceiling jumps **`≥ +10 cm` (`N = 3,963`)**, Too-Low pitch rate rises from **`21.32% → 23.97%` (`p = 0.00003`)** and Ball% rises **`39.41% → 42.42%` (`p = 0.00025`)** — while **`≤ -10 cm` drops (`N = 1,949`)** flip symmetrically to **`18.01%`** Too-Low. Samsung is the **only club systematically wielding this weapon (`6.76%` `≥12 cm` jumps, 4.3× #2 SSG `1.59%`)**, where Gu/Diaz (`55 cm`) following Kim Ji-chan/Kim Seong-yun (`47 cm`) saw BB% jump from `7.1%` (2023 human) to `12.6%` (2024–2026 ABS, Too-Low `25.3%`).
- **Controlled Absence OLS (`2024–2026, N = 430G`, Year FE + Home/Away + Opponent Win%)**: With Gu Ja-wook in the lineup, Samsung scored **`+1.53 runs/G` (`p = 0.0035`)** and won **`+18.5%p` more games (`p = 0.0118`)**; teammate wOBA dropped `.337 → .321 (-16p)` in his 54 absent games (**Kim Young-woong `-76p`**, **Kim Seong-yun `-44p`**, **Diaz `-36p`**, **Lee Jae-hyeon `-24p`**). *(Caveat: short-window slump confounding is explicitly separated from direct `+4.6 xWAR` in the simulation.)*

![FIG 03 — Hidden Externalities: ABS Elevator & Teammate Spillover](magazine/charts/fig3_hidden_externalities_abs_lapak.png)

### 4. Roster Depth Buffer & 10,000-Run 2027 Monte Carlo Simulation

Won + Gu's share of Samsung total WAR fell from **`31.3%` in 2023 (`61W, 8th`)** to **`17.5%` in 2026 (`83W, 2nd`)** as non-Won domestic pitching surged `0.94 → 14.24 WAR` (15×) and 6th+ batter depth rose `-0.33 → +4.55 WAR`. Using a 40 team-season KBO win model (`W = 41.67 + 0.828·DomWAR + 0.506·ForWAR`, `R² = 0.832, RMSE = 4.22W`):

| 2027 Front-Office Scenario | Domestic WAR | Mean Wins | P10–P90 Band | Playoff (Top-5) | Top-2 |
|---|---:|---:|---:|---:|---:|
| **Both Retained (Baseline)** | 37.7 | **79.9W** | 74.2–85.7W | **90.6%** | 37.9% |
| **Only Gu Ja-wook Retained** (`+4.6 xWAR`) | 33.1 | 76.1W | 70.4–81.9W | 70.8% | 13.7% |
| **Only Won Tae-in Retained** (`+4.6 xWAR`) | 33.1 | 76.0W | 70.3–81.8W | 70.0% | 13.4% |
| **Both Depart (No Replacement)** | 28.5 | **72.3W** | 66.4–78.1W | **39.6%** | 3.2% |
| **Both Depart + Moneyball Aggregate (`+7.8 WAR`)** | 36.3 | **78.7W** | 72.9–84.5W | **85.8%** | **28.7%** |

![FIG 04 — Depth Buffer & 2027 Monte Carlo Simulation](magazine/charts/fig4_front_office_decision_and_2027_mc.png)

---

## Repository Structure

```text
├── magazine/
│   ├── KU_SDA_매거진_원고_삼성FA가치평가.md     # Full Korean KU-SDA magazine feature (GFM-safe)
│   ├── KU_SDA_매거진_웹프리뷰.html              # Responsive standalone HTML editorial preview
│   ├── hero_대표사진_16x9.jpg                   # Daegu Samsung Lions Park night facade (CC BY-SA 3.0)
│   └── charts/                                 # 4 editorial charts (SVG + 2.5x Retina PNG)
├── reports/
│   └── KU_SDA_삼성FA가치평가_리포트.pdf          # Clean 5-page print-ready executive report
├── outputs/data/
│   ├── samsung_fa_valuation_verified.json      # Complete verified metrics & simulation JSON
│   ├── 01_won_gu_yearly_xstats.csv             # 2023–2026 Won Tae-in & Gu Ja-wook surface vs xStats
│   ├── 02_kbo_vector_embedding_clones.csv      # 10D/14D PCA uniqueness ranks & nearest clones
│   ├── 03_abs_elevator_and_gu_spillover.csv    # 10-team ABS jumps + Gu absence teammate spillover
│   └── 04_samsung_2027_montecarlo_scenarios.csv # 2027 10,000-run Monte Carlo scenario table
└── scripts/
    ├── portfolio_demo.py                       # Zero-dependency instant summary verifier
    ├── compute_samsung_fa_valuation.py         # Full KBO 882K-pitch empirical pipeline (CLI)
    └── make_samsung_fa_charts.py               # Portable SVG/PNG editorial chart generator
```

## Quick Verification

```bash
python3 scripts/portfolio_demo.py
```

## Data Scope & Attribution
- Raw 3D KBO pitch tracking & Statiz seasonal records are not redistributed in this repository; all aggregated tables, verified JSON metrics, publication charts, and scripts are openly inspectable here.
- Hero photograph: Wikimedia Commons, *Daegu Samsung Lions Park* (Author: 한림, CC BY-SA 3.0).
- License: [MIT](LICENSE)
