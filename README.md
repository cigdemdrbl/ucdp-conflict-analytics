# UCDP Conflict Analytics (1989–2025)

Team project from the Workintech Data Analyst program. We analysed every recorded organised-violence event from 1989 to 2025 (UCDP GED v26.1, 417,968 events) together with World Bank WDI country indicators. We asked five questions, answered them in a Data Studio dashboard, and built a model that flags conflict events likely to become high-fatality (25+ deaths).

**Live dashboard:** [Data Studio report](https://datastudio.google.com/reporting/36a54941-0df0-4e27-96df-e356796f35cc) (in Turkish; see the [reading note](#reading-the-dashboard))

![Dashboard cover](dashboard/01_cover.png)

## Questions

1. Do arms imports increase conflict deaths in the following years?
2. Where and when do conflict deaths concentrate?
3. Which actor types kill more civilians?
4. How have state-based, non-state and one-sided violence changed over the last decade?
5. Two machine-learning questions: where do conflicts cluster in space (DBSCAN), and can we predict a high-fatality event from what is known when it starts?

## Data and tools

| | |
|---|---|
| **Data** | [UCDP Georeferenced Event Dataset (GED) v26.1](https://ucdp.uu.se/downloads/): one row per violent event, with date, location, actors and best-estimate deaths. [World Bank WDI](https://databank.worldbank.org/source/world-development-indicators): military spending (% of GDP), arms imports, GDP per capita, population. |
| **Storage and SQL** | Google BigQuery |
| **Analysis and ML** | Python (Colab): pandas, SciPy, scikit-learn, LightGBM, SHAP |
| **Dashboard** | Data Studio (formerly Looker Studio), connected to BigQuery |

## Key findings

### 1. Arms imports: group differences, but no linear relationship

![Imports vs deaths](dashboard/03_imports_vs_deaths.png)

- ANOVA across import levels (p = 0.045) and a t-test (p = 0.0007) both reject the null hypothesis: deaths in the following year differ between import groups.
- The correlation between imports and deaths is practically zero (r = −0.05). With this many observations, small differences become statistically significant, but they do not form a straight-line relationship. The highest deaths occur in the *low* import group, not the highest.
- The ML model points the same way. Adding lagged WDI indicators (arms imports, military spending, income, population) leaves its performance unchanged (PR-AUC 0.084 → 0.084).

### 2. Deaths are concentrated in a few places and moments

![Deaths over time](dashboard/04_deaths_over_time.png)

- 4.26 million deaths across 126 countries. **10 countries account for 73%** of them.
- The 1994 Rwandan genocide is the largest single peak: about 772,000 deaths in roughly 100 days, **about 18% of all deaths in 37 years**. Over 99% of the victims were civilians. A single country-year like this dominates any total or average, so we analyse it separately.
- Civilians make up 1.57 million deaths (37%) overall.
- After 2021, deaths rose again with the wars in Ethiopia (Tigray) and Ukraine, passing 300,000 in 2022.

![Top 10 countries](dashboard/05_top10_countries.png)

### 3. Civilian harm: the total and the typical case tell different stories (2016–2025)

![Actor types](dashboard/06_actor_types_civilians.png)

- In total, non-state groups killed more civilians (about 130,000 vs 33,000 by states). But about 62,000 of these come from one actor in one year (SFA, 2025).
- In a typical actor-year, **states kill more civilians** (median 87 vs 61).
- So "non-state actors are more dangerous" is not supported by the data. Risk comes from a few extreme actors rather than from an actor type. Reports should show the median next to the total.

Notebook: [`notebooks/civilian_harm_by_actor_type_tests.ipynb`](notebooks/civilian_harm_by_actor_type_tests.ipynb)

### 4. More events, lower intensity, until one-sided violence jumped in 2025

![Violence types](dashboard/07_violence_types_trend.png)

- After the 2021–2022 peak, the number of events kept rising while deaths per event fell.
- In 2025, one-sided violence against civilians rose sharply.
- Geographically, state-based war (Ukraine, Ethiopia) became dominant again, while Mexico (cartels, non-state) and Sudan (one-sided) emerged as new hotspots.

![Geographic shift](dashboard/08_geographic_shift.png)

### 5a. DBSCAN finds conflict zones that cross borders

![DBSCAN hotspots](dashboard/09_dbscan_hotspots.png)

DBSCAN clusters events by location alone, without country labels. The largest cluster spans the **Syria–Iraq** border as one zone. Ranked by number of events, the main hotspots are Syria–Iraq, Afghanistan and Ukraine, followed by Mexico, DR Congo, Yemen and Myanmar.

### 5b. Predicting high-fatality events

Notebook: [`notebooks/ucdp_high_fatality_prediction.ipynb`](notebooks/ucdp_high_fatality_prediction.ipynb)

![High-fatality model](dashboard/10_high_fatality_model.png)

**Setup**
- **Target:** whether an event has 25 or more deaths. Only 2.9% of test events do, so accuracy is meaningless. We report PR-AUC, recall and precision.
- **Time-based split:** train 1990–2020, validate 2021, test 2022–2025. The test period starts with the Russia–Ukraine war, which the model never saw in training.
- **Features known when the event starts:** violence type, region, month, whether the attacker is a government, and the country's and actor's recent history (previous year; last 30 days, excluding the event itself).
- **No country names as features.** The model learns "a country with many deaths in the last 30 days", not "Sudan", so it can generalise to new conflicts.

**Results (test 2022–2025, 104,271 events)**

| Model | PR-AUC | vs. random (0.029) |
|---|---|---|
| Logistic regression | **0.084** | 2.9× |
| LightGBM | 0.079 | 2.7× |

- The simpler model performs as well as the gradient-boosted one, so the dashboard uses logistic regression. LightGBM is kept for SHAP explanations.
- **Ranking is the practical use.** Reviewing the riskiest 20% of events catches **54% of high-fatality events** (2.7× random). In the top 5%, 11.0% of events are high-fatality, against 0.5% in the bottom 20%.
- **Most important features (SHAP):** the country's share of high-fatality events last year, high-fatality events in the country in the last 30 days, and the actor's record last year. Recent violence predicts severe violence. Economic indicators do not.

**Measuring leakage on purpose.** A second feature set adds information that is only known after an event is reported: duration, number of sources, precision of location and date. PR-AUC jumps from 0.079 to 0.241. This shows how much of an apparently strong result would come from "news value" rather than early warning, so the post-event features are excluded from the main model.

**Limitations**
- Predictive, not causal.
- Because the model learns from recent history, it struggles with the first days of a new war or a sudden escalation (structural breaks).
- UCDP is built from media reports, so events in places with weak news coverage may be missing.
- Precision is low (about 8% at the 20% review level). This is a prioritisation tool for analysts, not an alarm system.

## Reading the dashboard

- The dashboard is in Turkish, and number abbreviations follow Turkish: **B** = thousand (*bin*), **Mn** = million, **Mr** = billion, **Tn** = trillion.
- On the actor page, set the year slider to **2016–2025**. The page opens on 1989–2025 by default, which pulls in Rwanda 1994.

All screenshots are in [`dashboard/`](dashboard/).

## Repository structure

```
├── dashboard/   # Data Studio screenshots (10 pages)
├── notebooks/
│   └── ucdp_high_fatality_prediction.ipynb   # high-fatality event model (BigQuery → features → LR / LightGBM / SHAP)
│   ├── civilian_harm_by_actor_type_tests.ipynb   # state vs non-state actors (Mann-Whitney, bootstrap, sensitivity)
└── README.md
```

## Team

Ata Laçin Tan, Çiğdem Durbal, Hasan Aydos, Furkan Yurtbak

**My focus:** which actor types cause more civilian harm (question 3, dashboard page 6), including the comparison of totals and medians for state and non-state actors, and the high-fatality event prediction model (joint work, notebook in this repository). I also sourced the UCDP dataset and proposed the project topic.

## Data citation

Sundberg, Ralph and Erik Melander (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research* 50(4). Data: Uppsala Conflict Data Program, [ucdp.uu.se](https://ucdp.uu.se).

