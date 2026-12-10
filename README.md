# Market-Level A/B Testing Simulation of Surge Pricing

An end-to-end data science and experimentation notebook (`market_elasticity_ab_testing(2).ipynb`) that simulates a market-level A/B test on NYC High-Volume For-Hire Vehicle (hvFHV) trip records to answer:

> **Does surge pricing reduce rider acceptance, and if so, is the revenue lift sufficient to offset the drop?**

## Project Overview

The notebook implements a complete experimentation workflow—from multi-source data ingestion and exploratory data analysis (EDA) to market segmentation, logistic demand simulation, hypothesis testing, and arc price elasticity analysis.

### Pipeline Stages

1. **Setup & Data Ingestion**
   - Automatically checks a primary local `Data` directory, relative/sample fallback paths, and a Microsoft Fabric Lakehouse path (`/lakehouse/default/Files/AB_data/market_level_elasticity/staged_df.parquet`) for `.parquet`, `.csv`, or `.csv.gz` files.
   - Detects whether data is already pre-staged (`IS_PRE_STAGED`) or raw.
   - Includes a **standalone synthetic fallback** (`np.random.default_rng(52)`) that generates 10,000 realistic NYC hvFHV trip records if no external dataset is present.
2. **Data Cleaning & EDA**
   - Drops 13 operational, identifier, and boolean flag columns not needed for pricing elasticity.
   - Parses `pickup_datetime` as `datetime64` and converts `trip_time` from seconds to minutes.
   - Plots a 2×3 grid of boxplots and histograms (capped at the 99th percentile) for `trip_miles`, `trip_time`, and `base_passenger_fare`.
3. **Feature Engineering & Market Segmentation**
   - Engineers five segmentation dimensions to capture heterogeneous price sensitivity:

| Feature | Definition |
| :--- | :--- |
| `is_airport` | `1` if `airport_fee > 0`, else `0` |
| `is_peak` | `1` if `pickup_hour` is in `{8, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22}`, else `0` |
| `is_weekend` | `1` if `day_of_week >= 5` (Saturday/Sunday), else `0` |
| `distance_segment` | Fixed buckets: `short≤3`, `urban3-6`, `ext urban6-11`, `airport/suburban11-26`, `very_long>26` |
| `time_segment` | Percentile buckets: `short ≤50%`, `medium 50-85%`, `long 85-99%`, `verylong >99%` |

4. **A/B Experiment Design & Surge Simulation**
   - **Randomization:** 50:50 split (`np.random.seed(42)`) into `control` and `treatment` with balance verification across `trip_miles`, `trip_time`, and `base_passenger_fare`.
   - **Treatment:** Applies a **+20% surge** (`surge_multiplier = 1.2`) to `base_passenger_fare`.
   - **Demand Model:** Models rider acceptance probability using a logistic demand curve:
     $$p_{\text{accept}} = \frac{1}{1 + \exp(\alpha \cdot (\text{fare}_{\text{exp}} - \beta))}$$
     where $\alpha = 0.05$ (price sensitivity per dollar) and $\beta = \text{median}(\text{base\_passenger\_fare})$.
   - **Outcome Simulation:** Draws `accepted ~ Bernoulli(p_accept)` and computes `revenue = fare_exp * accepted`.
5. **Statistical Hypothesis Testing**
   - **Acceptance Rate:** One-sided two-proportion Z-test ($H_1$: treatment acceptance < control acceptance) via `statsmodels.stats.proportion.proportions_ztest` with a pure `scipy.stats.norm.cdf` fallback.
   - **Revenue per Request:** Independent two-sample T-test (`scipy.stats.ttest_ind`) comparing control and treatment revenue.
6. **Price Elasticity & Segment Deep Dive**
   - Computes **Arc (Midpoint) Price Elasticity** overall and across all five segments via a reusable `analyze_segment(data, seg_col)` helper, accompanied by bar charts for elasticity and revenue lift across `distance_segment`.

## Key Results

### Saved Full-Month Run (`fhvhv_tripdata_2026-01.parquet`, 20,940,373 Trips)

| Metric | Control (`n = 10,467,371`) | Treatment (`n = 10,473,002`) | Delta / Test Result |
| :--- | :---: | :---: | :--- |
| **Acceptance Rate** | 0.50 | 0.41 | −0.0904 (−18.07%), $z = -415.166, p < 0.0001$ |
| **Avg Experimental Fare** | \$25.65 | \$30.79 | +20.0% (+ \$5.14) |
| **Avg Revenue / Request** | \$5.87 | \$11.14 | +\$5.27 (+89.76%), $t = -1009.792, p < 0.0001$ |
| **Overall Arc Elasticity** | — | — | **−1.0910** |

### Microsoft Fabric Lakehouse Benchmark (508,301 Trips)

The notebook also documents benchmark findings from a 508,301-trip Fabric Lakehouse sample (253,760 control / 254,541 treatment):

| Dimension | Segment | Arc Elasticity | Accept (C → T) | Rev/Req (C → T) | Δ Revenue |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **All Markets** | Overall | −0.89 | 0.50 → 0.43 | \$5.97 → \$11.42 | +91% |
| **Airport** | Non-Airport (`0`) | −0.51 | 0.47 → 0.43 | \$6.41 → \$11.47 | +77% |
| **Airport** | Airport (`1`) | −1.51 | 0.18 → 0.14 | \$0.61 → \$10.84 | +1,677% |
| **Distance** | `short≤3` | −0.33 | 0.56 → 0.52 | \$9.57 → \$6.88 | −\$2.69 |
| **Distance** | `urban3-6` | −0.70 | 0.44 → 0.38 | \$3.88 → \$17.99 | +\$14.10 |
| **Distance** | `ext urban6-11` | −1.14 | 0.32 → 0.26 | \$0.66 → \$18.05 | +\$17.39 |
| **Distance** | `airport/suburban11-26` | −1.89 | 0.16 → 0.12 | \$0.05 → \$11.31 | +\$11.26 |
| **Distance** | `very_long>26` | −4.43 | 0.02 → 0.01 | \$0.00 → \$1.83 | +\$1.83 |

### Strategic Takeaways

- **Net Positive Revenue Lift Overall:** A +20% surge reduces acceptance by ~15%–18% relative, but higher fares more than offset lost volume (+90%–91% revenue per request).
- **Short Trips Lose Money Under Blanket Surge:** `short≤3` miles (−\$2.69/req) and `short ≤50%` duration (−\$3.23/req) experience negative revenue lift because the dollar increase per ride does not compensate for lost bookings.
- **Segmented Pricing Opportunity:** Replace a flat 20% surge with segmented surge pricing—keeping short trips near base fare while targeting medium, extended-urban (3–11 mi), and airport corridors.

## Requirements & Setup

### Python Dependencies

- Python 3.10+ (uses `X | None` union type syntax)
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scipy`
- `pyarrow` or `fastparquet` (for reading `.parquet` files)
- `statsmodels` *(optional; falls back to `scipy.stats` if absent)*
- `jupyter` / `ipykernel`

Install dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scipy pyarrow statsmodels jupyter
```

## How to Run

1. **With Your Own Data:** Place raw NYC TLC hvFHV `.parquet` or `.csv`/`.csv.gz` trip files (or a pre-staged `staged_df.parquet`) inside a local `Data/` folder next to `market_elasticity_ab_testing(2).ipynb`, or update `DATA_DIR` in Cell 3.
2. **Standalone Mode:** Run the notebook as-is without external files; Cell 3 automatically generates a 10,000-row synthetic hvFHV dataset so all cells execute end-to-end.
3. Launch Jupyter and run all cells:

```bash
jupyter notebook "market_elasticity_ab_testing(2).ipynb"
```
