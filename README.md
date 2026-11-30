# Neural Networks for American Option Pricing

**IE517 — Machine Learning in Finance**  
**Team:** Zi Wang, Sivant Dosaj  
**Date:** November 2026

## Project overview

We investigate whether neural networks can estimate American option market prices from daily contract and market information, generalize to later trading dates, and improve on a conventional American pricing model. American options allow early exercise, so their value includes the decision to exercise or continue holding.

The core task is **contemporaneous market-price estimation**, not next-day price forecasting. At a test date, the model receives permitted information available at that time and estimates an option quote withheld from its inputs. Historical market quotes supply the training targets; synthetic solver prices do not.

**Status:** proposal and data-preparation stage. No empirical model or hedging results are reported yet. Items below describe planned work unless explicitly identified as existing repository contents.

## Research questions

1. Can a direct neural network estimate market prices more accurately than a conventional American pricer on unseen dates?
2. Does independently available implied-volatility information improve estimation without target leakage?
3. Does learning a correction to a financial model generalize better than directly learning the full price?
4. As extensions, do learned sensitivities and IV dynamics improve held-out hedging outcomes?

Pricing accuracy is the primary objective. Training and inference speed are secondary measurements; neither NN superiority nor trading profitability is assumed.

## Initial data

The `raw_zips/` directory contains `.7z` end-of-day archives for:

| Underlying | Filename-indicated coverage | Type |
|---|---|---|
| AAPL | 2016–2023 | Equity |
| NVDA | 2016–2023 | Equity |
| TSLA | 2016–2023 | Equity |
| QQQ | 2012–2023 | ETF |

These ranges are inferred from archive names, not a verified completeness audit. We will inspect actual dates, available quote fields, IV definitions, contract exercise styles, corporate-action adjustments, and overlapping records. Some TSLA annual/quarterly archives may overlap.

Where suitable synchronized bid and ask fields exist, the target will be their midpoint. Filters will address invalid/crossed quotes, stale observations, missing inputs, and liquidity. Rates and dividend information may require supplemental sources; their presence in the archives is not yet confirmed.

### Existing data-building script

`build_csvs.py` groups archives by ticker, extracts monthly text files, normalizes column names, parses quote/expiration dates, and writes one CSV per ticker. It skips repeated monthly filenames; this is not a complete row-level deduplication or data-quality check. Existing output CSVs are replaced when the script is rerun.

```bash
# Use an appropriate Python environment first.
pip install -r requirements.txt
python build_csvs.py raw_zips data/processed
```

Expected output naming: `aapl_options_eod.csv`, `nvda_options_eod.csv`, `tsla_options_eod.csv`, and `qqq_options_eod.csv`.

## Core models

| Model | Planned role |
|---|---|
| Black–Scholes–Merton (BSM) | Theoretical baseline: closed-form European price |
| Binomial-tree American pricer | Theoretical baseline that includes early exercise |
| Direct feed-forward NN | Learn the full market price from contract and market inputs |
| Hybrid residual NN | Learn market-price corrections to the financial benchmark |

Both theoretical baselines use the same permitted inputs (`r` and a leakage-safe volatility such as `hist_vol` or lagged IV). The question is how much better a neural network does than these baselines. TSLA pays no dividends, so in theory the BSM and American prices agree for calls. For puts, BSM leaves out the early-exercise premium, and the binomial tree includes it.

**Hybrid estimate = conventional model price + NN correction.**

The hybrid is a planned experimental comparison, not only a fallback. It retains a financial baseline while asking whether ML captures persistent market discrepancies. Residuals can also reflect noise, spreads, and timing mismatches, so out-of-sample evaluation is essential.

Candidate inputs include underlying price, strike or normalized moneyness, remaining maturity, rates, dividends, contract type, underlying identity, and permitted volatility features. Exact inputs will follow a field audit. Use smooth activations such as tanh or softplus to support derivative evaluation. Handle normalization and derived features consistently when computing Greeks.

### IV experiments and leakage controls

Compare:

1. Historical-volatility features based only on available past observations.
2. Lagged IV, with a documented rule for matching contracts or surface locations across dates.
3. Optionally, contemporaneous IV fitted from **other contracts**, excluding the target quote.

Do **not** use IV inferred from the target contract's contemporaneous quote as an independent predictor of that same quote: it largely encodes the target. Vendor IV methodology must be documented, including its pricing model. American IV requires an appropriate American inversion convention.

All models must use comparable information sets. Same-day surface fitting is an explicitly permitted cross-sectional input, not future information; held-out target quotes must remain excluded from that fit and any tuning involving them.

## Experimental design and evaluation

- Split chronologically into training, validation, and final test periods; do not randomly mix contract rows across dates.
- Fit preprocessing on training data and tune models on validation data only.
- Keep the final test period untouched until design choices are fixed.
- Evaluate price MAE/RMSE and the proportion of estimates within bid–ask spreads.
- Break down errors by underlying, moneyness, maturity, liquidity, and market period.
- Inspect valid price bounds and other financial consistency conditions under the stated assumptions. Selected checks do not prove global arbitrage freedom.
- Compare direct and residual learning, alternative volatility inputs, and conventional baselines.
- Report training/inference costs separately; match numerical benchmark accuracy when comparing runtimes.

### Lagged-price experiment (no-lag vs lag)

The core task estimates today's quote without seeing it, and BSM and the binomial tree never see past option prices. So the main comparison leaves lagged option prices out of the NN, and a lag version runs as a separate experiment:

| Run | NN inputs | Compared with | Role |
|---|---|---|---|
| No-lag | Contract and market inputs only, no past option prices | BSM, binomial tree | **Main result.** Same information as the theoretical baselines. |
| Lag | No-lag inputs + `mid_over_S_lag1` (see `features/README.md`) | Persistence baseline, no-lag NN | Extra experiment. Shows how much yesterday's market price adds. |

- **Persistence baseline:** `mid_over_S_lag1 × S_today`, i.e. yesterday's price as a fraction of the stock price, scaled to today's stock price. No learning involved.
- **Why the lag stays out of the main run:** if only the NN saw yesterday's market price, it could beat BSM and the binomial tree by copying the market rather than by pricing better. The comparison would no longer be fair.
- **Why the persistence baseline matters:** option prices change little from day to day once the stock move is accounted for, so a lag model can look accurate while doing no more than persistence. It has to beat persistence to show it learned anything else.
- **Same rows:** `mid_over_S_lag1` is missing when a contract has no earlier row (for example, it was outside the ATM window). Compare the lag run, the no-lag run and persistence on the rows where the lag exists, and also report the no-lag run on all rows.

Expected contributions are evidence about generalization, IV information, and residual learning. A finding that a simple benchmark remains competitive is also informative. Fitting quotes does not establish a profitable strategy or uniquely correct fair value.

## Extensions and why they matter

### 1. Fixed-IV delta: price accuracy does not imply sensitivity accuracy

Delta is the local response of option value to the underlying price; gamma is its curvature. A network can fit prices closely but have unstable derivatives. First differentiate the learned price with IV and other specified inputs fixed, and compare with converged numerical-model deltas. Check stability near expiration and exercise boundaries.

This compares model outputs; market delta is not directly observable. In the hybrid model, differentiate both the financial baseline and residual, including relevant derived-feature transformations.

### 2. IV dynamics and an effective hedge ratio

IV often moves with the underlying, so fixed-IV delta may miss an important exposure. Estimate historical spot/IV co-movement, starting with regression and adding ML only if justified. A same-day cross-sectional IV smile does not by itself identify these temporal dynamics.

For a scalar IV input, a local response can be written:

```text
effective delta = fixed-IV delta
                + IV sensitivity × estimated IV response to spot
```

For multiple volatility-state inputs, include their respective responses. This is a conditional hedge-ratio estimate, not a deterministic law: independent volatility shocks remain. Fit dynamics only with information available before the hedge decision.

### 3. Held-out hedging: test economic usefulness

Compare effective and fixed-IV hedge ratios under a shared out-of-sample protocol. Specify rebalancing, financing, dividends, transaction costs, and exercise/assignment treatment or sample restrictions. Assess hedge-error dispersion and tail losses, not just price fit. Daily price changes mix time decay, volatility shocks, and spot movements and are not ground-truth Greeks.

Gamma is a later extension because second derivatives amplify fitting noise. IV-adjusted curvature also involves cross derivatives and the curvature of the IV response, rather than only differentiating at fixed IV.

### 4. Optional IV-surface calibration

Fit a same-day surface using other contracts to estimate the withheld contract's IV. Compare this input with lagged IV in the existing pricing framework. Calibration describes today's surface; a separately estimated dynamics model describes how it changes. Historical calibrated surfaces can become state variables for the dynamics model.

Full Heston or local-volatility inverse calibration would substantially expand scope and is not part of the minimum project.

### 5. High-frequency application

The team has access to raw exchange feeds stored as zstd-compressed packet captures (`.pcap.zst`):

- **CME Globex:** potential futures/options application after decoding and verification of instrument, channel, exercise, and settlement coverage.
- **Nasdaq TotalView-ITCH:** equity order-book events, not option quotes; potentially useful underlying-liquidity features for covered names.

Ten-minute capture files are storage partitions, not OHLC bars. Select a manageable instrument group, reconstruct and synchronize observations, and sample at an interval suited to the question. Fine timestamp precision does not require nanosecond-frequency modeling. The purpose is to examine intraday IV dynamics, liquidity, and hedging. Applying the model to options on futures requires an adapted baseline and contract conventions.

## Planned sequence

- [ ] Audit daily archive fields, coverage, timestamps, and duplicates.
- [ ] Build chronological splits and the BSM and binomial-tree baselines.
- [ ] Train direct and residual price networks (no-lag, the main result).
- [ ] Run the lag experiment against the persistence baseline.
- [ ] Compare historical-volatility and leakage-controlled IV inputs.
- [ ] Evaluate price errors, quote-spread coverage, and financial consistency.
- [ ] Evaluate fixed-IV delta.
- [ ] Estimate IV dynamics and evaluate effective hedge ratios.
- [ ] Run held-out hedging experiments.
- [ ] Consider gamma or selected intraday data as further extensions.

IV-surface calibration can enter at the IV-input stage. Extensions are not prerequisites for completing the core pricing experiment.

## Starting reference

Anderson, D., and Ulrych, U. (2023). [Accelerated American option pricing with deep neural networks](https://doi.org/10.3934/QFE.2023011). *Quantitative Finance and Economics*, 7(2), 207–228.

The paper motivates neural approximation of American prices. Our planned core experiment differs by training on observed market quotes rather than solver-generated pricing labels.

## Repository status

Current inspected contents include `raw_zips/` and `build_csvs.py`. Training code, evaluation scripts, and empirical results remain planned. The README documents intended research and should be updated as implementation progresses.
