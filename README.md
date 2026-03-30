# Forecasting Bitcoin Returns: Prophet vs. XGBoost vs. LSTM

A comparative analysis of three machine learning approaches for forecasting daily Bitcoin returns, using 3,118 days of BTC/USDT data from Binance (August 2017 to February 2026) combined with six macroeconomic indicators from FRED. The project investigates whether ML models incorporating macro features can outperform simple benchmarks, and what the results imply about market efficiency.

## Key Results

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|-----|
| Naive Baseline | $2,056 | $1,475 | 1.80% | 0.9899 |
| Prophet | $23,408 | $20,031 | 22.45% | -0.3146 |
| XGBoost | $2,053 | $1,475 | 1.80% | 0.9912 |
| LSTM | $2,176 | $1,612 | 1.92% | 0.9886 |

| Backtest (Cumulative Return) | Performance |
|------------------------------|-------------|
| Buy and Hold | +55.5% |
| LSTM | +33.9% |
| XGBoost | +31.5% |
| Naive Baseline | +30.9% |
| Prophet | -21.0% |

**Directional Accuracy:** Prophet 47.6%, XGBoost 50.5%, LSTM 49.5%, all essentially indistinguishable from a coin flip. This is consistent with the weak-form efficient market hypothesis.

## The Level-vs-Return Discovery

The most substantive finding in this project is methodological. XGBoost was initially trained to predict next-day closing prices directly (price levels). It failed catastrophically on the test set, producing an R² of -1.48. The reason: Bitcoin's test set prices ($60K to $125K) were entirely outside the training range (max ~$69K), and tree-based models cannot extrapolate beyond the range of their training data.

Reformulating the target as daily log returns and then converting predictions back to prices resolved the issue completely, bringing XGBoost's R² to 0.9912. This illustrates a fundamental limitation of decision tree architectures that is rarely discussed in introductory ML courses but matters enormously in production financial forecasting.

## Data

**Target:** BTC/USDT daily OHLCV from Binance (3,118 observations)

**Macro Features (FRED):**

| Feature | Series | Economic Channel |
|---------|--------|-----------------|
| VIX | VIXCLS | Market risk sentiment |
| 10-Year Treasury Yield | DGS10 | Long-term interest rates |
| 2-Year Treasury Yield | DGS2 | Short-term rate expectations |
| Yield Curve Spread (10Y-2Y) | T10Y2Y | Recession expectations |
| Federal Funds Rate | DFF | Monetary policy stance |
| USD/EUR Exchange Rate | DEXUSEU | Dollar strength |

**Feature Engineering:** 29 technical features (lagged returns, moving averages at 5/21/63 day windows, rolling volatility, momentum ratios, volume changes) plus 3 PCA components extracted from the macro indicators.

**PCA on Macro Features:** Three principal components capture 94.7% of the variance. PC1 (66.1%) loads on interest rate variables and captures "monetary policy tightness." PC2 (20.1%) loads on VIX and USD/EUR, capturing "risk sentiment and dollar strength."

## Models

**Prophet:** Facebook's time-series decomposition model, trained on price levels with VIX, federal funds rate, and yield spread as external regressors. Prophet struggles because it extrapolates trend linearly and cannot adapt to regime shifts in Bitcoin's price dynamics.

**XGBoost:** Gradient-boosted trees trained on daily log returns with all 32 features (29 technical + 3 PCA). Uses TimeSeriesSplit cross-validation (5 folds) with early stopping (32 trees selected from a maximum of 500).

**LSTM:** Two-layer LSTM (128 hidden units) in PyTorch, trained on 30-day look-back sequences with MinMaxScaler normalization. 100 epochs with a cosine annealing learning rate schedule.

**Naive Baseline:** Tomorrow's price equals today's price. This serves as the benchmark that any useful model must beat.

## Repository Structure

```
├── Forecasting_Bitcoin_Returns_with_Macroeconomic_Indicators.ipynb
├── README.md
├── BTCUSDT_daily_combined.csv         # Bitcoin daily OHLCV (Binance)
├── VIXCLS.csv                         # VIX (FRED)
├── DGS10.csv                          # 10-Year Treasury (FRED)
├── DGS2.csv                           # 2-Year Treasury (FRED)
├── T10Y2Y.csv                         # Yield Curve Spread (FRED)
├── DFF.csv                            # Federal Funds Rate (FRED)
└── DEXUSEU.csv                        # USD/EUR Exchange Rate (FRED)
```

## How to Run

1. Place all CSV data files in the same directory as the notebook.
2. Install dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `prophet`, `torch`.
3. Open the notebook in Jupyter or VS Code and run all cells sequentially.
4. All visualizations and metrics are generated inline.

## Environment

Python 3.10, PyTorch 2.5.1, XGBoost 3.2.0, Prophet 1.3.0, scikit-learn 1.7.2.

## Context

This project was developed as the final project for Econ 425T (Machine Learning for Economists) at UCLA, Winter 2026.

## Author

**Rudransh Khera**, Master of Quantitative Economics, UCLA
- [GitHub](https://github.com/kherarudransh-oss)
- [LinkedIn](https://www.linkedin.com/in/rudransh-khera/)
