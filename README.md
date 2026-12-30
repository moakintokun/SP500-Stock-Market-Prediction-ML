# S&P 500 Stock Market Direction Prediction Using Machine Learning

## Project Overview

This project investigates whether historical financial market data can be used to predict the next trading day's direction of the S&P 500 index. It combines financial data acquisition, preprocessing, exploratory analysis, feature engineering, machine learning and time-series backtesting within a Python-based analytical workflow.

Historical market data is retrieved from Yahoo Finance using the `yfinance` library. The data is then transformed into a supervised machine learning dataset, with a binary target indicating whether the S&P 500 closes higher on the next trading day. A Random Forest Classifier is trained on historical observations and evaluated on subsequent, chronologically ordered market data.

The project compares an initial model using raw market variables with an enhanced model using rolling price ratios and historical market direction features. It also explores how adjusting the classification threshold affects predictive precision and the number of positive predictions.

The final model achieved **57.53% precision**, compared with **54.53% for an always-up baseline on the same backtesting sample**. This represents an improvement of approximately **3.00 percentage points in positive-class precision**, while highlighting a substantial trade-off between precision and prediction coverage.

## Business Problem

Financial markets are influenced by numerous economic, political and behavioural factors, making short-term market direction difficult to predict. Financial analysts and quantitative researchers need systematic methods for assessing whether historical market information contains useful predictive signals.

This project explores how historical market price movements can be transformed into meaningful predictive features and evaluated through a chronological machine learning framework. The objective is to examine predictive performance rather than to forecast an exact future index value or demonstrate a profitable trading strategy.

## Project Objectives

- Retrieve historical S&P 500 market data using a Python financial data interface.
- Clean and prepare financial time-series data for machine learning.
- Construct a binary target representing the next trading day's market direction.
- Develop a baseline Random Forest model using raw market variables.
- Engineer rolling price ratios and historical market trend indicators.
- Apply expanding-window backtesting to evaluate predictions on later observations.
- Compare alternative model configurations and classification thresholds.
- Interpret precision, recall, coverage and the limitations of historical predictive performance.

## Data Source and Dataset

| Attribute | Description |
| --- | --- |
| Data source | Yahoo Finance, accessed through yfinance |
| Market index | S&P 500 |
| Ticker | `^GSPC` |
| Frequency | Daily trading observations |
| Historical data requested | Maximum available history |
| Raw historical records | 24,848 |
| Raw historical date range | 30 December 1927 – 2 December 2026 |
| Working period | From January 1990 |
| Records after date filtering | 9,298 |
| Final modelling dataset | 8,297 rows and 17 columns |
| Engineered model inputs | 10 |
| Final backtesting observations | 5,797 |

These figures are based on the saved notebook outputs. A new download can produce different row counts because the market data request is dynamic. The early historical series is reported as supplied by the data provider rather than independently verified.

### Original Market Variables

| Variable | Description |
| --- | --- |
| Open | Index opening value |
| High | Highest index value during the trading session |
| Low | Lowest index value during the trading session |
| Close | Index closing value |
| Volume | Reported trading volume |
| Dividends | Dividend-related field, excluded from the model |
| Stock Splits | Split-related field, excluded from the model |

## Technologies and Libraries

| Technology | Purpose |
| --- | --- |
| Python | Data processing and model development |
| Jupyter Notebook | Interactive analysis, experimentation and documentation |
| yfinance | Historical market data retrieval |
| Pandas | Time-series preparation, filtering, feature engineering and aggregation |
| Scikit-learn | Random Forest classification and performance evaluation |
| Matplotlib | Market price and prediction visualisations through Pandas plotting |
| GitHub | Project documentation and version control |

## Project Methodology

### Workflow

Historical market data → Data cleaning and preparation → Binary target creation → Initial Random Forest model → Rolling-window feature engineering → Expanding-window backtesting → Classification threshold adjustment → Performance evaluation

### 1. Historical Financial Data Extraction

The notebook retrieves the maximum available historical data for the S&P 500 index using `yf.Ticker("^GSPC").history(period="max")`. The returned data is organised as a time-indexed Pandas DataFrame.

A line chart of the historical closing price is used to explore the long-run behaviour of the index before modelling.

### 2. Data Cleaning and Preparation

The dividend and stock split fields are removed because they are not required for this index-direction classification exercise. The working dataset is restricted to observations beginning in January 1990, reducing the influence of much older market history.

Observations without sufficient rolling history or a known next-day closing value are removed from the final modelling dataset. In particular, the latest observation is not used as a labelled sample when its next trading day's closing value is unavailable.

### 3. Target Variable Creation

The next trading day's closing value is generated by shifting the closing price series backwards by one observation:

```python
sp500["Tomorrow"] = sp500["Close"].shift(-1)
sp500["Target"] = (sp500["Tomorrow"] > sp500["Close"]).astype(int)
```

The classification target represents:

- **Class 1:** The next trading day's close is higher than the current close.
- **Class 0:** The next trading day's close is lower than or equal to the current close.

The future closing value is used only to construct the target, not as a predictive input. Rows without a known next-day close must be excluded before model training and evaluation.

### 4. Initial Machine Learning Model

The initial Random Forest Classifier uses five raw market predictors: Close, Volume, Open, High and Low. It is configured with 100 trees, a minimum of 100 samples required to split an internal node and a fixed random seed of 1.

An initial chronological holdout reserves the last 100 labelled observations for testing and trains the model on the preceding observations.

The holdout achieved **55.56% positive-class precision**. Subsequent expanding-window backtesting of the initial configuration achieved **53.07% precision**, compared with an always-up baseline of approximately 53.66% in that evaluation sample.

### 5. Feature Engineering

To investigate whether relative price movements and historical directional patterns provide more useful information than raw market levels, two feature types are constructed across five rolling horizons: 2, 5, 60, 250 and 1,000 trading observations.

**Closing price ratio**

The current closing price is divided by its trailing rolling average. A ratio above 1 indicates a price above its corresponding trailing mean, while a ratio below 1 indicates a price below that mean.

**Historical trend count**

The binary target is lagged by one observation and then summed over each rolling window. This measures how many of the preceding trading-day transitions were upward. Lagging the target means the feature does not directly use tomorrow's closing price.

| Rolling horizon | Engineered inputs |
| --- | --- |
| 2 observations | Close_Ratio_2, Trend_2 |
| 5 observations | Close_Ratio_5, Trend_5 |
| 60 observations | Close_Ratio_60, Trend_60 |
| 250 observations | Close_Ratio_250, Trend_250 |
| 1,000 observations | Close_Ratio_1000, Trend_1000 |

The final model uses these ten features rather than the five raw market inputs. The engineered DataFrame contains 17 columns in total, including original variables, the next-day closing value and the target.

Features are calculated using the current session's closing price, so the prediction is interpreted as being generated after the current session's close.

### 6. Expanding-Window Time-Series Backtesting

Unlike a randomly shuffled train-test split, the implemented backtest preserves chronological order. It begins with 2,500 labelled observations for initial training, predicts the next 250 observations and then expands the training window by 250 observations. This process continues until all eligible later observations have been evaluated.

Example sequence:

- Train on observations 1–2,500; test on observations 2,501–2,750.
- Train on observations 1–2,750; test on observations 2,751–3,000.
- Continue expanding the training set and concatenate the out-of-sample predictions.

The final engineered dataset produces 5,797 backtest predictions. A remaining methodological consideration is the exact availability of the final training label at each test-window boundary: the next-day target requires the subsequent closing price. The execution schedule and label alignment should therefore be explicitly validated for strict point-in-time evaluation.

### 7. Enhanced Model Configuration and Threshold Adjustment

| Parameter | Initial model | Enhanced model |
| --- | --- | --- |
| Estimator | Random Forest Classifier | Random Forest Classifier |
| Number of trees | 100 | 200 |
| min_samples_split | 100 | 50 |
| Random seed | 1 | 1 |
| Model inputs | Five raw market variables | Ten engineered rolling features |
| Decision rule | Default classifier prediction | Default prediction, then 0.60 positive-class probability threshold |

The final experiment predicts an upward movement only when the model's estimated positive-class probability is at least 0.60. This more selective rule is intended to increase positive-class precision, although the probability estimates have not been independently calibrated and a higher threshold does not establish greater overall accuracy.

## Model Evaluation and Results

Precision is the proportion of predicted upward movements that actually correspond to upward movements. It is calculated as true positives divided by true positives plus false positives.

An always-up classifier is used as the baseline: because it predicts an upward movement every day, its precision equals the proportion of actual upward observations in the evaluation sample.

| Model | Evaluated observations | Precision | Same-sample always-up baseline |
| --- | ---: | ---: | ---: |
| Initial raw-feature Random Forest (backtest) | 6,797 | 53.07% | 53.66% |
| Enhanced Random Forest, default prediction | 5,797 | 55.52% | 54.53% |
| Enhanced Random Forest, 0.60 threshold | 5,797 | 57.53% | 54.53% |

The initial 100-observation holdout precision of 55.56% is reported separately because it covers a different evaluation period.

The initial and enhanced backtests cover different sample sizes because rolling features require additional historical observations. Their raw results should not be interpreted as a fully controlled comparison. The two enhanced-model results, however, share the same backtesting sample.

### Threshold Trade-Off

The following additional metrics are reconstructed from the saved prediction counts, precision values and target distribution.

| Metric | Enhanced model: default | Enhanced model: 0.60 threshold |
| --- | ---: | ---: |
| Predicted upward observations | 4,069 | 890 |
| Correct upward predictions | 2,259 | 512 |
| Positive-class precision | 55.52% | 57.53% |
| Positive prediction coverage | 70.19% | 15.35% |
| Positive-class recall | 71.46% | 16.20% |
| Overall accuracy | 53.22% | 47.78% |

The higher threshold improves precision by around two percentage points relative to the default enhanced model, while reducing the number of positive predictions substantially. The final model captures only about 16.20% of actual upward observations, and its overall accuracy is lower than the always-up baseline's 54.53%.

Accordingly, the final experiment is evidence of a precision–coverage trade-off rather than proof that the model reliably outperforms a simple market-direction benchmark across all metrics.

## Key Findings

- The original data extraction provides a substantial historical daily financial dataset for quantitative modelling.
- Combining rolling closing-price ratios and historical directional counts creates an interpretable set of ten model features.
- Chronological backtesting provides a more appropriate historical evaluation structure for time-series data than random shuffling.
- The enhanced model with the 0.60 threshold achieves 57.53% precision, approximately 3.00 percentage points above its same-sample always-up baseline.
- Increasing the decision threshold sharply reduces prediction frequency and recall, demonstrating why multiple performance metrics are essential.
- Directional classification precision alone does not measure investment performance or profitability.

## Visualisations

The notebook includes a historical S&P 500 closing-price line chart and a plot comparing the initial holdout's actual and predicted target values. Numerical model outputs are used to compare historical precision and predicted class frequencies.

## Potential Business Applications

The analytical workflow is relevant to quantitative research, financial time-series exploration, benchmarking of forecasting models and the development of reproducible financial data pipelines. It demonstrates how historical financial data can be acquired, transformed, modelled and evaluated systematically.

It is an exploratory research project, not a live trading system or a validated investment strategy.

## Limitations and Future Enhancements

- Evaluate baseline and enhanced models over an identical test period and feature-availability window.
- Reserve an untouched final test period for assessment after feature, model and threshold selection.
- Validate data and label availability at each training boundary to prevent look-ahead bias.
- Add confusion matrices, F1 scores, balanced accuracy, probability calibration and confidence intervals.
- Compare simpler models, such as logistic regression, and formalise time-series hyperparameter validation.
- Examine performance across different market regimes, volatility environments and time periods.
- Pin historical data dates and library versions, validate missing observations and add automated data quality checks.
- Consider a separate, rigorously defined simulated strategy evaluation with execution timing, transaction costs, returns and risk measures. No such profitability evaluation is implemented in this notebook.

## Running the Project

1. Install the required Python libraries:

   ```bash
   pip install notebook yfinance pandas scikit-learn matplotlib
   ```

2. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

3. Open `SP500_Market_Prediction(Data Analysis).ipynb`.
4. Remove or correct the earlier exploratory cells that contain failed library installations and lowercase `close` references; the actual column name is `Close`.
5. Ensure the initial prediction function is defined before the default-threshold backtest, and the probability-threshold version is defined before the final backtest.
6. Restart the kernel, run the notebook in order and check that the results can be reproduced. Internet access is needed to retrieve market data.

The figures in this README reflect the supplied notebook's saved results, not a newly executed or independently validated model. Results may differ when market history or software versions change.

## Conclusion

This project applies machine learning and time-series analysis to a practical financial research problem. It demonstrates the importance of feature engineering, chronological evaluation, benchmark selection and careful interpretation of model metrics. The final experiment illustrates a modest historical improvement in positive-class precision alongside significant reductions in recall and prediction coverage, providing a useful foundation for further financial machine learning research.
