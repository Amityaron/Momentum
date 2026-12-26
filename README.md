# Momentum Production

Momentum detects volume and price-movement anomalies, builds event-level features, and publishes Random Forest signals for individual securities. The project has two independently runnable applications and a separate exit-rule simulator.

## Architecture

| Component | Responsibility |
| --- | --- |
| `trading/` | Poll MySQL during the configured session, detect and store live events, and publish predictions using verified model artifacts. |
| `training/` | Prepare historical events when needed, calculate offline labels, train the RF from SQL Outliers, and publish verified artifacts. |
| `production/` | Source normalization, Book Stage, minute features, event aggregation, offline labels, model code, and SQL repositories. |
| `common/momentum_common/` | Shared config, security profiles, model compatibility, connection checks, and structured logging. |
| `exit_optimizer/` | Read-only MySQL backtests. The root tool closes all positions in the entry session. The `next day/` tool allows a one-session carry. |
| `tests/`, `tools/` | Local verification, reference scripts, environment setup, and report tooling. |

```text
MySQL Books + Deals -> Book Stage + minute features -> confirmed event -> SQL Outliers
                                                                          |
                                     Trading: existing RF -> SQL Predictions
                                     Training: offline Y -> SQL Outliers -> fit RF -> verified model
                                     Research: SQL Predictions + Books -> exit optimizer
```

### Worked example

```mermaid
flowchart TD
    Books["MySQL Books"] --> Stage["Calculate Book Stage"]
    Deals["MySQL Deals"] --> Minutes["Aggregate deals into minute features"]
    Minutes --> Volume{"Volume reaches its rolling 95th percentile?"}
    Volume -->|Yes| Movement{"Diff, VWAP slope or Z-score outlier in a separate minute within 3 minutes?"}
    Volume -->|No| Skip["Continue monitoring"]
    Movement -->|No| Skip
    Movement -->|Yes| Event["Build the event row"]
    Stage --> Event
    Event --> Outliers["Save to momentum_outliers"]
    Outliers --> Model["Apply the matching trained Random Forest"]
    Model --> Predictions["Save signal -2, 0 or +2 to momentum_predictions"]
```

1. **Read and normalize market data.** The Books source supplies order-book snapshots. Deals supply executions. The engine normalizes the security key and aggregates the Deals into minute features. For example, `qty_sum` is the sum of executed quantities in a minute. Book Stage classifies snapshots and derives event features such as `Stage_time_A/B/W` and `dummy_A/B/W`. The example uses a 120-minute trading-time Stage window.
2. **Create the Outliers DataFrame.** The supplied profile uses the 95th percentile of minute volume over a prior-only rolling two-hour window. For example, a 10,000-unit minute crosses a threshold of 8,000. A separate minute within three minutes before or after that volume minute must have a movement outlier. A Z-score of 2.4 two minutes earlier qualifies. Diff and VWAP slope use the 1st and 99th percentiles. Z-score uses thresholds of -2 and +2. The movement minute is distinct from the volume minute.
3. **Store the confirmed event.** The engine aggregates the event area and saves its features to `momentum_outliers` under the source security. Stage values and price changes can be model inputs. The two-minute forward price change is a delayed RF feature where configured. Event confirmation uses volume and the movement flags described above.
4. **Publish a signal.** Trading reads the ordered feature list for that profile and uses its approved RF artifact. Signals are `-2` (sell), `0` (hold), or `2` (buy). Predictions go to `momentum_predictions`. The configured delay and `no_2_minutes` distinguish immediate and delayed variants. The source event is shared across variants. For the delayed example the RF class weights are 8 for -2, 1 for 0, and 8 for 2. The weights are applied at fit time and are configurable per profile.
5. **Complete labels after the session.** Training computes offline Y from closed-day Deals and updates Outliers. A first preparation can build historical features and labels from Books and Deals, including optional CSV Books. Ongoing SQL mode refreshes labels as applicable and trains from the prepared Outliers history. The example delayed target is `Y_hat_at_p_t_plus_2` and the immediate target is `Y_hat`. Trading checks that the artifact matches the current feature list and calculation settings.

## Random Forest Model and Research Methodology

Momentum uses a **Random Forest (RF)** classifier to identify the beginning of directional price movements following unusual trading activity. A Random Forest combines many decision trees trained on variations of historical data. Each tree estimates class probabilities; the forest averages these estimates and predicts the class with the highest probability.

Feature selection is performed independently for each security and model variant, allowing the selected features to reflect differences in liquidity, volatility, trading activity and order-book behavior.

### Step 1 — Target labeling using the Mann–Kendall test

The Mann–Kendall test is a non-parametric statistical test for detecting increasing or decreasing monotonic trends in a time series. It does not require a linear trend or normally distributed observations.

For an ordered price sequence $P_1,\ldots,P_n$, the test compares earlier and later observations:

```math
S_{MK}=\sum_{i=1}^{n-1}\sum_{j=i+1}^{n}\mathrm{sign}(P_j-P_i)
```
Kendall's $\tau$ measures the direction and consistency of the trend, while the p-value measures evidence against the null hypothesis of no monotonic trend.

In the research pipeline, the test is applied to one-minute VWAP windows. The reference configuration searches windows of 25–100 observations, requires a p-value below 0.05, an absolute Kendall's tau of at least 0.35 and an absolute VWAP change of at least 0.3%, with matching trend and return directions. Selected non-overlapping windows identify the main intraday trends.

#### How the test is applied in Momentum

**Example of a single test.** Consider five consecutive minute-level VWAP observations:

| Time | VWAP |
| --- | ---: |
| 10:00 | 100 |
| 10:01 | 102 |
| 10:02 | 101 |
| 10:03 | 104 |
| 10:04 | 105 |

Of the ten possible observation pairs, nine are increasing and one is decreasing. Therefore, the Mann–Kendall statistic is 8 and Kendall's tau is 0.8:

```math
S_{MK}=9-1=8,\qquad \tau=\frac{9-1}{10}=0.8
```

Although the trend is positive, the two-sided exact p-value is approximately 0.0833, so it does not pass the 5% significance threshold. This small example illustrates how the test works; the actual research uses longer windows.

#### Variable-length window search and statistical filtering

Rather than choosing a single fixed duration, the algorithm performs a **separate Mann–Kendall test on every candidate window** within each trading day, using window lengths of 25 to 100 observations. Each possible start position is tested with all admissible lengths.

```mermaid
flowchart TD
    Prices["One-minute VWAP observations"] --> Start["Each possible start position"]
    Start --> W25["Window: 25 observations"]
    Start --> W26["Window: 26 observations"]
    Start --> W100["... up to 100 observations"]
    W25 --> MK["Independent Mann–Kendall test per window"]
    W26 --> MK
    W100 --> MK
    MK --> Results["Tau, p-value, VWAP return and direction"]
    Results --> Filter["Apply statistical and price-change filters"]
    Filter --> Rank["Rank accepted trend windows"]
```

A window is accepted only when it satisfies all three thresholds:

```math
p < 0.05
```

```math
|\tau|\geq 0.35
```

```math
|\Delta VWAP|\geq 0.3\%
```

In addition, the sign of Kendall's tau must agree with the sign of the window's VWAP return. This avoids accepting a window whose measured trend and net price change point in opposite directions.

#### Ranking and preventing overlap

Accepted windows are ranked in the following order, using each subsequent criterion only to break ties:

1. **Lowest p-value** — strongest statistical evidence against the null hypothesis.
2. **Highest absolute Kendall's tau** — strongest monotonic association.
3. **Longest window** — preferred when the first two criteria are equal.

The algorithm then greedily selects windows in ranked order. A candidate is retained only if it does not overlap any previously selected window. Selection continues until all candidates have been considered or a maximum of 10 non-overlapping windows has been selected for that trading day.

For example, the following synthetic results illustrate the selection logic (the scores are illustrative, not measured market results):

| Window | Start | End | Tau | P-value | VWAP change | Decision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| W1 | 10:00 | 10:30 | +0.75 | 0.0010 | +0.8% | Reject: overlaps W2 |
| W2 | 10:05 | 10:45 | +0.85 | 0.0001 | +1.2% | Select first |
| W3 | 10:15 | 11:00 | +0.60 | 0.0050 | +0.7% | Reject: overlaps W2 |
| W4 | 11:15 | 12:00 | -0.80 | 0.0002 | -1.1% | Select second |
| W5 | 12:10 | 12:40 | +0.15 | 0.3500 | +0.1% | Reject: fails filters |

```mermaid
gantt
    title Illustrative trend-window selection
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %H:%M
    todayMarker off
    section Candidate windows
    W1 - overlap rejected :done, w1, 2025-01-01 10:00, 2025-01-01 10:30
    W2 - selected uptrend :active, w2, 2025-01-01 10:05, 2025-01-01 10:45
    W3 - overlap rejected :done, w3, 2025-01-01 10:15, 2025-01-01 11:00
    W4 - selected downtrend :crit, w4, 2025-01-01 11:15, 2025-01-01 12:00
    W5 - filter rejected :done, w5, 2025-01-01 12:10, 2025-01-01 12:40
    section Final non-overlapping trends
    Uptrend W2 :active, up, 2025-01-01 10:05, 2025-01-01 10:45
    Downtrend W4 :crit, down, 2025-01-01 11:15, 2025-01-01 12:00
```

The selected trend endpoints can subsequently be adjusted toward the local VWAP maximum for an increasing trend or minimum for a decreasing trend, subject to the minimum adjusted window length. Periods without a selected trend are treated as neutral regions before assigning the minute labels.

**Bottom line:** the research uses variable-length trend detection, statistical filtering and greedy selection of non-overlapping windows to construct the target labels for the Random Forest. It does not average the test statistics or p-values across windows; each test is evaluated independently. The thresholds are operational labeling rules: repeated overlapping tests and serial dependence in financial prices mean their nominal p-values should not be interpreted as independently calibrated significance guarantees.


The labels distinguish trend initiation from continuation. The onset region is approximately 10 minutes before to 10 minutes after the start, subject to neighboring windows.

| Original Y | Meaning | Model class after mapping |
| ---: | --- | ---: |
| -2 | Near the beginning of a downward trend | -2 |
| -1 | Downward trend continuation | 0 |
| 0 | No significant trend | 0 |
| +1 | Upward trend continuation | 0 |
| +2 | Near the beginning of an upward trend | +2 |

For immediate events, the minute labels within the event environment are aggregated into $Y_{\mathrm{agg}}$. An extreme label (-2 or +2) takes priority; if both occur, the event is marked as a conflict (99). Otherwise, the most frequent label is used. Mapping -1, 0 and +1 to 0 produces the final three-class target, `Y_hat`. Missing and conflicting targets are excluded from training. Targets are computed offline, not used as input features.

### Step 2 — Add a two-minute forward price feature

Let $t$ be the event confirmation time and $P_t$ the corresponding minute price. In addition to the historical two-minute return, the delayed model can observe the price movement during the two minutes following confirmation.

$$
r_{t-2,t}=100\left(\frac{P_t}{P_{t-2}}-1\right),\qquad
r_{t,t+2}=100\left(\frac{P_{t+2}}{P_t}-1\right)
$$

The combined four-minute return, $100(P_{t+2}/P_{t-2}-1)$, is also a candidate in the delayed research variant. These features capture whether the abnormal event is followed by further movement or a reversal. They are available only after the two-minute delay.

### Step 3 — Shift the target to match the prediction time

Because the delayed model makes its prediction at $t+2$, the target is also aligned with that time. The original event target is replaced by the three-class minute label at the delayed prediction time, `Y_hat_at_p_t_plus_2`.

~~~mermaid
flowchart LR
    Event["Event confirmed at t"] --> Immediate["Immediate model: Y_hat"]
    Event --> Wait["Wait 2 minutes"]
    Wait --> Delayed["Delayed features through t + 2"]
    Delayed --> Target["Offline target: Y_hat at t + 2"]
~~~

The target alignment matches the model's decision time with the time at which the additional features become available.

### Step 4 — Compress the Outlier environment into event-level features

An Outlier is not treated as a single minute in isolation. It represents a surrounding time interval, from `event_start` to `event_end`, containing the trading activity associated with the detected anomaly.

To convert this environment into a fixed-length input for the Random Forest, the research expands each applicable numerical feature into its minimum and maximum within the event interval $E$:

$$
X_{j,\min}(E)=\min_{t\in E}X_j(t),\qquad
X_{j,\max}(E)=\max_{t\in E}X_j(t)
$$

This compression preserves both extremes of the observed behavior, while converting events of different durations into one row each. For $p$ numerical features, this produces up to $2p$ candidate features before adding separately defined event statistics.

**Before compression — illustrative minute-level observations:**

| Minute | Z-score | CountU | CountD | Price change (%) |
| --- | ---: | ---: | ---: | ---: |
| 10:24 | -1.4 | 3 | 8 | -0.18 |
| 10:25 | 2.6 | 9 | 2 | +0.31 |
| 10:26 | 0.8 | 5 | 4 | +0.10 |

~~~mermaid
flowchart LR
    A["10:24 — minute features"] --> C["Outlier environment"]
    B["10:25 — minute features"] --> C
    D["10:26 — minute features"] --> C
    C --> Min["Minimum per feature"]
    C --> Max["Maximum per feature"]
    Min --> Row["One event row"]
    Max --> Row
    Row --> RF["Random Forest"]
~~~

**After compression — one event with eight feature columns:**

| Z_min | Z_max | CountU_min | CountU_max | CountD_min | CountD_max | Return_min | Return_max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -1.4 | 2.6 | 3 | 9 | 2 | 8 | -0.18 | +0.31 |

The same principle substantially expands the candidate feature space in the full research dataset. Existing event statistics, such as Stage durations and binary indicators, can retain their own aggregation rules.

Candidate features include price-difference and VWAP-slope outliers, Z-score extremes, order-book Stage A/B/W durations and indicators, historical price changes, and delayed price changes where applicable. Only information available by the respective prediction time may be used in a live model.

### Step 5 — Define a custom optimization objective from the confusion matrix

The RF predicts -2 (short), 0 (neutral), or +2 (long). Performance is evaluated through a three-class confusion matrix:

| Actual / Predicted | -2 | 0 | +2 |
| --- | ---: | ---: | ---: |
| -2 | A | B | C |
| 0 | D | E | F |
| +2 | G | H | I |

- **A, E, I:** correct predictions.
- **C, G:** opposite-direction errors.
- **D, F:** neutral events incorrectly classified as directional signals.
- **B, H:** missed directional events.

Instead of maximizing accuracy, Momentum maximizes the following customized F-beta score:

$$
J=\frac{\widehat F_{\beta,-2}+0.5F_{\beta,0}+\widehat F_{\beta,+2}}{2.5}
$$

Directional precision is adjusted using the confusion matrix:

$$
\widehat P_{-2}=\frac{A}{A+D/\alpha+G},
\qquad
\widehat P_{+2}=\frac{I}{I+F/\alpha+C}
$$

The neutral class uses conventional precision. All classes use conventional recall. The F-beta formula is:

$$
F_\beta(P,R)=\frac{(1+\beta^2)PR}{\beta^2P+R}
$$

| Parameter | Research value | Interpretation |
| --- | ---: | --- |
| Alpha | 3 | Neutral-to-directional false positives receive one-third of their usual penalty in adjusted precision; opposite-direction errors retain the full penalty. |
| Beta | 0.5 | Emphasizes precision over recall. |
| Neutral score weight | 0.5 | Neutral contributes 20% of the objective; each directional score contributes 40%. |

The score ranges from 0 to 1, and undefined ratios are treated as zero. The objective prioritizes directional classification quality rather than directly optimizing trading profitability.

### Step 6 — Forward and Backward Feature Selection

After expanding the feature space, the research searches for a suitable feature subset separately for each security and model variant. Each candidate subset is evaluated using RF predictions on cross-validation folds and the same objective $J$.

- **Baseline:** evaluate the model using all candidate features.
- **Forward selection:** start with an empty feature set. Test each possible addition, retain the feature that yields the greatest improvement in $J$, and repeat.
- **Backward selection:** start with all candidate features. Test removing each feature, retain the removal that yields the greatest improvement in $J$, and repeat.

The research script stops when the best available improvement falls below 0.0001. The baseline, forward and backward results are compared to identify a high-scoring subset.

~~~mermaid
flowchart TD
    All["Candidate feature pool"] --> Base["Baseline: all features"]
    All --> Forward["Forward: start empty"]
    All --> Backward["Backward: start with all features"]
    Forward --> Add["Test each addition using RF and J"]
    Add --> GainF{"Improvement at least 0.0001?"}
    GainF -->|Yes| KeepF["Add best feature"]
    KeepF --> Add
    Backward --> Remove["Test each removal using RF and J"]
    Remove --> GainB{"Improvement at least 0.0001?"}
    GainB -->|Yes| KeepB["Remove best feature"]
    KeepB --> Remove
    GainF -->|No| Compare["Compare feature subsets"]
    GainB -->|No| Compare
    Base --> Compare
    Compare --> Profile["Selected features per security and model variant"]
~~~

These greedy search methods do not guarantee a global optimum. The reference feature-selection script uses pooled out-of-fold predictions from up to five stratified folds. Independent chronological validation is important for evaluating performance on unseen trading sessions.

The final feature list is configured in the security's model profile and used consistently during training and live prediction. The RF fitting parameters, including class weights and tree-splitting criteria, are distinct from the external optimization objective used to compare feature subsets.


## Windows setup

Use Python 3.11+ and run the commands from the repository root. The example security IDs and database values are placeholders. Replace them with your environment values before SQL checks.

```powershell
Copy-Item config/mysql.example.yaml config/mysql.yaml
Copy-Item config/system.example.yaml config/system.yaml
foreach ($project in @("training", "trading")) {
    python -m venv "$project/.venv"
    & "$project/.venv/Scripts/python.exe" -m pip install -r shared/dependencies.lock
    & "$project/.venv/Scripts/python.exe" -m pip install -e . -e common -e "./$project"
}
.\training\.venv\Scripts\python.exe training/main.py --validate-config
.\trading\.venv\Scripts\python.exe trading/main.py --validate-config
```

In `system.yaml`, set each security as a quoted string, its source identifiers, ordered RF features, target and delay. A paired immediate profile uses a source-security reference. For initial preparation set the dates, use `mode: auto`, and configure any local Books CSV source. For ongoing training use `mode: sql` once the historical preparation is current.

### MySQL

Set the host, TCP port, user and schema in your local `config/mysql.yaml`. Set `MOMENTUM_MYSQL_PASSWORD` through your organization's secret management. In an interactive shell the CLI can prompt for it without echoing. Use a read-only account for the optimizer. Trading and Training need the applicable read and write permissions for their application tables. Have a database administrator provision the required schema and keys before running against production. The repository contracts are in `production/database/`. The delayed workflow also uses `momentum_prediction_jobs`. Source time columns can differ between Books and Deals.

Example source checks in MySQL Workbench, using local market time and placeholder identifiers:

```sql
SELECT id, security_number, update_time, created_at, ask_price_1, bid_price_1
FROM recorder_securities_log
WHERE security_number = '1' AND update_time >= '2026-11-26 10:20:00'
  AND update_time < '2026-11-26 10:25:00'
ORDER BY update_time, id LIMIT 20;

SELECT id, security, `time`
FROM recorder_trades_log
WHERE security = '00000001' AND `time` >= '2026-11-26 10:20:00'
  AND `time` < '2026-11-26 10:25:00'
ORDER BY `time`, id LIMIT 20;
```

```powershell
.\training\.venv\Scripts\python.exe training/main.py --check
.\trading\.venv\Scripts\python.exe trading/main.py --check
.\training\.venv\Scripts\python.exe training/main.py
.\trading\.venv\Scripts\python.exe trading/main.py --once --preview
.\trading\.venv\Scripts\python.exe trading/main.py
```

Use the preview for a read-only Trading cycle. Run Training after the configured session and close delay. Verify publication for each enabled profile before launching live Trading.

## Logs and troubleshooting

The CLI emits JSON Lines to the console and to the configured `logs/training` and `logs/trading` paths. Use the `run_id` to follow one run, `security` for the profile, and `code` for the processing outcome. The snippets below illustrate selected fields.

| Example | Meaning |
| --- | --- |
| `{"code":"SOURCE_CYCLE_COMPLETED","status":"OUTSIDE_SESSION"}` | The cycle checked the schedule and the market session was closed. |
| `{"code":"LIVE_PREDICTION_PUBLISHED"}` | A prediction was written for the event. |
| `{"code":"MODEL_NOT_READY","level":"ERROR"}` | Inspect the message for an absent or incompatible model. Check the feature list and calculation contract. |
| `{"code":"SOURCE_GAP"}` | The historical reader found a day with missing Books or Deals. Check coverage and the date range. |
| `{"code":"LABEL_DAY_STARTED","date":"2026-11-26"}` | Offline label computation started for that data date. |
| `{"code":"MODEL_PUBLISHED"}` | The profile's verified model was published. |
| `{"code":"RUN_FINISHED"}` | The Training summary was written. Read its per-profile results for failures. |

```powershell
Get-Content .\logs\trading\latest.jsonl -Tail 20 -Wait
Get-ChildItem .\logs\training -Filter 'summary_*.json' |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
```

## Exit strategy

The selected strategy is the **next-session carry with a stop-to-target cap**, implemented in `exit_optimizer/next day/`. The selected rules are research results.

- Enter eligible signals through session close minus `T` minutes. A long enters at Ask and a short at Bid.
- Try to exit at `+X%` before `T` expires. After that, exit at the first executable return at or above signed threshold `W`.
- The signed stop `Y` is active throughout. In the simulation it uses half the Air adjustment from the triggering five-level Book. Grid pairs satisfy `abs(Y) <= 1.5 × X`.
- Carry remaining longs and shorts for one session. Restart the `T` clock at the next session's opening, retain the original entry price, and close any remainder at the last valid quote of that session.

| Variant | Take profit X | Stop Y | Wait T (min) | Timed threshold W | Opened | Closed | Unresolved | Profit | Loss | Flat | Mean return | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| With two minutes | 5.000% | (7.300%) | 170 | 0.050% | 181 | 168 | 13 | 142 | 26 | 0 | 0.279% | 2.052% |
| Immediate | 4.300% | (6.400%) | 200 | 0.100% | 179 | 160 | 19 | 123 | 37 | 0 | 0.115% | 2.353% |

The table reports the updated optimization results. Parentheses denote a negative stop return. Opened positions are split into closed and unresolved positions; closed positions are split into profit, loss, and flat outcomes. Mean return and SD describe the reported closed-position returns. The next-day optimizer uses the full sample for tuning, so these results should be treated as in-sample rather than independent out-of-sample performance. The same-day version provides a separate close-before-overnight comparison.

For optimizer setup, see [same-day usage](exit_optimizer/README.md) and [next-session usage](<exit_optimizer/next day/README.md>). Copy the applicable `config.example.json` to `config.json` before running. Configure MySQL in that local copy and run from the selected optimizer directory.

## Validation

From the repository root, install the development extra and run the portable checks:

```powershell
.\training\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\training\.venv\Scripts\python.exe -m pytest tests/test_outliers.py tests/test_rolling_stage.py tests/test_delayed_prediction.py
```

Historical reference comparisons require local market datasets. Some deployment tests depend on the original production profile layout. Reference fixture paths in this export are placeholders.
