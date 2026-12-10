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

The selected strategy is the **next-session carry with a stop-to-target cap**, documented by the historical `exit_optimizer/next day/optimization_summary.xlsx` run. The selected rules are research results.

- Enter eligible signals through session close minus `T` minutes. A long enters at Ask and a short at Bid.
- Try to exit at `+X%` before `T` expires. After that, exit at the first executable return at or above signed threshold `W`.
- The signed stop `Y` is active throughout. In the simulation it uses half the Air adjustment from the triggering five-level Book. Grid pairs satisfy `abs(Y) <= 1.5 × X`.
- Carry remaining longs and shorts for one session. Restart the `T` clock at the next session's opening, retain the original entry price, and close any remainder at the last valid quote of that session.

| Variant | Take profit X | Stop Y | T | Timed threshold W | Positions | Historical mean return | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| With two minutes | +5.00% | -7.30% | 170 min | +0.05% | 46 | +0.813% | 1.909% |
| Immediate | +4.30% | -6.40% | 200 min | +0.05% | 52 | +0.484% | 1.628% |

The table combines all closed positions from the archived run, including the positions used to select the parameters. The mean gives each position equal weight and is gross before fees. The current next-day optimizer uses the full sample for tuning. Its new output is an in-sample comparison and may select different values. The same-day version provides a separate close-before-overnight comparison.

For optimizer setup, see [same-day usage](exit_optimizer/README.md) and [next-session usage](<exit_optimizer/next day/README.md>). Copy the applicable `config.example.json` to `config.json` before running. Configure MySQL in that local copy and run from the selected optimizer directory.

### Historical return percentiles

SD is the sample standard deviation. Percentiles use the same closed positions and gross returns as the table above. The 50th percentile is the median. The 100th percentile is the highest observed return.

| Variant | 25th percentile | 50th percentile | 75th percentile | 100th percentile |
| --- | ---: | ---: | ---: | ---: |
| With two minutes | +0.095% | +0.738% | +1.779% | +5.043% |
| Immediate | +0.054% | +0.275% | +1.206% | +4.309% |

## Validation

From the repository root, install the development extra and run the portable checks:

```powershell
.\training\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\training\.venv\Scripts\python.exe -m pytest tests/test_outliers.py tests/test_rolling_stage.py tests/test_delayed_prediction.py
```

Historical reference comparisons require local market datasets. Some deployment tests depend on the original production profile layout. Reference fixture paths in this export are placeholders.
