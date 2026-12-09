# Exit Optimizer

This standalone tool reads active predictions and historical order-book snapshots from MySQL in a read-only transaction. It uses no Trading or Training modules.

## PowerShell

```powershell
Copy-Item config.example.json config.json
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --validate-config
.\.venv\Scripts\python.exe main.py --check-sql
.\.venv\Scripts\python.exe main.py
```

The server and user are configured in the mysql section of config.json. Environment variables can override those defaults. The MySQL password is read from the session environment or requested without echo. The default port is 3306 and the default database is momentum_demo.

## Configuration and results

Set each grid axis with min, max and step. Both endpoints are included even if the step does not land on max. X is a positive target, Y is a negative stop, T is in minutes, and W is the signed return threshold after T. For example, W = -0.10 closes at a loss of up to 0.10% or better, while W = 0.10 requires at least 0.10% profit.

Null dates use all available active directional predictions through yesterday in Israel. Books are read through yesterday. Every available entry in the requested date range is evaluated in the tuning sample. Set dates explicitly to override these defaults. --check-sql reports the dates and counts without loading the historical Book or running the grid. The market calendar uses Israel local timestamps. Weekdays are numbered Monday as 0 through Sunday as 6. Add dates under overrides with opening and closing hours, or null for a holiday. Verify the market calendar for your sample before a full run.

The entry cutoff is session close minus T. Entries use prediction Ask for longs and Bid for shorts. Take profit and timed exits use executable Book quotes. Stops use Bid plus half Air for longs and Ask minus half Air for shorts. Air uses five levels at a cash budget of 10,000 and falls back to zero if depth is unavailable. A stop wins ties at the same snapshot. An open position carries for one session, with T measured from that session's opening. Incomplete follow-up remains unresolved.

Model 0 waits two minutes and model 1 is immediate. Each model is optimized separately on equal-weight, gross realized returns. The mean is measured on the same sample used to choose the parameters. The reported near-best ranges describe tested candidates and are not confidence intervals. Missing prices and sample coverage are reported in the results.

- grid.csv contains every candidate and its training performance.
- by_security.csv compares the chosen parameters by security for the tuning sample.
- positions.csv lists entries, exits, returns, and stop Air.
- summary.json contains the selected parameters, near-best ranges, coverage, and tuning results.

The default output is results_tuning_only. Use a fresh output directory with --output to preserve an earlier run.



## Stop-to-target cap

The max_stop_to_take_profit value in config.json limits the stop magnitude for every tested pair. With 1.5 and X = 2%, the grid permits signed Y values from -3% up to zero, subject to the configured Y axis. The cap filters pairs before positions are simulated. The previous implementation and reports remain in old.
