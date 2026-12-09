
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from production.book_stage import depth_weighted_price

from production.mysql_connection import connect_mysql, load_mysql_settings
from tools.export_prediction_book_quotes import NAME_QUERY, ROOT
from tools.momentum_daily_report import runtime

OUTPUT = ROOT / "outputs/prediction_analysis/momentum_exit_rules_air_price.xlsx"
HALF = Decimal("0.5")
ONE = Decimal(1)
SIGNALS = """
SELECT p.prediction_id,TRIM(TRAILING '*' FROM p.security_key),p.target_date,p.event_id,p.no_2_minutes,
       p.prediction_time,p.signal,p.ask_price_1,p.bid_price_1,o.qty_sum_max
FROM momentum_predictions p
LEFT JOIN momentum_outliers o
 ON o.security_key COLLATE utf8mb4_bin = TRIM(TRAILING '*' FROM p.security_key) COLLATE utf8mb4_bin
 AND o.target_date=p.target_date AND o.event_id=p.event_id
WHERE p.signal IN (-2,2) AND p.no_2_minutes IN (0,1)
 AND p.status='ACTIVE' AND p.target_date >= %s AND p.target_date <= %s
ORDER BY p.prediction_time,p.prediction_id
"""
BOOK_COLUMNS = ",".join(f"{side}_quantity_{level}" for side in ("ask","bid") for level in range(1,6))
DEPTH_PRICES = tuple(f"{side}_price_{level}" for side in ("ask","bid") for level in range(2,6))
BOOKS = f"""
SELECT /*+ MAX_EXECUTION_TIME(25000) */ created_at, ask_price_1, bid_price_1,{BOOK_COLUMNS},{",".join(DEPTH_PRICES)},security_number
FROM recorder_securities_log FORCE INDEX (idx_created_at)
WHERE security_number IN ({{securities}}) AND created_at >= %s AND created_at < %s
ORDER BY created_at,id
"""


BASE_STOP = Decimal("-0.003")
LATE_ENTRY_TIME = time(15)


def snapshot_air(books):
    names = ["ask_price_1","bid_price_1",*BOOK_COLUMNS.split(","),*DEPTH_PRICES]
    frame = pd.DataFrame([book[1:] for book in books], columns=names, dtype=float)
    values = frame.to_numpy()
    valid = (np.isfinite(values) & (values >= 0)).all(axis=1)
    eligible = frame.loc[valid]
    ask = depth_weighted_price(eligible,"ask",10000)
    bid = depth_weighted_price(eligible,"bid",10000)
    results = [(None,"Invalid Book depth")] * len(books)
    for index, offer in ask.items():
        demand = bid.at[index]
        if pd.isna(offer) or pd.isna(demand):
            results[index] = (None,"Insufficient 10K depth")
        elif demand <= 0 or offer < demand:
            results[index] = (None,"Crossed or invalid 10K prices")
        else:
            results[index] = (Decimal(str(offer))-Decimal(str(demand)),"OK")
    return results


def valid_quote(ask, bid):
    return ask is not None and bid is not None and ask >= bid > 0


@dataclass
class Position:
    row: tuple
    entry: Decimal
    threshold: Decimal | None
    stop_loss: Decimal = BASE_STOP
    hold_remainder_to_close: bool = False
    full_target_only: bool = False
    timed_break_even: bool = False
    timed_exit_return: Decimal = Decimal(0)
    first_target: Decimal = Decimal("0.005")
    final_target: Decimal = Decimal("0.010")
    carried_to: date | None = None
    carry_profit_until: datetime | None = None
    remaining: Decimal = ONE
    since: datetime | None = None
    exit_for_reverse: bool = False
    exits: list = field(default_factory=list)

    @property
    def long(self):
        return self.row[6] == 2

    @property
    def stop(self):
        return self.entry * (ONE + self.stop_loss if self.long else ONE - self.stop_loss)

    def close(self, time, price, reason, quantity=None, *, book_price=None, air=None, air_status=None):
        quantity = self.remaining if quantity is None else quantity
        change = (price-self.entry if self.long else self.entry-price)/self.entry
        self.exits.append((time, price, quantity, reason, change, price if book_price is None else book_price, air, air_status))
        self.remaining -= quantity

    def on_book(self, book, air, air_status):
        if self.hold_remainder_to_close and self.remaining < ONE:
            return
        time, ask, bid, *sizes = book
        side = sizes[:5] if self.long else sizes[5:10]
        qualifies = self.threshold is not None and any(v is not None and v >= self.threshold for v in side)
        self.since = (self.since or time) if qualifies else None
        if not valid_quote(ask,bid):
            return
        price = bid if self.long else ask
        change = (price-self.entry if self.long else self.entry-price)/self.entry
        adjustment = HALF * (air or Decimal(0))
        adjusted = price + adjustment if self.long else price - adjustment
        stop_hit = adjusted < self.stop if self.long else adjusted > self.stop
        if self.full_target_only:
            if stop_hit:
                self.close(time,adjusted,"Stop loss",book_price=price,air=air,air_status=air_status)
            else:
                entered = self.row[5]
                if self.carry_profit_until is not None and time < self.carry_profit_until:
                    target, reason = Decimal("0.0025"), "Next-session take profit 0.25%"
                elif self.timed_break_even and time >= entered + timedelta(minutes=120):
                    target = self.timed_exit_return
                    reason = "Break even after 120m" if target == 0 else "Timed exit after 120m"
                elif self.timed_break_even and entered.time() > LATE_ENTRY_TIME:
                    target, reason = Decimal("0.0025"), "Take profit 0.25% full"
                else:
                    target, reason = self.first_target, "Take profit 0.5% full"
                if change >= target:
                    self.close(time,price,reason)
            return
        if self.exit_for_reverse:
            self.close(time,price,"Opposite signal")
        elif stop_hit:
            self.close(time,adjusted,"Stop loss",book_price=price,air=air,air_status=air_status)
        elif self.since is not None and time-self.since >= timedelta(seconds=60):
            self.close(time,price,"Book volume for 60s")
        else:
            if self.remaining == ONE and change >= self.first_target:
                self.close(time,price,f"Take profit {self.first_target*100:.1f}%",HALF)
            if not self.hold_remainder_to_close and change >= self.final_target and self.remaining:
                self.close(time,price,f"Take profit {self.final_target*100:.1f}%")


def simulate(signals, books, stop_loss=BASE_STOP, *, air_values=None, entry_policy='reverse', hold_remainder_to_close=False,
             first_target=Decimal('0.005'), final_target=Decimal('0.010'), full_target_only=False, timed_break_even=False, timed_exit_return=Decimal(0),
             carried=(), carry_forward=None, session_cutoff=None):
    if air_values is None:
        air_values = snapshot_air(books)
    opened = [[],[]]
    for position in carried:
        opened[position.row[4]].append(position)
    positions, skipped = [], []
    last_book = None
    next_signal = iter(signals)
    signal = next(next_signal,None)

    def accept(row):
        flag,time,direction,ask,bid,qty=row[4:]
        active=opened[flag]
        if active and entry_policy != "reverse":
            if entry_policy == "single":
                skipped.append((*row,"Position still open"))
                return
            if active[0].long != (direction==2):
                skipped.append((*row,"Opposite signal ignored while positions open"))
                return
        quote=valid_quote(ask,bid)
        for position in opened[flag]:
            if position.exit_for_reverse or position.long != (direction==2):
                position.exit_for_reverse=True
                if quote:
                    position.close(time,bid if position.long else ask,"Opposite signal")
        opened[flag] = [p for p in opened[flag] if p.remaining]
        if quote:
            threshold=Decimal(str(qty))*Decimal("0.75") if qty is not None and qty>0 else None
            position=Position(row,ask if direction==2 else bid,threshold,stop_loss=stop_loss,
                              hold_remainder_to_close=hold_remainder_to_close,
                              first_target=first_target,final_target=final_target,full_target_only=full_target_only,timed_break_even=timed_break_even,
                              timed_exit_return=timed_exit_return)
            positions.append(position)
            opened[flag].append(position)
        else:
            skipped.append(row)

    for book,(air,air_status) in zip(books,air_values,strict=True):
        while signal is not None and signal[5] <= book[0]:
            accept(signal)
            signal=next(next_signal,None)
        if valid_quote(*book[1:3]):
            last_book=book
        for group in opened:
            for position in group[:]:
                position.on_book(book,air,air_status)
                if not position.remaining:
                    group.remove(position)
    while signal is not None:
        accept(signal)
        signal=next(next_signal,None)
    if not full_target_only or timed_break_even:
        for group in opened:
            for position in group:
                if (carry_forward is not None and position.long and position.carried_to is None
                        and session_cutoff >= position.row[5]+timedelta(minutes=120)):
                    carry_forward.append(position)
                    continue
                if last_book and last_book[0] >= position.row[5]:
                    price=last_book[2] if position.long else last_book[1]
                    position.close(last_book[0],price,"End of session")
    return positions,skipped


def output_tables(positions, skipped, names):
    trades, legs, groups = [], [], defaultdict(list)
    for p in positions:
        ident,key,day,event,flag,stamp,direction,ask,bid,qty=p.row
        label=names.get(key) or key
        model="With 2 min" if flag==0 else "Without 2 min"
        side="Long" if p.long else "Short"
        final=p.exits[-1] if p.exits else None
        ret=sum(leg[2]*leg[4] for leg in p.exits) if not p.remaining else None
        trades.append([ident,key,label,str(day),model,side,str(stamp),p.entry,qty,p.threshold,
                       str(final[0]) if final and not p.remaining else None,
                       " + ".join(leg[3] for leg in p.exits),ret,p.remaining,
                       str(final[0]) if final and final[7] else None,
                       final[6] if final else None,p.stop,final[7] if final else None,
                       str(p.carried_to) if p.carried_to else None])
        for i,(time,price,fraction,reason,change,book_price,air,status) in enumerate(p.exits,1):
            legs.append([ident,key,label,model,side,i,str(stamp),p.entry,str(time),price,
                         fraction,reason,change,change*fraction,book_price,str(time) if status else None,air,status])
        for scope in ("All securities",label+" | "+key):
            groups[scope,model].append(ret)
    stats=[]
    for (scope,model), values in sorted(groups.items(),key=lambda item:(item[0][0]!="All securities",item[0])):
        closed=[v for v in values if v is not None]
        stats.append([scope,model,len(values),len(closed),sum(v>0 for v in closed),
                      sum(v<0 for v in closed),sum(v==0 for v in closed),len(values)-len(closed),
                      min(closed,default=None),max(closed,default=None),mean(closed) if closed else None,
                      stdev(closed) if len(closed)>1 else None])
    skipped_rows=[[r[0],r[1],names.get(r[1]) or r[1],str(r[5]),r[4],r[6],r[7],r[8],
                   r[10] if len(r)>10 else "Invalid entry quote"] for r in skipped]
    return [
        ["Statistics",["Security","Model","Opened","Closed","Profit","Loss","Flat","Unresolved",
                       "Min return","Max return","Mean return","Std dev"], stats, [8,9,10,11]],
        ["Positions",["Prediction ID","Security ID","Security name","Date","Model","Side","Entry time",
                      "Entry price","Qty sum max","Book threshold","Final exit time","Exit reasons",
                      "Gross return","Remaining","Air Book time","Exit Air (price units)","Stop trigger price","Air status","Carry session"],trades,[12,13]],
        ["Exit Legs",["Prediction ID","Security ID","Security name","Model","Side","Leg","Entry time",
                      "Entry price","Exit time","Exit price","Fraction closed","Exit reason","Leg return",
                      "Weighted return","Book exit price","Air Book time","Exit Air (price units)","Air status"],legs,[10,12,13]],
        ["Skipped Signals",["Prediction ID","Security ID","Security name","Prediction time","No 2 minutes",
                            "Signal","Ask","Bid","Reason"],skipped_rows,[]],
    ]


def main():
    parser=argparse.ArgumentParser(description="Backtest exit rules using historical MySQL quotes")
    parser.add_argument("--start",type=date.fromisoformat,default=date(2000,1,1))
    parser.add_argument("--end",type=date.fromisoformat,default=datetime.now(ZoneInfo("Asia/Jerusalem")).date()-timedelta(days=1))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--stop-loss-pct",type=Decimal,action="append",
                        help="Positive loss magnitude in percentage points. Repeat to compare thresholds.")
    parser.add_argument("--entry-policy", choices=("reverse","single","accumulate"), action="append",
                        help="Repeat to compare position entry policies")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--hold-remainder-to-close",action="store_true")
    parser.add_argument("--latest-entry-time",type=time.fromisoformat)
    parser.add_argument("--compare-profit-rules",action="store_true",
                        help="Run the eight single/accumulate scenarios with both alternative profit rules")
    parser.add_argument("--full-target-only",action="store_true",
                        help="Close fully at 0.5 percent or stop. Leave other positions unresolved at session end.")
    parser.add_argument("--timed-break-even",action="store_true",
                        help="Use a late-entry target, break even after 120 minutes, and close at session end.")
    parser.add_argument("--timed-exit-pct",type=Decimal,default=Decimal(0),
                        help="Minimum return in percentage points after 120 minutes")
    parser.add_argument("--carry-long-next-session",action="store_true",
                        help="Carry eligible longs through at most the next trading session")
    parser.add_argument("--carry-profit-window",action="store_true",
                        help="Target 0.25 percent in the first 120 minutes of the carry session")
    args=parser.parse_args()
    if args.carry_profit_window and not args.carry_long_next_session:
        parser.error("--carry-profit-window requires --carry-long-next-session")
    if args.carry_long_next_session and (not args.timed_break_even or args.entry_policy != ["accumulate"]):
        parser.error("--carry-long-next-session requires timed exits and accumulation")
    if not args.timed_exit_pct.is_finite() or not -100 < args.timed_exit_pct <= 0:
        parser.error("--timed-exit-pct must be greater than -100 and at most zero")
    if args.timed_exit_pct and not args.timed_break_even:
        parser.error("--timed-exit-pct requires --timed-break-even")
    if args.timed_break_even and not args.full_target_only:
        parser.error("--timed-break-even requires --full-target-only")
    if args.full_target_only and (args.entry_policy != ["accumulate"] or args.compare_profit_rules or args.hold_remainder_to_close):
        parser.error("--full-target-only requires --entry-policy accumulate without another profit rule")
    if args.compare_profit_rules and (args.entry_policy or args.stop_loss_pct or args.hold_remainder_to_close or args.output):
        parser.error("--compare-profit-rules sets its own entry policies, stop thresholds and output filenames")
    if args.output and args.output_dir:
        parser.error("Use --output or --output-dir")
    if args.hold_remainder_to_close and (not args.entry_policy or "reverse" in args.entry_policy):
        parser.error("--hold-remainder-to-close requires an entry policy that ignores opposite signals")
    if args.start>args.end:
        parser.error("--start must not follow --end")
    percentages=args.stop_loss_pct or [Decimal("0.3")]
    if any(not p.is_finite() or not 0<p<100 for p in percentages):
        parser.error("--stop-loss-pct must be between 0 and 100")
    if len(set(percentages))!=len(percentages) or (args.output and len(percentages)>1):
        parser.error("Use distinct thresholds and omit --output when comparing multiple thresholds")
    policies=args.entry_policy or ["reverse"]
    if len(set(policies))!=len(policies) or (args.output and len(policies)>1):
        parser.error("Use distinct policies and omit --output for multiple policies")
    if args.compare_profit_rules:
        scenarios=[(policy,Decimal(p)) for policy,stops in
                   (("single",("0.3","0.5","0.7")),("accumulate",("0.3","0.5","0.7","2","3")))
                   for p in stops]
        rules=("half_to_close","tp_0p4_0p7")
    else:
        scenarios=[(policy,p) for policy in policies for p in percentages]
        rules=("half_to_close" if args.hold_remainder_to_close else "default",)
    runs={(policy,p,rule):([],[]) for policy,p in scenarios for rule in rules}
    config=yaml.safe_load((ROOT/"config/system.yaml").read_text(encoding="utf-8"))
    schedules={str(item["security"]):item["trading"] for item in config["securities"]}
    names, grouped = {}, defaultdict(list)
    skipped = []
    settings=load_mysql_settings(ROOT/"config/mysql.yaml")
    with closing(connect_mysql(settings)) as connection, connection.cursor() as cursor:
        cursor.execute("START TRANSACTION READ ONLY")
        cursor.execute(SIGNALS,(args.start,args.end))
        seen=set()
        for row in cursor.fetchall():
            if args.latest_entry_time and row[5].time()>args.latest_entry_time:
                continue
            if row[0] in seen:
                raise ValueError(f"Multiple Outliers match prediction {row[0]}")
            seen.add(row[0])
            grouped[row[1],row[2]].append(row)
        days=defaultdict(dict)
        for (key,day), signals in sorted(grouped.items()):
            if key not in names:
                cursor.execute(NAME_QUERY,(int(key),))
                row=cursor.fetchone()
                names[key]=row[0] if row else key
            schedule=schedules.get(key,{})
            cutoff=datetime.fromisoformat(f"{day} {schedule.get('friday_close','13:25') if day.weekday()==4 else schedule.get('close','17:20')}")
            within=[row for row in signals if row[5]<=cutoff]
            skipped.extend((*row,"After configured session close") for row in signals if row[5]>cutoff)
            live_entries=[row for row in within if valid_quote(row[7],row[8])]
            if not live_entries:
                skipped.extend(within)
                continue
            first=live_entries[0][5]
            skipped.extend(row for row in within if row[5]<first)
            days[day][int(key)]=(first,cutoff,[row for row in within if row[5]>=first])
        carry = defaultdict(list)
        while days:
            day=min(days)
            securities=days.pop(day)
            snapshots=defaultdict(list)
            lower=min(window[0] for window in securities.values())
            end=max(window[1] for window in securities.values())+timedelta(microseconds=1)
            query=BOOKS.format(securities=",".join(["%s"]*len(securities)))
            print(f"Reading Books for {day} and {len(securities)} securities",flush=True)
            while lower<end:
                upper=min(lower+timedelta(minutes=15),end)
                cursor.execute(query,(*securities,lower,upper))
                for book in cursor.fetchall():
                    security=book[-1]
                    first,cutoff,_=securities[security]
                    if first<=book[0]<=cutoff:
                        snapshots[security].append(book[:-1])
                lower=upper
            for security,(_,_,signals) in securities.items():
                books=snapshots[security]
                air_values=snapshot_air(books)
                for (policy,percent,rule),(positions,invalid) in runs.items():
                    run_key=(policy,percent,rule)
                    pending=[]
                    new,missing=simulate(signals,books,-percent/100,air_values=air_values,entry_policy=policy,
                                         hold_remainder_to_close=rule=="half_to_close",
                                         first_target=Decimal("0.004") if rule=="tp_0p4_0p7" else Decimal("0.005"),
                                         final_target=Decimal("0.007") if rule=="tp_0p4_0p7" else Decimal("0.010"),
                                         full_target_only=args.full_target_only,timed_break_even=args.timed_break_even,
                                         timed_exit_return=args.timed_exit_pct/100,
                                         carried=carry.pop((day,security,run_key),()),
                                         carry_forward=pending if args.carry_long_next_session else None,
                                         session_cutoff=securities[security][1])
                    if pending:
                        schedule=schedules.get(pending[0].row[1],{})
                        next_day=day+timedelta(days=1)
                        while next_day.weekday() >= 5 or str(next_day) in {str(d) for d in schedule.get("excluded_dates",())}:
                            next_day+=timedelta(days=1)
                        opening=datetime.combine(next_day,time.fromisoformat(schedule.get("open","10:20")))
                        close_key="friday_close" if next_day.weekday()==4 else "close"
                        cutoff=datetime.combine(next_day,time.fromisoformat(schedule.get(close_key,"13:25" if next_day.weekday()==4 else "17:20")))
                        existing=days[next_day].get(security)
                        days[next_day][security]=(min(opening,existing[0]) if existing else opening,cutoff,existing[2] if existing else [])
                        for position in pending:
                            position.carried_to=next_day
                            if args.carry_profit_window:
                                position.carry_profit_until=opening+timedelta(minutes=120)
                        carry[next_day,security,run_key].extend(pending)
                    positions.extend(new)
                    invalid.extend(missing)
            print(f"{day}: processed {len(securities)} securities",flush=True)
    if not grouped:
        raise ValueError("No directional active predictions in the selected dates")
    node=runtime()
    for (policy,percent,rule),(positions,invalid) in runs.items():
        suffix=format(percent.normalize(),"f").replace(".","p")
        if policy == "reverse":
            default_output = OUTPUT if percent == Decimal("0.3") else OUTPUT.with_stem(OUTPUT.stem+"_stop_"+suffix+"pct")
        else:
            default_output = OUTPUT.with_stem(OUTPUT.stem+"_"+policy+"_stop_"+suffix+"pct")
        if rule!="default":
            default_output=default_output.with_stem(default_output.stem+"_"+rule)
        output=args.output or ((args.output_dir/default_output.name) if args.output_dir else default_output)
        output.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=output.parent,prefix="exit-report-") as directory:
            draft=Path(directory)/"report.xlsx"
            payload=Path(directory)/"report.json"
            tables=output_tables(positions,skipped+invalid,names)
            if args.compare_profit_rules:
                first,second=("0.4%","0.7%") if rule=="tp_0p4_0p7" else ("0.5%","session close")
                tables.append(["Exit Rules",["Rule","Behavior"],[
                    ["Entry policy","Single open position per security and model" if policy=="single" else
                     "Allow multiple positions in the same direction per security and model"],
                    ["Opposite signal","Ignored while a position is open"],
                    ["First profit target",f"Close 50% of the original position at +{first}."],
                    ["Remaining half",f"Close at +{second}; stop and book-volume exits remain active." if rule=="tp_0p4_0p7"
                     else "After the first target, hold the remaining half until session close."],
                    ["Stop loss",f"-{percent}% from entry. Stop uses Bid + half Air for longs or Ask - half Air for shorts."],
                    ["Book volume","At least one level reaches 75% of qty_sum_max for 60 seconds. Exit at raw Bid or Ask."],
                    ["Session close","Close any remaining position at the last valid exit quote."],
                    ["Sample",f"Through {args.end}. Latest entry: {args.latest_entry_time or 'session close'}. Returns before fees."],
                ],[]])
            if args.full_target_only:
                tables.append(["Exit Rules",["Rule","Behavior"],[
                    ["Entry policy","Accumulate positions only in the same direction per security and model."],
                    ["Profit", "Close fully at +0.5% using the observed Bid or Ask." if args.timed_break_even and args.latest_entry_time and args.latest_entry_time <= LATE_ENTRY_TIME
                     else "Close fully at +0.5% through 15:00 entries or +0.25% for later entries." if args.timed_break_even
                     else "Close the entire position at +0.5% using the observed Bid or Ask."],
                    *( [["120 minutes",f"Switch the target to {args.timed_exit_pct}%. Stop remains active. Use the first executable quote."]]
                       if args.timed_break_even else [] ),
                    ["Stop",f"Close the entire position at -{percent}% using Bid + half Air or Ask - half Air."],
                    ["Air","Measured from the triggering Book. Use zero when unavailable and record the reason."],
                    ["Session end","Carry longs that reached 120 minutes. Close shorts and younger longs at the last valid quote." if args.carry_long_next_session
                     else "Close at the last valid Bid for longs or Ask for shorts at or before close." if args.timed_break_even else "Unresolved positions are reported separately and excluded from realized returns. Each day is simulated independently."],
                    *( [["Next session","Target +0.25% for 120 minutes from the configured opening, then -0.10% or better. Stop and session close still apply." if args.carry_profit_window else "Exit carried longs at the timed target, stop, or last valid Bid of that session."]]
                       if args.carry_long_next_session else [] ),
                    ["Sample",f"Entries through {args.end}. Latest entry: {args.latest_entry_time or 'session close'}. Before fees."],
                ],[]])
            content={"timed_break_even":args.timed_break_even,"full_target_only":args.full_target_only,"stop_pct":str(percent),"entry_policy":policy,"hold_remainder_to_close":rule=="half_to_close","tables":tables}
            payload.write_text(json.dumps(content,ensure_ascii=False,default=float),encoding="utf-8")
            subprocess.run([str(node/"bin/node.exe"),str(ROOT/"tools/momentum_exit_workbook.mjs"),
                            str(node/"node_modules"),str(payload),str(draft)],check=True)
            draft.replace(output)
        print(f"{output}: {len(positions)} positions, {sum(not p.remaining for p in positions)} closed",flush=True)


if __name__=="__main__":
    main()

