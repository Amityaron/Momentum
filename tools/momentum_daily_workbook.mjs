
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const [modules, payload, output, preview] = process.argv.slice(2);
const resolvePackage = createRequire(path.join(modules, '..', 'report.cjs'));
const { Workbook, SpreadsheetFile } = await import(
  pathToFileURL(resolvePackage.resolve('@oai/artifact-tool')).href);
const { headers, rows, names, source, horizons } = JSON.parse(await fs.readFile(payload, 'utf8'));
const workbook = Workbook.create();
const raw = workbook.worksheets.add('Raw Data');
const report = workbook.worksheets.add('Statistics');
const compact = workbook.worksheets.add('Trade Signals - Compact');
const full = workbook.worksheets.add('Trade Signals - Full');
const percent = '0.00%;[Red](0.00%);0.00%';
const metrics = [...horizons.map(m => 'Return ' + m + 'm'), 'Long Max P&L', 'Long Min P&L', 'Short Max P&L', 'Short Min P&L'];
const derived = ['Bid vs Outlier %', 'Ask vs Outlier %',
  ...['Long','Short'].flatMap(side => [...horizons.map(m=>side+' '+m+'m %'),side+' Max P&L %',side+' Min P&L %'])];
const col = n => n < 26 ? String.fromCharCode(65+n) : col(Math.floor(n/26)-1)+col(n%26);
const pos = Object.fromEntries(headers.map((key,i) => [key,i]));
const numeric = /^(prediction_id|event_id|event_revision|signal|no_2_minutes|probability_|ta35_|.*price_1$)/;
const data = rows.map(row => row.map((v,i) => v === '' ? null : numeric.test(headers[i]) ? Number(v) : v));
for (const name of ['security_key','prediction_time','signal','no_2_minutes','ask_price_1','bid_price_1',
  'outlier_ask_price_1','outlier_bid_price_1','probability_minus_2','probability_0','probability_2',
  ...horizons.flatMap(m => ['book_'+m+'m_ask_price_1','book_'+m+'m_bid_price_1'])]) {
  if (!(name in pos)) throw new Error('Missing CSV column '+name);
}

function band(sheet, address) {
  const format = sheet.getRange(address).format;
  format.fill = '#233B50';
  format.font.color = '#FFFFFF';
  format.font.bold = true;
  format.wrapText = true;
  format.rowHeight = 29;
}
function matrix(sheet, top, left, values, prop='values') {
  if (!values.length) return;
  sheet.getRange(col(left)+top+':'+col(left+values[0].length-1)+(top+values.length-1))[prop] = values;
}

raw.showGridLines = report.showGridLines = compact.showGridLines = full.showGridLines = false;
matrix(raw, 2, 0, [['Source: '+source]]);
matrix(raw, 5, 0, [[...headers,...derived]]);
matrix(raw, 6, 0, data);
const formulas = data.map((_,i) => {
  const r=i+6, cell=name=>col(pos[name])+r;
  const ask=cell('ask_price_1'), bid=cell('bid_price_1'), signal=cell('signal');
  const gap=side=>{
    const base=cell('outlier_'+side+'_price_1'), end=cell(side+'_price_1');
    return '=IF(AND(ISNUMBER('+base+'),'+base+'>0,ISNUMBER('+end+'),'+end+'>0),('+end+'-'+base+')/'+base+',"")';
  };
  const result=['bid','ask'].map(gap);
  for (const [flag,entry] of [[2,ask],[-2,bid]]) {
    const first=col(headers.length+result.length)+r;
    for (const m of horizons) {
      const a=cell('book_'+m+'m_ask_price_1'), b=cell('book_'+m+'m_bid_price_1');
      const diff=flag===2 ? b+'-'+entry : entry+'-'+a;
      result.push('=IF(AND('+signal+'='+flag+',ISNUMBER('+ask+'),ISNUMBER('+bid+'),'+bid+'>0,'+ask+'>='+bid+',ISNUMBER('+a+'),ISNUMBER('+b+'),'+b+'>0,'+a+'>='+b+'),('+diff+')/'+entry+',"")');
    }
    const range=first+':'+col(headers.length+result.length-1)+r;
    result.push(...['MAX','MIN'].map(fn=>'=IF(COUNT('+range+')=0,"",'+fn+'('+range+'))'));
  }
  return result;
});
matrix(raw,6,headers.length,formulas,'formulas');
const rawLast = col(headers.length+derived.length-1);
band(raw,'A5:'+rawLast+'5');
raw.getRange('A5:'+rawLast+'5').format.columnWidth=18;
for (const name of ['prediction_time','book_created_at']) raw.getRange(col(pos[name])+'5').format.columnWidth=28;
if (data.length) raw.getRange(col(headers.length)+'6:'+rawLast+(data.length+5)).setNumberFormat(percent);
raw.freezePanes.freezeRows(5);


matrix(report,2,1,[['Momentum | Prediction performance']]);
report.getRange('B2').format.font.bold=true;
report.getRange('B2').format.font.size=14;
matrix(report,3,1,[['Gross returns before fees. TA-35 follows the signal direction and uses horizons with valid stock and index prices.']]);
const summaryHeaders=['Metric','With 2m N','With 2m Avg','With 2m SD','Without 2m N','Without 2m Avg','Without 2m SD'];
matrix(report,5,1,[summaryHeaders]);
band(report,'B5:H5');
const count = horizons.length;
const benchmarkTitle = 8 + metrics.length;
const benchmarkHeader = benchmarkTitle + 1;
const detailsTitle = 2;
const detailsHeader = 5;
const detailsStart = detailsHeader + 1;
const reportLast = col(7 + metrics.length);
const detailHeaders=['Security','Security name','Prediction time','Signal','Entry price','Model','Max probability',...metrics];
matrix(full,detailsTitle,1,[['Trade signals and TA-35 benchmark']]);
matrix(full,detailsHeader,1,[detailHeaders]);
band(full,'B'+detailsHeader+':'+reportLast+detailsHeader);
matrix(report,benchmarkTitle,1,[['TA-35 benchmark | Paired observations']]);
matrix(report,benchmarkHeader,1,[summaryHeaders]);
band(report,'B'+benchmarkHeader+':H'+benchmarkHeader);

const positive = value => Number.isFinite(value) && value>0;
const validBook = (ask,bid) => positive(bid) && Number.isFinite(ask) && ask>=bid;
const rawRef=(c,r)=>"'Raw Data'!"+col(c)+r;
const groups=[[],[]];
data.forEach((row,i)=>{
  const flag=row[pos.no_2_minutes], signal=row[pos.signal];
  if ((flag===0||flag===1)&&(signal===2||signal===-2)) groups[flag].push({row,i,flag,signal});
});
const trades=groups.flat().sort((a,b)=>String(b.row[pos.prediction_time]).localeCompare(String(a.row[pos.prediction_time])));
const results = [ [[],[]], [[],[]] ];
const detailValues=[];
const stockReturnsBySecurity=new Map();
const detailFormulas=[];
function extremes(values, long) {
  const available=values.filter(Number.isFinite);
  const pair=available.length?[Math.max(...available),Math.min(...available)]:[null,null];
  return long?[...pair,null,null]:[null,null,...pair];
}
for (const {row,i,flag,signal} of trades) {
  const r=i+6, long=signal===2, key=row[pos.security_key];
  const name=names[key] || names[String(key).replace(/\*\*$/,'')] || row[pos.security_name] || '';
  const timestamp=row[pos.prediction_time], model=flag===0?'**':'-';
  const ask=row[pos.ask_price_1], bid=row[pos.bid_price_1], entry=long?ask:bid;
  const level=row[pos.ta35_0m];
  const stock=horizons.map(m=>{
    const a=row[pos['book_'+m+'m_ask_price_1']], b=row[pos['book_'+m+'m_bid_price_1']];
    return validBook(ask,bid)&&validBook(a,b)?(long?b-entry:entry-a)/entry:null;
  });
  const market=horizons.map((m,n)=>{
    const exit=row[pos['ta35_'+m+'m']];
    return stock[n]!==null&&positive(level)&&positive(exit)?(long?exit-level:level-exit)/level:null;
  });
  const stockMetrics=[...stock,...extremes(stock,long)];
  results[0][flag].push(stockMetrics);
  if (!stockReturnsBySecurity.has(key)) stockReturnsBySecurity.set(key,{name,groups:[[],[]]});
  stockReturnsBySecurity.get(key).groups[flag].push(stockMetrics);
  results[1][flag].push([...market,...extremes(market,long)]);
  detailValues.push([key,name,timestamp,long?'Buy':'Sell',entry,model],['TA-35','מעוף',timestamp,null,level??null,model]);
  const probability=rawRef(pos.probability_minus_2,r)+':'+col(pos.probability_2)+r;
  const take=n=>{const ref=rawRef(headers.length+n,r);return '=IF(ISNUMBER('+ref+'),'+ref+',"")';};
  detailFormulas.push(['=IF(COUNT('+probability+')=0,"",MAX('+probability+'))',
    ...horizons.map((_,n)=>take((long?2:count+4)+n)),...[count+2,count+3,2*count+4,2*count+5].map(take)]);
  detailFormulas.push([null,...market.map(value=>value===null?null:'='+value),...extremes(market,long).map(value=>value===null?null:'='+value)]);
}
matrix(full,detailsStart,1,detailValues);
matrix(full,detailsStart,7,detailFormulas,'formulas');
const summary = dataset=>metrics.map((metric,i)=>[metric,...dataset.flatMap(group=>{
  const vals=group.map(row=>row[i]).filter(Number.isFinite);
  if (!vals.length) return [0,null,null];
  const average=vals.reduce((a,b)=>a+b,0)/vals.length;
  const sd=vals.length>1?Math.sqrt(vals.reduce((total,v)=>total+(v-average)**2,0)/(vals.length-1)):null;
  return [vals.length,average,sd];
})]);
matrix(report,6,1,summary(results[0]));
matrix(report,benchmarkHeader+1,1,summary(results[1]));
for (const start of [6,benchmarkHeader+1]) {
  const end=start+metrics.length-1;
  for (const [left,right] of [['D','E'],['G','H']]) report.getRange(left+start+':'+right+end).setNumberFormat(percent);
}
report.getRange('B5:H5').format.columnWidth=16;
report.getRange('B5').format.columnWidth=21;
report.getRange('B'+benchmarkTitle).format.font.bold=true;

const compactHorizons = [5,30,60,120];
const compactMetrics = [...compactHorizons.map(m=>'Return '+m+'m'),...metrics.slice(-4)];
const compactHeaders = ['Security','Security name','Prediction time','Signal','Entry price','Model',
  ...compactMetrics];
const compactLast = col(compactHeaders.length);
matrix(compact,detailsTitle,1,[['Trade signals and TA-35 benchmark']]);
matrix(compact,detailsHeader,1,[compactHeaders]);
band(compact,'B'+detailsHeader+':'+compactLast+detailsHeader);
matrix(compact,detailsStart,1,detailValues.map(([key,name,time,...rest])=>
  [key,name,typeof time==='string'?time.split('.')[0]:time,...rest]));
matrix(compact,detailsStart,7,detailFormulas.map((_,i)=>compactMetrics.map(label=>{
  const metric=metrics.indexOf(label);
  if (metric<0) return null;
  const ref="'Trade Signals - Full'!"+col(8+metric)+(detailsStart+i);
  return '=IF(ISNUMBER('+ref+'),'+ref+',"")';
})),'formulas');
const lastRow = detailsStart + Math.max(0,detailValues.length-1);
for (const [sheet,last,returnCol] of [[full,reportLast,'H'],[compact,compactLast,'H']]) {
  matrix(sheet,3,1,[['Model: ** with 2 min | - without 2 min']]);
  sheet.getRange('B2').format.font.bold=true;
  sheet.getRange('B2').format.font.size=14;
  sheet.getRange('B5:'+last+'5').format.columnWidth=16;
  sheet.getRange('C5').format.columnWidth=25;
  sheet.getRange('D5').format.columnWidth=29;
  sheet.getRange('B5:B'+lastRow).setNumberFormat('@');
  sheet.getRange(returnCol+detailsStart+':'+last+lastRow).setNumberFormat(percent);
  sheet.freezePanes.freezeRows(detailsHeader);
  for (let i=0;i<trades.length;i++) {
    const r=detailsStart+1+2*i;
    sheet.getRange('B'+r+':'+last+r).format.fill='#E9F2F8';
    sheet.getRange('F'+r).setNumberFormat('0.0');
  }
}
const opportunityTitle = benchmarkHeader + metrics.length + 3;
const opportunityHeader = opportunityTitle + 2;
const bands = ['Above 0.30%', '-0.10% to 0.30%', 'Below -0.10%'];
const countBands = groups=>groups.map(group=>{
  const totals=[0,0,0,0];
  for (const row of group) {
    const returns=row.slice(0,count).filter(Number.isFinite);
    if (!returns.length) {
      totals[3]++;
      continue;
    }
    const best=Math.max(...returns);
    totals[best > 0.003 + 1e-12 ? 0 : best >= -0.001 - 1e-12 ? 1 : 2]++;
  }
  return totals;
});
const counts = countBands(results[0]);
matrix(report,opportunityTitle,1,[['Best observed exit return | Stock positions']]);
report.getRange('B'+opportunityTitle).format.font.bold=true;
matrix(report,opportunityTitle+1,1,[['One count per position, using its best available sampled exit through 120 minutes.']]);
matrix(report,opportunityHeader,1,[['Best return before fees','With 2m','Without 2m','Total']]);
band(report,'B'+opportunityHeader+':E'+opportunityHeader);
matrix(report,opportunityHeader+1,1,bands.map((label,i)=>
  [label,counts[0][i],counts[1][i],counts[0][i]+counts[1][i]]));
const totalRow = opportunityHeader + bands.length + 1;
const classified = counts.map(group=>group.slice(0,3).reduce((total,n)=>total+n,0));
matrix(report,totalRow,1,[['Total classified positions',...classified,classified[0]+classified[1]]]);
report.getRange('B'+totalRow+':E'+totalRow).format.font.bold=true;
matrix(report,totalRow+2,1,[['No valid exit quote',counts[0][3],counts[1][3],counts[0][3]+counts[1][3]]]);
report.getRange('B'+opportunityHeader).format.columnWidth=34;
let nextSecurityRow = totalRow+4;
for (const [key,{name,groups}] of [...stockReturnsBySecurity].sort(([a],[b])=>String(a).localeCompare(String(b)))) {
  const [withDelay,withoutDelay] = countBands(groups);
  const sum = values=>values.slice(0,bands.length).reduce((total,n)=>total+n,0);
  matrix(report,nextSecurityRow,1,[[name ? key+' | '+name : String(key)]]);
  report.getRange('B'+nextSecurityRow).format.font.bold=true;
  matrix(report,nextSecurityRow+1,1,[['Best return before fees','With 2m','Without 2m','Total']]);
  band(report,'B'+(nextSecurityRow+1)+':E'+(nextSecurityRow+1));
  matrix(report,nextSecurityRow+2,1,[
    ...bands.map((label,i)=>[label,withDelay[i],withoutDelay[i],withDelay[i]+withoutDelay[i]]),
    ['Total classified positions',sum(withDelay),sum(withoutDelay),sum(withDelay)+sum(withoutDelay)],
    ['No valid exit quote',withDelay[3],withoutDelay[3],withDelay[3]+withoutDelay[3]],
  ]);
  report.getRange('B'+(nextSecurityRow+5)+':E'+(nextSecurityRow+5)).format.font.bold=true;
  nextSecurityRow+=9;
}
if (preview) {
  await fs.mkdir(preview,{recursive:true});
  for (const [sheetName,range,file] of [['Raw Data','A2:J12','raw.png'],['Statistics','A1:H'+(totalRow+2),'report.png'],['Statistics','A'+(totalRow+4)+':E'+Math.max(totalRow+10,nextSecurityRow-3),'securities.png'],
      ['Trade Signals - Compact','A1:O12','compact.png'],['Trade Signals - Full','A1:O12','full.png']]) {
    const rendered=await workbook.render({sheetName,range,scale:1,format:'png'});
    await fs.writeFile(path.join(preview,file),new Uint8Array(await rendered.arrayBuffer()));
  }
}
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);

