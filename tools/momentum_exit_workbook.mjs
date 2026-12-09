
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
const [modules, payload, output] = process.argv.slice(2);
const load=createRequire(path.join(modules,'..','report.cjs'));
const { Workbook, SpreadsheetFile }=await import(pathToFileURL(load.resolve('@oai/artifact-tool')).href);
const workbook=Workbook.create();
const col=i=>String.fromCharCode(65+i);
const {stop_pct,entry_policy,hold_remainder_to_close,full_target_only,timed_break_even,tables}=JSON.parse(await fs.readFile(payload,'utf8'));
for (const [name,headers,rows,percent] of tables) {
  const sheet=workbook.worksheets.add(name);
  const last=col(headers.length-1);
  sheet.showGridLines=false;
  sheet.getRange('A2').values=[[name==='Statistics'?'Momentum | '+({single:'Single position',accumulate:'Same-side accumulation'}[entry_policy] || 'Exit-rule backtest')+' | Stop -'+stop_pct+'%':name]];
  sheet.getRange('A2').format.font.bold=true;
  if (name==='Statistics') {
    sheet.getRange('A3').values=[['Gross returns before fees. One unit per entry. Statistics use fully closed positions.']];
    if (hold_remainder_to_close) sheet.getRange('A5').values=[['After the 0.5% target, the remaining half exits only at session close.']];
    sheet.getRange('A4').values=[[full_target_only
      ? (timed_break_even ? 'Full exit at target, Air-adjusted stop, or the last valid quote at session close.'
        : 'Full exit at +0.5% or the Air-adjusted stop. Unresolved positions remain separate.')
      : 'Stop fills use half Air from the triggering snapshot. Book-volume exits use the observed Bid or Ask.']];
  }
  const header=sheet.getRange('A6:'+last+'6');
  header.values=[headers];
  header.format.fill='#233B50';
  header.format.font.color='#FFFFFF';
  header.format.font.bold=true;
  header.format.columnWidth=17;
  header.format.wrapText=true;
  header.format.rowHeight=30;
  headers.forEach((h,i)=>{
    if (h.includes('time')||h==='Exit reasons'||h==='Security'||h==='Security name'||h==='Air status')
      sheet.getRange(col(i)+'6').format.columnWidth=h==='Exit reasons'?40:29;
  });
  if (name==='Exit Rules') sheet.getRange('B6').format.columnWidth=110;
  if (rows.length) {
    sheet.getRange('A7:'+last+(6+rows.length)).values=rows;
    for (const i of percent) sheet.getRange(col(i)+'7:'+col(i)+(6+rows.length)).setNumberFormat('0.00%;[Red](0.00%);0.00%');
  }
  sheet.freezePanes.freezeRows(6);
  const image=await workbook.render({sheetName:name,range:'A1:'+last+Math.min(15,6+rows.length),scale:1,format:'png'});
  await fs.writeFile(path.join(path.dirname(output),name+'.png'),new Uint8Array(await image.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);

