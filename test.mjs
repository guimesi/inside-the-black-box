import fs from 'node:fs';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {createRun} from './sentences.mjs';
import assert from 'node:assert/strict';
import {infer,integrated,blank} from './model.mjs';
const model=JSON.parse(fs.readFileSync(new URL('./weights.json',import.meta.url)));
assert.equal(Object.values(model.weights).reduce((s,v)=>s+v.length,0),4897);
for(const [str,y] of [['o filme não é ruim',1],['o filme é ruim',0],['the movie is not bad',1],['the movie is bad',0],['o filme não é muito bom',0],['the movie is very good',1],['o roteiro é bom mas o final é ruim',0],['the script is good but the ending is great',1]]){
 const words=str.split(' '),n=words.length+1,run=infer(model,words);
 assert.equal(Number(run.p>=.5),y);
 for(const layer of run.layers)for(const head of layer.heads){
  for(let i=0;i<n;i++){
   const row=head.a.slice(i*n,(i+1)*n);assert.ok(row.every(x=>x>=0&&x<=1));
   assert.ok(Math.abs(row.reduce((s,x)=>s+x,0)-1)<1e-10);
  }
 }
 for(let mute=0;mute<4;mute++){
  let r=infer(model,words,{mute});assert.ok(Number.isFinite(r.p));
  assert.deepEqual(r.layers[mute>>1].heads[mute%2].a,run.layers[mute>>1].heads[mute%2].a);
 }
 const ig=integrated(model,words,-1,768);console.log(str,run.p.toFixed(4),'IG residual',ig.residual.toFixed(4));
 assert.ok(Math.abs(ig.residual)<.09);
}
const words='o filme não é ruim'.split(' '),grad=blank(model);
infer(model,words,{grad,label:1});
const loss=()=>-Math.log(infer(model,words).p);
for(const [name,w] of Object.entries(model.weights)){
 const g=grad[name];const i=g.reduce((best,v,j)=>Math.abs(v)>Math.abs(g[best])?j:best,0);
 const x=w[i],eps=1e-6;w[i]=x+eps;const a=loss();w[i]=x-eps;const b=loss();w[i]=x;
 assert.ok(Math.abs((a-b)/(2*eps)-g[i])<1e-5,'gradient '+name);
}
assert.throws(()=>infer(model,['missing']));
assert.throws(()=>infer(model,Array(16).fill('bom')));
assert.ok(infer(model,words,{mute:0}).p<.1);
// Replay every training draw. No complete test sentence should occur in training.
const {seed,updates,batch}=model.info;
const replay=createRun(seed);
const seen=new Set();
for(let step=0;step<updates;step++){
  for(let i=0;i<batch;i++)seen.add(replay.trainingExample(i).words.join(' '));
}
const heldOut=[...replay.testExamples()];
const unique=new Set(heldOut.map(ex=>ex.words.join(' ')));
assert.equal(heldOut.length,960);
assert.equal(unique.size,960);
for(const sentence of unique)assert.ok(!seen.has(sentence),sentence);

const script=fileURLToPath(new URL('./experiment.mjs',import.meta.url));
const report=JSON.parse(execFileSync(process.execPath,[script,'--json'],{encoding:'utf8'}));
assert.deepEqual(report.test,model.info.test);
assert.equal(report.mistakes.length,1);
const [miss]=report.mistakes;
assert.equal(miss.sentence,'o roteiro foi excelente mas é fraco');
assert.equal(miss.label,0);
assert.ok(Math.abs(miss.p-.877663239)<1e-7);

// Each pair changes only the intensifier before the final adjective.
assert.equal(report.pairs.length,128);
assert.equal(new Set(report.pairs.map(row=>row.plain.sentence)).size,128);
for(const {lang,plain,intensified,label} of report.pairs){
  const terms=plain.sentence.split(' ');
  terms.splice(-1,0,lang==='pt'?'muito':'very');
  assert.equal(terms.join(' '),intensified.sentence);
  for(const sample of [plain,intensified]){
    assert.equal(unique.has(sample.sentence),sample.inTest);
    assert.equal(Number(sample.p>.5)===label,sample.correct);
  }
}
const overlap=report.pairs.flatMap(pair=>[pair.plain,pair.intensified]).filter(s=>s.inTest);
assert.deepEqual(overlap.map(s=>s.sentence),[miss.sentence]);
for(const lang of ['pt','en']){
  const rows=report.pairs.filter(row=>row.lang===lang);
  assert.equal(rows.length,64);
  assert.equal(rows.filter(r=>!r.plain.correct).length,lang==='pt'?4:0);
  assert.ok(rows.every(r=>r.intensified.correct));
}
const pair=report.pairs.find(row=>row.plain.sentence===miss.sentence);
assert.ok(Math.abs(pair.intensified.p-.032692874)<1e-7);
assert.equal(report.examples.length,2);
for(const ex of report.examples){
  const token=ex.tokens.find(t=>['não','not'].includes(t.word));
  assert.ok(token.attention<.03 && token.deletionPP>92);
  assert.ok(Math.abs(ex.residual)<.01);
  assert.ok(Math.abs(ex.delta-ex.tokens.reduce((s,w)=>s+w.attribution,0)-ex.residual)<1e-10);
}
console.log('All checks passed, including 960 test predictions and 128 paired comparisons.');
