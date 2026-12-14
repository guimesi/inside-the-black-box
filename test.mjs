import fs from 'node:fs';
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
console.log('All checks passed.');
