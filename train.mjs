// Usage: node train.mjs [seed] [updates] [output file]  (defaults: 4207 2100 rebuilt.json)
import fs from 'node:fs';
import {infer,blank} from './model.mjs';
import {createRun, evaluate} from './sentences.mjs';
const seed=Number(process.argv[2]||4207),updates=Number(process.argv[3]||2100);
const {model, trainingExample, testExamples} = createRun(seed);
const mom=blank(model),vel=blank(model),batch=16;
const names=Object.keys(mom);
for(let t=1;t<=updates;t++){
 const grad=blank(model);
 const lr=.005*Math.min(t/65,1)*(.12+.88*Math.cos(t/updates*Math.PI/2)**2);
 let loss=0;
 for(let i=0;i<batch;i++){
  const {words,y}=trainingExample(i);
  const {p}=infer(model,words,{grad,label:y?.966:.034});
  loss-=Math.log(Math.max(1e-9,y?p:1-p))/batch;
 }
 let norm=0;
 for(const k of names)for(const g of grad[k])norm+=(g/batch)**2;
 const factor=1/(batch*Math.max(1,Math.sqrt(norm)));
 const c1=1/(1-Math.pow(.9,t)),c2=1/(1-Math.pow(.999,t));
 for(const k of names){
  const w=model.weights[k],m=mom[k],v=vel[k];
  for(let i=0;i<w.length;i++){
   const g=grad[k][i]*factor;
   m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;
   w[i]-=lr*(c1*m[i]/(Math.sqrt(c2*v[i])+1e-8)+.005*w[i]);
  }
 }
 if(t%300===0)console.log('step',t,'minibatch NLL',loss.toFixed(3));
}
for(const k of names)model.weights[k]=model.weights[k].map(v=>+v.toFixed(7));
model.info={seed,updates,batch,parameters:Object.values(model.weights).reduce((s,x)=>s+x.length,0),test:evaluate(model, testExamples()).test};
console.log(JSON.stringify(model.info));
for(const str of ['o filme não é ruim','o filme é ruim','o filme é muito bom','o filme não é muito bom','o roteiro é bom mas o final é ruim','o roteiro é bom mas o final é ótimo','the movie is not bad','the movie is bad','the movie is very good','the movie is not very good','the script is good but the ending is bad','the script is good but the ending is great']){
 const {p}=infer(model,str.split(' ')); console.log(str,p.toFixed(3));
}
fs.writeFileSync(process.argv[4]||'rebuilt.json',JSON.stringify(model));
