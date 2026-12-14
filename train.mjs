// Usage: node train.mjs [seed] [updates] [output file]
import fs from 'node:fs';
import {infer,init,blank} from './model.mjs';
const seed=Number(process.argv[2]||4207),updates=Number(process.argv[3]||1800);
let state=seed;
function rnd(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
const pick=a=>a[Math.floor(rnd()*a.length)];
const nouns=['filme roteiro final começo ritmo elenco diálogo visual'.split(' '),'movie script ending beginning pacing cast dialogue look'.split(' ')];
const pos=['bom ótimo incrível divertido excelente bonito interessante envolvente'.split(' '),'good great amazing fun excellent beautiful interesting engaging'.split(' ')];
const neg=['ruim péssimo horrível chato fraco previsível cansativo confuso'.split(' '),'bad awful terrible boring weak predictable tedious confusing'.split(' ')];
const other='o é foi não muito tão realmente mas the is was not very so really but'.split(' ');
const vocab=['[CLS]',...new Set([...nouns.flat(),...pos.flat(),...neg.flat(),...other])];
function clause(en,test,all=true){
 const sentiment=rnd()<.5,not=rnd()<.42;
 const adjectives=(sentiment?pos:neg)[en];
 let i,j;
 // Completely withhold one adjective per noun and polarity, in both languages.
 do{i=Math.floor(rnd()*8);j=Math.floor(rnd()*8)}while(((i+j)%8===5)!==test);
 const verb=pick(en?['is','was']:['é','foi']);
 const adv=rnd()<.38?pick(en?['very','so','really']:['muito','tão','realmente']):'';
 const words=all?[en?'the':'o',nouns[en][i]]:[];
 if(en)words.push(verb,not?'not':'',adv,adjectives[j]);
 else words.push(not?'não':'',verb,adv,adjectives[j]);
 return {words:words.filter(Boolean),y:Number(not!==sentiment)};
}
function make(en,test,contrast){
 const first=clause(en,test);
 if(!contrast)return {...first,kind:first.words.includes(en?'not':'não')?'negation':'simple'};
 const last=clause(en,test,rnd()<.76);
 return {words:first.words.concat(en?'but':'mas',last.words),y:last.y,kind:'contrast'};
}
const model=init(vocab,rnd),mom=blank(model),vel=blank(model),batch=16;
const names=Object.keys(mom);
for(let t=1;t<=updates;t++){
 const grad=blank(model);
 const lr=.005*Math.min(t/65,1)*(.12+.88*Math.cos(t/updates*Math.PI/2)**2);
 let loss=0;
 for(let i=0;i<batch;i++){
  const {words,y}=make(i%2,false,rnd()<.42);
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
model.info={seed,updates,batch,parameters:Object.values(model.weights).reduce((s,x)=>s+x.length,0),test:[]};
for(const en of [0,1]){
 const stats={lang:en?'en':'pt',correct:0,n:0,byKind:{}};
 const used=new Set();
 for(let i=0;i<2;i++){
  let count=0;
  while(count<240){
   const ex=make(en,true,i);
   const key=ex.words.join(' ');
   if(used.has(key))continue;
   used.add(key);
   const record=stats.byKind[ex.kind]??={n:0,correct:0};
   const ok=Number((infer(model,ex.words).p>.5)===!!ex.y);
   stats.correct+=ok;stats.n++;record.correct+=ok;record.n++;count++;
  }
 }
 model.info.test.push(stats);
}
console.log(JSON.stringify(model.info));
for(const str of ['o filme não é ruim','o filme é ruim','o filme é muito bom','o filme não é muito bom','o roteiro é bom mas o final é ruim','o roteiro é bom mas o final é ótimo','the movie is not bad','the movie is bad','the movie is very good','the movie is not very good','the script is good but the ending is bad','the script is good but the ending is great']){
 const {p}=infer(model,str.split(' ')); console.log(str,p.toFixed(3));
}
fs.writeFileSync(process.argv[4]||'weights.json',JSON.stringify(model));
