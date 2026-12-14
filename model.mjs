// Tiny two-layer Transformer encoder. Row-major arrays, no external runtime.
// The same forward pass is used in the browser and for training in Node.
export const D=16, H=2, K=D/H, F=24, MAX=16;
const vec=n=>new Float64Array(n);
export function init(vocab,random){
 const weights={};
 const matrix=(name,r,c,scale=Math.sqrt(6/(r+c)))=>{
  weights[name]=Array.from({length:r*c},()=>scale*(random()*2-1));
 };
 matrix('word',vocab.length,D,.42);
 matrix('pos',MAX,D,.11);
 for(let l=0;l<2;l++){
  for(const n of ['q','k','v','o'])matrix(n+l,D,D);
  matrix('in'+l,D,F);matrix('out'+l,F,D);
 }
 matrix('read',D,1);weights.bias=[0];
 return {vocab,weights};
}
export function blank({weights}){
 return Object.fromEntries(Object.entries(weights).map(([name,m])=>[name,vec(m.length)]));
}
export function infer(model,words,{mute=-1,grad=null,label=0,scale=1,derivative=false}={}){
 const {weights:w,vocab}=model;
 const ids=[0,...words.map(word=>vocab.indexOf(word.toLowerCase()))],n=ids.length;
 if(n>MAX||ids.some(i=>i<0))throw new Error('Sentence outside the model vocabulary or length limit');
 const tape=[],layers=[],track=grad||derivative;
 const variable=data=>({data,g:track?vec(data.length):null});
 function project(x,name,from=D,to=D){
  const a=w[name],y=variable(vec(n*to));
  for(let r=0;r<n;r++)for(let i=0;i<from;i++){
   const xi=x.data[r*from+i];
   for(let j=0;j<to;j++)y.data[r*to+j]+=xi*a[i*to+j];
  }
  if(track)tape.push(()=>{
   const dw=grad?.[name];
   for(let r=0;r<n;r++)for(let i=0;i<from;i++){
    const xi=x.data[r*from+i];
    let dx=0;
    for(let j=0;j<to;j++){
     const dy=y.g[r*to+j];
     dx+=a[i*to+j]*dy;
     if(dw)dw[i*to+j]+=xi*dy;
    }
    x.g[r*from+i]+=dx;
   }
  });
  return y;
 }
 function add(x,b){
  const y=variable(vec(x.data.length));
  for(let i=0;i<y.data.length;i++)y.data[i]=x.data[i]+b.data[i];
  if(track)tape.push(()=>{for(let i=0;i<y.g.length;i++){x.g[i]+=y.g[i];b.g[i]+=y.g[i]}});
  return y;
 }
 function norm(x){
  const y=variable(vec(n*D)),inv=vec(n);
  for(let r=0;r<n;r++){
   const base=r*D;let m=0,s=0;
   for(let i=base;i<base+D;i++)m+=x.data[i]/D;
   for(let i=base;i<base+D;i++)s+=(x.data[i]-m)**2/D;
   inv[r]=1/Math.sqrt(s+1e-5);
   for(let i=base;i<base+D;i++)y.data[i]=(x.data[i]-m)*inv[r];
  }
  if(track)tape.push(()=>{
   for(let r=0;r<n;r++){
    const base=r*D;let a=0,b=0;
    for(let i=base;i<base+D;i++){a+=y.g[i]/D;b+=y.g[i]*y.data[i]/D}
    for(let i=base;i<base+D;i++)x.g[i]+=(y.g[i]-a-y.data[i]*b)*inv[r];
   }
  });
  return y;
 }
 function relu(x){
  const y=variable(vec(x.data.length));
  for(let i=0;i<x.data.length;i++)y.data[i]=Math.max(0,x.data[i]);
  if(track)tape.push(()=>{for(let i=0;i<x.data.length;i++)if(x.data[i]>0)x.g[i]+=y.g[i]});
  return y;
 }
 function attend(x,l){
  const q=project(x,'q'+l),k=project(x,'k'+l),v=project(x,'v'+l);
  const z=variable(vec(n*D)),heads=[];
  const div=1/Math.sqrt(K);
  for(let h=0;h<H;h++){
   const a=vec(n*n),scores=vec(n*n),enabled=l*H+h!==mute;
   heads.push({a,scores,enabled});
   for(let i=0;i<n;i++){
    const ii=i*D+h*K;let max=-Infinity,s=0;
    for(let j=0;j<n;j++){
     const jj=j*D+h*K;let dot=0;
     for(let d=0;d<K;d++)dot+=q.data[ii+d]*k.data[jj+d];
     scores[i*n+j]=dot*div;
     max=Math.max(max,scores[i*n+j]);
    }
    for(let j=0;j<n;j++)s+=(a[i*n+j]=Math.exp(scores[i*n+j]-max));
    for(let j=0;j<n;j++){
     const p=(a[i*n+j]/=s),jj=j*D+h*K;
     if(enabled)for(let d=0;d<K;d++)z.data[ii+d]+=p*v.data[jj+d];
    }
   }
   if(track&&enabled)tape.push(()=>{
    const da=vec(n);
    for(let i=0;i<n;i++){
     const ii=i*D+h*K;let sum=0;
     for(let j=0;j<n;j++){
      const jj=j*D+h*K,p=a[i*n+j];let y=0;
      for(let d=0;d<K;d++){
       y+=z.g[ii+d]*v.data[jj+d];
       v.g[jj+d]+=p*z.g[ii+d];
      }
      da[j]=y;sum+=p*y;
     }
     for(let j=0;j<n;j++){
      const jj=j*D+h*K,ds=(da[j]-sum)*a[i*n+j]*div;
      for(let d=0;d<K;d++){
       q.g[ii+d]+=ds*k.data[jj+d];k.g[jj+d]+=ds*q.data[ii+d];
      }
     }
    }
   });
  }
  layers.push({heads,q:q.data,k:k.data,v:v.data});
  return project(z,'o'+l);
 }
 const emb=variable(vec(n*D));
 for(let r=0;r<n;r++)for(let d=0;d<D;d++)emb.data[r*D+d]=w.word[ids[r]*D+d]*(r?scale:1)+w.pos[r*D+d];
 let x=emb;
 for(let l=0;l<2;l++){
  x=add(x,attend(norm(x),l));
  x=add(x,project(relu(project(norm(x),'in'+l,D,F)),'out'+l,F,D));
 }
 x=norm(x);
 let logit=w.bias[0];
 for(let d=0;d<D;d++)logit+=w.read[d]*x.data[d];
 const p=1/(1+Math.exp(-logit));
 if(track){
  const dz=grad?p-label:1;
  if(grad)grad.bias[0]+=dz;
  for(let d=0;d<D;d++){
   if(grad)grad.read[d]+=dz*x.data[d];
   x.g[d]=dz*w.read[d];
  }
  for(let i=tape.length-1;i>=0;i--)tape[i]();
  if(grad)for(let r=0;r<n;r++)for(let d=0;d<D;d++){
   grad.word[ids[r]*D+d]+=emb.g[r*D+d]*(r?scale:1);
   grad.pos[r*D+d]+=emb.g[r*D+d];
  }
 }
 return {p,logit,layers,g:emb.g};
}
// Integrated gradients on the positive logit. Baseline retains [CLS] and position vectors.
export function integrated(model,words,mute=-1,steps=96){
 const grad=vec(words.length),w=model.weights.word;
 const ids=words.map(s=>model.vocab.indexOf(s.toLowerCase()));
 for(let i=0;i<steps;i++){
  const {g}=infer(model,words,{derivative:true,mute,scale:(i+.5)/steps});
  for(let r=0;r<words.length;r++)for(let d=0;d<D;d++)grad[r]+=w[ids[r]*D+d]*g[(r+1)*D+d]/steps;
 }
 const delta=infer(model,words,{mute}).logit-infer(model,words,{mute,scale:0}).logit;
 return {grad,delta,residual:delta-grad.reduce((s,x)=>s+x,0)};
}
