import {infer,integrated,MAX} from './model.mjs';
const $=s=>document.getElementById(s);
const symbols={
 code:'M7 6l-6 6 6 6M17 6l6 6-6 6M14 4l-4 16',
 minus:'M8 12h8 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
 plus:'M8 12h8M12 8v8M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
 edit:'M12 20h9M4 14 16 2a2 2 0 0 1 3 0l2 2a2 2 0 0 1 0 3L9 19l-7 2zM14 4l5 5',
 flow:'M3 18c0-11 9-4 9-15m9 15c0-11-9-4-9-15M12 4v14M2 21h2m7 0h2m7 0h2',
 matrix:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 impact:'M4 19h16M6 15v-4m6 4V4m6 11V8',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.5',
 reset:'M3 11a9 9 0 1 1 1.4 6M3 4v7h7',
 smile:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M8 14q4 5 8 0M8.5 9v1m7-1v1',
 sad:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M8 17q4-5 8 0M8.5 9v1m7-1v1',
 close:'M6 6l12 12M18 6 6 18', book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
 download:'M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5'
};
const icon=k=>'<svg class="ic" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="'+symbols[k]+'"/></svg>';
let en=new URL(location.href).searchParams.get('lang')==='en';
const t=(pt,eng)=>en?eng:pt;
const num=(x,d=1)=>x.toLocaleString(en?'en-US':'pt-BR',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=x=>x>0&&x<.0005?t('<0,1%','<0.1%'):num(100*x)+'%';
const signed=(x,d=1)=>Math.abs(x)<.5*10**(-d)?'≈ '+num(0,0):(x>=0?'+':'−')+num(Math.abs(x),d);
const points=x=>signed(100*x,Math.abs(x)<.0005?2:1)+t(' p.p.',' pp');
const cap=s=>s.charAt(0).toUpperCase()+s.slice(1);
const opts=a=>a.map((label,i)=>'<option value="'+i+'">'+label+'</option>').join('');
const pressed=(el,on)=>el.setAttribute('aria-pressed',String(on));
// Keep the observed Portuguese error in both UI languages. Removing
// "muito" from this variant recovers the original held-out sentence.
const errorCase=['o roteiro foi excelente mas é muito fraco',6];
const presets=[
 [['o filme não é ruim',2],['the movie is not bad',3]],
 [['o filme não é muito bom',2],['the movie is not very good',3]],
 [['o roteiro é bom mas o final é ruim',4],['the script is good but the ending is bad',4]],
 [['o elenco foi incrível mas o roteiro foi previsível',4],['the cast was amazing but the script was predictable',4]],
 [['o final não foi tão ruim',2],['the ending was not so bad',3]],
 [['o filme é muito divertido',3],['the movie is very fun',3]],
 [errorCase,errorCase]
];
const errorIndex=presets.length-1;
const cases=new Map([['negation',1],['error',errorIndex]]);
function syncCase(){
 const u=new URL(location.href);
 const name=[...cases].find(([,i])=>i===example)?.[0];
 if(name)u.searchParams.set('case',name);else u.searchParams.delete('case');
 if(u.href!==location.href)history.replaceState(history.state,'',u);
}
let model,example=0,base=[],target=2,removed=false,layer=1,head=0,query=0,mode='flow',method=0,mute=false;
let words=[],tokens=[],run,original,active,weights,peak,probe=null,igCache={};
const activeId=()=>2*layer+head;
function loadExample(i){
 example=i;syncCase();
 const [s,j]=presets[i][+en];
 base=s.split(' ');target=j;query=0;removed=false;mute=false;probe=null;
}
function changeLanguage(to){
 if(en===to)return;
 en=to;
 if(example>=0){
  const [s,j]=presets[example][+en];
  const [,old]=presets[example][+!en];
  if(target===old)target=j;
  else if(old!==j&&(target===j))target=old;
  base=s.split(' ');query=0;probe=null;
 }
 const u=new URL(location.href);u.searchParams.set('lang',en?'en':'pt');
 history.replaceState(null,'',u);localize();route();
}
function localize(){
 document.documentElement.lang=t('pt-BR','en');
 $('back').href=$('home').href=t('https://guimesi.github.io/#lab','https://guimesi.github.io/en.html#lab');
 $('back').querySelector('span').textContent=t('Portfólio','Portfolio');
 $('back').setAttribute('aria-label',t('Voltar ao portfólio','Back to portfolio'));
 $('goExplore').textContent=t('Explorar','Explore');$('goModel').textContent=t('O modelo','The model');
 $('code').innerHTML=icon('code')+t('Código','Code');$('code').setAttribute('aria-label',t('Baixar código, pesos e testes','Download code, weights and tests'));
 pressed($('pt'),!en);pressed($('en'),en);
 $('eyebrow').textContent=t('Interpretabilidade','Interpretability');
 $('lead').textContent=t('Como uma palavra muda a previsão de um Transformer?','How does a single word change a Transformer’s prediction?');
 $('examples').innerHTML=icon('edit')+t('Trocar frase','Edit sentence');
 $('modes').setAttribute('aria-label',t('Visualização','Visualization'));
 for(const [key,pt,eng] of [['flow','Fluxo','Flow'],['matrix','Matriz','Matrix'],['impact','Impacto','Impact']])$(key).innerHTML=icon(key)+t(pt,eng);
 for(const [el,pt,eng] of [['head','Cabeça','Head'],['layer','Camada','Layer']]){
  $(el).innerHTML=opts([1,2].map(i=>t(pt,eng)+' '+i));
  $(el).setAttribute('aria-label',t(pt,eng));
 }
 $('method').innerHTML=opts([t('Remoção','Deletion'),t('Gradientes integrados','Integrated gradients')]);
 $('method').setAttribute('aria-label',t('Método de atribuição','Attribution method'));
 $('reset').innerHTML=icon('reset')+t('Reiniciar experimento','Reset experiment');
 $('notes').innerHTML='<span>'+t('Transformer treinado com frases sintéticas sobre cinema. Tudo roda no seu navegador.','Transformer trained on synthetic movie reviews. Everything runs in your browser.')+'</span><a href="#model">'+icon('book')+t('Como funciona','How it works')+'</a>';
 $('editorTitle').textContent=t('Escolha ou escreva uma frase','Pick or write a sentence');
 $('close').innerHTML=icon('close');$('close').setAttribute('aria-label',t('Fechar','Close'));
 $('presets').innerHTML=presets.map((v,i)=>'<button type="button" data-id="'+i+'">'+cap(v[+en][0])+'.</button>').join('');
 $('own').textContent=t('Sua frase','Your sentence');$('run').textContent=t('Analisar','Analyze');
 $('help').textContent=t('Use de 2 a 15 palavras do vocabulário do modelo. A pontuação é ignorada.','Use 2 to 15 words from the model vocabulary. Punctuation is ignored.');
 $('vocabTitle').textContent=t('Ver vocabulário e inserir palavras','Show vocabulary and insert words');
 $('vocab').innerHTML=[...model.vocab.slice(1)].sort((a,b)=>a.localeCompare(b)).map(w=>'<button type="button">'+w+'</button>').join('');
}
function compute(){
 words=base.filter((_,i)=>!removed||i!==target);
 tokens=['[CLS]',...words];if(query>=tokens.length)query=0;
 original=infer(model,base);active=removed?infer(model,words):original;
 run=mute?infer(model,words,{mute:activeId()}):active;
 const n=tokens.length;
 weights=run.layers[layer].heads[head].a.slice(query*n,(query+1)*n);
 peak=weights.indexOf(Math.max(...weights));
 if(probe===null||probe>=n)probe=peak;
}
function sentence(){
 $('words').innerHTML=base.map((w,i)=>'<button data-id="'+i+'" aria-pressed="'+(i===target)+'" class="'+(i===target&&removed?'removed':'')+'" aria-label="'+t('Selecionar ','Select ')+w+' ('+(i+1)+')">'+(i?w:cap(w))+'</button>').join('');
 for(const button of $('words').children)button.title=t('Selecionar para remoção','Select for deletion');
 $('words').setAttribute('aria-label',t('Escolha uma palavra para remover','Select a word to remove'));
 $('remove').innerHTML=icon(removed?'plus':'minus')+t(removed?'Restaurar ':'Remover ',removed?'Restore ':'Remove ')+'“'+base[target]+'”';
}
function results(){
 const p=run.p,positive=p>=.5;
 let note=t('Escolha uma palavra na frase e remova-a para comparar as previsões.','Select a word in the sentence and remove it to compare predictions.');
 if(removed||mute){
  note=t('A probabilidade de positivo passou de ','The probability of a positive review went from ')+'<b>'+pct(original.p)+'</b> '+t('para ','to ')+'<b>'+pct(p)+'</b> ('+points(p-original.p)+').';
  if(example===errorIndex&&removed&&target===errorCase[1]&&!mute){
   note+=' '+t('Este foi o único erro no teste. Pela regra da última oração, “fraco” indica sentimento negativo.','This was the only test error. Under the final-clause rule, “fraco” (weak) makes the label negative.');
  }
 }else if(example===errorIndex&&target===errorCase[1]){
  note=t('Remova <b>“muito”</b> para reproduzir o único erro nas 960 frases do teste. A última oração continua negativa.','Remove <b>“muito”</b> (very) to reproduce the only error in 960 test sentences. The final clause still means “is weak”.');
 }else if(base[target]===t('não','not')){
  note=t('O modelo entendeu a negação? Remova <b>“não”</b> e compare as previsões.','Did the model pick up the negation? Remove <b>“not”</b> and compare the predictions.');
 }
 const v=positive?t('Positivo','Positive'):t('Negativo','Negative');
 $('result').innerHTML='<h2 class="rtitle">'+t('Sentimento previsto','Predicted sentiment')+'</h2><div class="pred"><div class="verdict '+(positive?'plus':'minus')+'">'+icon(positive?'smile':'sad')+v+'</div><strong>'+pct(positive?p:1-p)+'</strong></div><div class="meter"><i style="width:'+100*p+'%"></i></div><div class="keys"><span>'+t('Positivo ','Positive ')+pct(p)+'</span><span>'+t('Negativo ','Negative ')+pct(1-p)+'</span></div><p class="hint">'+note+'</p>';
 $('switchLabel').textContent=t('Desligar cabeça ','Disable head ')+(head+1);
 $('mute').checked=mute;
 $('muteText').textContent=mute?t('Camada ','Layer ')+(layer+1)+t(' com esta cabeça desligada. Variação na probabilidade de positivo de ',' with this head disabled. Change in positive probability of ')+points(p-active.p)+t('','.'):t('Teste o efeito de zerar a saída desta cabeça na camada ','Set this head’s output to zero in layer ')+(layer+1)+'.';
}
function render(){
 compute();sentence();results();visual();
}
function caption(s){
 $('caption').innerHTML=icon('info')+'<div>'+s+'</div>';
}
function flow(){
 const q=tokens[query],top=tokens[peak];
 const long=tokens.length>7||tokens.some(w=>w.length>9)&&tokens.length>5;
 $('visual').innerHTML='<div class="flowbox'+(long?' long':'')+'"><div class="fibers"><svg aria-hidden="true"></svg><div class="origin"><span>'+q+'</span></div></div><div class="ends">'+tokens.map((v,i)=>'<button data-query="'+i+'" aria-pressed="'+(i===query)+'" class="dest '+(i===query?'focus ':'')+(i===peak?'peak':'')+'"><span>'+v+'</span><small>'+pct(weights[i])+'</small></button>').join('')+'</div></div>';
 const intro=query?t('Para ','For ')+'<b>“'+q+'”</b>'+t(', o maior peso vai para ',', the largest weight goes to '):t('<b>[CLS]</b> resume a frase. Seu maior peso vai para ','<b>[CLS]</b> represents the sentence. Its largest weight goes to ');
 caption(intro+'<b>“'+top+'” ('+pct(weights[peak])+')</b>. '+(mute?t('A saída desta cabeça está desligada.','This head’s output is disabled.'):t('Selecione outra palavra para ver a atenção dela.','Select another word to see its attention.')));
 draw();
}
function draw(){
 const el=document.querySelector('.fibers');
 if(!el||!el.clientWidth)return;
 const parent=el.parentNode;
 const vertical=parent.classList.contains('long')||parent.clientWidth<tokens.reduce((s,v)=>s+Math.max(66,25+v.length*8.5),27);
 parent.classList.toggle('vertical',vertical);
 const svg=el.querySelector('svg'),box=el.getBoundingClientRect(),origin=el.querySelector('.origin').getBoundingClientRect();
 const x0=vertical?origin.right-box.left:box.width/2,y0=vertical?box.height/2:origin.bottom-box.top;
 let seed=3566;
 const rnd=()=>(seed=(1664525*seed+1013904223)>>>0)/4294967296;
 let s='<defs><linearGradient id="wire" x1="0" x2="'+(vertical?1:0)+'" y1="0" y2="'+(vertical?0:1)+'"><stop stop-color="#ffaf68"/><stop offset=".5" stop-color="#ff6b25"/><stop offset="1" stop-color="#ffa164"/></linearGradient><filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="5"/></filter></defs>';

 const bundle=[],spots=[];
 for(const [i,but] of [...document.querySelectorAll('.dest')].entries()){
  const b=but.getBoundingClientRect();
  let x=b.left+b.width/2-box.left,y=b.top-box.top;
  if(vertical){x=b.left-box.left;y=b.top+b.height/2-box.top}
  const w=weights[i],amp=Math.sqrt(w),width=(box.width>520?40:25)*amp+2;
  const path=(a,b,c,d)=>vertical?'M'+x0+' '+(y0+a)+' C'+(x0+(x-x0)*.46)+' '+(y0+b)+','+(x-(x-x0)*.43)+' '+(y+c)+','+x+' '+(y+d):'M'+(x0+a)+' '+y0+' C'+(x0+b)+' '+(y0+(y-y0)*.43)+','+(x+c)+' '+(y-(y-y0)*.45)+','+(x+d)+' '+y;
  const p=path(0,0,0,0);
  if(w>.02)s+='<path d="'+p+'" stroke="#ff661d" stroke-width="'+(width*.85)+'" opacity="'+(.05+.24*amp)+'" filter="url(#glow)"/>';
  bundle.push('<path d="'+p+'" stroke="url(#wire)" opacity="'+(.22+.46*amp)+'" stroke-width="'+(.8+2.6*amp)+'"/>');
  const count=Math.ceil(3+68*amp);
  for(let j=0;j<count;j++){
   const spread=width*(rnd()-.5);
   const line=path(spread*.47,spread*2.1+(rnd()-.5)*7,spread*1.48+(rnd()-.5)*7,spread*.13);
   bundle.push('<path d="'+line+'" stroke="url(#wire)" opacity="'+(.13+rnd()*.35)+'" stroke-width=".66"/>');
   if(j%8===0&&w>.003)spots.push('<path class="threads" pathLength="100" stroke="#fff2cd" stroke-width="1.25" stroke-linecap="round" d="'+line+'" style="animation-delay:-'+(rnd()*4)+'s;animation-duration:'+(2.3+rnd()*2.1)+'s"/>');
  }
 }
 svg.setAttribute('viewBox','0 0 '+box.width+' '+box.height);
 svg.innerHTML=s+'<g fill="none" opacity="'+(mute?.44:1)+'">'+bundle.join('')+spots.join('')+'</g>';
}
function matrix(){
 const n=tokens.length,row=run.layers[layer].heads[head],best=row.a[query*n+probe];
 const list=tokens.map((w,i)=>'<div class="colname '+(i===probe?'marked':'')+'"><span>'+w+'</span></div>').join('');
 let html='<div class="heat" style="--n:'+n+'"><span></span>'+list;
 for(let i=0;i<n;i++){
  html+='<button class="rowname '+(query===i?'marked':'')+'" data-query="'+i+'">'+tokens[i]+'</button>';
  for(let j=0;j<n;j++){
   const w=row.a[i*n+j],title=tokens[i]+' · '+tokens[j]+' · '+pct(w);
   html+='<button class="cell" style="--a:'+Math.sqrt(w)+'" title="'+title+'" aria-label="'+title+'" data-cell="'+i+'-'+j+'" aria-pressed="'+(i===query&&probe===j)+'"></button>';
  }
 }
 $('visual').innerHTML='<div class="gridbox'+(n>10?' many':'')+'">'+html+'</div></div><p class="relation"><b>'+tokens[query]+'</b> '+t('atribui ','assigns ')+'<strong>'+pct(best)+'</strong>'+t(' a ',' to ')+'<b>'+tokens[probe]+'</b>.</p>';
 caption(t('Cada linha distribui 100% da atenção entre as colunas. Selecione uma célula para conferir o peso.','Each row distributes 100% of its attention across columns. Select a cell to inspect the calculation.')+' <a href="#calculation">'+t('Ver cálculo','See calculation')+'</a>');
}
function impact(){
 const muted=mute?activeId():-1;
 let values,extra='';
 if(method===0){
  values=words.map((w,i)=>infer(model,words.filter((_,j)=>j!==i),{mute:muted}).p-run.p);
  extra=t('Variação na probabilidade de positivo ao retirar cada palavra, uma por vez. Remover muda também a posição das palavras seguintes.','Change in positive probability when deleting each word in turn. Deleting a word also shifts the positions that follow it.');
 }else{
  const key=words.join(' ')+muted;
  if(igCache.key!==key)igCache={key,...integrated(model,words,muted,768)};
  values=Array.from(igCache.grad);
  extra=t('Contribuição de cada palavra para o logit positivo em relação a embeddings de palavras zerados. Resíduo da integração','Each word’s contribution to the positive logit relative to zero word embeddings. Integration residual')+' ≈ '+num(igCache.residual,3)+'.';
 }
 const extent=Math.max(.00001,...values.map(Math.abs));
 $('visual').innerHTML='<div class="effects" style="--chars:'+Math.max(8,...words.map(w=>w.length))+'"><div class="effect-title">'+(method?t('Contribuição para o logit positivo','Contribution to the positive logit'):t('Variação ao remover cada palavra','Change when removing each word'))+'</div>'+values.map((v,i)=>'<div class="effect"><span>'+words[i]+'</span><div><i class="'+(v>=0?'pos':'neg')+'" style="width:'+50*Math.abs(v)/extent+'%"></i></div><small class="'+(v>=0?'plus':'minus')+'">'+(method?signed(v,2):points(v))+'</small></div>').join('')+'</div>';
 caption(extra);
}
function visual(){
 $('selectors').hidden=mode==='impact';$('methods').hidden=mode!=='impact';
 $('layer').value=layer;$('head').value=head;$('method').value=method;
 for(const id of ['flow','matrix','impact'])pressed($(id),id===mode);
 ({flow,matrix,impact})[mode]();
}
function explain(){
 const tests=model.info.test,tot=tests.reduce((s,v)=>s+v.correct,0),n=tests.reduce((s,v)=>s+v.n,0);
 const pairs=tests.map(v=>'<tr><th scope="row">'+(v.lang==='pt'?t('Português','Portuguese'):t('Inglês','English'))+'</th>'+['simple','negation','contrast'].map(k=>'<td>'+v.byKind[k].correct+' / '+v.byKind[k].n+'</td>').join('')+'<td>'+v.correct+' / '+v.n+'</td></tr>').join('');
 const h=run.layers[layer].heads[head],a=h.scores.slice(query*tokens.length,(query+1)*tokens.length);
 const mx=Math.max(...a),den=a.reduce((s,x)=>s+Math.exp(x-mx),0);
 const dot=(a[probe]*Math.sqrt(8)),q=tokens[query],k=tokens[probe];
 $('model').innerHTML=`
 <section><div><div class="subhead">${t('Arquitetura','Architecture')}</div><h2>${t('Por dentro do modelo','Inside the model')}</h2></div>
 <div><p>${t('Treinei um Transformer pequeno para classificar frases sobre filmes como positivas ou negativas. Cada palavra vira um vetor de 16 números. O modelo soma um vetor de posição e acrescenta o token especial <b>[CLS]</b> no início.','I trained a small Transformer to classify movie reviews as positive or negative. Each word becomes a vector of 16 numbers. The model adds a position vector and prepends a special <b>[CLS]</b> token.')}</p>
 <p>${t('São duas camadas com duas cabeças de atenção cada. Cada camada também contém uma rede de 24 unidades com ReLU, conexões residuais e normalização antes dos blocos. Uma projeção linear do último [CLS] seguida de uma sigmoide estima a probabilidade de positivo.','There are two layers, each with two attention heads, a 24-unit ReLU feed-forward network, residual connections and pre-normalization. A linear projection of the final [CLS] vector followed by a sigmoid estimates the probability of a positive prediction.')}</p>
 <div class="stats"><div><b>${num(model.info.parameters,0)}</b>${t('parâmetros','parameters')}</div><div><b>${model.vocab.length}</b>tokens</div><div><b>15</b>${t('palavras por frase, no máximo','words per sentence at most')}</div></div></div></section>
 <section id="math-section"><div><div class="subhead">${t('Camada ','Layer ')}${layer+1} · ${t('Cabeça ','Head ')}${head+1}</div><h2>${t('Como ler a atenção','Reading attention')}</h2></div>
 <div><p>${t('Cada token produz uma consulta (Q), uma chave (K) e um valor (V). A consulta de um token é comparada com as chaves de todos os tokens, inclusive dele mesmo. A função softmax transforma os resultados em pesos que somam 1. Cada cabeça combina os valores usando esses pesos.','Every token produces a query (Q), a key (K) and a value (V). Each query is compared with every key, including its own. Softmax turns the resulting scores into weights summing to 1. Each head uses those weights to combine the values.')}</p>
 <div class="math">Attention(Q, K, V) = softmax(QKᵀ / √8) V</div>
 <p>${t('Na célula selecionada, a consulta de','In the selected cell, the query for')} <b>${q}</b> ${t('e a chave de','and the key for')} <b>${k}</b> ${t('têm 8 dimensões. O produto escalar dividido por √8 vale','each have 8 dimensions. Their dot product divided by √8 is')} ${num(dot,3)} / √8 ≈ ${num(a[probe],3)}.</p>
 <div class="math">exp(${num(a[probe],3)} − (${num(mx,3)})) / ${num(den,3)} ≈ <b>${pct(weights[probe])}</b></div>
 <p>${t('Subtraímos o maior valor da linha antes de calcular as exponenciais, para manter a estabilidade numérica. O denominador soma todas essas exponenciais.','We subtract the largest row score before exponentiation for numerical stability. The denominator sums all the resulting exponentials.')}</p>
 <button class="btn" id="inspect">${icon('matrix')}${t('Voltar à matriz','Return to matrix')}</button></div></section>
 <section><div><div class="subhead">${t('Interpretação','Interpretation')}</div><h2>${t('Atenção e impacto','Attention and impact')}</h2></div>
 <div><p>${t('Uma conexão intensa mostra como uma cabeça combina informações. Sozinha, ela não determina quanto a palavra influenciou a decisão. Compare três testes.','A strong connection shows how one head combines information. By itself, it does not establish how much a word influenced the decision. Compare three tests.')}</p>
 <p><b>${t('Remoção.','Deletion.')}</b> ${t('Retiramos uma palavra por vez e calculamos a nova probabilidade de positivo menos a anterior. O resultado é dado em pontos percentuais. Algumas frases ficam incompletas ou fora do padrão de treino.','We delete each word in turn and subtract the original positive probability from the new one. The result is in percentage points. This can produce incomplete sentences or inputs outside the training distribution.')}</p>
 <p><b>${t('Gradientes integrados.','Integrated gradients.')}</b> ${t('Medimos a contribuição para o logit positivo ao longo de 768 pontos médios, desde vetores de palavras zerados até os reais, preservando [CLS] e posições. O resíduo é a diferença entre a variação do logit e a soma das contribuições. Aqui, um número positivo favorece a classe positiva.','We estimate each contribution to the positive logit at 768 midpoints along a straight path from zero word vectors to the real ones, keeping [CLS] and position vectors fixed. The residual is the logit change minus the sum of contributions. Positive numbers favor the positive class.')}</p>
 <p><b>${t('Ablação de cabeça.','Head ablation.')}</b> ${t('Zeramos a saída da cabeça selecionada antes da projeção de saída, mantendo seus pesos visíveis. O efeito é medido com a frase atual. Trocar de cabeça ou camada reativa a anterior.','We zero the selected head’s output before the output projection while keeping its weights visible. We measure the effect on the current sentence. Changing the head or layer restores the previous head.')}</p></div></section>
 <section><div><div class="subhead">${t('Treino e avaliação','Training and evaluation')}</div><h2>${t('Até onde isso funciona?','How far does this go?')}</h2></div>
 <div><p>${t('Gerei frases em português e inglês com regras simples. Um adjetivo define a polaridade, a negação a inverte e, em frases com “mas”, vale a última oração. O treino usou AdamW por 2.100 passos com 16 exemplos por lote e suavização dos rótulos.','I generated sentences in Portuguese and English using simple rules. An adjective defines polarity, negation flips it and the final clause wins after “but”. Training used AdamW for 2,100 steps, batches of 16 and label smoothing.')}</p>
 <p>${t('Reservei combinações de substantivo e adjetivo ausentes do treino. Dentre as','I held out noun–adjective combinations that never appeared during training. Of the')} ${n} ${t('frases sintéticas únicas do teste, o modelo acertou','unique synthetic test sentences, the model correctly classified')} <b>${tot} (${pct(tot/n)})</b>.</p>
 <table><thead><tr>${t('<th>Idioma</th><th>Simples</th><th>Negação</th><th>Contraste</th><th>Total</th>','<th>Language</th><th>Simple</th><th>Negation</th><th>Contrast</th><th>Total</th>')}</tr></thead><tbody>${pairs}</tbody></table>
 <p>${t('O teste usa a mesma gramática artificial do treino. O resultado não mede desempenho em críticas reais, ironia ou texto livre. As probabilidades não foram calibradas. A demo é independente dos modelos e dados da minha pesquisa sobre notícias falsas.','Testing uses the same artificial grammar as training. This result does not measure performance on real reviews, irony or unrestricted text. Probabilities were not calibrated. This demo is separate from the models and data in my fake news research.')}</p>
 <button class="btn" id="tryError">${icon('flow')}${t('Reproduzir o único erro','Reproduce the only error')}</button>
 <div class="links"><a class="btn" href="https://github.com/guimesi/inside-the-black-box/archive/refs/heads/main.zip" download>${icon('download')}${t('Código, pesos e testes','Code, weights and tests')}</a><a href="${t('https://guimesi.github.io/#research','https://guimesi.github.io/en.html#research')}">${t('Minha pesquisa','My research')}</a></div></div></section>`;
 $('tryError').onclick=()=>{resetExample(errorIndex);location.hash='explore'};
 $('inspect').onclick=()=>{mode='matrix';location.hash='explore'};
}
function route(){
 const show=location.hash==='#model'||location.hash==='#calculation';
 $('studio').hidden=show;$('model').hidden=!show;
 for(const key of ['goModel','goExplore'])if((key==='goModel')===show)$(key).setAttribute('aria-current','page');else $(key).removeAttribute('aria-current');
 if(show){compute();explain()}else render();
 if(location.hash==='#calculation')$('math-section').scrollIntoView();else window.scrollTo(0,0);
}
function resetExample(i){
 layer=1;head=0;method=0;mode='flow';loadExample(i);
}
function wire(){
 $('pt').onclick=()=>changeLanguage(false);$('en').onclick=()=>changeLanguage(true);
 $('words').onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  const i=+b.dataset.id;
  if(removed&&target!==i)removed=false;
  target=i;query=0;probe=null;render();
  if(!e.detail)$('words').children[i].focus();
 };
 $('remove').onclick=()=>{removed=!removed;query=0;probe=null;render()};
 for(const id of ['flow','matrix','impact'])$(id).onclick=()=>{mode=id;visual()};
 $('visual').onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  let sel='';
  if(b.dataset.cell){
   [query,probe]=b.dataset.cell.split('-').map(Number);sel='[data-cell="'+b.dataset.cell+'"]';
  }else if(b.dataset.query!==undefined){
   query=+b.dataset.query;probe=null;sel='[data-query="'+query+'"]';
  }else return;
  compute();visual();
  if(!e.detail)document.querySelector(sel)?.focus({preventScroll:true});
 };
 $('layer').onchange=()=>{layer=+$('layer').value;mute=false;probe=null;render()};
 $('head').onchange=()=>{head=+$('head').value;mute=false;probe=null;render()};
 $('method').onchange=()=>{method=+$('method').value;visual()};
 $('mute').onchange=()=>{mute=$('mute').checked;render()};
 $('reset').onclick=()=>{resetExample(0);render()};
 $('examples').onclick=()=>{
  $('error').textContent='';$('input').value=cap(base.join(' '))+'.';
  $('editor').querySelector('details').open=false;$('editor').showModal();
 };
 $('close').onclick=()=>$('editor').close();
 $('editor').onclick=e=>{
  const r=$('editor').getBoundingClientRect();
  if(e.target===$('editor')&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))$('editor').close();
 };
 $('presets').onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  loadExample(+b.dataset.id);$('editor').close();render();
 };
 $('vocab').onclick=e=>{
  if(e.target.tagName!=='BUTTON')return;
  $('input').value=($('input').value.replace(/[. ]+$/,'')+' '+e.target.textContent).trim();
  $('error').textContent='';
 };
 $('input').oninput=()=>$('error').textContent='';
 $('form').onsubmit=e=>{
  e.preventDefault();
  const list=$('input').value.normalize('NFC').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[];
  const bad=[...new Set(list.filter(w=>!model.vocab.includes(w)))];
  if(bad.length){$('error').textContent=t('Fora do vocabulário — ','Outside the vocabulary — ')+bad.join(', ')+'.';return}
  if(list.length<2||list.length>=MAX){$('error').textContent=t('Use de 2 a 15 palavras.','Use 2 to 15 words.');return}
  example=-1;syncCase();base=list;target=list.findIndex(w=>['não','not','mas','but'].includes(w));
  if(target<0)target=list.length-1;
  probe=null;query=0;removed=false;mute=false;$('editor').close();render();
 };
 window.addEventListener('hashchange',route);
 new ResizeObserver(()=>draw()).observe($('visual'));
 document.fonts.ready.then(draw);
}
async function start(){
 const res=await fetch('./weights.json');if(!res.ok)throw new Error('Weights unavailable');
 model=await res.json();
 const requested=new URL(location.href).searchParams.get('case');
 loadExample(cases.get(requested)??0);localize();wire();$('loading').hidden=true;route();
}
start().catch(err=>{$('loading').hidden=false;$('loading').textContent=t('Erro ao carregar. Recarregue a página.','Could not load the model. Reload the page.');console.error(err)});
