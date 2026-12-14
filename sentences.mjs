// Deterministic inputs for training, test replay and controlled comparisons.
import {init, infer} from './model.mjs';

const nouns=['filme roteiro final começo ritmo elenco diálogo visual'.split(' '),'movie script ending beginning pacing cast dialogue look'.split(' ')];
const pos=['bom ótimo incrível divertido excelente bonito interessante envolvente'.split(' '),'good great amazing fun excellent beautiful interesting engaging'.split(' ')];
const neg=['ruim péssimo horrível chato fraco previsível cansativo confuso'.split(' '),'bad awful terrible boring weak predictable tedious confusing'.split(' ')];
const other='o é foi não muito tão realmente mas the is was not very so really but'.split(' ');
const vocab=['[CLS]',...new Set([...nouns.flat(),...pos.flat(),...neg.flat(),...other])];

const verbs = [['é','foi'], ['is','was']];
const held = (i,j) => (i+j)%8 === 5;

// Initialization and sentence generation share one random stream. Replaying
// the training inputs advances it without running the optimizer again.
export function createRun(seed) {
  let state=seed;
  function rnd(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
  const pick=a=>a[Math.floor(rnd()*a.length)];
  function clause(en,test,all=true){
   const sentiment=rnd()<.5,not=rnd()<.42;
   const adjectives=(sentiment?pos:neg)[en];
   let i,j;
   // Completely withhold one adjective per noun and polarity, in both languages.
   do{i=Math.floor(rnd()*8);j=Math.floor(rnd()*8)}while(held(i,j)!==test);
   const verb=pick(verbs[en]);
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

  const model = init(vocab, rnd);
  const trainingExample = i => make(i%2, false, rnd()<.42);

  function* testExamples() {
    for (const en of [0,1]) {
      const used = new Set();
      for (const contrast of [false,true]) {
        let count = 0;
        while (count < 240) {
          const ex = make(en, true, contrast);
          const key = ex.words.join(' ');
          if (used.has(key)) continue;
          used.add(key);
          yield {...ex, lang: en ? 'en' : 'pt'};
          count++;
        }
      }
    }
  }
  return {model, trainingExample, testExamples};
}

export function evaluate(model, examples) {
  const groups = new Map();
  const mistakes = [];
  for (const {lang, kind, words, y} of examples) {
    if (!groups.has(lang)) groups.set(lang, {lang, correct:0, n:0, byKind:{}});
    const stats = groups.get(lang);
    const record = stats.byKind[kind] ??= {n:0, correct:0};
    const {p} = infer(model, words);
    const ok = Number((p>.5) === Boolean(y));
    stats.correct += ok;
    stats.n++;
    record.correct += ok;
    record.n++;
    if (!ok) mistakes.push({lang, kind, sentence:words.join(' '), label:y, p});
  }
  return {test:[...groups.values()], mistakes};
}

// A post hoc diagnostic, separate from the original evaluation. The final
// adjective sets the label, so inserting one intensifier should preserve it.
export function* contrastPairs() {
  for (const en of [0,1]) {
    for (const [i, noun] of nouns[en].entries()) {
      const j = pos[en].findIndex((_, k) => held(i, k));
      for (const y of [0,1]) {
        const first = (y ? neg : pos)[en][j];
        const last = (y ? pos : neg)[en][j];
        for (const v1 of verbs[en]) for (const v2 of verbs[en]) {
          const start = [en ? 'the' : 'o', noun, v1, first, en ? 'but' : 'mas', v2];
          yield {
            lang: en ? 'en' : 'pt', y,
            plain: [...start, last],
            intensified: [...start, en ? 'very' : 'muito', last]
          };
        }
      }
    }
  }
}
