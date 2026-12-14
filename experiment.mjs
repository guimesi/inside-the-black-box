// Run with Node.js 22+. No training or network access needed.
import {readFileSync} from 'node:fs';
import {infer, integrated} from './model.mjs';
import {contrastPairs, createRun, evaluate} from './sentences.mjs';

function replay(model) {
  const {seed, updates, batch} = model.info;
  const run = createRun(seed);
  for (let step=0; step<updates; step++) {
    for (let i=0; i<batch; i++) run.trainingExample(i);
  }
  const examples = [...run.testExamples()];
  const testSentences = new Set(examples.map(ex => ex.words.join(' ')));
  const pairs = [];
  for (const {lang, y, plain, intensified} of contrastPairs()) {
    const predict = words => {
      const sentence = words.join(' ');
      const {p} = infer(model, words);
      return {sentence, p, correct: Number(p>.5)===y, inTest:testSentences.has(sentence)};
    };
    pairs.push({lang, label:y, plain:predict(plain), intensified:predict(intensified)});
  }
  return {...evaluate(model, examples), pairs};
}

function explain(model, sentence) {
  const words = sentence.split(' ');
  const {p, layers} = infer(model, words);
  const head = layers[1].heads[0]; // [CLS] query, layer 2, head 1
  const {grad, delta, residual} = integrated(model, words, -1, 768);
  const tokens = words.map((word, i) => ({
    word, attention:head.a[i+1],
    deletionPP:100*(infer(model, words.filter((_, j) => i!==j)).p-p),
    attribution:grad[i]
  }));
  return {sentence, p, muted:infer(model, words, {mute:2}).p, tokens, delta, residual};
}

const args = process.argv.slice(2);
const path = args.find(arg => arg !== '--json') ?? new URL('./weights.json', import.meta.url);
const model = JSON.parse(readFileSync(path, 'utf8'));
const result = replay(model);
result.examples = ['o filme não é muito bom', 'the movie is not very good']
  .map(sentence => explain(model, sentence));

if (args.includes('--json')) {
  console.log(JSON.stringify(result, null, 2));
} else {
  const pct = p => (p*100).toFixed(2)+'%';
  console.log('Original synthetic test set');
  for (const row of result.test) console.log(row.lang, row.correct+'/'+row.n);
  for (const miss of result.mistakes) {
    console.log('Miss:', miss.sentence, '| target', miss.label, '| P(+) =', pct(miss.p));
  }
  console.log('\nExploratory contrast pairs (some sentences recur from the test set)');
  for (const {lang} of result.test) {
    const rows = result.pairs.filter(row => row.lang===lang);
    const flips = rows.filter(row => row.plain.correct !== row.intensified.correct);
    const correct = key => rows.filter(row => row[key].correct).length+'/'+rows.length;
    console.log(lang, 'correct before', correct('plain'), 'after', correct('intensified'),
                '| changed predictions', flips.length);
    for (const {plain, intensified} of flips) {
      console.log(' ', plain.sentence, pct(plain.p), '->', intensified.sentence, pct(intensified.p));
    }
  }
  for (const ex of result.examples) {
    console.log('\n'+ex.sentence, '| P(+) =', pct(ex.p), '| L2 H1 disabled:', pct(ex.muted));
    console.table(ex.tokens.map(t => ({
      token:t.word, 'CLS attention (L2 H1)':pct(t.attention),
      'deletion (pp)':t.deletionPP.toFixed(2), 'IG (logit)':t.attribution.toFixed(3)
    })));
    console.log('IG residual:', ex.residual.toFixed(5));
  }
}
