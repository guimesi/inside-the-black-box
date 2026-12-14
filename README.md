# <img src="icon.svg" width="32" alt=""> Inside the Black Box

**A Transformer got 959 of 960 synthetic sentences right. Can you reproduce its one mistake?**

[**Try the error case →**](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en&case=error) · [Explore attention](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en&case=negation) · [Inside the model](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en#model) · [Demo em português](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=pt&case=error)

This bilingual sentiment classifier runs in your browser. You can inspect individual attention heads, remove words, disable a head and compare the results with Integrated Gradients. The browser and the training script share the same [JavaScript implementation](model.mjs).

## One word flips the prediction

[Open the example](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en&case=error) and click **Remove “muito”**. The sentence stays in Portuguese in both interfaces so you can replay the exact test input.

| Sentence | Final clause | P(positive) | Prediction |
| --- | --- | ---: | --- |
| O roteiro foi excelente mas é **muito** fraco. | is **very** weak | 3.3% | Negative |
| O roteiro foi excelente mas é fraco. | is weak | 87.8% | Positive |

The synthetic grammar assigns the label from the last clause. Both sentences are negative by that rule. The shorter one was in the test set. I added *muito* (“very”) after seeing the error.

Select **Impact → Deletion** after restoring the word. The bar for *muito* shows a **+84.5 percentage point** change. Removing a word also shifts the position of the next word, so the comparison alone cannot tell us why the prediction flipped.

<details>
<summary><strong>Passo a passo em português</strong></summary>

1. [Abra o exemplo](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=pt&case=error) e clique em **Remover “muito”**. A probabilidade de positivo passa de 3,3% para 87,8%. A última oração continua negativa pela regra do teste.
2. [Abra o caso da negação](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=pt&case=negation). Na **Camada 2**, **Cabeça 1**, observe os pesos que o token `[CLS]` atribui a “bom” (99,9%) e a “não” (menos de 0,1%).
3. Em **Impacto → Remoção**, confira a variação ao retirar “não”. A probabilidade de positivo sobe 92,8 pontos percentuais. Volte a **Fluxo** e ative **Desligar cabeça 1** com a frase intacta. A variação é de 8,6 pontos.
4. Em [O modelo](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=pt#model), veja a regra de classificação, o cálculo de atenção e os resultados por idioma.

</details>

## What does one attention head tell you?

[Open “The movie is not very good”](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en&case=negation). Keep **Layer 2**, **Head 1** and the `[CLS]` query. Try each intervention on the original sentence.

| View or action | What it measures | English example |
| --- | --- | --- |
| Flow | Attention from `[CLS]` to each token in this head | 89.2% to *good*, 2.9% to *not* |
| Matrix → See calculation | A selected query–key dot product, scaled by √8 and normalized across the row | Select `[CLS]` → *not* to trace the 2.9% |
| Impact → Deletion | Change in positive probability after removing one word | Removing *not* adds 93.0 percentage points |
| Disable head 1 | Change after zeroing this head’s output before projection | P(positive) goes from 3.1% to 3.3% |
| Impact → Integrated gradients | Contribution to the positive logit along a path from zero word embeddings | *not* contributes −0.58 logit units |

The attention row describes how this head combines values. Other heads, earlier layers and residual connections also carry information. Integrated Gradients keeps positions and `[CLS]` fixed, uses 768 midpoints and reports the difference between the logit change and the sum of the attributions.

## Evaluation

The two-layer encoder has 4,897 parameters, two 8-dimensional heads per layer, 16-dimensional embeddings and a 24-unit feed-forward network. A linear classifier reads the final `[CLS]` vector. The [generator](sentences.mjs) reserves noun–adjective combinations for testing. Within each language and polarity, a pair belongs to the test split when its zero-based indices satisfy `(i + j) % 8 === 5`.

| Synthetic test | Simple | Negation | Contrast | Total |
| --- | ---: | ---: | ---: | ---: |
| Portuguese | 126/126 | 114/114 | 239/240 | 479/480 |
| English | 120/120 | 120/120 | 240/240 | 480/480 |

Both splits use the same grammar. The scores are uncalibrated. This test cannot estimate accuracy on real reviews, sarcasm or unrestricted text.

**Follow-up after inspecting the error.** I compared 64 pairs per language. Each pair inserts *muito* or *very* before the last adjective. The design crosses eight nouns, two orders of adjective polarity and four verb combinations. Four Portuguese predictions changed, all with *roteiro*, *excelente* and *fraco*. No English prediction changed. The original error appears in this analysis, so the 128 pairs are an exploratory check.

## Reproduce the results

Use Node.js 22 or later. No package installation or API key is needed.

```sh
git clone https://github.com/guimesi/inside-the-black-box.git
cd inside-the-black-box
node test.mjs
node experiment.mjs
```

[experiment.mjs](experiment.mjs) regenerates the 960 sentences by replaying the original random draws, then evaluates [the saved weights](weights.json). It also runs the 128 paired comparisons and computes token attributions. Append `--json` for the individual pairs, predictions and test-set overlap.

<details>
<summary><strong>Retrain the model or run the demo locally</strong></summary>

```sh
node train.mjs 4207 2100 rebuilt.json
node experiment.mjs rebuilt.json
python -m http.server 8080 --bind 127.0.0.1
```

[Training](train.mjs) uses AdamW, batches of 16 and label smoothing. The default command `node train.mjs` uses seed 4207 and 2,100 updates. It writes `rebuilt.json` so you can compare the run with the original weights. Calculations use Float64 and the saved parameters have seven decimal places of precision.

Open [the local demo](http://127.0.0.1:8080/?lang=en&case=error). The browser reads `weights.json`. The [tests](test.mjs) check attention normalization, head ablation, finite differences, integration residuals, train–test overlap and the paired comparisons.

</details>
