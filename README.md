# Inside the Black Box

Compare attention maps, token masking, head ablation and Integrated Gradients for sentiment classification.

[Interactive demo](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=en) · [Português](https://guimesi.github.io/lab/inside-the-black-box/index.html?lang=pt)

## Quick start

Run `node test.mjs` on Node.js 22+ and serve the folder with `python -m http.server 8080 --bind 127.0.0.1`.

A two-layer Transformer classified 959 of 960 held-out synthetic sentences correctly. Performance on this controlled grammar does not estimate accuracy on real movie reviews.

## Documentation

Guilherme Oliveira • AI Lab

## Run

Use Node.js 22 or later. No libraries, server-side inference or API keys are required. From this directory, run the following commands.

- `node test.mjs` checks the trained model, score normalization, head ablation, example predictions, derivatives against finite differences and integrated-gradients residuals.
- `node train.mjs 4207 2100 rebuilt.json` retrains a copy with the original seed and prints the held-out scores. Training uses Float64 and saves 7 decimal places. The default output without the last argument is weights.json.
- To explore the interface locally, serve this directory over HTTP, e.g. `python -m http.server 8080 --bind 127.0.0.1`. Open http://127.0.0.1:8080/ or add ?lang=en for English. The portfolio links refer back to the hosted portfolio.

## Method

A two-layer bidirectional Transformer encoder has two 8-dimensional heads per layer. The classifier reads the final [CLS] vector. Synthetic sentences have a noun and adjective, optional negation and intensifier, and sometimes a second clause. The last clause defines polarity and negation reverses it. For each language and polarity, training excludes adjective index j when (noun index i + j) modulo 8 equals 5. The test generation uses only these held-out pairings, with unique sentences within each language. The same grammatical rules apply to training and test data.

The model is a teaching tool. A high score on the synthetic test is not evidence of generalization to human reviews. Deletions can disturb both grammar and position. Selected attention weights describe one head at one layer. For head ablation we set the weighted sum of values to zero, before the output projection. The deletion score is the percentage-point change after deleting a word. Integrated gradients use the positive logit, zero word embeddings, unchanged positions and [CLS], and 768 midpoints. An explicit numerical residual reports the integration error in logit units.

## Files

The model and browser share model.mjs. The generator, optimizer, split and evaluation live in train.mjs. Weights and held-out counts are in weights.json. Font licenses are included in assets.
