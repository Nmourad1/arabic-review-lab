# Arabic Review Lab

Can a sentiment model still read an Arabic hotel review when someone stretches the spelling? This project compares two small Naive Bayes models. One learns whole words and short phrases. The other learns fragments of words.

![Arabic Review Lab showing an interactive Arabic review and test results for clean and stretched text](preview.png)

## Try the demo

Open `docs/index.html` in a browser. Try an example or enter an Arabic hotel review. Turn on **Stretch the spelling** to compare the predictions after the app repeats some letters. Predictions run locally in the browser using the trained model weights.

## What the experiment found

| Model | Clean macro-F1 | Stretched macro-F1 | Drop |
| --- | ---: | ---: | ---: |
| Always negative | 33.33% | 33.33% | 0.00 points |
| Words and phrases | **90.80%** | 85.96% | 4.84 points |
| Character fragments | 89.33% | **88.83%** | 0.50 points |

Whole words performed best on clean reviews. With stretched spellings, the character model performed best. One possible reason is that a changed word can lose its exact feature match while retaining some familiar fragments.

## How it works

1. Normalize common Arabic letter variants and remove diacritics. Deduplicate by normalized text and discard reviews with conflicting labels.
2. Use a fixed random seed to select 12,000 training reviews and 3,000 held-out reviews from AraReview. Each split has an equal number of positive and negative examples. The models learn their vocabularies and weights from the training split.
3. Train two multinomial Naive Bayes models. One counts words and consecutive pairs of words. The other counts character fragments of length three and four within words. Each model uses up to 10,000 frequent features. A feature gets a positive weight when it occurs proportionally more often in positive training reviews.
4. Evaluate the same 3,000 held-out reviews twice. The first pass uses normalized text. The second pass repeats the middle letter of every third eligible word three times, starting with the first eligible word. Eligible words have four or more letters. All 3,000 reviews changed in this pass. Macro-F1 averages F1 for the positive and negative classes equally.

The individual results and confusion matrices are in [results.json](results.json). In each matrix, rows are actual labels and columns are predictions, both in negative-then-positive order. The demo shows **No match** if it recognizes no features. For benchmark scoring, a tied score defaults to negative.

## Scope and limitations

This experiment uses star-rating labels from Arabic hotel reviews and a synthetic spelling change. Mixed reviews, sarcasm, and text from other domains can be harder to classify. Kuwaiti Arabic in particular would need a separate labeled test set. Near-duplicates may remain after exact-text deduplication. The project reports results from one fixed split.

## Reproduce the results

Install Python 3.10 or newer, open a terminal in this folder, and run the command below. The script downloads the pinned CSV, checks its SHA-256, and regenerates `results.json` and `docs/model.js`. It uses Python’s standard library.

```sh
python train.py
```

You can also [download the exact CSV](https://huggingface.co/datasets/dralsarrani/AraReview/resolve/84b6c16/arareviews_clean.csv) and pass the local path.

```sh
python train.py --data path/to/arareviews_clean.csv
```

**Data credit.** [AraReview by Danah Al-Sarrani](https://huggingface.co/datasets/dralsarrani/AraReview) is derived from the [HARD Arabic hotel review dataset](https://github.com/elnagara/HARD-Arabic-Dataset). The CSV is downloaded separately.

## Five informal Arabic examples

These short, AI-assisted examples use colloquial phrases such as `وايد` and `ما يسوى`. The expected tone was assigned before running the models.

| Review | Expected tone | Word model, clean / stretched | Character model, clean / stretched |
| --- | --- | --- | --- |
| الفندق وايد حلو، الغرفة نظيفة والموظفين تعاملهم ممتاز. | Positive | Positive / Positive | Positive / Positive |
| عجبني المكان حيل، السرير مريح والفطور لذيذ. | Positive | Positive / Positive | Positive / Positive |
| المكيف خربان والغرفة وصخة، ما أنصح فيه. | Negative | Negative / Negative | Negative / Negative |
| السعر ما يسوى، انتظرنا ساعة والخدمة سيئة. | Negative | Negative / Negative | Negative / Negative |
| الموقع وايد زين، بس الغرفة صغيرة والتكييف ضعيف. | Mixed | Negative / Negative | Negative / Negative |

The last example praises the location and criticizes the room and air conditioning. Both models chose negative because each produces a single overall polarity. These five examples illustrate the demo. The 3,000-review benchmark above gives the systematic comparison.

**Project provenance.** The initial implementation, interface, and benchmark write-up were created with AI assistance.
