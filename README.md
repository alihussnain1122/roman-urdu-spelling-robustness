# How Much Does Spelling Variation Hurt Roman Urdu Sentiment Classifiers?

Code, results and paper for a controlled robustness study of Roman Urdu sentiment classification under spelling variation (e.g. *kia / kya*, *nahi / nhi / nahin*, *acha / achha / accha*).

**Paper:** [paper/paper.pdf](paper/paper.pdf)
**Preprint:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25605349.svg)](https://doi.org/10.5281/zenodo.25605349)
## Summary

Models are trained on clean text, and only the test set is rewritten by a rule-based spelling-variation simulator at perturbation levels p = 0, 0.25, 0.5 and 0.75. We compare word-level and character-level TF-IDF + logistic regression classifiers, with and without three normalizers: letter collapsing, a hand-written dictionary and a normalizer learned from the training vocabulary. We then test the same models on a second, naturally written corpus.

Key findings (macro-F1; split seed 42 unless noted):

| Configuration | p = 0 | p = 0.75 | Change over 5 splits | RUSA-19 (natural text) |
|---|---|---|---|---|
| Word TF-IDF + LR | 0.8063 | 0.7264 | −0.0807 ± 0.0097 | 0.8550 |
| Word + collapse-only | 0.8146 | 0.8064 | −0.0101 ± 0.0047 | 0.8651 |
| Word + dictionary | 0.8182 | 0.8109 | −0.0103 ± 0.0045 | 0.8649 |
| Word + learned | 0.8136 | 0.8149 | −0.0078 ± 0.0082 | 0.8621 |
| Char TF-IDF + LR | 0.8309 | 0.7955 | −0.0320 ± 0.0079 | 0.8660 |
| Char + dictionary | 0.8189 | 0.8040 | −0.0046 ± 0.0075 | 0.8600 |

- At p = 0.75 (45.5% of test tokens changed), the word model loses about 8 points and the character model about 3.5.
- All three normalizers remove almost the whole simulated drop. However, 92% of simulated edits are vowel alternations, and letter collapsing alone undoes most of them.
- On natural text (RUSA-19), letter collapsing, the dictionary and character n-grams improve on the word-level model by only about 1 macro-F1 point; the learned normalizer shows no significant gain, even though it cuts the out-of-vocabulary rate from 13.5% to 3.9%.

All tables are in [results/tables.md](results/tables.md); figures are in [figures/](figures/).

## Repository structure

```
├── paper/paper.pdf          the paper
├── src/
│   ├── download_data.py     downloads both datasets into data/
│   ├── run_experiments.py   all experiments → results/*.csv, results/summary.txt
│   ├── make_tables.py       results/*.csv → results/tables.md
│   └── make_figures.py      results/*.csv → figures/*.png
├── results/                 result files produced by the scripts
├── figures/                 figures used in the paper
├── requirements.txt
└── LICENSE
```

## Reproducing the results

Requires Python 3.10+ (results were produced with Python 3.14.4, 3.12.3).

```bash
pip install -r requirements.txt
python src/download_data.py      # fetches RUSAD (UCI) and RUSA-19 into data/
python src/run_experiments.py    # about 10 minutes on a laptop CPU
python src/make_tables.py
python src/make_figures.py
```

All randomness is seeded (split seeds 42, 1, 2, 3, 4; perturbation seeds 1000–1004; bootstrap seed 0), so a rerun reproduces the files in `results/`.

## Data

The datasets are not stored in this repository; `src/download_data.py` downloads them from their original sources.

- **RUSAD**: Roman Urdu Sentiment Analysis Dataset, 11,000 reviews with positive/negative labels (Mehmood et al.). [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/854), [doi:10.24432/C59046](https://doi.org/10.24432/C59046), CC BY 4.0. Cleaning: we remove 1 row with a blank label and every copy of the 26 duplicated texts, leaving 10,947 texts.
- **RUSA-19**: Roman Urdu sentiment corpus of Mahmood et al. (2020), from [github.com/slab-itu/rusa_19](https://github.com/slab-itu/rusa_19). It is used for evaluation only. We keep sentences on which all three annotators agree on positive or negative, and remove duplicates and sentences that also appear in RUSAD, leaving 3,501 sentences. The label codes are undocumented; from the data we take 1 = positive, 2 = negative and 0 = neutral.

## Citation

@misc{hussnain2026romanurdu,
  title     = {How Much Does Spelling Variation Hurt Roman Urdu Sentiment Classifiers? A Controlled Robustness Study},
  author    = {Hussnain, Ali},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25605349},
  url       = {https://doi.org/10.5281/zenodo.25605349},
  note      = {Preprint}
}
```

Please also cite the dataset authors:

- K. Mehmood, D. Essam, K. Shafi, and M. K. Malik. 2020. Sentiment analysis for a resource poor language—Roman Urdu. *ACM TALLIP*, 19(1):1–15. doi:10.1145/3329709
- Z. Mahmood et al. 2020. Deep sentiments in Roman Urdu text using Recurrent Convolutional Neural Network model. *Information Processing & Management*, 57(4):102233. doi:10.1016/j.ipm.2020.102233

## License

Code: [MIT](LICENSE). The datasets keep their own licenses (see [Data](#data)).
