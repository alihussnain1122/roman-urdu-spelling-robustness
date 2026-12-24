"""
Full experiment suite for the paper:
  - word / char TF-IDF + logistic regression, with and without three normalizers
  - rule-based spelling-variation simulator applied to the test set only
  - standard deviations for every setting
  - bootstrap 95% CIs (test-set resampling) for p=0 scores and for the p=0 -> p=0.75 drop
  - measured fraction of test tokens actually changed at each p
  - normalizer restoration accuracy on perturbed tokens, by rule group
  - a collapse-only normalizer ablation
  - 5 different train/val/test split seeds
  - an external test on RUSA-19 (natural text, unanimous pos/neg items only)

Run from the repository root:  python src/run_experiments.py
(download the data first with: python src/download_data.py)
Outputs: results/*.csv and results/summary.txt
"""
import os, re, random, time, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

# ------------------------------------------------------------------ data
df = pd.read_csv(os.path.join(ROOT, "data", "Dataset 11000 Reviews.tsv"), sep="\t", header=None,
                 names=["label", "text"], dtype=str)
df = df[df["label"].isin(["pos", "neg"])].copy()
df["text"] = df["text"].str.strip()
df = df.drop_duplicates(subset="text", keep=False)
df["y"] = (df["label"] == "pos").astype(int)
log("clean size", len(df))

def split(seed):
    tr, tmp = train_test_split(df, test_size=0.20, stratify=df["y"], random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["y"], random_state=seed)
    return tr, va, te

# ------------------------------------------------------------------ simulator (unchanged)
RULES = [
    ("ain", "ayn"), ("ai", "ay"), ("ay", "ai"), ("ee", "i"), ("oo", "u"),
    ("u", "oo"), ("aa", "a"), ("a", "aa"), ("ia", "iya"), ("iya", "ia"),
    ("hai", "hy"), ("hai", "hay"), ("nahi", "nahin"), ("nahi", "nai"),
    ("nahi", "nhi"), ("kya", "kia"), ("kia", "kya"), ("acha", "achha"),
    ("acha", "accha"), ("bohat", "bohot"), ("bahut", "bohat"),
    ("zyada", "ziada"), ("kyun", "kiun"), ("kh", "k"), ("sh", "s"),
]
GROUP = {}
for i, r in enumerate(RULES):
    GROUP[r] = "vowel" if i < 10 else ("consonant" if r in [("kh", "k"), ("sh", "s")] else "word")

def perturb_tokens(text, p, rng):
    """Same RNG call sequence as the original perturb(); also returns (orig, new, rule) per token."""
    out = []
    for tok in text.lower().split():
        rule = None
        new = tok
        if rng.random() < p:
            ok = [(a, b) for a, b in RULES if a in tok]
            if ok:
                rule = rng.choice(ok)
                new = tok.replace(rule[0], rule[1], 1)
        out.append((tok, new, rule))
    return out

def perturb(text, p, rng):
    return " ".join(n for _, n, _ in perturb_tokens(text, p, rng))

# ------------------------------------------------------------------ normalizers
def squeeze(tok):
    return re.sub(r"(.)\1+", r"\1", tok)

CANON = {"nahin": "nahi", "nai": "nahi", "nhi": "nahi", "hy": "hai", "hay": "hai", "kia": "kya",
         "achha": "acha", "accha": "acha", "bohot": "bohat", "bahut": "bohat", "ziada": "zyada",
         "kiun": "kyun"}

def dict_tok(t):
    t = squeeze(t)
    return CANON.get(t, t)

def dict_norm(s):
    return " ".join(dict_tok(t) for t in s.lower().split())

def collapse_norm(s):
    return " ".join(squeeze(t) for t in s.lower().split())

class LearnedNormalizer:
    def __init__(self, min_freq=3, max_dist=2, min_len=3):
        self.min_freq, self.max_dist, self.min_len = min_freq, max_dist, min_len
    def fit(self, texts):
        self.freq = Counter(squeeze(t) for s in texts for t in s.lower().split())
        self.canon = {w for w, c in self.freq.items() if c >= self.min_freq}
        self.by_first = defaultdict(list)
        for w in sorted(self.canon):   # sorted: full ties resolve alphabetically (deterministic)
            self.by_first[w[0]].append(w)
        self.cache = {}
        return self
    def tok(self, t):
        t = squeeze(t)
        if t in self.canon or len(t) < self.min_len:
            return t
        if t in self.cache:
            return self.cache[t]
        best, best_key = t, None
        for w in self.by_first.get(t[0], []):
            if abs(len(w) - len(t)) > 2:
                continue
            d = Levenshtein.distance(t, w, score_cutoff=self.max_dist)
            if d <= self.max_dist:
                key = (-d, self.freq[w])
                if best_key is None or key > best_key:
                    best, best_key = w, key
        self.cache[t] = best
        return best
    def __call__(self, s):
        return " ".join(self.tok(t) for t in s.lower().split())

# ------------------------------------------------------------------ models
def build(kind, C):
    if kind == "word":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return make_pipeline(vec, LogisticRegression(C=C, max_iter=2000))

def fit_best(kind, Xtr, ytr, Xva, yva):
    best = None
    for C in [0.3, 1, 3, 10]:
        m = build(kind, C).fit(Xtr, ytr)
        f = f1_score(yva, m.predict(Xva), average="macro")
        if best is None or f > best[0]:
            best = (f, C, m)
    return best[2], best[1]

def configs(train):
    learned = LearnedNormalizer().fit(train["text"])
    lower = lambda s: s.lower()
    return learned, {
        "word":            ("word", lower),
        "word+collapse":   ("word", collapse_norm),
        "word+dictionary": ("word", dict_norm),
        "word+learned":    ("word", learned),
        "char":            ("char", lower),
        "char+dictionary": ("char", dict_norm),
    }

LEVELS, N_REP = [0.0, 0.25, 0.5, 0.75], 5
B = 1000
mf1 = lambda y, p: f1_score(y, p, average="macro")

def mf1_rows(Y, P):
    """Vectorized binary macro-F1 for each row of Y, P (shape B x n)."""
    tp = ((Y == 1) & (P == 1)).sum(1); fp = ((Y == 0) & (P == 1)).sum(1)
    fn = ((Y == 1) & (P == 0)).sum(1); tn = ((Y == 0) & (P == 0)).sum(1)
    f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / np.maximum(2 * tn + fn + fp, 1), 0.0)
    return (f_pos + f_neg) / 2

# ================================================================== 1. main split (seed 42)
t0 = time.time()
train, val, test = split(42)
yte = test["y"].to_numpy()
learned, CFG = configs(train)
boot_idx = np.random.default_rng(0).integers(0, len(test), size=(B, len(test)))

rows, boot_rows, preds, MODELS = [], [], {}, {}
for name, (kind, f) in CFG.items():
    m, C = fit_best(kind, train["text"].map(f), train["y"], val["text"].map(f), val["y"])
    MODELS[name] = (m, C)
    preds[name] = {}
    for p in LEVELS:
        f1s, plist = [], []
        for r in range(N_REP if p > 0 else 1):
            rng = random.Random(1000 + r)
            Xte = test["text"].map(lambda s: perturb(s, p, rng)).map(f)
            pr = m.predict(Xte)
            plist.append(pr); f1s.append(mf1(yte, pr))
        preds[name][p] = plist
        rows.append(dict(setting=name, C=C, p=p, f1=np.mean(f1s), f1_std=np.std(f1s)))
    # bootstrap: p=0 score and drop p0 -> p0.75 (p0.75 averaged over the 5 perturbation runs)
    Yb = yte[boot_idx]
    b0 = mf1_rows(Yb, preds[name][0.0][0][boot_idx])
    b75 = np.mean([mf1_rows(Yb, pr[boot_idx]) for pr in preds[name][0.75]], axis=0)
    boot_rows.append(dict(setting=name,
        f1_p0=mf1(yte, preds[name][0.0][0]), p0_lo=np.percentile(b0, 2.5), p0_hi=np.percentile(b0, 97.5),
        drop=np.mean([mf1(yte, pr) for pr in preds[name][0.75]]) - mf1(yte, preds[name][0.0][0]),
        drop_lo=np.percentile(b75 - b0, 2.5), drop_hi=np.percentile(b75 - b0, 97.5)))
    log(f"[main] {name} C={C} done ({time.time()-t0:.0f}s)")

main = pd.DataFrame(rows); main.to_csv(os.path.join(OUT, "main_seed42.csv"), index=False)
boot = pd.DataFrame(boot_rows); boot.to_csv(os.path.join(OUT, "bootstrap_seed42.csv"), index=False)
log("\n== MAIN (split seed 42) =="); log(main.round(4).to_string(index=False))
log("\n== BOOTSTRAP 95% CI (1000 resamples) =="); log(boot.round(4).to_string(index=False))

# paired bootstrap: differences between settings at p=0 and at p=0.75
pairs = [("word+learned", "word"), ("word+dictionary", "word"), ("char", "word"),
         ("word+learned", "char"), ("word+collapse", "word"), ("word+learned", "word+collapse")]
pair_rows = []
for a, b in pairs:
    for p in [0.0, 0.75]:
        Yb = yte[boot_idx]
        d = (np.mean([mf1_rows(Yb, pr[boot_idx]) for pr in preds[a][p]], axis=0)
             - np.mean([mf1_rows(Yb, pr[boot_idx]) for pr in preds[b][p]], axis=0))
        fa = np.mean([mf1(yte, pr) for pr in preds[a][p]]); fb = np.mean([mf1(yte, pr) for pr in preds[b][p]])
        pair_rows.append(dict(a=a, b=b, p=p, diff=fa - fb, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
pairs_df = pd.DataFrame(pair_rows); pairs_df.to_csv(os.path.join(OUT, "paired_bootstrap_seed42.csv"), index=False)
log("\n== PAIRED BOOTSTRAP DIFFERENCES (a - b) =="); log(pairs_df.round(4).to_string(index=False))

# ================================================================== 2. token change rate + restoration accuracy
norms = {"collapse": squeeze, "dictionary": dict_tok, "learned": learned.tok}
rate_rows, rest = [], defaultdict(lambda: [0, 0])
for p in LEVELS[1:]:
    changed = total = 0
    for r in range(N_REP):
        rng = random.Random(1000 + r)
        for s in test["text"]:
            for orig, new, rule in perturb_tokens(s, p, rng):
                total += 1
                if new != orig:
                    changed += 1
                    for nn, fn in norms.items():
                        ok = fn(new) == fn(orig)
                        for g in (GROUP[rule], "all"):
                            rest[(p, nn, g)][0] += ok; rest[(p, nn, g)][1] += 1
    rate_rows.append(dict(p=p, tokens_changed=changed / total))
rate = pd.DataFrame(rate_rows); rate.to_csv(os.path.join(OUT, "token_change_rate.csv"), index=False)
rest_df = pd.DataFrame([dict(p=k[0], normalizer=k[1], rule_group=k[2], restored=v[0] / v[1], n=v[1] // N_REP)
                        for k, v in rest.items()])
rest_df.to_csv(os.path.join(OUT, "restoration.csv"), index=False)
log("\n== FRACTION OF TEST TOKENS CHANGED =="); log(rate.round(4).to_string(index=False))
log("\n== RESTORATION RATE (normalized perturbed token == normalized original) ==")
log(rest_df.pivot_table(index=["p", "rule_group"], columns="normalizer", values="restored").round(3).to_string())
log(rest_df[rest_df.normalizer == "learned"][["p", "rule_group", "n"]].to_string(index=False))

# over-normalization of clean text by the learned normalizer
clean_toks = [t for s in test["text"] for t in s.lower().split()]
over = np.mean([learned.tok(t) != squeeze(t) for t in clean_toks])
log(f"\nlearned normalizer rewrites {over:.4f} of clean test tokens beyond letter-collapsing")
examples = {t: learned.tok(t) for t in ["kia", "nhi", "hy", "hay", "achha", "accha", "bohot", "ziada", "kiun", "nahin", "nai"]}
log("learned mappings of dictionary variants:", examples)
log("in train vocab (freq>=3):", {t: (squeeze(t) in learned.canon) for t in examples})

# ================================================================== 3. multi-seed splits
SEEDS = [42, 1, 2, 3, 4]
ms_rows = []
for seed in SEEDS:
    tr, va, te = split(seed)
    _, cfg = configs(tr)
    for name, (kind, f) in cfg.items():
        m, C = fit_best(kind, tr["text"].map(f), tr["y"], va["text"].map(f), va["y"])
        for p in LEVELS:
            f1s = []
            for r in range(N_REP if p > 0 else 1):
                rng = random.Random(1000 + r)
                f1s.append(mf1(te["y"], m.predict(te["text"].map(lambda s: perturb(s, p, rng)).map(f))))
            ms_rows.append(dict(seed=seed, setting=name, C=C, p=p, f1=np.mean(f1s)))
    log(f"[multiseed] seed {seed} done ({time.time()-t0:.0f}s)")
ms = pd.DataFrame(ms_rows); ms.to_csv(os.path.join(OUT, "multiseed.csv"), index=False)
agg = ms.groupby(["setting", "p"])["f1"].agg(["mean", "std", "min", "max"]).reset_index()
agg.to_csv(os.path.join(OUT, "multiseed_summary.csv"), index=False)
piv = ms.pivot_table(index=["setting", "seed"], columns="p", values="f1")
drops = (piv[0.75] - piv[0.0]).groupby("setting").agg(["mean", "std", "min", "max"])
drops.to_csv(os.path.join(OUT, "multiseed_drop.csv"))
log("\n== MULTI-SEED (5 splits): mean/std across splits =="); log(agg.round(4).to_string(index=False))
log("\n== MULTI-SEED drop p0 -> p0.75 =="); log(drops.round(4).to_string())

# ================================================================== 4. external test: RUSA-19
ru = pd.read_csv(os.path.join(ROOT, "data", "rusa19.csv"), header=None, dtype=str)
ru = ru[ru[1] != "Review Id"].dropna(subset=[4])
ru["text"] = ru[4].str.strip()
unan = (ru[6] == ru[7]) & (ru[7] == ru[8])
ru = ru[unan & ru[6].isin(["1", "2"])].copy()
n_unan = len(ru)
ru = ru.drop_duplicates(subset="text", keep=False)
ours = set(df["text"].str.lower())
ru = ru[~ru["text"].str.lower().isin(ours)]
ru["y"] = (ru[6] == "1").astype(int)   # 1 = positive, 2 = negative (inferred from inspection)
log(f"\nRUSA-19 unanimous pos/neg: {n_unan}; after dedup and overlap removal: {len(ru)} "
    f"(pos {int(ru['y'].sum())}, neg {int((1-ru['y']).sum())})")
ext_rows = []
yr = ru["y"].to_numpy()
bidx = np.random.default_rng(0).integers(0, len(ru), size=(B, len(ru)))
for name, (kind, f) in CFG.items():
    m, C = MODELS[name]
    pr = m.predict(ru["text"].map(f))
    bs = mf1_rows(yr[bidx], pr[bidx])
    ext_rows.append(dict(setting=name, C=C, f1=mf1(yr, pr), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
ext = pd.DataFrame(ext_rows); ext.to_csv(os.path.join(OUT, "external_rusa19.csv"), index=False)
log("\n== EXTERNAL TEST: RUSA-19 =="); log(ext.round(4).to_string(index=False))

# paired bootstrap on RUSA-19 (same resampled sentences for both models)
ext_preds = {n: MODELS[n][0].predict(ru["text"].map(CFG[n][1])) for n in CFG}
ext_pairs = []
for a, b in [("word+collapse", "word"), ("word+dictionary", "word"), ("word+learned", "word"),
             ("word+learned", "word+collapse"), ("char", "word"), ("char+dictionary", "char")]:
    d = mf1_rows(yr[bidx], ext_preds[a][bidx]) - mf1_rows(yr[bidx], ext_preds[b][bidx])
    ext_pairs.append(dict(a=a, b=b, diff=mf1(yr, ext_preds[a]) - mf1(yr, ext_preds[b]),
                          lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
ext_pairs = pd.DataFrame(ext_pairs)
ext_pairs.to_csv(os.path.join(OUT, "external_paired_rusa19.csv"), index=False)
log("\n== RUSA-19 PAIRED BOOTSTRAP (a - b) =="); log(ext_pairs.round(4).to_string(index=False))

# OOV rate of RUSA-19 tokens w.r.t. training vocabulary, before and after normalization
def oov(fn):
    vocab = set(t for s in train["text"].map(fn) for t in s.split())
    toks = [t for s in ru["text"].map(fn) for t in s.split()]
    return np.mean([t not in vocab for t in toks])
oov_rows = [dict(normalization=n, oov_rate=oov(fn)) for n, fn in
            [("none", lambda s: s.lower()), ("collapse", collapse_norm), ("dictionary", dict_norm), ("learned", learned)]]
pd.DataFrame(oov_rows).to_csv(os.path.join(OUT, "external_oov.csv"), index=False)
log("\n== RUSA-19 token OOV rate vs training vocabulary =="); log(pd.DataFrame(oov_rows).round(4).to_string(index=False))
log(f"\ntotal time {time.time()-t0:.0f}s")
