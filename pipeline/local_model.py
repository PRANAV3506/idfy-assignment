"""Stage 2b: small local classifier (runs on our CPU, ~free).

TF-IDF word 1-2 grams + character 3-5 grams (robust to OCR noise) on the first 3,000
characters, plus "meta" tokens from the free inventory and stage 1: file extension,
folder/product prefix, file-name words, size bucket, OCR quality, and which rules fired.
Multinomial logistic regression with balanced class weights (every class counts equally
in macro-F1, so rare classes must not be drowned out).

In production the training labels come from the pilot: a random sample labelled by the
top LLM tier and spot-checked by people.  Here the pilot split's ground truth plays that
role.
"""
import math
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

TEXT_CHARS = 3000


def meta_tokens(item):
    toks = [f"EXT_{item['ext']}", f"KIND_{item['kind']}"]
    size = item.get("size", 0) or 1
    toks.append(f"SIZE_{int(math.log2(size / 1024 + 1))}")
    parts = item["key"].split("/")
    toks.append(f"DIR_{parts[0]}")
    for w in re.split(r"[^A-Za-z]+", parts[-1].rsplit(".", 1)[0].lower()):
        if len(w) >= 2:
            toks.append(f"FN_{w}")
    if item["kind"] == "ocr":
        g = item.get("good_words") or 0
        toks.append("OCRQ_" + ("none" if g < 5 else "low" if g < 25 else "ok"))
    for _, name in item.get("rule_hits", []):
        toks.append(f"RULE_{name}")
    return " ".join(toks)


class LocalModel:
    def __init__(self, C=20.0):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True,
                                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-/\.']+\b")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=40000, sublinear_tf=True)
        self.meta = CountVectorizer(token_pattern=r"\S+", lowercase=False, binary=True)
        self.clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")

    @staticmethod
    def _text(items):
        return [it["text"][:TEXT_CHARS] for it in items]

    def fit(self, items, y):
        t = self._text(items)
        X = hstack([self.word.fit_transform(t), self.char.fit_transform(t),
                    0.5 * self.meta.fit_transform([meta_tokens(i) for i in items])]).tocsr()
        self.clf.fit(X, y)
        self.classes_ = list(self.clf.classes_)
        return self

    def transform(self, items):
        t = self._text(items)
        return hstack([self.word.transform(t), self.char.transform(t),
                       0.5 * self.meta.transform([meta_tokens(i) for i in items])]).tocsr()

    def predict_proba(self, items):
        return self.clf.predict_proba(self.transform(items))


def out_of_fold(items, y, folds=5, seed=0, **kw):
    """Out-of-fold probabilities for threshold setting (each doc scored by a model that never saw it)."""
    y = np.asarray(y)
    classes = sorted(set(y))
    P = np.zeros((len(items), len(classes)))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = LocalModel(**kw).fit([items[i] for i in tr], y[tr])
        p = m.predict_proba([items[i] for i in te])
        for j, c in enumerate(m.classes_):
            P[te, classes.index(c)] = p[:, j]
    return P, classes
