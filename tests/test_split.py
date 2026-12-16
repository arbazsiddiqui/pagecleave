import json
import os

import numpy as np

import pagecleave
from pagecleave.features import FEATURE_NAMES, IMAGE_COLUMNS, pile_features
from pagecleave.model import Trees

HERE = os.path.dirname(os.path.abspath(__file__))
PILE = os.path.join(HERE, "..", "examples", "us-bills-pile.pdf")
GOLD = json.load(open(os.path.join(HERE, "..", "examples", "us-bills-pile.json")))


def test_model_file():
    t = Trees()
    assert t.meta["n_features"] == len(FEATURE_NAMES) == 401
    assert t.feature_names == FEATURE_NAMES
    assert t.meta["n_trees"] == 300 and t.cut == 0.48


def test_example_pile_splits_at_the_gold_starts():
    docs = pagecleave.split(PILE, ocr="never")
    assert [d.first_page for d in docs] == GOLD["starts"]
    assert docs[-1].last_page == GOLD["pages"]
    assert docs[0].start_probability == 1.0
    assert sum(len(d.page_probabilities) for d in docs) == GOLD["pages"]


def test_text_only_marks_image_columns_missing():
    x = pile_features(["Page 1 of 2\nhello", "Page 2 of 2\nworld", "Dear Sir,\nnew letter"])
    assert x.shape == (2, 401)
    assert np.isnan(x[:, IMAGE_COLUMNS]).all()
    assert not np.isnan(np.delete(x[:, :369], IMAGE_COLUMNS, axis=1)).any()


def test_split_texts_edge_cases(recwarn):
    assert pagecleave.split_texts([]) == []
    one = pagecleave.split_texts(["only page"])
    assert [(d.first_page, d.last_page) for d in one] == [(1, 1)]
    docs = pagecleave.split_texts(["a", "b", "c"], cut=0.0)
    assert [d.first_page for d in docs] == [1, 2, 3]
    docs = pagecleave.split_texts(["a", "b", "c"], cut=1.01)
    assert [(d.first_page, d.last_page) for d in docs] == [(1, 3)]


def test_nan_goes_the_missing_way():
    t = Trees()
    x = np.full((1, 401), np.nan)
    assert np.isfinite(t.raw(x)).all()
