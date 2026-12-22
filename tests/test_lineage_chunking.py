"""Regression tests for reviewer report R3-2 (SoftwareX, Nov 2026).

Before 0.1.4 the A10 matcher took value frequencies from each chunk of the searched
corpus but compared them with a bound based on the whole corpus, so its decision changed
with the chunk size, the row order and the length of the final chunk."""
import numpy as np
import pandas as pd
import pytest

from leakdepth import lineage
from leakdepth.lineage import _chunks, bits_from_counts, bits_matrix, canonicalise, corpus_value_counts, match_rows


def _permutation_table(n=1000, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({c: r.permutation(n) for c in "abcd"})


def _containment(rep):
    return [round(x["containment"], 6) for x in rep.results["containment"]]


@pytest.mark.parametrize("chunk", [1000, 100, 37, 7])
def test_identical_tables_independent_of_chunk_size(chunk):
    a = _permutation_table()
    rep = lineage(a, a.copy(), "A", "B", chunk=chunk, compare_matchers=False, baseline=False)
    assert _containment(rep) == [1.0, 1.0]
    assert rep.to_dict()["config"]["chunk"] == chunk
    assert rep.to_dict()["config"]["value_frequencies"] == "corpus"


def test_decision_independent_of_row_order():
    a = _permutation_table(seed=1)
    b = a.sample(frac=1.0, random_state=3).reset_index(drop=True)
    ref = _containment(lineage(a, a.copy(), "A", "B", chunk=150, compare_matchers=False, baseline=False))
    got = _containment(lineage(a, b, "A", "B", chunk=150, compare_matchers=False, baseline=False))
    assert got == ref


@pytest.mark.parametrize("where", ["head", "tail"])
def test_copies_in_short_final_chunk_are_found(where):
    r = np.random.default_rng(2)
    cols = list("abcdefgh")
    big = pd.DataFrame({c: r.integers(0, 1_000_000, 200_000) for c in cols})
    copies = pd.DataFrame({c: r.integers(0, 1_000_000, 10) for c in cols})
    ref = pd.concat([copies, big] if where == "head" else [big, copies], ignore_index=True)
    m = match_rows(copies, ref, cols, cols, ["num"] * 8, [None] * 8, info_margin=20.0)
    assert int(m["matched"].sum()) == 10


def test_iterable_of_chunks_equals_dataframe():
    r = np.random.default_rng(4)
    cols = list("abcdef")
    b = pd.DataFrame({c: r.integers(0, 5000, 3000) for c in cols})
    a = b.sample(300, random_state=0).reset_index(drop=True)
    args = (cols, cols, ["num"] * 6, [None] * 6)
    whole = match_rows(a, b, *args, info_margin=20.0, chunk=500)
    parts = match_rows(a, list(_chunks(b, 211)), *args, info_margin=20.0)
    assert np.array_equal(whole["matched"], parts["matched"])
    assert whole["info_needed"] == parts["info_needed"]


def test_corpus_counts_equal_single_pass_bits():
    r = np.random.default_rng(5)
    df = pd.DataFrame({"x": r.integers(0, 20, 500), "y": r.integers(0, 3, 500)})
    H = canonicalise(df, ["x", "y"], ["num", "num"], [0, 0]).col_hashes()
    counts, n = corpus_value_counts(list(_chunks(df, 64)), ["x", "y"], ["num", "num"], [0, 0])
    assert n == 500
    assert np.allclose(bits_from_counts(H, counts, n), bits_matrix(H))


@pytest.mark.parametrize("chunk", [10_000, 997, 50])
def test_exact_copies_found_despite_band_collisions(chunk):
    """Many rows share half their columns with the copies; exact copies must still be found."""
    r = np.random.default_rng(7)
    cols = list("abcdefgh")
    n = 10_000
    ref = pd.DataFrame({c: r.integers(0, 1_000_000, n) for c in cols})
    for c in "abcd":                                   # every row shares the same half of its columns
        ref[c] = int(ref[c].iloc[0])
    copies = ref.sample(25, random_state=1).reset_index(drop=True)
    shuffled = ref.sample(frac=1.0, random_state=2).reset_index(drop=True)
    m = match_rows(copies, shuffled, cols, cols, ["num"] * 8, [None] * 8, info_margin=20.0, chunk=chunk)
    assert int(m["matched"].sum()) == 25


def test_warn_message_keeps_similarity_provenance_distinction():
    import numpy as np
    import pandas as pd

    import leakdepth as L
    rng = np.random.default_rng(0)
    a = pd.DataFrame(rng.integers(0, 10**6, size=(300, 5)), columns=list("abcde"))
    rep = L.lineage(a, a.copy(), "A", "B", seed=0)
    msgs = [f.message for f in rep.findings if f.id == "lineage-containment" and f.severity != "INFO"]
    assert msgs and all("not established provenance" in m for m in msgs)
