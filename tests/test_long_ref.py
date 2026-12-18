"""A ref longer than the window can be lined up with is skipped, not scored.

No model or reference needed: the annotator and ensemble are stand-ins, since
what is tested is which records reach the alignment and that it holds there.
"""
import logging
from collections import namedtuple

import numpy as np
import pytest

from fastspliceai import get_delta_scores
from fastspliceai.engine import CONTEXT

Record = namedtuple("Record", "chrom pos ref alts")
DIST = 50
WID = CONTEXT + 2 * DIST + 1


class FakeAnnotator:
    genes = ["GENE"]
    strands = ["+"]

    def __init__(self):
        rng = np.random.default_rng(0)
        self.seq = "".join(rng.choice(list("ACGT"), WID))

    def transcripts(self, chrom, pos):
        return [0]

    def sequence(self, chrom, start, end):
        return self.seq

    def dist_to_boundaries(self, i, pos):
        return (-20000, 20000, 0)

    def ref(self, n):
        return self.seq[WID // 2 : WID // 2 + n]


class FakeEnsemble:
    calls = 0

    def predict(self, x):
        self.calls += 1
        rng = np.random.default_rng(x.shape[2])
        return rng.random((1, 3, x.shape[2] - CONTEXT)).astype(np.float32)


@pytest.mark.parametrize("alt", ["TCA", "first"])
@pytest.mark.parametrize("ref_len", [2, DIST, DIST + 1])
def test_ref_up_to_the_window_plus_one_is_scored(ref_len, alt):
    ann = FakeAnnotator()
    ref = ann.ref(ref_len)
    alt = ref[0] if alt == "first" else alt
    scores = get_delta_scores(Record("1", 1000, ref, [alt]), ann, FakeEnsemble(), dist_var=DIST)
    assert len(scores) == 1 and scores[0].startswith(alt + "|GENE|")


@pytest.mark.parametrize("alt", ["TCA", "first"])
@pytest.mark.parametrize("ref_len", [DIST + 2, DIST + 4, 2 * DIST, 2 * DIST + 1])
def test_longer_ref_is_skipped_with_a_warning(ref_len, alt, caplog):
    """DIST + 2 and + 3 with a delins raised a broadcast error, DIST + 4 on a
    zero-size array error; a deletion scored with zeros next to the variant."""
    ann = FakeAnnotator()
    ref = ann.ref(ref_len)
    alt = ref[0] if alt == "first" else alt
    ensemble = FakeEnsemble()
    with caplog.at_level(logging.WARNING, logger="fastspliceai.score"):
        scores = get_delta_scores(Record("1", 1000, ref, [alt]), ann, ensemble, dist_var=DIST)
    assert scores == []
    assert ensemble.calls == 0
    assert "too long" in caplog.text
    # the message names the variant without printing the whole ref
    assert ref not in caplog.text
