import torch

from ensemble_eval import simplify_comment_tail
from tagger_v2 import LinearChainCRF


def test_crf_marginals_sum_to_one_and_viterbi_matches_lengths() -> None:
    torch.manual_seed(42)
    crf = LinearChainCRF(5)
    crf.transitions.data.normal_(0, 0.5)
    crf.start_transitions.data.normal_(0, 0.5)
    crf.end_transitions.data.normal_(0, 0.5)

    emissions = torch.randn(3, 8, 5, requires_grad=True)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    tags = torch.randint(0, 5, (3, 8))

    loss = crf.neg_log_likelihood(emissions, tags, mask)
    assert float(loss.item()) >= 0.0
    loss.backward()
    assert emissions.grad is not None

    marginals = crf.marginals(emissions.detach(), mask).exp()
    for b, expected_len in enumerate((8, 5, 2)):
        sums = marginals[b, :expected_len].sum(dim=-1)
        assert torch.allclose(sums, torch.ones(expected_len), atol=1e-5)

    paths = crf.viterbi_decode(emissions.detach(), mask)
    assert [len(p) for p in paths] == [8, 5, 2]


def test_simplify_comment_tail_only_collapses_trailing_cited_chains() -> None:
    # Real multi-chain entry with a trailing cited chain inside collector comment
    labels = [
        "chain", "link", "matn", "matn",
        "chain", "formula", "matn",
        "comment", "chain", "chain", "comment",
    ]
    out = simplify_comment_tail(labels)
    assert out == [
        "chain", "link", "matn", "matn",
        "chain", "formula", "matn",
        "comment", "comment", "comment", "comment",
    ]
    # Zero matn indices changed
    assert [i for i, l in enumerate(labels) if l == "matn"] == [
        i for i, l in enumerate(out) if l == "matn"
    ]
