import pytest
import torch

from pixelbudget.masks import budget_to_k, random_mask, topk_mask, uniform_mask


@pytest.mark.parametrize("k", [1, 7, 16, 39, 100])
def test_random_mask_keeps_exactly_k(k: int) -> None:
    m = random_mask(k, 28 * 28, seed=3)
    assert m.sum().item() == k and set(m.unique().tolist()) <= {0.0, 1.0}


def test_random_mask_depends_on_seed_and_is_reproducible() -> None:
    assert torch.equal(random_mask(20, 784, 1), random_mask(20, 784, 1))
    assert not torch.equal(random_mask(20, 784, 1), random_mask(20, 784, 2))


@pytest.mark.parametrize("k", [1, 2, 8, 16, 39, 78, 196, 783, 784])
def test_uniform_mask_keeps_exactly_k(k: int) -> None:
    assert uniform_mask(k).sum().item() == k


def test_uniform_mask_is_regular_for_perfect_grid() -> None:
    m = uniform_mask(16, 28, 28).view(28, 28)
    ys = torch.nonzero(m.sum(1)).flatten().tolist()
    xs = torch.nonzero(m.sum(0)).flatten().tolist()
    assert len(ys) == 4 and len(xs) == 4
    # every kept row has the same kept columns, and spacing is even (7 pixels apart)
    assert {b - a for a, b in zip(ys, ys[1:])} == {7}
    assert {b - a for a, b in zip(xs, xs[1:])} == {7}
    assert int(m.sum()) == len(ys) * len(xs)


def test_uniform_mask_small_image_regular() -> None:
    m = uniform_mask(4, 8, 8).view(8, 8)
    assert torch.nonzero(m).tolist() == [[2, 2], [2, 6], [6, 2], [6, 6]]


def test_budget_100_percent_keeps_everything() -> None:
    k = budget_to_k(100)
    assert k == 784
    assert random_mask(k, 784, 0).all() and uniform_mask(k).all()
    assert topk_mask(torch.randn(784), k).all()


def test_budget_to_k_values() -> None:
    assert [budget_to_k(p) for p in (1, 2, 5, 10, 25, 100)] == [8, 16, 39, 78, 196, 784]


def test_topk_mask_selects_highest_scores() -> None:
    scores = torch.tensor([0.1, 5.0, -2.0, 3.0, 4.0, 0.0])
    m = topk_mask(scores, 3)
    assert m.tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]


def test_topk_mask_exact_k_with_ties() -> None:
    m = topk_mask(torch.zeros(10), 4)
    assert m.sum().item() == 4
    assert m.tolist() == [1.0] * 4 + [0.0] * 6  # lowest index wins ties
