import torch

from pixelbudget.l1 import l1_masks


def _data():
    g = torch.Generator().manual_seed(0)
    n, d = 600, 20
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.rand(n, d, generator=g) * 0.05
    x[:, 0] = 0.0
    x[torch.arange(n), 1 + y] += 1.0  # pixels 1,2,3 carry the class
    return x, y


def test_l1_masks_exact_k_and_prefers_informative_pixels() -> None:
    x, y = _data()
    ms = l1_masks(x, y, [1, 3, 6], n_classes=3, iters=100)
    assert [int(ms[k].sum()) for k in (1, 3, 6)] == [1, 3, 6]
    assert ms[3][1:4].sum() == 3  # exactly the informative pixels
    assert ms[6][1:4].sum() == 3  # informative pixels stay in; extra picks are tie-broken arbitrarily
    assert ms[1].sum() == 1 and ms[1][1:4].sum() == 1


def test_l1_is_deterministic() -> None:
    x, y = _data()
    a = l1_masks(x, y, [3], n_classes=3, iters=50)[3]
    b = l1_masks(x, y, [3], n_classes=3, iters=50)[3]
    assert torch.equal(a, b)


def test_l1_k_larger_than_reachable_still_exact() -> None:
    x, y = _data()
    m = l1_masks(x, y, [20], n_classes=3, iters=20)[20]
    assert m.sum() == 20
