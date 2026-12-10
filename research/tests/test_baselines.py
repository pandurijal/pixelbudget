import torch

from pixelbudget.masks import anova_f_scores, topk_mask, variance_scores


def _data():
    g = torch.Generator().manual_seed(0)
    n, d = 400, 12
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.rand(n, d, generator=g) * 0.05
    x[:, 0] = 0.0                      # constant pixel
    x[:, 1] = 0.5                      # constant, non-zero
    x[torch.arange(n), 2 + y] += 1.0   # pixels 2,3,4 are class-informative
    x[:, 5] += 5.0 * torch.rand(n, generator=g)  # high variance, unrelated to the label
    return x, y


def test_variance_scores_match_manual() -> None:
    x, _ = _data()
    assert torch.allclose(variance_scores(x), x.var(0, unbiased=True))
    assert variance_scores(x)[0] == 0 and variance_scores(x)[1] < 1e-12


def test_variance_topk_prefers_high_variance_pixel() -> None:
    x, _ = _data()
    m = topk_mask(variance_scores(x), 1)
    assert m[5] == 1.0


def test_anova_prefers_informative_pixels_over_noisy_high_variance_pixel() -> None:
    x, y = _data()
    f = anova_f_scores(x, y, n_classes=3)
    assert set(torch.topk(f, 3).indices.tolist()) == {2, 3, 4}
    assert f[5] < f[2]


def test_anova_constant_pixels_score_zero_and_finite() -> None:
    x, y = _data()
    f = anova_f_scores(x, y, n_classes=3)
    assert f[0] == 0 and f[1] == 0 and torch.isfinite(f).all()


def test_anova_equals_t_squared_for_two_classes() -> None:
    g = torch.Generator().manual_seed(3)
    x = torch.randn(200, 4, generator=g)
    y = (torch.rand(200, generator=g) > 0.4).long()
    a, b = x[y == 0], x[y == 1]
    na, nb = len(a), len(b)
    sp = (((a - a.mean(0)) ** 2).sum(0) + ((b - b.mean(0)) ** 2).sum(0)) / (na + nb - 2)
    t = (a.mean(0) - b.mean(0)) / torch.sqrt(sp * (1 / na + 1 / nb))
    assert torch.allclose(anova_f_scores(x, y, 2), t**2, rtol=1e-3)


def test_baseline_masks_keep_exactly_k() -> None:
    x, y = _data()
    for k in (1, 4, 12):
        assert topk_mask(variance_scores(x), k).sum() == k
        assert topk_mask(anova_f_scores(x, y, 3), k).sum() == k
