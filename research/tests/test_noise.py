import torch

from pixelbudget.config import load_config
from pixelbudget.noise import noisy
from pixelbudget.train import fit_learned_scores, train_classifier


def _data():
    g = torch.Generator().manual_seed(0)
    return torch.rand(200, 16, generator=g), torch.randint(0, 3, (200,), generator=g)


def _cfg():
    return load_config("config.yaml").with_updates(hidden=8, epochs=2, learned_epochs=2, batch_size=32)


def _weights(model):
    return torch.cat([p.flatten() for p in model.parameters()])


def test_sigma_zero_is_identical_to_noise_free_training() -> None:
    x, y = _data()
    mask = torch.ones(16)
    assert torch.equal(_weights(train_classifier(x, y, mask, _cfg(), 0)),
                       _weights(train_classifier(x, y, mask, _cfg(), 0, sigma=0.0)))
    assert torch.equal(fit_learned_scores(x, y, 4, _cfg(), 0), fit_learned_scores(x, y, 4, _cfg(), 0, sigma=0.0))


def test_dropped_pixels_get_no_noise_in_training() -> None:
    x, y = _data()
    mask = torch.zeros(16)
    mask[:4] = 1
    x2 = x.clone()
    x2[:, 4:] = 123.0  # anything in a dropped pixel must not matter, with or without noise
    a = train_classifier(x, y, mask, _cfg(), 0, sigma=0.3)
    b = train_classifier(x2, y, mask, _cfg(), 0, sigma=0.3)
    assert torch.equal(_weights(a), _weights(b))


def test_noise_is_reproducible_and_has_the_requested_scale() -> None:
    x = torch.zeros(2000, 50)
    assert torch.equal(noisy(x, 0.3, 1), noisy(x, 0.3, 1))
    assert not torch.equal(noisy(x, 0.3, 1), noisy(x, 0.3, 2))
    assert abs(noisy(x, 0.3, 1).std().item() - 0.3) < 0.005
    assert torch.equal(noisy(x, 0.0, 1), x)
