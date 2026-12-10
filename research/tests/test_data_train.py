import torch

from pixelbudget.config import load_config
from pixelbudget.data import make_split, split_indices, count_content_overlap
from pixelbudget.masks import topk_mask
from pixelbudget.models import MaskedMLP
from pixelbudget.train import fit_learned_scores, temperature, train_classifier


def _tiny_data(n: int = 300, d: int = 16):
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.rand(n, d, generator=g) * 0.1
    x[torch.arange(n), y] += 1.0  # pixel i carries class i
    return x, y


def _cfg(**kw):
    return load_config("config.yaml").with_updates(hidden=8, epochs=5, learned_epochs=5, batch_size=32, **kw)


def test_split_has_no_leakage_and_covers_everything() -> None:
    tr, va = split_indices(1000, 100, seed=5)
    assert len(tr) == 900 and len(va) == 100
    assert set(tr.tolist()).isdisjoint(va.tolist())
    assert set(tr.tolist()) | set(va.tolist()) == set(range(1000))


def test_split_is_reproducible_and_seed_dependent() -> None:
    a, _ = split_indices(500, 50, 1)
    b, _ = split_indices(500, 50, 1)
    c, _ = split_indices(500, 50, 2)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_make_split_shapes() -> None:
    x, y = _tiny_data()
    s = make_split(x, y, 50, 0)
    assert s.x_train.shape[0] == 250 and s.x_val.shape[0] == 50
    assert torch.equal(s.x_val, x[s.val_idx])


def test_content_overlap_detection() -> None:
    x, _ = _tiny_data()
    assert count_content_overlap(x[:100], x[200:]) == 0
    assert count_content_overlap(x[:100], x[50:150]) == 50


def test_temperature_schedule_endpoints() -> None:
    assert temperature(0, 10, 1.0, 0.05) == 1.0
    assert abs(temperature(9, 10, 1.0, 0.05) - 0.05) < 1e-9


def test_learned_scores_find_informative_pixels_on_synthetic_data() -> None:
    x, y = _tiny_data()
    cfg = _cfg(penalty=1.0, temp_start=1.0, temp_end=0.1, score_lr=0.1, lr=0.01)
    scores = fit_learned_scores(x, y, k=3, cfg=cfg, seed=0)
    mask = topk_mask(scores, 3)
    assert mask.sum().item() == 3
    assert mask[:3].sum().item() >= 2  # the 3 informative pixels (0, 1, 2) are mostly kept


def test_masked_classifier_ignores_masked_pixels() -> None:
    x, y = _tiny_data()
    mask = topk_mask(torch.arange(16.0), 5)
    model = train_classifier(x, y, mask, _cfg(lr=0.01), seed=0)
    wrapped = MaskedMLP(model, mask)
    x2 = x.clone()
    x2[:, mask == 0] = 99.0
    assert torch.allclose(wrapped(x), wrapped(x2))


def test_run_grid_smoke_on_synthetic_data(tmp_path) -> None:
    from pixelbudget.run import run_grid, write_outputs
    from pixelbudget.masks import budget_to_k  # noqa: F401

    g = torch.Generator().manual_seed(1)
    n = 784
    y = torch.randint(0, 10, (400,), generator=g)
    x = torch.rand(400, n, generator=g) * 0.1
    x[torch.arange(400), y * 70] += 1.0
    split = make_split(x, y, 80, 0)
    cfg = _cfg(lr=0.01, score_lr=0.1, temp_end=0.1)
    res = run_grid(cfg, split, seeds=[0, 1], budgets=[5, 100], log=False)
    assert len(res["records"]) == 2 * 2 * 6
    for (s, b, sd), m in res["masks"].items():
        assert int(m.sum()) == budget_to_k(b)
    write_outputs(tmp_path, cfg, res, split, None, None, False, None, False)
    for name in ("results.csv", "results.json", "accuracy_vs_budget.png", "learned_masks.png", "masks.npz"):
        assert (tmp_path / name).exists()


def test_shuffle_train_labels_keeps_validation_labels_and_is_a_permutation() -> None:
    from pixelbudget.data import shuffle_train_labels

    x, y = _tiny_data()
    s = make_split(x, y, 50, 0)
    sh = shuffle_train_labels(s, seed=3)
    assert torch.equal(sh.y_val, s.y_val) and torch.equal(sh.x_train, s.x_train)
    assert not torch.equal(sh.y_train, s.y_train)
    assert torch.equal(sh.y_train.sort().values, s.y_train.sort().values)
    assert torch.equal(shuffle_train_labels(s, 3).y_train, sh.y_train)


def test_shuffle_val_labels_only_touches_validation() -> None:
    from pixelbudget.data import shuffle_train_labels, shuffle_val_labels

    x, y = _tiny_data()
    s = make_split(x, y, 80, 0)
    sv = shuffle_val_labels(s, seed=5)
    assert torch.equal(sv.y_train, s.y_train) and not torch.equal(sv.y_val, s.y_val)
    assert torch.equal(sv.y_val.sort().values, s.y_val.sort().values)
    both = shuffle_val_labels(shuffle_train_labels(s, 1), 2)
    assert not torch.equal(both.y_train, s.y_train) and not torch.equal(both.y_val, s.y_val)


def test_shuffle_control_v2_smoke_and_val_labels_do_not_change_test_accuracy() -> None:
    from pixelbudget.experiments import shuffle_control_v2

    g = torch.Generator().manual_seed(1)
    y = torch.randint(0, 10, (300,), generator=g)
    x = torch.rand(300, 784, generator=g) * 0.1
    x[torch.arange(300), y * 70] += 1.0
    split = make_split(x, y, 60, 0)
    ty = torch.randint(0, 10, (100,), generator=g)
    tx = torch.rand(100, 784, generator=g)
    cfg = _cfg(shuffle_seeds=2, shuffle_budgets_percent=[5], lr=0.01, score_lr=0.1, temp_end=0.1)
    a = shuffle_control_v2(cfg, split, (tx, ty), shuffle_val=False)
    b = shuffle_control_v2(cfg, split, (tx, ty), shuffle_val=True)
    assert len(a["records"]) == 2 * 1 * 3
    assert [r["test_acc"] for r in a["records"]] == [r["test_acc"] for r in b["records"]]
    r = a["records"][0]
    assert abs(sum(r["pred_fraction"]) - 1.0) < 1e-5 and len(r["per_class_acc"]) == 10
