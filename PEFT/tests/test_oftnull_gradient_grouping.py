from types import SimpleNamespace

import pytest
import torch

from PEFT.tuners.custom.oftnull import Linear as OFTNullLinear
from method.custom.oftnull.gradient_grouping import (
    cayley_skew_gradient,
    gradient_guided_partition,
    partition_score,
    refine_cross_block_swaps,
)
from method.custom.oftnull.integration import OftnullIntegration


def test_virtual_dense_cayley_gradient_matches_autograd_at_identity():
    torch.manual_seed(23)
    samples, input_dim, output_dim, null_dim = 7, 9, 5, 6
    inputs = torch.randn(samples, input_dim, dtype=torch.float64)
    basis = torch.linalg.qr(torch.randn(input_dim, null_dim, dtype=torch.float64)).Q
    weight = torch.randn(output_dim, input_dim, dtype=torch.float64)
    target = torch.randn(samples, output_dim, dtype=torch.float64)
    raw = torch.zeros(null_dim, null_dim, dtype=torch.float64, requires_grad=True)

    skew = 0.5 * (raw - raw.transpose(0, 1))
    eye_null = torch.eye(null_dim, dtype=torch.float64)
    small_rotation = torch.linalg.solve(eye_null + skew, eye_null - skew)
    rotation = (
        torch.eye(input_dim, dtype=torch.float64)
        + basis @ (small_rotation - eye_null) @ basis.transpose(0, 1)
    )
    output = inputs @ rotation @ weight.transpose(0, 1)
    loss = 0.5 * (output - target).square().sum()
    loss.backward()

    delta = output.detach() - target
    h = (inputs @ basis).transpose(0, 1) @ delta
    z = basis.transpose(0, 1) @ weight.transpose(0, 1)
    analytic = cayley_skew_gradient(h, z)

    # The repository parameterizes P as 0.5 * (raw - raw.T), so its raw
    # gradient is exactly -(G_S - G_S.T) at the identity.
    assert torch.allclose(raw.grad, -analytic, atol=1e-10, rtol=1e-10)


def test_accumulating_h_before_dense_materialization_is_equivalent():
    torch.manual_seed(27)
    h_batches = [torch.randn(6, 5, dtype=torch.float64) for _ in range(4)]
    z = torch.randn(6, 5, dtype=torch.float64)

    old_per_batch = sum(cayley_skew_gradient(h, z) for h in h_batches)
    new_once = cayley_skew_gradient(sum(h_batches), z)

    assert torch.allclose(old_per_batch, new_once, atol=1e-12, rtol=1e-12)


def test_gradient_grouping_recovers_disjoint_high_energy_blocks():
    affinity = torch.zeros(6, 6, dtype=torch.float64)
    expected_blocks = ({0, 3, 5}, {1, 2, 4})
    for block in expected_blocks:
        for left in block:
            for right in block:
                if left != right:
                    affinity[left, right] = 10.0 - abs(left - right) * 0.01

    result = gradient_guided_partition(
        affinity,
        block_size=3,
        restarts=4,
        candidate_topk=3,
        max_swaps=50,
        seed=7,
    )

    assert {frozenset(block) for block in result.blocks} == {
        frozenset(block) for block in expected_blocks
    }
    assert abs(result.retention - 1.0) < 1e-6
    assert torch.equal(torch.sort(result.order).values, torch.arange(6))


def test_default_swaps_improve_greedy_pairing_unless_disabled():
    # The best single edge scores 10, but the two disjoint alternatives sum to 17.
    affinity = torch.tensor([
        [0., 10., 9., 0.],
        [10., 0., 0., 8.],
        [9., 0., 0., 0.],
        [0., 8., 0., 0.],
    ])
    greedy = gradient_guided_partition(affinity, 2, restarts=1, max_swaps=0)
    refined = gradient_guided_partition(affinity, 2, restarts=1)
    assert greedy.score == 10
    assert refined.score == 17
    assert gradient_guided_partition(affinity, 2).score == 17


def test_cross_block_swap_strictly_improves_a_bad_partition():
    affinity = torch.zeros(6, 6, dtype=torch.float64)
    for block in ({0, 1, 2}, {3, 4, 5}):
        for left in block:
            for right in block:
                if left != right:
                    affinity[left, right] = 4.0
    initial = [[0, 1, 3], [2, 4, 5]]
    refined = refine_cross_block_swaps(affinity, initial, max_swaps=10)
    assert partition_score(affinity, refined) > partition_score(affinity, initial)
    assert {frozenset(block) for block in refined} == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }


def test_installed_order_matches_explicit_uq_rotation():
    torch.manual_seed(29)
    ambient_dim, null_dim, output_dim = 9, 6, 4
    basis = torch.linalg.qr(torch.randn(ambient_dim, null_dim)).Q
    layer = OFTNullLinear(
        torch.nn.Linear(ambient_dim, output_dim, bias=False),
        "default",
        r=2,
        null_space=basis,
    )
    order = torch.tensor([0, 3, 5, 1, 2, 4])
    layer.set_oftnull_permutation_order("default", order)
    layer.oft_null_r["default"].data.normal_()

    blocks = layer._block_transform_for_adapter("default")
    block_diagonal = torch.block_diag(*blocks.unbind())
    explicit = (
        torch.eye(ambient_dim)
        + basis[:, order]
        @ (block_diagonal - torch.eye(null_dim))
        @ basis[:, order].transpose(0, 1)
    )

    assert torch.equal(layer.oft_null_permutation_inverse["default"], order)
    assert torch.equal(layer.oft_null_permutation["default"], torch.argsort(order))
    assert torch.allclose(layer.get_delta_weight("default"), explicit, atol=1e-6, rtol=1e-6)


class _ProbeModel(torch.nn.Module):
    def __init__(self, null_dim=6):
        super().__init__()
        basis = torch.eye(8)[:, :null_dim]
        self.proj = OFTNullLinear(
            torch.nn.Linear(8, 4, bias=False),
            "default",
            r=2,
            null_space=basis,
            poet_random_permutation=False,
        )

    def forward(self, inputs):
        return self.proj(inputs)


class _ProbeTrainer:
    def __init__(self, model, batches):
        self.model = model
        self.model_wrapped = model
        self.deepspeed = None
        self.accelerator = None
        self._batches = batches
        self.compute_loss_calls = 0

    def get_train_dataloader(self):
        return self._batches

    @staticmethod
    def _prepare_inputs(batch):
        return batch

    def compute_loss(self, model, batch):
        self.compute_loss_calls += 1
        prediction = model(batch["inputs"])
        return 0.5 * (prediction - batch["targets"]).square().mean()


@pytest.mark.parametrize(
    "last_edge, accept",
    [(0.0, False), (0.125, True), (0.5, True), (None, False)],
    ids=["worse", "tie", "better", "zero-gradient"],
)
def test_probe_only_installs_a_non_degrading_order(last_edge, accept, capsys):
    model = _ProbeModel(null_dim=4)
    initial = torch.tensor([1, 3, 0, 2])
    model.proj.set_oftnull_permutation_order("default", initial)
    with torch.no_grad():
        model.proj.get_base_layer().weight.copy_(torch.eye(4, 8))

    # Identity inputs and weights make the skew gradient proportional to
    # edges - edges.T. The initial pairs score 65/64 and the greedy pairs
    # (0, 1), (2, 3) score 1 + last_edge**2 after normalization.
    edges = torch.zeros(4, 4)
    if last_edge is not None:
        edges[0, 1], edges[2, 3] = 1.0, last_edge
        edges[1, 3], edges[0, 2] = 0.875, 0.5
    trainer = _ProbeTrainer(model, [{"inputs": torch.eye(4, 8), "targets": -edges}])
    integration = OftnullIntegration(SimpleNamespace(
        oftnull_gradient_grouping_restarts=1,
        oftnull_gradient_grouping_max_swaps=0,
        oftnull_gradient_grouping_device="cpu",
    ))
    integration.prepare_before_training(model, context=None, trainer=trainer)

    expected = torch.arange(4) if accept else initial
    assert torch.equal(model.proj.oft_null_permutation_inverse["default"], expected)
    assert torch.equal(model.proj.oft_null_permutation["default"], expected.argsort())
    log = capsys.readouterr().out
    assert f"layers=1 guided={int(accept)}" in log
    assert ("selection=gradient_restart_0" if accept else "selection=initial_fallback") in log
    if not accept:
        retained = 0.0 if last_edge is None else 65 / 129
        assert f"retained={retained:.2%} initial={retained:.2%}" in log


def test_task_zero_matches_explicit_identity_and_accumulates_two_probe_batches():
    torch.manual_seed(42)
    batch = [{"inputs": torch.randn(4, 8), "targets": torch.randn(4, 4)} for _ in range(40)]
    orders = []
    layer = torch.nn.Linear(8, 4, bias=False)
    for basis in (None, torch.eye(8)):
        model = _ProbeModel()
        model.proj = OFTNullLinear(layer, "default", r=2, null_space=basis,
                                   poet_random_permutation=False)
        config = SimpleNamespace(cur_task=0, oftnull_gradient_probe_batches=-1,
            oftnull_gradient_probe_fraction=.05, oftnull_gradient_grouping_restarts=1,
            oftnull_gradient_grouping_candidate_topk=1, oftnull_gradient_grouping_max_swaps=0)
        integration = OftnullIntegration(config)
        trainer = _ProbeTrainer(model, batch)
        integration.prepare_before_training(model, context=None, trainer=trainer)
        integration.prepare_before_training(model, context=None, trainer=trainer)
        assert trainer.compute_loss_calls == 2
        assert not any(p.grad is not None for p in model.parameters())
        assert not model.proj.oft_null_r["default"].count_nonzero()
        orders.append(model.proj.oft_null_permutation_inverse["default"].detach().clone())
    assert torch.equal(*orders)
    assert not torch.equal(orders[0], torch.arange(8))
    assert torch.equal(orders[0].sort().values, torch.arange(8))


def test_full_history_still_uses_gradient_grouping():
    from PEFT.tuners.custom.oftnull import OFTNullConfig, OFTNullModel

    torch.manual_seed(42)
    data = [{"inputs": torch.randn(4, 8), "targets": torch.randn(4, 4)}]
    cfg = OFTNullConfig(r=2, target_modules=["proj"], task_index=1,
                        null_thres=.2, null_space_device="cpu")
    # Both modalities reach 20% energy only in their last direction.
    cfg.visual_covs = {"proj": torch.diag(torch.tensor([1.] * 7 + [100.]))}
    cfg.text_covs = {"proj": cfg.visual_covs["proj"].clone()}
    base = torch.nn.Sequential()
    base.add_module("proj", torch.nn.Linear(8, 4, bias=False))
    model = OFTNullModel(base, {"default": cfg}, "default")
    assert base.proj.null_space_default is None
    assert base.proj.full_history_space["default"]
    reference = _ProbeModel()
    reference.proj = OFTNullLinear(base.proj.get_base_layer(), "default", r=2, null_space=torch.eye(8))
    orders = []
    for net in [reference, model]:
        args = SimpleNamespace(cur_task=1, oftnull_gradient_probe_batches=1,
                               oftnull_gradient_grouping_restarts=1,
                               oftnull_gradient_grouping_max_swaps=0)
        integration = OftnullIntegration(args)
        integration.prepare_before_training(net, context=None, trainer=_ProbeTrainer(net, data))
        orders.append(net.proj.oft_null_permutation_inverse["default"].detach().clone())
        assert net.proj.oft_null_r["default"].grad is None
    assert torch.equal(*orders)
    assert not torch.equal(orders[0], torch.arange(8))


def test_unresolved_history_is_still_rejected():
    from PEFT.tuners.custom.oftnull import OFTNullConfig, OFTNullModel

    cfg = OFTNullConfig(r=2, target_modules=["proj"], task_index=1)
    base = torch.nn.Sequential()
    base.add_module("proj", torch.nn.Linear(8, 4, bias=False))
    model = OFTNullModel(base, {"default": cfg}, "default")
    with pytest.raises(RuntimeError, match="Missing historical basis"):
        OftnullIntegration(SimpleNamespace(cur_task=1))._gradient_probe_specs(model)


def test_zero2_probe_discards_nonboundary_gradient_partitions():
    optimizer = SimpleNamespace(all_grad_tensors={0: [torch.ones(2)]},
                                averaged_gradients={0: [torch.ones(2)]})
    engine = SimpleNamespace(zero_grad=lambda: None, optimizer=optimizer)
    OftnullIntegration._probe_zero_grad(None, SimpleNamespace(deepspeed=engine))
    assert not optimizer.all_grad_tensors and not optimizer.averaged_gradients


def test_greedy_growth_selects_largest_remaining_gain():
    torch.manual_seed(17)
    a = torch.rand(24, 24)
    a = (a + a.T).fill_diagonal_(0.)
    groups = gradient_guided_partition(a, 6, restarts=1, candidate_topk=1, max_swaps=0).blocks
    remaining = set(range(24))
    for group in groups[:-1]:
        assert a[group[0], group[1]] == a[list(remaining)][:, list(remaining)].max()
        remaining.difference_update(group[:2])
        for i in range(2, 6):
            assert group[i] == max(remaining, key=lambda k: a[k, group[:i]].sum().item())
            remaining.remove(group[i])
    assert set(groups[-1]) == remaining


def test_pretraining_probe_installs_and_freezes_a_valid_permutation():
    torch.manual_seed(31)
    model = _ProbeModel()
    batches = [
        {"inputs": torch.randn(3, 8), "targets": torch.randn(3, 4)},
        {"inputs": torch.randn(2, 8), "targets": torch.randn(2, 4)},
    ]
    config = SimpleNamespace(
        oftnull_gradient_probe_batches=2,
        oftnull_gradient_probe_max_dimension=0,
        oftnull_gradient_grouping_restarts=3,
        oftnull_gradient_grouping_candidate_topk=2,
        oftnull_gradient_grouping_max_swaps=20,
        oftnull_gradient_grouping_seed=5,
    )
    integration = OftnullIntegration(config)
    trainer = _ProbeTrainer(model, batches)

    integration.prepare_before_training(
        model,
        context=SimpleNamespace(),
        trainer=trainer,
    )
    order = model.proj.oft_null_permutation_inverse["default"].detach().clone()

    assert integration._gradient_permutation_prepared
    assert torch.equal(torch.sort(order).values, torch.arange(6))
    assert model.proj.oft_null_r["default"].grad is None

    # The preparation hook is one-shot and must not change Q when called again.
    integration.prepare_before_training(
        model,
        context=SimpleNamespace(),
        trainer=trainer,
    )
    assert torch.equal(model.proj.oft_null_permutation_inverse["default"], order)


def test_negative_probe_batch_limit_consumes_complete_train_loader():
    torch.manual_seed(37)
    model = _ProbeModel()
    batches = [
        {"inputs": torch.randn(size, 8), "targets": torch.randn(size, 4)}
        for size in (3, 2, 4)
    ]
    config = SimpleNamespace(
        oftnull_gradient_probe_batches=-1,
        oftnull_gradient_probe_max_dimension=0,
        oftnull_gradient_grouping_restarts=1,
        oftnull_gradient_grouping_candidate_topk=1,
        oftnull_gradient_grouping_max_swaps=0,
        oftnull_gradient_grouping_seed=7,
    )
    integration = OftnullIntegration(config)
    trainer = _ProbeTrainer(model, batches)

    integration.prepare_before_training(
        model,
        context=SimpleNamespace(),
        trainer=trainer,
    )

    assert trainer.compute_loss_calls == len(batches)
    assert integration._gradient_permutation_prepared


def test_probe_fraction_uses_ceiling_of_loader_length():
    torch.manual_seed(41)
    model = _ProbeModel()
    batches = [
        {"inputs": torch.randn(2, 8), "targets": torch.randn(2, 4)}
        for _ in range(5)
    ]
    config = SimpleNamespace(
        oftnull_gradient_probe_batches=-1,
        oftnull_gradient_probe_fraction=0.1,
        oftnull_gradient_probe_max_dimension=0,
        oftnull_gradient_grouping_restarts=1,
        oftnull_gradient_grouping_candidate_topk=1,
        oftnull_gradient_grouping_max_swaps=0,
        oftnull_gradient_grouping_seed=11,
    )
    integration = OftnullIntegration(config)
    trainer = _ProbeTrainer(model, batches)

    integration.prepare_before_training(
        model,
        context=SimpleNamespace(),
        trainer=trainer,
    )

    assert trainer.compute_loss_calls == 1


def test_historical_covariance_sources_are_released_after_basis_construction():
    config = SimpleNamespace(
        visual_covs={"a": torch.zeros(3, 4, dtype=torch.bfloat16)},
        visual_nums={"a": torch.zeros(1, dtype=torch.float32)},
        text_covs={"b": torch.zeros(5, 6, dtype=torch.float32)},
        text_nums={"b": torch.zeros(1, dtype=torch.int64)},
    )

    released = OftnullIntegration._release_historical_covariance_sources(config)

    expected = 3 * 4 * 2 + 4 + 5 * 6 * 4 + 8
    assert released == expected
    assert config.visual_covs is None
    assert config.visual_nums is None
    assert config.text_covs is None
    assert config.text_nums is None


def test_probe_micro_batch_split_preserves_batched_and_shared_values():
    shared = object()
    batch = {
        "input_ids": torch.arange(20).reshape(5, 4),
        "labels": torch.arange(15).reshape(5, 3),
        "images": [f"image-{index}" for index in range(5)],
        "metadata": shared,
    }

    chunks = OftnullIntegration._split_probe_batch(batch, 2)

    assert [chunk["input_ids"].shape[0] for chunk in chunks] == [2, 2, 1]
    assert [image for chunk in chunks for image in chunk["images"]] == batch["images"]
    assert torch.equal(torch.cat([chunk["labels"] for chunk in chunks]), batch["labels"])
    assert all(chunk["metadata"] is shared for chunk in chunks)


def test_probe_micro_batch_split_preserves_qwen_packed_image_boundaries():
    # Mixed text-only/multi-image samples and unequal image resolutions.
    grids = torch.tensor([[1, 2, 2], [1, 2, 3], [1, 3, 4], [1, 2, 4]])
    pixels = torch.arange(30 * 3).reshape(30, 3)
    batch = {
        "input_ids": torch.arange(20).reshape(5, 4),
        "labels": torch.arange(20).reshape(5, 4),
        "images": torch.randn(5, 3, 2, 2),
        "cl_raw_example": [
            {"image": "a"}, {}, {"image": ["b", "c"]},
            {"image": "d"}, {"image": []},
        ],
        "pixel_values": pixels,
        "image_grid_thw": grids,
        "pixel_values_videos": None,
        "video_grid_thw": None,
    }
    chunks = OftnullIntegration._split_probe_batch(batch, 2)
    assert [chunk["pixel_values"].shape[0] for chunk in chunks] == [4, 26, 0]
    assert [chunk["image_grid_thw"].shape[0] for chunk in chunks] == [1, 3, 0]
    assert torch.equal(torch.cat([chunk["pixel_values"] for chunk in chunks]), pixels)
    assert torch.equal(torch.cat([chunk["image_grid_thw"] for chunk in chunks]), grids)
    for chunk in chunks:
        assert chunk["pixel_values"].shape[0] == chunk["image_grid_thw"].prod(-1).sum().item()
    assert chunks[-1]["pixel_values_videos"] is None


def test_probe_micro_batch_split_packed_images_with_one_image_per_sample():
    batch = {
        "input_ids": torch.zeros(3, 4, dtype=torch.long),
        "pixel_values": torch.arange(36).reshape(12, 3),
        "image_grid_thw": torch.tensor([[1, 2, 2]] * 3),
    }
    chunks = OftnullIntegration._split_probe_batch(batch, 2)
    assert [chunk["pixel_values"].shape[0] for chunk in chunks] == [8, 4]
    assert torch.equal(chunks[1]["pixel_values"], batch["pixel_values"][8:])
