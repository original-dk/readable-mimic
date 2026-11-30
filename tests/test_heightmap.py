"""Static atlas accuracy, boundary semantics, mirror identity and policy gradients."""
import numpy as np
import pytest
import torch

from readable_mimic.heightmap import StaticHeightMaps
from readable_mimic.terrain import height_at, height_scan, mirror_boxes


def boxes():
    angle = .37
    return [(0., 0., .15, np.cos(angle / 2), 0., 0., np.sin(angle / 2), 1.2, .6, .3),
            (.12, -.08, .4, 1., 0., 0., 0., .2, .2, .8)]


def test_nearest_lookup_matches_geometry_at_sample_nodes_and_outside_is_ground():
    atlas = StaticHeightMaps([boxes(), []], "cpu", resolution=.01)
    torch.manual_seed(31)
    points = torch.rand(2, 3000, 2) * 2 - 1
    context = torch.tensor([0, 1])
    actual = atlas.height_at(points, context)
    origin = atlas.origins[context]
    snapped = torch.floor((points - origin[:, None]) / .01 + .5) * .01 + origin[:, None]
    expected = height_at(snapped[:1], torch.tensor(boxes(), dtype=torch.float32))
    # Float-roundoff at exact box edges is excluded; nearest-node quantization is explicit.
    uncertain = (snapped[0, :, 0].abs() - .22).abs() < 1e-6
    uncertain |= (snapped[0, :, 0] - .02).abs() < 1e-6
    uncertain |= (snapped[0, :, 1] - .02).abs() < 1e-6
    uncertain |= (snapped[0, :, 1] + .18).abs() < 1e-6
    torch.testing.assert_close(actual[0, ~uncertain], expected[0, ~uncertain])
    assert not actual[1].any()
    assert set(actual.unique().tolist()) <= {0., float(torch.tensor(.3)), float(torch.tensor(.8))}
    far = torch.tensor([[[1e6, 1e6], [-1e6, 0.]], [[0., 0.], [30., 30.]]])
    assert not atlas.height_at(far, context).any()


def test_atlas_mirror_and_root_height_gradient_compile():
    atlas = StaticHeightMaps([boxes()], "cpu", resolution=.01)
    p = torch.tensor([[.03, .07, .9]], requires_grad=True)
    rotation = torch.eye(3)[None]
    scan = atlas.scan((p, rotation), torch.tensor([0]), (9, 7))
    scan.sum().backward()
    torch.testing.assert_close(p.grad, torch.tensor([[0., 0., -63.]]))
    reflected = p.detach() * torch.tensor([1., -1., 1.])
    actual = atlas.scan((reflected, rotation), torch.tensor([-1]), (9, 7))
    original = scan.detach().reshape(1, 9, 7).flip(-1).reshape(1, 63)
    torch.testing.assert_close(actual, original)
    exact_mirrored = height_scan((reflected, rotation), mirror_boxes(torch.tensor(boxes(), dtype=torch.float32)), (9, 7))
    # These particular probes avoid box boundaries by more than half a cell.
    torch.testing.assert_close(actual, exact_mirrored)
    compiled = torch.compile(atlas.scan, backend="aot_eager", fullgraph=True)
    q = p.detach().clone().requires_grad_(True)
    result = compiled((q, rotation), torch.tensor([0]), (9, 7))
    torch.testing.assert_close(result, scan.detach())
    result.sum().backward()
    torch.testing.assert_close(q.grad, p.grad)


def test_map_storage_is_shared_and_cell_budget_is_checked_before_allocation():
    one = StaticHeightMaps([boxes()], "cpu")
    repeated = StaticHeightMaps([boxes(), boxes(), boxes()], "cpu")
    assert repeated.num_unique == 1
    assert repeated.values.numel() == one.values.numel()
    with pytest.raises(ValueError, match="budget|exceed"):
        StaticHeightMaps([boxes()], "cpu", resolution=.0001, max_cells=100)
