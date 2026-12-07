import numpy as np

from prisehat_green.core.render import render_heatmap, render_mask, render_overlay


def test_output_shapes() -> None:
    rgb = np.zeros((64, 80, 3), dtype=np.uint8)
    mask = np.zeros((64, 80), dtype=bool)
    mask[10:20, 10:20] = True
    assert render_overlay(rgb, mask).shape == rgb.shape
    assert render_mask(mask).shape == mask.shape
    heatmap = render_heatmap(np.linspace(-0.2, 0.8, 64*80).reshape(64, 80).astype(np.float32))
    assert heatmap.shape[:2] == (64, 80)
