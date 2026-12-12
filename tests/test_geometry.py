import pytest

from meshtherm.geometry import column_section, load_preset

UM = 1e-6


@pytest.fixture
def fyrillas():
    p = load_preset("fyrillas2025")
    return column_section(6, heated=[3], **p["geometry"])


def test_fyrillas_preset_geometry(fyrillas):
    cs = fyrillas
    assert cs.height == pytest.approx(300 * UM, abs=1e-12)
    oxide_top = cs.layers[0][1] + cs.layers[1][1]
    assert oxide_top == pytest.approx(250 * UM, abs=1e-12)
    assert len(cs.waveguides) == 6
    core = cs.rects[cs.waveguides[3]]
    assert (core.y0, core.y1) == pytest.approx((246.55 * UM, 246.70 * UM), abs=1e-12)
    assert core.x1 - core.x0 == pytest.approx(0.8 * UM, abs=1e-12)
    strips = [cs.rects[i] for i in cs.heaters[0]]
    assert all(s.y0 == pytest.approx(248.40 * UM, abs=1e-12) for s in strips)
    assert all(s.y1 == pytest.approx(248.80 * UM, abs=1e-12) for s in strips)
    trenches = [r for r in cs.rects if r.material == "air"]
    assert len(trenches) == 5
    assert all(t.y0 == pytest.approx(50 * UM, abs=1e-12) for t in trenches)
    centres = [(cs.rects[i].x0 + cs.rects[i].x1) / 2 for i in cs.waveguides]
    gaps = [b - a for a, b in zip(centres, centres[1:])]
    assert gaps == pytest.approx([45 * UM] * 5, abs=1e-12)


def test_strips_centred(fyrillas):
    cs = fyrillas
    core = cs.rects[cs.waveguides[3]]
    xc = (core.x0 + core.x1) / 2
    offsets = sorted((cs.rects[i].x0 + cs.rects[i].x1) / 2 - xc for i in cs.heaters[0])
    assert offsets == pytest.approx([-5 * UM, 0.0, 5 * UM], abs=1e-12)


def test_heater_in_trench_rejected():
    g = dict(load_preset("fyrillas2025")["geometry"], pitch=20 * UM)  # strips reach 6 um, trench starts at 5 um
    with pytest.raises(ValueError, match="trench"):
        column_section(4, heated=[1], **g)
    column_section(4, heated=[1], **dict(g, trench_depth=0.0))  # fine without trenches


def test_no_trench_when_depth_zero():
    p = load_preset("fyrillas2025")
    g = dict(p["geometry"], trench_depth=0.0)
    cs = column_section(4, heated=[0, 2], **g)
    assert not any(r.material == "air" for r in cs.rects)
    assert len(cs.heaters) == 2
