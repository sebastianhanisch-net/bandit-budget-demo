"""Presets und Einstellungs-Spezifikation."""

import pytest

import bbu_constants as C
import bbu_presets as P
import bbu_vehicle as V


def test_presets_haben_nur_bekannte_schluessel_und_gueltige_werte():
    assert set(C.PRESET_HELP) == set(C.PRESETS)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS)
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key)


def test_erstes_preset_ist_der_standard():
    first = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert first[key] == P.SETTING_SPECS[state_key].default


def test_presets_sind_die_vier_instanzen():
    assert [p["inst"] for p in C.PRESETS.values()] == ["F1", "F2", "N1", "S1"]


def test_presets_sind_paarweise_verschieden():
    values = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(values)) == len(values)


@pytest.mark.parametrize("name", list(C.INSTANCES))
def test_instanzen_sind_gueltig(name):
    inst = V.get(name)
    assert len(inst.theta) == len(inst.cost) == inst.K
    assert ((inst.theta > 0) & (inst.theta < 1)).all() and ((inst.cost > 0) & (inst.cost < 1)).all()


def test_nearest():
    assert P.nearest(150, C.B_OPTIONS) == 100 and P.nearest(151, C.B_OPTIONS) == 200
    assert P.nearest(0.4, C.WIDTHS) == 0.5
