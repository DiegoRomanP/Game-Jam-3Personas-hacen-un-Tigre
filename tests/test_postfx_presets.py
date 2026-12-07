from operacion_tigre.engine.postfx import QUALITY_PRESETS


def test_low_preset_disables_ao_and_volumetrics_but_keeps_bloom():
    low = QUALITY_PRESETS["low"]
    assert not low["effects"]
    assert low["bloom_levels"] >= 1


def test_high_preset_meets_max_quality_targets():
    high = QUALITY_PRESETS["high"]
    assert high["effects"]
    assert high["ao_samples"] >= 16
    assert high["vol_steps"] >= 64
    assert high["bloom_levels"] > QUALITY_PRESETS["low"]["bloom_levels"]
