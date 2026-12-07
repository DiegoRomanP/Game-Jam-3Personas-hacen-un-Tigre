import numpy as np

from operacion_tigre.engine.audio import BGM_SPECS, compose_loop


def test_loops_keep_original_tempo_and_are_normalized():
    tempos = {"campus": 0.18, "pokemon": 0.11, "unibot": 0.12, "duel": 0.10}
    for name, spec in BGM_SPECS.items():
        root, step, prog, pattern = spec
        assert step == tempos[name]
        loop = compose_loop(*spec)
        assert loop.size == int(22050 * step) * len(prog) * len(pattern)
        assert np.isclose(np.abs(loop).max(), 1.0)
        assert np.sqrt(np.mean(loop**2)) > 0.05


def test_loops_avoid_harsh_square_spectrum():
    loop = compose_loop(*BGM_SPECS["campus"])
    spectrum = np.abs(np.fft.rfft(loop))
    freqs = np.fft.rfftfreq(loop.size, 1 / 22050)
    assert spectrum[freqs > 4000].sum() / spectrum.sum() < 0.05
