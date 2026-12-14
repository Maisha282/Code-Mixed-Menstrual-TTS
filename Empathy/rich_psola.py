"""
Step 4 - register-conditioned TD-PSOLA prosody teacher T_r.

realize_rich(y, f0_mult, dur_mult, range_mult) shifts the median F0, scales the F0 range
around the median and stretches the duration (Praat overlap-add resynthesis). RICH holds
the per-register targets; registers without an entry (neutral) are left unchanged.
The teacher is used offline only, to build the self-distillation targets (Step 5).
"""
import numpy as np, parselmouth
from parselmouth.praat import call

SR = 16000
# (f0_mult, dur_mult, range_mult) per register
RICH = {
    "alert":         (1.00, 1.05, 0.55),   # level pitch, measured, FLATTER = firm/controlled
    "encouragement": (1.06, 0.96, 1.45),   # brighter, livelier, WIDER = enthusiastic
    "compassion":    (0.88, 1.08, 0.80),   # lower, slower, slightly narrowed = tender
    "reassurance":   (0.90, 1.06, 0.85),
}


def realize_rich(y, f0_mult, dur_mult, range_mult):
    snd = parselmouth.Sound(np.ascontiguousarray(y, np.float64), sampling_frequency=SR)
    manip = call(snd, "To Manipulation", 0.01, 140.0, 320.0)
    ptier = call(manip, "Extract pitch tier")
    n = int(call(ptier, "Get number of points"))
    if n < 2:
        return np.asarray(y, np.float32)
    times = [call(ptier, "Get time from index", i) for i in range(1, n + 1)]
    vals = np.array([call(ptier, "Get value at index", i) for i in range(1, n + 1)])
    pos = vals[vals > 0]
    med = float(np.median(pos)) if pos.size else 200.0
    new = med * f0_mult + (vals - med) * range_mult          # shift median, scale range
    new = np.clip(new, 90.0, 380.0)
    call(ptier, "Remove points between", snd.xmin, snd.xmax)
    for t, v in zip(times, new):
        call(ptier, "Add point", float(t), float(v))
    call([ptier, manip], "Replace pitch tier")
    if abs(dur_mult - 1.0) > 1e-4:
        dtier = call(manip, "Extract duration tier")
        call(dtier, "Add point", (snd.xmin + snd.xmax) / 2.0, dur_mult)
        call([dtier, manip], "Replace duration tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    y2 = np.asarray(out.values).flatten()
    peak = float(np.max(np.abs(y2))) or 1.0
    return (y2 / peak * 0.97).astype(np.float32)
