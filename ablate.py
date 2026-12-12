"""Which realism ingredient breaks FCLS? Turn each on alone (f=8, range=32)."""
from dataclasses import replace
from generator import SceneParams, generate_scene, ENDMEMBERS
from baselines import fcls, rmse_per_class

off = dict(psf_scale=0.0, illum_sd=0.0, jitter_sd=0.0, tree_shadow_sd=0.0, snr=1e9)
cases = {
    "all off": {},
    "+PSF only": dict(psf_scale=0.5),
    "+illum only": dict(illum_sd=0.08),
    "+jitter only": dict(jitter_sd=0.05),
    "+tree shadow only": dict(tree_shadow_sd=0.15),
    "+noise SNR100 only": dict(snr=100.0),
    "all on (default)": {k: getattr(SceneParams(), k) for k in off},
}
for n, kw in cases.items():
    sc = generate_scene(replace(SceneParams(range_fine=32, factor=8, seed=11), **{**off, **kw}))
    d = rmse_per_class(fcls(sc["image"], ENDMEMBERS), sc["fractions"])
    print(f"{n:20s}", "  ".join(f"{c}={v:.3f}" for c, v in d.items()), flush=True)
