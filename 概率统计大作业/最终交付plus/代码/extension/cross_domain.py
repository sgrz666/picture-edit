from study import *
from baselines import fit_baselines
from learning import VelocityMLP
from threadpoolctl import threadpool_limits
import time
def stream(seed,index):
    return np.random.default_rng(np.random.SeedSequence([seed,index]))

DIM=63
def test(seed):
    verify()
    tt=np.load(ROOT.parent/'experiments/exp06-smplx-pose/data/tiktok-smplx-v1/poses.npz')
    train,val=tt['train'],tt['val']
    m,s=normalization(train)
    path=ROOT/'frozen'/f'fm-seed-{seed}.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name in (path.parent/'SHA256SUMS').read_text().splitlines()
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert np.allclose(m,ck['mean'].numpy()) and np.allclose(s,ck['scale'].numpy())
    model=VelocityMLP(DIM)
    model.load_state_dict(ck['state_dict'],strict=True)
    x=np.load(ROOT/'xhs_single_63d.npz')['poses']
    fm=(np.log(s).sum()-density(model.eval(),(x-m)/s,32))/DIM
    with threadpool_limits(limits=1):
        fitted=fit_baselines(train,val,seed=seed,steps=2400,batch_size=256,device='cpu')
    return fm,-fitted['gmm'].logpdf(x)/DIM,-fitted['realnvp'].logpdf(x)/DIM

if __name__=='__main__':
    OUT_DIR=Path(sys.argv[1]); OUT_DIR.mkdir(parents=True,exist_ok=False)
    poses,clips=[np.load(ROOT/'xhs_single_63d.npz')[k] for k in ('poses','clips')]
    gauss_nll=-fit_gaussian(np.load(ROOT.parent/'experiments/exp06-smplx-pose/data/tiktok-smplx-v1/poses.npz')['train']).logpdf(poses)/DIM
    with ProcessPoolExecutor(3) as pool:
        fm_nlls,gmm_nlls,rnvp_nlls=zip(*pool.map(test,SEEDS))
    np.savez_compressed(OUT_DIR/'scores.npz',fm=fm_nlls,gmm=gmm_nlls,rnvp=rnvp_nlls,gauss=gauss_nll)
    def summarize_nll(arr_list):
        # arr_list: list of (N,) per seed
        seed_means = [float(a.mean()) for a in arr_list]
        per_frame = np.mean(arr_list, axis=0)
        uniq = np.unique(clips)
        clip_means = np.array([float(per_frame[clips == c].mean()) for c in uniq])
        return {
            "frame_weighted_mean": float(per_frame.mean()),
            "seed_sd": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else None,
            "clip_equal_mean": float(clip_means.mean()),
            "median_frame_nll": float(np.median(per_frame)),
            "p95_frame_nll": float(np.quantile(per_frame, 0.95)),
            "max_frame_nll": float(per_frame.max()),
            "per_clip_win_vs_gauss": None,
        }

    summary = {
        "n_frames": int(len(poses)),
        "n_clips": int(len(np.unique(clips))),
        "flow_matching": summarize_nll(fm_nlls),
        "gaussian": summarize_nll([gauss_nll]),
        "gmm": summarize_nll(gmm_nlls),
        "realnvp": summarize_nll(rnvp_nlls),
    }
    # Compute clip-level win rate of FM vs Gaussian
    fm_pf = np.mean(fm_nlls, axis=0)
    uniq = np.unique(clips)
    fm_c = np.array([fm_pf[clips == c].mean() for c in uniq])
    ga_c = np.array([gauss_nll[clips == c].mean() for c in uniq])
    summary["fm_beats_gaussian_clip_rate"] = float(np.mean(fm_c < ga_c))
    summary["fm_beats_gaussian_clip_count"] = int(np.sum(fm_c < ga_c))
    summary["fm_minus_gaussian_frame"] = float((fm_pf - gauss_nll).mean())
    summary["fm_minus_gaussian_clip"] = float((fm_c - ga_c).mean())

    (OUT_DIR / "xhs_single_cross_domain.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Cross-domain summary:", json.dumps(summary, indent=2), flush=True)
