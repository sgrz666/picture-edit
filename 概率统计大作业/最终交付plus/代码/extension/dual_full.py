from study import *
from metrics import sample_metrics
from baselines import fit_baselines
from learning import VelocityMLP
from threadpoolctl import threadpool_limits
import time
def stream(seed,index):
    return np.random.default_rng(np.random.SeedSequence([seed,index]))

DIM,SINGLE_DIM=126,63
def build_dual_dataset():
    d=verify()
    return tuple({k:d[k+suffix] for k in ('train','val','test')} for suffix in ('','_groups'))
def geodesic_nearest_deg_42(query, train_bank, device="cuda"):
    """42-joint RMS SO(3) geodesic distance (deg) to nearest training dual pose."""
    def to_quat(arr):
        rv = arr.reshape(-1, 42, 3)
        theta = np.linalg.norm(rv, axis=-1, keepdims=True)
        half = 0.5 * theta
        s = np.where(theta > 1e-8, np.sin(half) / np.where(theta > 1e-8, theta, 1.0), 0.5)
        w = np.cos(half)
        xyz = rv * s
        return np.concatenate([w, xyz], axis=-1).astype(np.float32)

    q_t = torch.from_numpy(to_quat(query)).to(device)       # (Q, 42, 4)
    b_t = torch.from_numpy(to_quat(train_bank)).to(device)  # (B, 42, 4)
    mins = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), 128):
        qc = q_t[start:start + 128]  # (c, 42, 4)
        # dot: (c, B, 42)
        dot = torch.einsum("qjd,bjd->qbj", qc, b_t).abs().clamp(max=1.0)
        ang = 2.0 * torch.acos(dot)  # radians
        rms = torch.sqrt(torch.mean(ang * ang, dim=-1))  # (c, B)
        mins[start:start + 128] = torch.rad2deg(rms.min(dim=1).values).cpu().numpy()
    return mins


def eval_fm_logpdf(model, data_raw, mean, scale, ode_steps=32):
    field = exact_velocity_trace(model)
    norm = (data_raw - mean) / scale
    log_jac = float(np.log(scale).sum())
    chunks = []
    for start in range(0, len(norm), 128):
        _, lp = reverse_density(field, norm[start:start + 128], ode_steps, "rk4")
        chunks.append(lp)
    return np.concatenate(chunks) - log_jac


def cross_cov_rel_error(generated, real):
    """Relative Frobenius error on the 63x63 inter-person cross-covariance block Cov(Y_L, Y_R)."""
    c_real = np.cov(real, rowvar=False)[:SINGLE_DIM, SINGLE_DIM:]
    c_gen = np.cov(generated, rowvar=False)[:SINGLE_DIM, SINGLE_DIM:]
    return float(np.linalg.norm(c_gen - c_real, "fro") / max(np.linalg.norm(c_real, "fro"), 1e-12))


def run_exp07(quick=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    print(f"=== Running EXP-07 126D Dual-Person Study on {device} ===", flush=True)

    data, groups = build_dual_dataset()
    train, val, test = data["train"], data["val"], data["test"]
    if quick:
        train,val,test=train[:256],val[:48],test[:32]
        data=dict(train=train,val=val,test=test)
        groups={k:groups[k][:len(data[k])] for k in data}
    test_groups = groups["test"]
    uniq_test_clips = np.unique(test_groups)

    mean, scale = normalization(train)
    mean_L, scale_L = mean[:SINGLE_DIM], scale[:SINGLE_DIM]
    mean_R, scale_R = mean[SINGLE_DIM:], scale[SINGLE_DIM:]

    # Deterministic Gaussian baselines: Joint 126D & Independent 63D x 63D
    gauss_joint = fit_gaussian(train)
    gauss_L = fit_gaussian(train[:, :SINGLE_DIM])
    gauss_R = fit_gaussian(train[:, SINGLE_DIM:])

    directions = stream(1267, 0).standard_normal((128, DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    val_geo = geodesic_nearest_deg_42(val, train, device=device)
    test_geo = geodesic_nearest_deg_42(test, train, device=device)
    geo_thresh = float(np.quantile(val_geo, 0.95))
    print(f"42-joint SO(3) geodesic threshold (val p95): {geo_thresh:.2f} deg, test median: {np.median(test_geo):.2f} deg, test >thresh: {np.mean(test_geo > geo_thresh)*100:.2f}%", flush=True)

    methods = ("flow_matching_joint", "flow_matching_indep", "gaussian_joint", "gaussian_indep", "realnvp", "gmm")
    grouped_nll = {m: [] for m in methods}
    trials = []
    demos = {"held_out": test[stream(101, 8).permutation(len(test))[:4]]}
    steps, batch, ode_steps = (3, 32, 2) if quick else (2400, 256, 32)

    (OUT_DIR / "checkpoints").mkdir(exist_ok=True)

    for seed in SEEDS:
        t0 = time.perf_counter()
        # 1) Joint 126D Flow Matching
        fm_joint, loss_j = fit_model(None, (train - mean) / scale, seed=seed, steps=steps, batch_size=batch, device=device)
        torch.save({"state_dict": fm_joint.state_dict(), "mean": mean, "scale": scale, "seed": seed},
                   OUT_DIR / "checkpoints" / f"fm-joint-seed-{seed}.pt")
        fm_joint.eval()
        lp_fm_joint = eval_fm_logpdf(fm_joint, test, mean, scale, ode_steps)
        lat_j = stream(seed, 1).standard_normal(test.shape)
        gen_fm_joint = integrate(model_field(fm_joint), lat_j, 0, 1, ode_steps, "rk4") * scale + mean

        # 2) Independent 63D x 63D Flow Matching
        fm_L, loss_L = fit_model(None, (train[:, :SINGLE_DIM] - mean_L) / scale_L, seed=seed + 1000, steps=steps, batch_size=batch, device=device)
        fm_R, loss_R = fit_model(None, (train[:, SINGLE_DIM:] - mean_R) / scale_R, seed=seed + 2000, steps=steps, batch_size=batch, device=device)
        fm_L.eval()
        fm_R.eval()
        lp_fm_indep = (
            eval_fm_logpdf(fm_L, test[:, :SINGLE_DIM], mean_L, scale_L, ode_steps)
            + eval_fm_logpdf(fm_R, test[:, SINGLE_DIM:], mean_R, scale_R, ode_steps)
        )
        lat_i = stream(seed, 2).standard_normal(test.shape)
        gen_L = integrate(model_field(fm_L), lat_i[:, :SINGLE_DIM], 0, 1, ode_steps, "rk4") * scale_L + mean_L
        gen_R = integrate(model_field(fm_R), lat_i[:, SINGLE_DIM:], 0, 1, ode_steps, "rk4") * scale_R + mean_R
        gen_fm_indep = np.concatenate([gen_L, gen_R], axis=1)

        # 3) Baselines (RealNVP 126D, Diag GMM 126D, Gaussian Joint & Indep)
        fitted = fit_baselines(train, val, seed=seed, steps=steps, batch_size=batch, device=device)
        drawings = {
            "flow_matching_joint": gen_fm_joint,
            "flow_matching_indep": gen_fm_indep,
            "gaussian_joint": gauss_joint.sample(stream(seed, 3), len(test)),
            "gaussian_indep": np.concatenate([
                gauss_L.sample(stream(seed, 4), len(test)),
                gauss_R.sample(stream(seed, 5), len(test)),
            ], axis=1),
            "realnvp": fitted["realnvp"].sample(stream(seed, 6), len(test)),
            "gmm": fitted["gmm"].sample(stream(seed, 7), len(test)),
        }
        logpdfs = {
            "flow_matching_joint": lp_fm_joint,
            "flow_matching_indep": lp_fm_indep,
            "gaussian_joint": gauss_joint.logpdf(test),
            "gaussian_indep": gauss_L.logpdf(test[:, :SINGLE_DIM]) + gauss_R.logpdf(test[:, SINGLE_DIM:]),
            "realnvp": fitted["realnvp"].logpdf(test),
            "gmm": fitted["gmm"].logpdf(test),
        }

        row = {"seed": seed, "train_loss_joint": loss_j, "methods": {}}
        for m in methods:
            nll_vec = -logpdfs[m] / DIM
            grouped_nll[m].append(nll_vec)
            gen = drawings[m]
            g_geo = geodesic_nearest_deg_42(gen, train, device=device)
            sm = sample_metrics(gen, test, directions)
            row["methods"][m] = {
                "nll_nats_per_dim": float(nll_vec.mean()),
                **sm,
                "cross_cov_rel_error": cross_cov_rel_error(gen, test),
                "nearest_train_median_deg": float(np.median(g_geo)),
                "nearest_train_p95_deg": float(np.quantile(g_geo, 0.95)),
                "above_validation_p95_rate": float(np.mean(g_geo > geo_thresh)),
            }
            if seed == SEEDS[0]:
                demos[m] = gen[:4]

        # Numerical audit on 48 val points for Joint 126D FM
        audit = (val[:48] - mean) / scale
        field = exact_velocity_trace(fm_joint)
        val_v, val_tr = field(audit[:8], 0.63)
        auto_v, auto_tr = model_field(fm_joint, with_divergence=True)(audit[:8], 0.63)
        reg_lp = eval_fm_logpdf(fm_joint, val[:48], mean, scale, ode_steps)
        ref_lp = eval_fm_logpdf(fm_joint, val[:48], mean, scale, 2 * ode_steps)
        row["likelihood_audit"] = {
            "trace_max_abs_error": float(np.max(np.abs(val_tr - auto_tr))),
            "velocity_max_abs_error": float(np.max(np.abs(val_v - auto_v))),
            "refinement_mae_per_dim": float(np.mean(np.abs(ref_lp - reg_lp)) / DIM),
        }
        row["wall_seconds"] = time.perf_counter() - t0
        trials.append(row)
        print(f"seed {seed} ({row['wall_seconds']:.1f}s): " + ", ".join(
            f"{m}={row['methods'][m]['nll_nats_per_dim']:.4f}" for m in methods
        ), flush=True)

    # Summarize across seeds and clips
    summary = {}
    fm_j_pf = np.mean(grouped_nll["flow_matching_joint"], axis=0)
    for m in methods:
        pf = np.mean(grouped_nll[m], axis=0)
        clip_means = np.array([pf[test_groups == c].mean() for c in uniq_test_clips])
        ex = [t["methods"][m] for t in trials]
        srow = {}
        for k in ex[0]:
            if isinstance(ex[0][k], (int, float)):
                vals = [e[k] for e in ex]
                srow[k] = {"mean": float(np.mean(vals)), "seed_sd": float(np.std(vals, ddof=1))}
        srow["clip_equal_nll"] = float(clip_means.mean())
        summary[m] = srow

    # Paired clip-level differences
    fm_j_clip = np.array([fm_j_pf[test_groups == c].mean() for c in uniq_test_clips])
    ga_j_clip = np.array([np.mean(grouped_nll["gaussian_joint"], axis=0)[test_groups == c].mean() for c in uniq_test_clips])
    fm_i_clip = np.array([np.mean(grouped_nll["flow_matching_indep"], axis=0)[test_groups == c].mean() for c in uniq_test_clips])
    diffs_gauss = fm_j_clip - ga_j_clip
    diffs_indep = fm_j_clip - fm_i_clip

    # Held-out log likelihood differences, not mutual information
    gain_fm_per_dim = float(summary["flow_matching_indep"]["nll_nats_per_dim"]["mean"] - summary["flow_matching_joint"]["nll_nats_per_dim"]["mean"])
    gain_gauss_per_dim = float(summary["gaussian_indep"]["nll_nats_per_dim"]["mean"] - summary["gaussian_joint"]["nll_nats_per_dim"]["mean"])

    results = {
        "quick": quick, "dim": DIM,
        "seeds": list(SEEDS),
        "steps": steps,
        "ode_steps": ode_steps,
        "data_counts": {k: {"frames": int(len(data[k])), "clips": int(len(np.unique(groups[k])))} for k in ("train", "val", "test")},
        "reference": {
            "val_geodesic_p95_deg": geo_thresh,
            "test_geodesic_median_deg": float(np.median(test_geo)),
            "test_above_val_p95_rate": float(np.mean(test_geo > geo_thresh)),
        },
        "coupling_analysis": {
            "fm_joint_minus_indep_nll_per_dim": -gain_fm_per_dim,
            "fm_log_gain_nats_per_frame": float(gain_fm_per_dim * DIM),
            "gauss_joint_minus_indep_nll_per_dim": -gain_gauss_per_dim,
            "gauss_log_gain_nats_per_frame": float(gain_gauss_per_dim * DIM),
            "fm_joint_beats_gauss_clip_rate": float(np.mean(diffs_gauss < 0)),
            "fm_joint_beats_gauss_clip_count": int(np.sum(diffs_gauss < 0)),
            "fm_joint_beats_indep_clip_rate": float(np.mean(diffs_indep < 0)),
            "fm_joint_beats_indep_clip_count": int(np.sum(diffs_indep < 0)),
            "total_test_clips": int(len(uniq_test_clips)),
        },
        "summary": summary,
        "trials": trials,
    }

    (OUT_DIR / "exp07_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

if __name__=='__main__':
    OUT_DIR=Path(sys.argv[1])
    OUT_DIR.mkdir(parents=True,exist_ok=False)
    quick='--quick' in sys.argv
    if quick: SEEDS=SEEDS[:2]
    run_exp07(quick)
