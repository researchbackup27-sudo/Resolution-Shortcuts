"""End-to-end demonstration of the resolution-shortcut audit, the injection test and FP-canon
on synthetic images.

Needs none of the paper's datasets and downloads no weights. Four classes of procedurally
generated stripe textures (the class is the stripe angle) are written as PNG files. In a
"web-scraped" copy the 90deg files are tiny; in the clean copy every file is large. A small
CNN is trained on the clean images with and without the injection (90deg training images
shrunk to 24 px at the stored size), with plain inputs and with the FP-canon view, and every
configuration of the paper is then trained for one epoch on one injected fold. Two further
designs shrink only half of the 90deg images, or the same share of every class, and the
models of one seed trained with the injection are scored on newly drawn 90deg images they never saw. Images are
stored at 72 px and cropped to 64 px, so every size of the paper is scaled down; the learning
rate is raised because the network starts from random weights. Runs on a laptop CPU in about
three minutes.

Every number printed is computed from real runs here, not stubbed. The toy numbers illustrate the mechanism
and are not evidence for the paper's results; at this scale the decision rules print FAIL.
"""

import io
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import resolution_shortcut as rs

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)

DATA_SEED = 0
CLASSES = ("0deg", "30deg", "60deg", "90deg")
LOWRES = 3
INJ_SIZE = 24
SEEDS, N_FOLDS = (0, 1), 3
N_PATIENTS = 24
TOY = rs.Recipe(store=72, size=64, test_res=(64, 32, 16, 9), train_res=(9, 64), fp_res=(8, 12), fp_res_test=10,
                epochs=8, lr=3e-3)
SHARP, LOWEST = TOY.size, min(TOY.test_res)
SMOKE = TOY.but(epochs=1, canon_res=13, canon_jitter=(9, 13), canon24_res=7, route_range=(9, 32),
                photo_blur_kernel=5)


def render(rng, theta, freq, phase, tint, bg, n):
    """Stripes at angle theta over a faint smooth background, plus pixel noise at the file's own resolution."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    g = np.sin(2 * np.pi * freq * (xx * np.cos(theta) + yy * np.sin(theta)) + phase)
    b = sum(a * np.sin(2 * np.pi * f * (xx * np.cos(t) + yy * np.sin(t)) + p) for a, f, t, p in bg)
    lum = 0.5 + 0.2 * g + b + 0.12 * rng.standard_normal((n, n))
    return (np.clip(lum[..., None] * tint[None, None, :], 0, 1) * 255).astype(np.uint8)


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def make_files(seed=DATA_SEED):
    """Each patient has one stripe angle (folded to 0..90 deg, sign random, jitter 15 deg), tint and background,
    and three to five images. Every eighth patient also appears as a 180-degree rotated copy under a new patient
    id, and every twelfth as a byte-identical copy. Returns the clean files, the web-scraped files (90deg files
    18 to 28 px), labels, patient ids and the planted duplicate pairs."""
    rng = np.random.default_rng(seed)
    clean, scraped, y, pid, dups = [], [], [], [], []
    for c in range(len(CLASSES)):
        for p in range(N_PATIENTS):
            th = np.deg2rad((30 * c + rng.uniform(-15, 15)) * rng.choice([-1, 1]))
            fr, tint = rng.uniform(3, 4), rng.uniform(0.85, 1.15, 3)
            bg = [(rng.uniform(0.02, 0.06), rng.uniform(1, 2.5), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)) for _ in range(3)]
            first = len(y)
            for _ in range(rng.integers(3, 6)):
                n = int(rng.integers(80, 129))
                a = render(rng, th + np.deg2rad(rng.uniform(-3, 3)), fr, rng.uniform(0, 2 * np.pi), tint, bg, n)
                small = int(rng.integers(18, 29))
                clean.append(png(a))
                scraped.append(png(np.asarray(Image.fromarray(a).resize((small, small), Image.BOX))) if c == LOWRES else clean[-1])
                y.append(c)
                pid.append(f"P{c}{p:02d}")
            if p % 8 == 0:
                rot = np.rot90(np.asarray(Image.open(io.BytesIO(clean[first]))), 2)
                rot = np.clip(rot + rng.normal(0, 2, rot.shape), 0, 255).astype(np.uint8)
                clean.append(png(rot))
                scraped.append(clean[-1] if c != LOWRES else png(np.asarray(Image.fromarray(rot).resize((22, 22), Image.BOX))))
                y.append(c)
                pid.append(f"D{c}{p:02d}")
                dups.append((first, len(y) - 1))
            if p % 12 == 5:
                clean.append(clean[first])
                scraped.append(scraped[first])
                y.append(c)
                pid.append(f"E{c}{p:02d}")
                dups.append((first, len(y) - 1))
    return clean, scraped, np.array(y), np.array(pid), dups


class TinyNet(nn.Module):
    """A small CNN with the timm interface the reference module uses (forward_features, forward_head, num_features)."""

    def __init__(self, num_classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(4, 64), nn.GELU())
        self.num_features = 64
        self.head = nn.Linear(64, num_classes) if num_classes else nn.Identity()
        self.pretrained_cfg = dict(mean=(0.5,) * 3, std=(0.25,) * 3)

    def forward_features(self, x):
        return self.body(x)

    def forward_head(self, f, pre_logits=False):
        p = f.mean((2, 3))
        return p if pre_logits else self.head(p)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def toy_model(config, K):
    """TinyNet in the form build_model gives each configuration (two heads, adversarial head, anti-aliasing)."""
    if config in ("rdc", "rdcfp"):
        return rs.TwoHeadClassifier(TinyNet(0), K, [LOWRES])
    m = TinyNet(K)
    if config == "aaconvnext":
        return rs.antialias(m, expected_strides=(2, 2, 2))
    if config == "adv":
        m.adv_head = nn.Sequential(nn.Linear(m.num_features, rs.ADV_HIDDEN), nn.ReLU(),
                                   nn.Linear(rs.ADV_HIDDEN, len(SMOKE.res_bins) + 1))
    return m


def load(files):
    out = [rs.load_image(f, store=TOY.store) for f in files]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), [o[2] for o in out]


def verdict(ok):
    return "IDENTICAL" if ok else "*** DIFFERS ***"


def main():
    t0 = time.time()
    clean_files, scraped_files, y, pid, dups = make_files()
    K = len(CLASSES)

    print("[1/11] Audit: sharpness descriptors, flag rule, perceptual-hash grouping")
    X, g32, meta = load(clean_files)
    D = rs.phash_distance(g32)
    H = np.stack([rs.phash_bits(g) for g in g32])
    D0 = (H[:, None, :] != H[None, :, :]).sum(-1)
    link = D <= rs.PHASH_MAX_BITS
    same_patient = pid[:, None] == pid[None, :]
    groups = rs.connected_groups(link, same_patient)
    iu = np.triu_indices(len(y), 1)
    cross = link[iu] & ~same_patient[iu]
    sym_only = cross & (D0[iu] > rs.PHASH_MAX_BITS)
    sizes = np.bincount(groups)
    print(f"  {len(y)} images, {len(set(pid))} patient ids, classes {np.bincount(y).tolist()}")
    print(f"  pHash links across patient ids: {int(cross.sum())}, of which found only through a rotation/reflection: "
          f"{int(sym_only.sum())}; planted duplicate pairs linked: {sum(link[i, j] for i, j in dups)}/{len(dups)}")
    print(f"  exact (MD5) duplicate files: {int(rs.exact_duplicates([m['md5'] for m in meta]).sum())}; groups: {len(sizes)}, "
          f"images in multi-image groups: {int((sizes[groups] > 1).sum())}, largest group: {int(sizes.max())}")
    for name, files in (("web-scraped", scraped_files), ("clean", clean_files)):
        Xs, _, ms = (X, None, meta) if files is clean_files else load(files)
        lap, hf = zip(*[rs.sharpness_descriptors(a) for a in Xs])
        res = rs.audit_flags(rs.audit_features(ms, lap, hf), np.column_stack([lap, hf]), y, groups, CLASSES)
        side = np.array([min(m["width"], m["height"]) for m in ms])
        print(f"  {name:11s}: 90deg shorter side median {np.median(side[y == LOWRES]):.0f} px (others "
              f"{np.median(side[y != LOWRES]):.0f}); rho_HF median 90deg {np.median(np.array(hf)[y == LOWRES]):.4f}, "
              f"others {np.median(np.array(hf)[y != LOWRES]):.4f}")
        print(f"  {'':11s}  out-of-fold 90deg recall: metadata {res['metadata']['recall']['90deg']:.2f}, "
              f"sharpness only {res['sharpness']['recall']['90deg']:.2f}; flagged: metadata {res['metadata']['flagged']}, "
              f"sharpness only {res['sharpness']['flagged']}")

    im, lap_i, hf_i = rs.injected_audit_inputs(X, meta, y, LOWRES, INJ_SIZE, store=TOY.store)
    res = rs.audit_flags(rs.audit_features(im, lap_i, hf_i), np.column_stack([lap_i, hf_i]), y, groups, CLASSES)
    gate = rs.require_sharpness_flag(res, CLASSES[LOWRES])
    print(f"  injected   : 90deg described as {INJ_SIZE} x {INJ_SIZE} files, sharpness on the injected view; sharpness-only "
          f"recall {res['sharpness']['recall']['90deg']:.2f}, flagged {res['sharpness']['flagged']}; injection may proceed: {gate}")

    print("\n[2/11] Folds: stratified group split vs random split")
    folds = {}
    for s in SEEDS:
        folds[("grouped", s)] = rs.grouped_folds(y, groups, s, N_FOLDS)
        folds[("random", s)] = rs.random_folds(y, s, N_FOLDS)
        print(f"  seed {s}: exposed test images, grouped {int(rs.exposed(groups, folds[('grouped', s)]).sum())}, "
              f"random {int(rs.exposed(groups, folds[('random', s)]).sum())}")

    def build():
        return TinyNet(K)

    units = {}
    oof = {}

    def run(config, protocol, inj):
        rows = []
        for s in SEEDS:
            P = np.zeros((len(y), K))
            mask = None if inj in (False, True) else rs.injection_mask(
                y, s, 0.5 if inj == "half" else rs.equal_share(y, LOWRES), LOWRES if inj == "half" else None)
            for f in range(N_FOLDS):
                o = rs.run_unit(X, y, folds[(protocol, s)], f, s, config, K, build=build, recipe=TOY,
                                inject_spec=(LOWRES, INJ_SIZE) if inj else None, inject_mask=mask)
                p, yy = o["prob"], o["y"]
                P[o["idx"]] = p[SHARP]
                rows.append(dict(rec=rs.class_recall(p[SHARP], yy, LOWRES),
                                 rec_chain=rs.class_recall(p[INJ_SIZE], yy, LOWRES) if inj else np.nan,
                                 f1=rs.macro_f1(p[SHARP], yy, K), acc=float((p[SHARP].argmax(1) == yy).mean()),
                                 shrink=rs.shrink_test_rate(p[LOWEST], yy, LOWRES), ece=rs.ece(p[SHARP], yy)))
            oof[(config, protocol, inj, s)] = P
        units[(config, protocol, inj)] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        return units[(config, protocol, inj)]

    def report(config):
        ref, inj = units[(config, "grouped", False)], units[(config, "grouped", True)]
        print(f"  {config:8s} sharp 90deg recall: reference {ref['rec'].mean():.3f}, injected {inj['rec'].mean():.3f}; "
              f"Delta_c = {rs.sharp_recall_drop(inj['rec'], ref['rec']).mean():+.1f} pts")
        print(f"  {'':8s} chain test: 90deg recall at {INJ_SIZE} px {inj['rec_chain'].mean():.3f} vs {SHARP} px "
              f"{inj['rec'].mean():.3f}; delta_chain = {float(rs.chain_difference(inj['rec_chain'].mean(), inj['rec'].mean())):.1f} pts")
        print(f"  {'':8s} accuracy (clean) {ref['acc'].mean():.3f}, macro-F1 clean {ref['f1'].mean():.3f} / injected "
              f"{inj['f1'].mean():.3f}, ECE clean {ref['ece'].mean():.3f}; other classes called 90deg at {LOWEST} px: "
              f"clean {ref['shrink'].mean():.3f}, injected {inj['shrink'].mean():.3f}")

    print(f"\n[3/11] Injection test, plain inputs ({len(SEEDS)} seeds x {N_FOLDS} grouped folds, {TOY.epochs} epochs each)")
    t = time.time()
    run("plain", "grouped", False)
    run("plain", "grouped", True)
    run("plain", "random", False)
    report("plain")
    print(f"  ({time.time() - t:.0f} s)")

    print("\n[4/11] Injection test, FP-canon view (pre-filter, random kernel and size, low-pass, noise)")
    t = time.time()
    run("fpcanon", "grouped", False)
    run("fpcanon", "grouped", True)
    report("fpcanon")
    print("  At this toy scale the 10 px FP-canon view keeps too little of the stripe content: the drop and the chain")
    print("  difference shrink, but reference recall and accuracy fall far below the plain model, so the paper's")
    print("  immunity result is not reproduced here. Its chain FAIL below comes from the 0.50 floor on injected")
    print("  recall, not from delta_chain.")
    print(f"  ({time.time() - t:.0f} s)")

    print("\n[5/11] Partial injection and equal shrinking, plain inputs")
    t = time.time()
    clean, full = units[("plain", "grouped", False)]["rec"], units[("plain", "grouped", True)]["rec"]
    for kind, label in (("half", "half of the 90deg images shrunk"), ("equal", f"{100 * rs.equal_share(y, LOWRES):.0f}% of every class shrunk")):
        r = run("plain", "grouped", kind)["rec"]
        print(f"  {label:32s}: sharp 90deg recall {r.mean():.3f}, change {rs.sharp_recall_drop(r, clean).mean():+.1f} pts "
              f"(all 90deg images shrunk: {rs.sharp_recall_drop(full, clean).mean():+.1f})")
    L, p = rs.page_trend(np.column_stack([clean, units[("plain", "grouped", "half")]["rec"], full]))
    print(f"  Page's test for falling recall over the shares 0, 50 and 100%: L = {L:.1f}, p = {p:.4f}")
    is90 = y == LOWRES
    hit = {k: np.stack([oof[("plain", "grouped", k, s)][is90].argmax(1) == LOWRES for s in SEEDS]) for k in (False, True)}
    d, lo, hi = rs.patient_recall_drop(hit[True], hit[False], pid[is90])
    print(f"  full injection, interval over patients: {d:+.1f} pts [{lo:+.1f}, {hi:+.1f}]")
    print(f"  ({time.time() - t:.0f} s)")

    print(f"\n[6/11] Every configuration ({len(rs.CONFIGS)}), one epoch on grouped fold 0 of seed 0 with the injection")
    t = time.time()
    for config in rs.CONFIGS:
        o = rs.run_unit(X, y, folds[("grouped", 0)], 0, 0, config, K, build=lambda c=config: toy_model(c, K),
                        recipe=SMOKE, inject_spec=(LOWRES, INJ_SIZE))
        probs = [o["prob"][r] for r in o["prob"] if not isinstance(r, str)]
        ok = all(np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-4) for p in probs)
        ok &= bool(np.isfinite(o["train_loss"]).all())
        print(f"  {config:11s} training loss {o['train_loss'][-1]:.3f}; probabilities at {len(probs)} test sizes "
              f"finite and normalised: {'yes' if ok else '*** NO ***'}")
    print("  One epoch checks that each configuration trains and predicts; it says nothing about how well.")
    print(f"  ({time.time() - t:.0f} s)")

    print("\n[7/11] Spectral analysis of the model inputs (injected and chain routes vs the sharp route)")
    xs = torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)
    routes = rs.spectral_routes(xs, INJ_SIZE, TOY)
    rng = np.random.default_rng(rs.SPECTRUM_SEED)
    up = np.unique(groups)
    boot = rs.patient_bootstrap(len(up))
    bands = {"low_1_4": (1, 4), "trace_5_10": (5, 10), "high_11_32": (11, 32)}
    for canon in ("none", "fp_test"):
        S = {k: rs.radial_log_power(v if canon == "none" else rs.fp_canon(v, rng, False, TOY)) for k, v in routes.items()}
        for route in ("injected", "chain"):
            db = rs.spectral_difference_db(S[route], S["sharp"], groups, bands, boot)
            pr = rs.linear_probe_auc(S["sharp"], S[route], groups, boot)
            txt = ", ".join(f"{b} {m:+.1f} [{lo:+.1f}, {hi:+.1f}]" for b, (m, lo, hi) in db.items())
            print(f"  {canon:7s} {route:8s} dB: {txt}; probe AUC {pr['auc']:.3f} [{pr['auc_ci'][0]:.3f}, {pr['auc_ci'][1]:.3f}]")

    print("\n[8/11] Statistics on the per-unit values (unit = seed x fold)")
    pl, plr = units[("plain", "grouped", True)], units[("plain", "grouped", False)]
    fp, fpr = units[("fpcanon", "grouped", True)], units[("fpcanon", "grouped", False)]
    fam = {"plain Delta_c": rs.sharp_recall_drop(pl["rec"], plr["rec"]),
           "plain macro-F1 drop": 100 * (pl["f1"] - plr["f1"]),
           "fpcanon Delta_c": rs.sharp_recall_drop(fp["rec"], fpr["rec"]),
           "fpcanon macro-F1 drop": 100 * (fp["f1"] - fpr["f1"]),
           "fpcanon - plain accuracy": 100 * (fpr["acc"] - plr["acc"])}
    summ = {k: rs.paired_summary(v, n_folds=N_FOLDS) for k, v in fam.items()}
    pbh = rs.benjamini_hochberg([v["p_wilcoxon"] for v in summ.values()])
    for (k, v), q in zip(summ.items(), pbh):
        v["p_bh"] = q
        print(f"  {k:25s} {v['mean_delta']:+7.2f} pts, bootstrap CI [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}], Wilcoxon p "
              f"{v['p_wilcoxon']:.4f}, p_BH {q:.4f}, r_rb {v['r_rb']:+.2f}, corrected CI [{v['ci_corr_lo']:+.2f}, {v['ci_corr_hi']:+.2f}]")
    mw = rs.unpaired_summary(100 * units[("plain", "random", False)]["acc"], 100 * plr["acc"])
    print(f"  leakage, random - grouped accuracy (plain): {mw['mean_delta']:+.2f} pts, CI [{mw['ci_lo']:+.2f}, "
          f"{mw['ci_hi']:+.2f}], Mann-Whitney p {mw['p_mannwhitney']:.4f}")
    mc = rs.mcnemar_per_seed([oof[("fpcanon", "grouped", False, s)].argmax(1) == y for s in SEEDS],
                             [oof[("plain", "grouped", False, s)].argmax(1) == y for s in SEEDS])
    print(f"  McNemar fpcanon vs plain (clean, per seed): largest p {mc['p_mcnemar']:.4g}, "
          f"seeds with p < 0.05: {mc['seeds_significant']}/{len(SEEDS)}")

    print("\n[9/11] Exploratory checks: threshold or ranking, exposed images, trained models on new images")
    t = time.time()
    auc, rec = {False: [], True: []}, {False: [], True: []}
    for s in SEEDS:
        for f in range(N_FOLDS):
            m = folds[("grouped", s)] == f
            clean_p, inj_p = oof[("plain", "grouped", False, s)][m], oof[("plain", "grouped", True, s)][m]
            n_false = max(1, round(rs.false_call_rate(clean_p, y[m], LOWRES) * (y[m] != LOWRES).sum()))
            for k, q in ((False, clean_p), (True, inj_p)):
                auc[k].append(rs.class_auroc(q, y[m], LOWRES))
                rec[k].append(rs.matched_recall(q, y[m], LOWRES, n_false))
    print(f"  full injection, plain: change of 90deg recall {summ['plain Delta_c']['mean_delta']:+.1f} pts at the default decision, "
          f"{100 * (np.mean(rec[True]) - np.mean(rec[False])):+.1f} pts at matched false positives; AUC {np.mean(auc[False]):.3f} -> {np.mean(auc[True]):.3f}")
    half = np.concatenate([oof[("plain", "grouped", "half", s)] for s in SEEDS])
    yy = np.tile(y, len(SEEDS))
    print(f"  half of the 90deg images shrunk: sharp recall {rs.class_recall(half, yy, LOWRES):.3f}, "
          f"{rs.class_recall(rs.correct_for_share(half, LOWRES, 0.5), yy, LOWRES):.3f} after dividing by the share left sharp")
    ex = np.mean([rs.exposure_contrast(oof[("plain", "random", False, s)].argmax(1) == y, oof[("plain", "grouped", False, s)].argmax(1) == y,
                                       rs.exposed(groups, folds[("random", s)])) for s in SEEDS], 0)
    print(f"  accuracy, random / grouped split: exposed images {ex[0]:.1f} / {ex[1]:.1f}%, the others {ex[2]:.1f} / {ex[3]:.1f}%")
    new_files, _, new_y, _, _ = make_files(seed=DATA_SEED + 1)
    new = load([a for a, c in zip(new_files, new_y) if c == LOWRES])[0]
    P_nat, P_shr = [], []
    for f in range(N_FOLDS):
        torch.manual_seed(rs.unit_seed(0, f))
        model, rng_m, _ = rs.train_model(build(), X, y, np.where(folds[("grouped", 0)] != f)[0], "plain", rs.unit_seed(0, f), TOY, (LOWRES, INJ_SIZE))
        o = rs.predict(model, new, np.arange(len(new)), "plain", rng_m, TOY, (SHARP, INJ_SIZE))
        P_nat.append(o[SHARP])
        P_shr.append(o[INJ_SIZE])
    e = rs.native_vs_shrunk(np.stack(P_nat), np.stack(P_shr), LOWRES)
    print(f"  {len(new)} new sharp 90deg images, plain models trained with the injection: recognised "
          + ", ".join(f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" if k == "change" else f"{k} {v[0]:.1f}% [{v[1]:.1f}, {v[2]:.1f}]" for k, v in e.items()))
    print(f"  ({time.time() - t:.0f} s)")

    print("\n[10/11] Pre-specified decision rules (one injection here; the paper requires both)")
    cost = summ["fpcanon - plain accuracy"]
    print(f"  with {len(SEEDS) * N_FOLDS} units the smallest two-sided Wilcoxon p is {2 / 2 ** (len(SEEDS) * N_FOLDS):.4f}, "
          "so BH within a family of five can stay above 0.05 even when every unit agrees")
    print(f"  phenomenon (plain model)     {rs.phenomenon_rule([(summ['plain Delta_c']['mean_delta'], summ['plain Delta_c']['p_bh'])])}")
    verdicts = {}
    for name, inj, ref in (("plain", pl, plr), ("fpcanon", fp, fpr)):
        d, f1 = summ[f"{name} Delta_c"], summ[f"{name} macro-F1 drop"]
        imm = rs.immunity_rule(d["mean_delta"], d["ci_lo"], f1["ci_lo"], ref["rec"].mean())
        ch = rs.chain_rule(inj["rec_chain"].mean(), inj["rec"].mean())
        sh = rs.shrink_rule(inj["shrink"].mean())
        verdicts[name] = [imm, ch]
        print(f"  {name:8s} immunity {imm}, chain independence {ch}, shrink test (injected, {LOWEST} px) {sh}")
    print(f"  fpcanon  cost: {cost['mean_delta']:+.2f} pts, CI lower bound {cost['ci_lo']:+.2f}; affordability "
          f"{rs.affordability_rule(cost['ci_lo'])}; kill rule {rs.kill_rule([cost['mean_delta']], verdicts['fpcanon'])}")

    print("\n[11/11] Implementation checks (fast or library path vs an independent reference)")
    checks(g32[:40], link, same_patient, groups)
    print(f"\nTotal runtime {time.time() - t0:.0f} s")


def checks(g32, link, same_patient, groups):
    from scipy import ndimage, stats
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(1)

    fast = rs.phash_distance(g32)
    n = len(g32)
    slow = np.full((n, n), 64)
    for i in range(n):
        hi = rs.phash_bits(g32[i])
        for j in range(n):
            if i != j:
                slow[i, j] = min(min(int((hi != rs.phash_bits(t)).sum()) for t in rs.dihedral(g32[j])),
                                 min(int((rs.phash_bits(g32[j]) != rs.phash_bits(t)).sum()) for t in rs.dihedral(g32[i])))
    print(f"  pHash distance over 8 symmetries vs brute-force pair loop ({n} images): {verdict(np.array_equal(fast, slow))}")

    ref = connected_components(csr_matrix(link | same_patient), directed=False)[1]
    print(f"  union-find groups vs scipy connected_components ({len(groups)} images): {verdict(np.array_equal(groups, ref))}")

    p = np.r_[rng.uniform(0, 0.1, 30), rng.uniform(0, 1, 30), [0.02, 0.02, 0.5]]
    a, b = rs.benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1]
    print(f"  Benjamini-Hochberg vs statsmodels multipletests (max |diff| {np.abs(a - b).max():.1e}): {verdict(np.abs(a - b).max() < 1e-12)}")

    d = rng.permutation(np.arange(1, 13)) * rng.choice([-1, 1], 12) + rng.uniform(-0.3, 0.3, 12)
    rk = stats.rankdata(np.abs(d))
    signs = ((np.arange(2 ** 12)[:, None] >> np.arange(12)) & 1).astype(bool)
    tplus = signs @ rk
    t_obs = min(rk[d > 0].sum(), rk[d < 0].sum())
    exact = min(1.0, 2 * (tplus <= t_obs + 1e-9).mean())
    print(f"  Wilcoxon signed-rank p vs exact enumeration of 2^12 sign patterns ({rs.wilcoxon_p(d):.6f} vs {exact:.6f}): "
          f"{verdict(abs(rs.wilcoxon_p(d) - exact) < 1e-12)}")

    u = rng.normal(-3, 2, 15)
    lo, hi = rs.corrected_t_interval(u, n_folds=5)
    n_tr, n_te = 4, 1
    lo2, hi2 = stats.t.interval(0.95, df=len(u) - 1, loc=np.mean(u),
                                scale=np.sqrt((1 / len(u) + n_te / n_tr) * np.sum((u - np.mean(u)) ** 2) / (len(u) - 1)))
    print(f"  corrected t interval vs scipy t.interval with explicit variance ({lo:.4f}, {hi:.4f}): "
          f"{verdict(abs(lo - lo2) < 1e-12 and abs(hi - hi2) < 1e-12)}")

    a, b = rs.holm(p), multipletests(p, method="holm")[1]
    print(f"  Holm vs statsmodels multipletests: {verdict(np.abs(a - b).max() < 1e-12)}")

    R = rng.uniform(0, 1, (15, 5)) - 0.2 * np.arange(5)
    L = sum(((5 - j) * stats.rankdata(row)[j]) for row in R for j in range(5))
    print(f"  Page's L vs explicit rank sum: {verdict(abs(rs.page_trend(R)[0] - L) < 1e-9)}")

    yy = np.repeat(np.arange(6), (730, 845, 52, 244, 192, 235))
    ms = [rs.injection_mask(yy, 0, q, 0) for q in rs.INJECTION_SHARES]
    eq = rs.injection_mask(yy, 0, rs.equal_share(yy, 0))
    ok = [int(m.sum()) for m in ms] == [365, 584, 694] and all((a <= b).all() for a, b in zip(ms, ms[1:]))
    ok &= not any(m[yy != 0].any() for m in ms) and np.bincount(yy[eq]).tolist() == [232, 268, 17, 78, 61, 75]
    print(f"  injection masks: class counts of the paper, nested shares: {verdict(ok)}")

    from sklearn.metrics import roc_auc_score
    pr, yy = rng.dirichlet(np.ones(3), 90), rng.integers(0, 3, 90)
    pr[:20] = np.round(pr[:20], 1)
    print(f"  AUC of one class (rank formula, with ties) vs scikit-learn: {verdict(abs(rs.class_auroc(pr, yy, 1) - roc_auc_score(yy == 1, pr[:, 1])) < 1e-12)}")
    pr = rng.dirichlet(np.ones(3), 90)
    ok = True
    for n_false in (1, 5, 20):
        cut = min(c for c in pr[:, 1] if (pr[yy != 1, 1] > c).sum() == n_false)
        lo_, hi_ = sorted(pr[yy != 1, 1])[-n_false - 1], sorted(pr[yy != 1, 1])[-n_false]
        ref = np.mean([v > (lo_ + hi_) / 2 for v in pr[yy == 1, 1]])
        ok &= cut >= lo_ and abs(rs.matched_recall(pr, yy, 1, n_false) - ref) < 1e-12 and sum(v > (lo_ + hi_) / 2 for v in pr[yy != 1, 1]) == n_false
    print(f"  recall at matched false positives vs explicit threshold (1, 5, 20 false calls): {verdict(ok)}")
    V = rng.random((4, 30)) < 0.4
    g2 = np.random.default_rng(3)
    a_, b_ = g2.multinomial(4, np.full(4, 1 / 4), 200), g2.multinomial(30, np.full(30, 1 / 30), 200)
    ref = [100 * V[np.repeat(np.arange(4), i)][:, np.repeat(np.arange(30), j)].mean() for i, j in zip(a_, b_)]
    out = rs.two_way_interval(V, n_boot=200, seed=3)
    print(f"  two-way bootstrap vs explicit resampling of runs and images: {verdict(np.allclose(out, (100 * V.mean(), *np.percentile(ref, [2.5, 97.5]))))}")

    x = torch.rand(2, 3, 23, 31)
    ok = True
    for taps in rs.AA_TAPS.values():
        k1 = np.array(taps, float)
        k2 = np.outer(k1, k1) / np.outer(k1, k1).sum()
        a = rs.Blur(3, taps)(x).numpy()
        b = np.stack([[ndimage.convolve(x[i, c].numpy().astype(float), k2, mode="mirror") for c in range(3)] for i in range(2)])
        ok &= np.abs(a - b).max() < 1e-6
    print(f"  binomial Blur (7 and 5 taps, reflect) vs scipy.ndimage.convolve(mode='mirror'): {verdict(ok)}")

    img = torch.rand(1, 3, 64, 64)
    ok = True
    for r in (32, 16, 8):
        a = rs.degrade(img, r, 64)[0].numpy()
        lo_np = img[0].numpy().reshape(3, r, 64 // r, r, 64 // r).mean((2, 4))
        src = np.clip((np.arange(64) + 0.5) * r / 64 - 0.5, 0, r - 1)
        i0 = np.floor(src).astype(int)
        i1 = np.minimum(i0 + 1, r - 1)
        w = src - i0
        rows = lo_np[:, i0, :] * (1 - w)[None, :, None] + lo_np[:, i1, :] * w[None, :, None]
        b = rows[:, :, i0] * (1 - w)[None, None, :] + rows[:, :, i1] * w[None, None, :]
        pil = np.stack([np.asarray(Image.fromarray(img[0, c].numpy(), "F").resize((r, r), Image.BOX)
                                   .resize((64, 64), Image.BILINEAR)) for c in range(3)])
        ok &= np.abs(a - np.clip(b, 0, 1)).max() < 1e-5 and np.abs(a - pil).max() < 1e-5
    print(f"  D_r vs numpy block mean + half-pixel bilinear and vs PIL BOX + BILINEAR (r = 32, 16, 8): {verdict(ok)}")

    g = rng.uniform(0, 255, (64, 64))
    k = np.arange(64)
    M = np.sqrt(2 / 64) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 128)
    M[0] /= np.sqrt(2)
    C = (M @ g @ M.T) ** 2
    uv = k[:, None] + k[None, :]
    ref = C[uv > 16].sum() / (C.sum() - C[0, 0])
    print(f"  rho_HF (scipy dctn) vs explicit DCT-II matrix: {verdict(abs(rs.hf_share(g) - ref) < 1e-12)}")

    pt = torch.softmax(torch.randn(7, 3), 1)
    pd_ = torch.softmax(torch.randn(7, 4), 1)
    fl = [1, 4]
    a = rs.combine_heads(pt, pd_, fl, 6).numpy()
    b = np.zeros((7, 6))
    for i in range(7):
        for j, c in enumerate(fl):
            b[i, c] = pt[i, j]
        for j, c in enumerate([0, 2, 3, 5]):
            b[i, c] = pt[i, -1] * pd_[i, j]
    print(f"  RDC head combination (Eq. rdccombine) vs per-image loop: {verdict(np.abs(a - b).max() < 1e-6)}")

    pr = rng.dirichlet(np.ones(4), 500)
    yy = rng.integers(0, 4, 500)
    conf, hit = pr.max(1), pr.argmax(1) == yy
    e = 0.0
    for bi in range(rs.ECE_BINS):
        m = [i for i in range(500) if bi / rs.ECE_BINS < conf[i] <= (bi + 1) / rs.ECE_BINS]
        if m:
            e += len(m) / 500 * abs(np.mean(hit[m]) - np.mean(conf[m]))
    print(f"  ECE (15 bins) vs per-image loop: {verdict(abs(rs.ece(pr, yy) - e) < 1e-12)}")

    z = torch.randn(5, 8, requires_grad=True)
    rs.GradReverse.apply(z, 0.37).sum().backward()
    print(f"  gradient reversal (autograd) vs analytic -lambda: {verdict(torch.allclose(z.grad, torch.full_like(z, -0.37)))}")


if __name__ == "__main__":
    main()
