"""Reference implementation of the methods in "When medical image classifiers learn resolution
instead of disease: a shortcut-injection test of whether fixes work".

Every function corresponds to a numbered equation or a named procedure in the paper.
Choices that affect results are module constants or arguments (collected per run in
`Recipe`), never hidden defaults.

Map from the paper to this module:
  Eq. (degrade), resolution operator D_r ............ degrade
  Pixel-level audit, Eq. (hfshare) rho_HF ........... laplacian_variance, hf_share,
                                                      sharpness_descriptors, audit_flags,
                                                      injected_audit_inputs, require_sharpness_flag
  Perceptual hash, 8 rotations/reflections .......... phash_bits, dihedral, phash_distance
  Groups (connected components), MD5, exposure ...... UnionFind, connected_groups,
                                                      feature_links, exact_duplicates, exposed
  Grouped and random folds .......................... grouped_folds, random_folds
  Res-aug, SRC, ADV, AugMix, Blur, JPEG ............. train_step (configs in CONFIGS),
                                                      GradReverse, grl_lambda, degradation_bin
  Injection at the stored size, chain test .......... inject, chain_view, training_views
  Graded injection, equal shrinking ................. injection_mask, equal_share
  Canon, FP-canon Eq. (fpcanon) ..................... canon_view, fp_canon
  Canon-24 ablation (24 px, nothing else) ........... train_step, predict (config "canon24")
  FP-canon without pre-filter (ablation) ............ fp_canon(prefilter=False), config "fpnopf"
  RDC / RDC-fp, Eqs. (rdcloss), (rdccombine) ........ TwoHeadClassifier, two_head_loss,
                                                      combine_heads
  Route-aug (matched / mismatched) .................. route_aug
  Anti-aliased ConvNeXt-T ........................... Blur, antialias
  Photo-aug (colour jitter, greyscale, blur) ........ photo_aug, config "photoaug"
  Models, training recipe, entry point .............. build_model, lr_factor, train_model,
                                                      predict, run_unit
  Eq. (drop), Eq. (chain), shrink test, metrics ..... sharp_recall_drop, chain_difference,
                                                      shrink_test_rate, class_recall, macro_f1, ece
  Statistical analysis .............................. rng_for, bootstrap_ci, wilcoxon_p,
                                                      benjamini_hochberg, rank_biserial,
                                                      corrected_t_interval, nadeau_bengio_p,
                                                      paired_summary, unpaired_summary,
                                                      mcnemar_per_seed, friedman, holm,
                                                      page_trend, patient_recall_drop
  Exploratory threshold checks ...................... class_auroc, matched_recall, correct_for_share,
                                                      false_call_rate
  Exposed images, random vs grouped split ........... exposure_contrast
  Trained models on external photographs ............ two_way_interval, native_vs_shrunk
  Table "Pre-specified decision rules" .............. phenomenon_rule, immunity_rule, chain_rule,
                                                      affordability_rule, recovery_rule, kill_rule,
                                                      shrink_rule, rdc_fix_rule, rdc_parity_rule
  Spectral analysis of the model inputs ............. spectral_routes, radial_log_power,
                                                      patient_bootstrap, spectral_difference_db,
                                                      linear_probe_auc
"""

import hashlib
import io
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.fft import dct, dctn

__all__ = [
    "IMG_STORE", "IMG_SIZE", "TEST_RES", "SEEDS", "N_FOLDS", "EPOCHS", "BATCH", "LR", "WEIGHT_DECAY",
    "WARMUP_EPOCHS", "BACKBONES", "INJECTIONS", "INJECTION_SHARES", "MASK_SEED", "TRAIN_RES_RANGE", "RES_BINS", "CANON_RES", "CANON_JITTER",
    "CANON24_RES", "FP_RES_RANGE", "FP_RES_TEST", "FP_PREFILTER", "FP_MODES", "FP_SIGMA", "FP_SIGMA_TEST", "FP_NOISE",
    "FP_NOISE_TEST", "ROUTE_P", "ROUTE_RANGE", "ROUTE_MM_DOWN", "ROUTE_MM_UP", "AA_TAPS", "AA_STRIDES",
    "PHOTO_JITTER", "PHOTO_P", "PHOTO_BLUR_KERNEL", "PHOTO_BLUR_SIGMA",
    "PHASH_SIZE", "PHASH_MAX_BITS", "FEAT_COS_MIN", "FLAG_RECALL", "RF_TREES", "N_BOOT", "ECE_BINS",
    "PHENOMENON_DROP", "ALPHA", "IMMUNITY_DROP", "IMMUNITY_CI_LO", "IMMUNITY_F1_CI_LO", "REF_RECALL_FLOOR",
    "CHAIN_MAX", "INJ_RECALL_FLOOR", "AFFORDABLE_CI_LO", "KILL_COST", "SHRINK_MAX", "RDC_FIX_DROP",
    "RDC_FIX_CI_LO", "RDC_PARITY_CI_LO", "SPECTRUM_SEED", "SPECTRUM_BOOT", "PROBE_BOOT", "SPECTRUM_BANDS",
    "CONFIGS", "Recipe", "unit_seed",
    "degrade", "load_image", "laplacian_variance", "hf_share", "sharpness_descriptors", "audit_features",
    "injected_audit_inputs", "require_sharpness_flag", "audit_flags", "phash_bits", "dihedral", "phash_distance", "UnionFind", "connected_groups",
    "feature_links", "exact_duplicates", "grouped_folds", "random_folds", "exposed",
    "inject", "equal_share", "injection_mask", "chain_view", "route_aug", "photo_aug", "training_views", "test_views", "canon_view", "fp_canon",
    "GradReverse", "grl_lambda", "degradation_bin", "TwoHeadClassifier", "two_head_loss", "combine_heads",
    "Blur", "antialias", "build_model", "lr_factor", "train_step", "train_model", "predict", "run_unit",
    "class_recall", "sharp_recall_drop", "chain_difference", "shrink_test_rate", "macro_f1", "ece",
    "rng_for", "bootstrap_ci", "wilcoxon_p", "benjamini_hochberg", "rank_biserial", "corrected_t_interval",
    "nadeau_bengio_p", "paired_summary", "unpaired_summary", "mcnemar_per_seed", "friedman",
    "holm", "page_trend", "patient_recall_drop", "class_auroc", "false_call_rate", "matched_recall", "correct_for_share",
    "exposure_contrast", "two_way_interval", "native_vs_shrunk",
    "phenomenon_rule", "immunity_rule", "chain_rule", "affordability_rule", "recovery_rule", "kill_rule",
    "shrink_rule", "rdc_fix_rule", "rdc_parity_rule",
    "spectral_routes", "radial_log_power", "patient_bootstrap", "spectral_difference_db", "linear_probe_auc",
]

IMG_STORE, IMG_SIZE = 256, 224
TEST_RES = (224, 112, 56, 32)
SEEDS = (0, 1, 2)
N_FOLDS = 5
EPOCHS = 12
BATCH = 32
LR, WEIGHT_DECAY, WARMUP_EPOCHS = 2e-4, 0.05, 1
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BACKBONES = {"convnext_tiny": "convnext_tiny.fb_in1k", "densenet121": "densenet121.ra_in1k",
             "deit_small": "deit_small_patch16_224.fb_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k"}

INJECTIONS = {"ACK": 56, "BCC": 40}
INJECTION_SHARES = (0.50, 0.80, 0.95)
MASK_SEED = 777
TRAIN_RES_RANGE = (32, 224)
RES_BINS = (160, 96, 56)
CONS_LAMBDA, ADV_WEIGHT, ADV_HIDDEN = 1.0, 1.0, 128
AUG_P = 0.5
BLUR_KERNEL, BLUR_SIGMA = 9, (0.1, 3.0)
JPEG_QUALITY = (10, 90)

CANON_RES = 45
CANON_JITTER = (32, 45)
CANON24_RES = 24
FP_RES_RANGE, FP_RES_TEST = (20, 28), 24
FP_PREFILTER = (0.8, 1.2)
FP_MODES = ("area", "bilinear", "bicubic")
FP_SIGMA, FP_SIGMA_TEST = (0.3, 0.9), 0.6
FP_NOISE, FP_NOISE_TEST = (0.01, 0.04), 0.025
FP_LOWPASS_KERNEL = 5

ROUTE_P, ROUTE_RANGE = 0.5, (32, 112)
ROUTE_MM_DOWN, ROUTE_MM_UP = ("bilinear", "bicubic"), "bicubic"
AA_TAPS = {4: (1, 6, 15, 20, 15, 6, 1), 2: (1, 4, 6, 4, 1)}
AA_STRIDES = (4, 2, 2, 2)
PHOTO_JITTER = (0.4, 0.4, 0.2, 0.1)
PHOTO_P = (0.8, 0.2, 0.5)
PHOTO_BLUR_KERNEL, PHOTO_BLUR_SIGMA = 13, (0.1, 2.0)

PHASH_SIZE, PHASH_BLOCK, PHASH_MAX_BITS = 32, 8, 6
FEAT_COS_MIN = 0.98
FLAG_RECALL = 0.90
RF_TREES, AUDIT_FOLDS, AUDIT_SEED = 300, 5, 0

N_BOOT = 10000
ECE_BINS = 15

PHENOMENON_DROP, ALPHA = -5.0, 0.05
IMMUNITY_DROP, IMMUNITY_CI_LO, IMMUNITY_F1_CI_LO, REF_RECALL_FLOOR = -5.0, -10.0, -5.0, 0.60
CHAIN_MAX, INJ_RECALL_FLOOR = 5.0, 0.50
AFFORDABLE_CI_LO = -2.0
KILL_COST = -1.0
SHRINK_MAX = 0.01
RDC_FIX_DROP, RDC_FIX_CI_LO = -2.0, -2.0
RDC_PARITY_CI_LO = -0.5

SPECTRUM_SEED, SPECTRUM_BOOT, PROBE_BOOT = 20261108, 2000, 1000
SPECTRUM_BANDS = {"low_1_10": (1, 10), "mid_11_22": (11, 22), "near_23_24": (23, 24), "high_25_112": (25, 112)}

CONFIGS = ("plain", "resaug1", "resaug2", "src", "adv", "augmix", "blur", "jpeg", "canon", "fpcanon",
           "rdc", "rdcfp", "routeaug", "routeaug_mm", "aaconvnext", "photoaug", "canon24", "fpnopf")


@dataclass(frozen=True)
class Recipe:
    """Every size and training setting of one run (Table "tab:hyper" and Table "tab:configs")."""
    store: int = IMG_STORE
    size: int = IMG_SIZE
    test_res: tuple = TEST_RES
    train_res: tuple = TRAIN_RES_RANGE
    res_bins: tuple = RES_BINS
    canon_res: int = CANON_RES
    canon_jitter: tuple = CANON_JITTER
    canon24_res: int = CANON24_RES
    fp_res: tuple = FP_RES_RANGE
    fp_res_test: int = FP_RES_TEST
    fp_prefilter: tuple = FP_PREFILTER
    fp_modes: tuple = FP_MODES
    fp_sigma: tuple = FP_SIGMA
    fp_sigma_test: float = FP_SIGMA_TEST
    fp_noise: tuple = FP_NOISE
    fp_noise_test: float = FP_NOISE_TEST
    route_p: float = ROUTE_P
    route_range: tuple = ROUTE_RANGE
    photo_jitter: tuple = PHOTO_JITTER
    photo_p: tuple = PHOTO_P
    photo_blur_kernel: int = PHOTO_BLUR_KERNEL
    photo_blur_sigma: tuple = PHOTO_BLUR_SIGMA
    aug_p: float = AUG_P
    blur_kernel: int = BLUR_KERNEL
    blur_sigma: tuple = BLUR_SIGMA
    jpeg_quality: tuple = JPEG_QUALITY
    cons_lambda: float = CONS_LAMBDA
    adv_weight: float = ADV_WEIGHT
    epochs: int = EPOCHS
    batch: int = BATCH
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    warmup_epochs: int = WARMUP_EPOCHS

    def but(self, **kw):
        return replace(self, **kw)


def unit_seed(seed, fold):
    """Each run is seeded with 1000 * seed + fold."""
    return 1000 * seed + fold


def degrade(x, r, size=IMG_SIZE):
    """Eq. (degrade): D_r(x) = U(A_r(x)), area down to r x r, bilinear back to size; D_r(x) = x for r >= size."""
    if r >= size:
        return x
    lo = F.interpolate(x, size=(r, r), mode="area")
    return F.interpolate(lo, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1)


def load_image(src, store=IMG_STORE, hash_size=PHASH_SIZE):
    """Read one file (path or bytes): stored RGB image (bilinear, aspect not kept), grey thumbnail for the hash, file metadata."""
    from PIL import Image
    if isinstance(src, (bytes, bytearray)):
        raw = bytes(src)
    else:
        with open(src, "rb") as fh:
            raw = fh.read()
    im = Image.open(io.BytesIO(raw))
    fmt, mode, (w, h) = im.format, im.mode, im.size
    if min(w, h) > 4 * store:
        im.draft("RGB", (2 * store, 2 * store))
        im = im.reduce(max(1, min(im.size) // (2 * store)))
    im = im.convert("RGB")
    stored = np.asarray(im.resize((store, store), Image.BILINEAR))
    g = np.asarray(im.convert("L").resize((hash_size, hash_size), Image.LANCZOS), np.float32)
    ext = "." + (fmt or "unknown").lower()
    meta = dict(width=w, height=h, bytes=len(raw), ext=ext, mode=mode, md5=hashlib.md5(raw).hexdigest())
    return stored, g, meta


def laplacian_variance(g):
    """Variance of the four-neighbour discrete Laplacian of a grey image."""
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def hf_share(g):
    """Eq. (hfshare): share of non-DC DCT energy with u + v > n/4 (u + v > 64 at 256 px)."""
    c = dctn(g, norm="ortho") ** 2
    u = np.add.outer(np.arange(g.shape[0]), np.arange(g.shape[1]))
    tot = c.sum() - c[0, 0]
    return float(c[u > g.shape[0] // 4].sum() / max(tot, 1e-9))


def sharpness_descriptors(stored_u8):
    """The two sharpness descriptors on the grey stored image (channel mean)."""
    g = stored_u8.astype(np.float32).mean(2)
    return laplacian_variance(g), hf_share(g)


def audit_features(meta, lap_var, hf):
    """Metadata-model features: width, height, file size, sharpness, aspect, pixel count, one-hot extension and colour mode."""
    w = np.asarray([m["width"] for m in meta], float)
    h = np.asarray([m["height"] for m in meta], float)
    cols = [w, h, np.asarray([m["bytes"] for m in meta], float), np.asarray(lap_var, float),
            np.asarray(hf, float), w / h, w * h]
    for key in ("ext", "mode"):
        v = np.asarray([m[key] for m in meta])
        cols += [(v == u).astype(float) for u in np.unique(v)]
    return np.column_stack(cols)


def injected_audit_inputs(stored, meta, y, inject_class, s, store=IMG_STORE, inject_mask=None):
    """Audit inputs of an injected dataset: the injected class's files are described as s x s and its
    sharpness is computed on the injected view (BOX down to s, bilinear back to the stored size).
    With inject_mask, only the marked images are treated this way (partial designs)."""
    from PIL import Image
    meta = [dict(m) for m in meta]
    lap, hf = np.zeros(len(stored)), np.zeros(len(stored))
    for i, a in enumerate(stored):
        if (y[i] == inject_class if inject_mask is None else inject_mask[i]):
            meta[i]["width"] = meta[i]["height"] = s
            a = np.asarray(Image.fromarray(a).resize((s, s), Image.BOX).resize((store, store), Image.BILINEAR))
        lap[i], hf[i] = sharpness_descriptors(a)
    return meta, lap, hf


def require_sharpness_flag(audit, class_name):
    """Injection gate: training starts only if the sharpness-only model flags the injected class."""
    if class_name not in audit["sharpness"]["flagged"]:
        raise RuntimeError(f"sharpness alone does not flag {class_name} "
                           f"(recall {audit['sharpness']['recall'][class_name]:.3f}); injection too weak")
    return True


def audit_flags(X_meta, X_sharp, y, groups, classes, flag_recall=FLAG_RECALL, n_trees=RF_TREES,
                n_folds=AUDIT_FOLDS, seed=AUDIT_SEED):
    """Pixel-level shortcut audit: two random forests scored out of fold with grouped CV.

    A class is flagged when a model recovers it with out-of-fold recall above flag_recall.
    Returns per-class recalls of the metadata and sharpness-only models and both flag lists.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y)
    out = {}
    for name, X, scale in (("metadata", X_meta, True), ("sharpness", X_sharp, False)):
        oof = np.zeros(len(y), int)
        for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, groups):
            mu, sd = (X[tr].mean(0), X[tr].std(0) + 1e-9) if scale else (0.0, 1.0)
            rf = RandomForestClassifier(n_trees, random_state=seed, n_jobs=-1).fit((X[tr] - mu) / sd, y[tr])
            oof[te] = rf.predict((X[te] - mu) / sd)
        cm = confusion_matrix(y, oof, labels=range(len(classes)))
        rec = cm.diagonal() / np.maximum(1, cm.sum(1))
        out[name] = dict(acc=float((oof == y).mean()), recall={c: float(r) for c, r in zip(classes, rec)},
                         flagged=[c for c, r in zip(classes, rec) if r > flag_recall])
    return out


def phash_bits(g):
    """64-bit perceptual hash: top-left 8 x 8 DCT block of the 32 x 32 grey thumbnail, thresholded at its median."""
    c = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:PHASH_BLOCK, :PHASH_BLOCK]
    return (c > np.median(c)).flatten()


def dihedral(g):
    """The eight rotations and reflections of a square image."""
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        out += [r, r[:, ::-1]]
    return out


def phash_distance(g32):
    """Pairwise distance: smallest Hamming distance over the eight symmetries of one image (64 on the diagonal)."""
    H0 = np.stack([phash_bits(g) for g in g32])
    HT = np.stack([[phash_bits(t) for t in dihedral(g)] for g in g32])
    D = np.full((len(g32), len(g32)), PHASH_BLOCK ** 2, np.int16)
    for t in range(8):
        D = np.minimum(D, (H0[:, None, :] != HT[None, :, t, :]).sum(-1).astype(np.int16))
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, PHASH_BLOCK ** 2)
    return D


class UnionFind:
    """Disjoint sets with path halving and union by size."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def connected_groups(*links):
    """Groups = connected components of the union of boolean link matrices, labelled by first member index."""
    n = links[0].shape[0]
    uf = UnionFind(n)
    adj = np.zeros((n, n), bool)
    for L in links:
        adj |= np.asarray(L, bool)
    for i, j in np.argwhere(np.triu(adj | adj.T, 1)):
        uf.union(int(i), int(j))
    roots = [uf.find(i) for i in range(n)]
    label, out = {}, np.empty(n, int)
    for i, r in enumerate(roots):
        out[i] = label.setdefault(r, len(label))
    return out


def feature_links(F, cos_min=FEAT_COS_MIN, valid=None):
    """Links between images whose feature vectors have cosine similarity at least cos_min."""
    F = np.asarray(F, np.float32)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    C = F @ F.T
    np.fill_diagonal(C, -1)
    if valid is not None:
        C[~valid] = -1
        C[:, ~valid] = -1
    return C >= cos_min


def exact_duplicates(md5s):
    """Boolean mask of files whose MD5 appears more than once."""
    _, inv, cnt = np.unique(np.asarray(md5s), return_inverse=True, return_counts=True)
    return cnt[inv] > 1


def grouped_folds(y, groups, seed, n_folds=N_FOLDS):
    """Stratified group split (shuffled): fold index per image, no group crosses a fold boundary."""
    from sklearn.model_selection import StratifiedGroupKFold
    fo = np.zeros(len(y), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)):
        fo[te] = f
    return fo


def random_folds(y, seed, n_folds=N_FOLDS):
    """Random stratified split (shuffled), used only to measure leakage."""
    from sklearn.model_selection import StratifiedKFold
    fo = np.zeros(len(y), int)
    for f, (_, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        fo[te] = f
    return fo


def exposed(groups, folds):
    """A test image is exposed when another member of its group lies in a different fold (so in its training part)."""
    groups, folds = np.asarray(groups), np.asarray(folds)
    ex = np.zeros(len(groups), bool)
    for gid in np.where(np.bincount(groups) > 1)[0]:
        mem = np.where(groups == gid)[0]
        for i in mem:
            ex[i] = (folds[mem] != folds[i]).any()
    return ex


def inject(x_store, s, store=IMG_STORE):
    """Shortcut injection: D_s applied at the stored size (A_s, bilinear back to store), before the crop."""
    return degrade(x_store, s, store)


def equal_share(y, inject_class):
    """Share of every class shrunk in the equal-shrinking control: that of the injected class in the dataset, so that
    about as many images are shrunk as in the full injection (731 against 730 for ACK on PAD-UFES-20)."""
    return float((np.asarray(y) == inject_class).mean())


def injection_mask(y, seed, share=1.0, inject_class=None):
    """Boolean mask of the images whose TRAINING copy is shrunk.

    Graded injection: a share of `inject_class` only. Equal shrinking: inject_class=None, the same share of every class.
    The order within each class is drawn once per seed, for every class, so a larger share contains the smaller ones.
    """
    y = np.asarray(y)
    g = np.random.default_rng(MASK_SEED + seed)
    m = np.zeros(len(y), bool)
    for c in range(int(y.max()) + 1):
        order = g.permutation(np.where(y == c)[0])
        if inject_class is None or c == inject_class:
            m[order[:int(round(share * len(order)))]] = True
    return m


def chain_view(x_crop, s, size=IMG_SIZE):
    """Chain test view: the test crop itself shrunk to the injected size s."""
    return degrade(x_crop, s, size)


def route_aug(x_store, rng, matched=True, recipe=None):
    """Route-aug (in place) on a batch at the stored size, before the crop, each image with probability route_p.

    matched: area down to s ~ U{32..112}, bilinear up (the injection's operator).
    mismatched: antialiased bilinear or bicubic down (drawn per image), bicubic up.
    """
    rc = recipe or Recipe()
    for j in np.where(rng.random(len(x_store)) < rc.route_p)[0]:
        s = int(rng.integers(rc.route_range[0], rc.route_range[1] + 1))
        xj = x_store[j:j + 1]
        if matched:
            x_store[j:j + 1] = degrade(xj, s, rc.store)
        else:
            mode = ROUTE_MM_DOWN[int(rng.integers(len(ROUTE_MM_DOWN)))]
            lo = F.interpolate(xj, size=(s, s), mode=mode, align_corners=False, antialias=True)
            x_store[j:j + 1] = F.interpolate(lo, size=(rc.store, rc.store), mode=ROUTE_MM_UP, align_corners=False).clamp(0, 1)
    return x_store


def photo_aug(x, rng, recipe=None):
    """Photo-aug on the training crops, drawn per image: colour jitter (probability 0.8; brightness and contrast 0.4,
    saturation 0.2, hue 0.1), greyscale (0.2) and Gaussian blur (0.5; 13 x 13, sigma ~ U(0.1, 2.0)). Test images are
    not changed. The jitter strengths come from torch's global generator, which run_unit seeds."""
    from torchvision.transforms import ColorJitter
    from torchvision.transforms.functional import gaussian_blur, rgb_to_grayscale
    rc = recipe or Recipe()
    jitter = ColorJitter(*rc.photo_jitter)
    out = []
    for im in x:
        p, s = rng.random(3), float(rng.uniform(rc.photo_blur_sigma[0], rc.photo_blur_sigma[1]))
        if p[0] < rc.photo_p[0]:
            im = jitter(im)
        if p[1] < rc.photo_p[1]:
            im = rgb_to_grayscale(im, num_output_channels=3)
        if p[2] < rc.photo_p[2]:
            im = gaussian_blur(im, [rc.photo_blur_kernel] * 2, [s, s])
        out.append(im)
    return torch.stack(out).clamp(0, 1)


def _cpu_aug(u8, kind, rng, recipe):
    t = torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1)
    if kind == "augmix":
        from torchvision.transforms import AugMix
        t = AugMix()(t)
    elif kind == "jpeg":
        from torchvision.io import decode_jpeg, encode_jpeg
        t = decode_jpeg(encode_jpeg(t, quality=int(rng.integers(recipe.jpeg_quality[0], recipe.jpeg_quality[1] + 1))))
    return t.permute(1, 2, 0).numpy()


def training_views(u8, rng, recipe=None, cpu_kind=None, inject_mask=None, inject_size=None, route=None, device="cpu"):
    """Training input: optional AugMix/JPEG on half the batch, injection and Route-aug at the stored size,
    then a random crop and a horizontal flip with probability 0.5. u8 is (B, store, store, 3)."""
    rc = recipe or Recipe()
    arr = np.array(u8, copy=True)
    if cpu_kind:
        for j in np.where(rng.random(len(arr)) < rc.aug_p)[0]:
            arr[j] = _cpu_aug(arr[j], cpu_kind, rng, rc)
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float().div_(255)
    if inject_mask is not None and np.any(inject_mask):
        m = torch.from_numpy(np.asarray(inject_mask)).to(device)
        x[m] = inject(x[m], inject_size, rc.store)
    if route:
        x = route_aug(x, rng, matched=(route == "exact"), recipe=rc)
    off = rc.store - rc.size
    crops = []
    for j in range(len(arr)):
        u, v = rng.integers(0, off + 1, 2)
        c = x[j, :, u:u + rc.size, v:v + rc.size]
        crops.append(torch.flip(c, [2]) if rng.random() < 0.5 else c)
    return torch.stack(crops)


def test_views(u8, recipe=None, device="cpu"):
    """Test input: the centre crop of the stored image."""
    rc = recipe or Recipe()
    x = torch.from_numpy(np.asarray(u8)).to(device).permute(0, 3, 1, 2).float().div_(255)
    o = (rc.store - rc.size) // 2
    return x[:, :, o:o + rc.size, o:o + rc.size]


def canon_view(x, r=None, recipe=None):
    """Canon: D_45(x) in training; at test D_45(D_r(x)) for r > 45, D_r(x) otherwise. Pass r=None for training."""
    rc = recipe or Recipe()
    if r is None:
        return degrade(x, rc.canon_res, rc.size)
    xr = degrade(x, r, rc.size)
    return degrade(xr, rc.canon_res, rc.size) if r > rc.canon_res else xr


def fp_canon(x, rng, train, recipe=None, prefilter=True):
    """Eq. (fpcanon): F_FP(x) = U(clip(G_sl * K_r(G_sp * x) + eta * eps)), sigma_p = u (size/r - 1) / 2.

    Training draws r, u, the kernel, sigma_l and eta once per batch; test uses r = 24, area,
    u = 1, sigma_l = 0.6, eta = 0.025, with noise drawn from the run's seeded generator.
    prefilter=False skips G_sp (the "FP-canon without pre-filter" ablation); u is still drawn,
    so every other random draw matches FP-canon.
    """
    from torchvision.transforms.functional import gaussian_blur
    rc = recipe or Recipe()
    if train:
        r = int(rng.integers(rc.fp_res[0], rc.fp_res[1] + 1))
        mode = rc.fp_modes[int(rng.integers(len(rc.fp_modes)))]
        s = float(rng.uniform(rc.fp_sigma[0], rc.fp_sigma[1]))
        eta = float(rng.uniform(rc.fp_noise[0], rc.fp_noise[1]))
        u = float(rng.uniform(rc.fp_prefilter[0], rc.fp_prefilter[1]))
    else:
        r, mode, s, eta, u = rc.fp_res_test, "area", rc.fp_sigma_test, rc.fp_noise_test, 1.0
    sp = u * 0.5 * (rc.size / r - 1)
    k = 2 * int(np.ceil(3 * sp)) + 1
    if prefilter:
        x = gaussian_blur(x, [k, k], [sp, sp])
    kw = {} if mode == "area" else dict(align_corners=False, antialias=True)
    lo = F.interpolate(x, size=(r, r), mode=mode, **kw)
    lo = gaussian_blur(lo, [FP_LOWPASS_KERNEL, FP_LOWPASS_KERNEL], [s, s])
    g = torch.from_numpy(rng.standard_normal(tuple(lo.shape)).astype(np.float32)).to(lo.device)
    lo = (lo + eta * g).clamp(0, 1)
    return F.interpolate(lo, size=(rc.size, rc.size), mode="bilinear", align_corners=False).clamp(0, 1)


class GradReverse(torch.autograd.Function):
    """Gradient-reversal layer (ADV): identity forward, gradient times -lambda backward."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl_lambda(progress):
    """Reversal coefficient 2 / (1 + exp(-10 p)) - 1 over training progress p."""
    return 2.0 / (1.0 + np.exp(-10 * progress)) - 1.0


def degradation_bin(r, bins=RES_BINS):
    """ADV target: 0 for r >= 160, 1 for 96 to 159, 2 for 56 to 95, 3 below 56 px."""
    return sum(r < b for b in bins)


class TwoHeadClassifier(nn.Module):
    """RDC / RDC-fp: shared backbone phi (pooled features) with a triage head h_t (flagged vs rest)
    and a diagnosis head h_d over the unflagged classes, both single linear layers."""

    def __init__(self, backbone, n_classes, flagged):
        super().__init__()
        self.backbone = backbone
        self.flagged = sorted(int(c) for c in flagged)
        self.unflagged = [c for c in range(n_classes) if c not in self.flagged]
        self.n_classes = n_classes
        self.triage = nn.Linear(backbone.num_features, len(self.flagged) + 1)
        self.diag = nn.Linear(backbone.num_features, len(self.unflagged))
        self.pretrained_cfg = getattr(backbone, "pretrained_cfg", {})

    def triage_logits(self, v_t):
        return self.triage(self.backbone(v_t))

    def diag_logits(self, v_d):
        return self.diag(self.backbone(v_d))

    def targets(self, y):
        tri = torch.full((self.n_classes,), len(self.flagged), dtype=torch.long, device=y.device)
        dia = torch.full((self.n_classes,), -100, dtype=torch.long, device=y.device)
        for i, c in enumerate(self.flagged):
            tri[c] = i
        for i, c in enumerate(self.unflagged):
            dia[c] = i
        return tri[y], dia[y]


def two_head_loss(model, v_t, v_d, y):
    """Eq. (rdcloss): CE(h_t(phi(v_t)), y_t) + CE(h_d(phi(v_d)), y_d), the second term over unflagged images only."""
    y_t, y_d = model.targets(y)
    loss = F.cross_entropy(model.triage_logits(v_t).float(), y_t)
    if (y_d >= 0).any():
        loss = loss + F.cross_entropy(model.diag_logits(v_d).float(), y_d, ignore_index=-100)
    return loss


def combine_heads(p_t, p_d, flagged, n_classes):
    """Eq. (rdccombine): p(f|x) = p_t(f|v_t); p(k|x) = p_t(rest|v_t) p_d(k|v_d) for k not flagged."""
    flagged = sorted(flagged)
    unfl = [c for c in range(n_classes) if c not in flagged]
    prob = torch.zeros(len(p_t), n_classes, dtype=p_t.dtype, device=p_t.device)
    for i, c in enumerate(flagged):
        prob[:, c] = p_t[:, i]
    prob[:, unfl] = p_t[:, -1:] * p_d
    return prob


class Blur(nn.Module):
    """Fixed binomial low-pass, depthwise, stride 1, reflect padding (anti-aliased ConvNeXt-T)."""

    def __init__(self, ch, taps):
        super().__init__()
        a = torch.tensor(taps, dtype=torch.float32)
        k = torch.outer(a, a)
        k = k / k.sum()
        self.register_buffer("k", k[None, None].repeat(ch, 1, 1, 1), persistent=False)
        self.ch, self.p = ch, len(taps) // 2

    def forward(self, x):
        return F.conv2d(F.pad(x, [self.p] * 4, mode="reflect"), self.k.to(x.dtype), groups=self.ch)


def antialias(model, taps=AA_TAPS, expected_strides=AA_STRIDES):
    """Insert Blur in front of every strided Conv2d (7 taps before the stride-4 stem, 5 before each stride-2 layer)."""
    targets = [(mod, name, child) for _, mod in model.named_modules() for name, child in mod.named_children()
               if isinstance(child, nn.Conv2d) and max(child.stride) > 1]
    strides = [max(c.stride) for _, _, c in targets]
    assert tuple(strides) == tuple(expected_strides), f"unexpected strided convolutions: {strides}"
    for mod, name, child in targets:
        setattr(mod, name, nn.Sequential(Blur(child.in_channels, taps[max(child.stride)]), child))
    return model


def build_model(config, n_classes, flagged=None, backbone="convnext_tiny", pretrained=False):
    """timm model for a configuration of Table "tab:configs". The paper used ImageNet-1k weights (pretrained=True)."""
    import timm
    tag = BACKBONES.get(backbone, backbone)
    if config in ("rdc", "rdcfp"):
        return TwoHeadClassifier(timm.create_model(tag, pretrained=pretrained, num_classes=0), n_classes, flagged)
    m = timm.create_model(tag, pretrained=pretrained, num_classes=n_classes)
    if config == "aaconvnext":
        return antialias(m)
    if config == "adv":
        m.adv_head = nn.Sequential(nn.Linear(m.num_features, ADV_HIDDEN), nn.ReLU(), nn.Linear(ADV_HIDDEN, len(RES_BINS) + 1))
    return m


def lr_factor(step, steps, warm):
    """Linear warm-up over the first epoch multiplied by a per-step cosine decay."""
    return min(1.0, (step + 1) / max(1, warm)) * 0.5 * (1 + np.cos(np.pi * min(1.0, step / max(1, steps))))


def _normaliser(model, device):
    pc = getattr(model, "pretrained_cfg", None) or {}
    mean = torch.tensor(pc.get("mean", IMAGENET_MEAN), device=device).view(1, 3, 1, 1)
    std = torch.tensor(pc.get("std", IMAGENET_STD), device=device).view(1, 3, 1, 1)
    return lambda x: (x - mean) / std


def train_step(model, x, t, config, rng, nrm, recipe=None, step=0, steps=1):
    """Loss of one batch for a configuration (x: training crops in [0, 1], t: labels)."""
    rc = recipe or Recipe()
    r = int(rng.integers(rc.train_res[0], rc.train_res[1] + 1))
    if config == "resaug1":
        sel = torch.from_numpy(rng.random(len(x)) < rc.aug_p).to(x.device)
        x = torch.where(sel[:, None, None, None], degrade(x, r, rc.size), x)
    elif config in ("blur", "canon", "fpcanon", "canon24", "fpnopf", "photoaug"):
        with torch.autocast(x.device.type, enabled=False):
            if config == "blur":
                from torchvision.transforms.functional import gaussian_blur
                sel = torch.from_numpy(rng.random(len(x)) < rc.aug_p).to(x.device)
                s = float(rng.uniform(rc.blur_sigma[0], rc.blur_sigma[1]))
                x = torch.where(sel[:, None, None, None], gaussian_blur(x, [rc.blur_kernel] * 2, [s, s]), x)
            elif config == "canon":
                x = canon_view(x, None, rc)
            elif config == "canon24":
                x = degrade(x, rc.canon24_res, rc.size)
            elif config == "photoaug":
                x = photo_aug(x, rng, rc)
            else:
                x = fp_canon(x, rng, True, rc, prefilter=config == "fpcanon")
    if config in ("resaug2", "src", "adv"):
        fh, fl = model.forward_features(nrm(x)), model.forward_features(nrm(degrade(x, r, rc.size)))
        zh, zl = model.forward_head(fh), model.forward_head(fl)
        loss = 0.5 * (F.cross_entropy(zh.float(), t) + F.cross_entropy(zl.float(), t))
        if config == "src":
            loss = loss + rc.cons_lambda * F.kl_div(torch.log_softmax(zl.float(), 1), torch.softmax(zh.float().detach(), 1),
                                                    reduction="batchmean")
        if config == "adv":
            ph, pl = model.forward_head(fh, pre_logits=True), model.forward_head(fl, pre_logits=True)
            rb = torch.cat([torch.zeros(len(t), dtype=torch.long),
                            torch.full((len(t),), degradation_bin(r, rc.res_bins), dtype=torch.long)]).to(x.device)
            ra = model.adv_head(GradReverse.apply(torch.cat([ph, pl]).float(), grl_lambda(step / max(1, steps))))
            loss = loss + rc.adv_weight * F.cross_entropy(ra, rb)
        return loss
    if config in ("rdc", "rdcfp"):
        if config == "rdcfp":
            v_t = fp_canon(x, rng, True, rc)
        else:
            v_t = degrade(x, int(rng.integers(rc.canon_jitter[0], rc.canon_jitter[1] + 1)), rc.size)
        sel = torch.from_numpy(rng.random(len(x)) < rc.aug_p).to(x.device)
        v_d = torch.where(sel[:, None, None, None], degrade(x, r, rc.size), x)
        return two_head_loss(model, nrm(v_t), nrm(v_d), t)
    return F.cross_entropy(model(nrm(x)).float(), t)


def train_model(model, images, labels, train_idx, config, seed_value, recipe=None, inject_spec=None, device="cpu",
                inject_mask=None):
    """Train for a fixed number of epochs (12 in the paper) with no early stopping and no model selection.

    AdamW, linear warm-up then per-step cosine decay, mixed float16 on CUDA.
    inject_spec = (class index, size) shrinks that class's training images at the stored size. With inject_mask, a
    boolean array over all images (see injection_mask), the marked images are shrunk to that size instead.
    Returns the generator so that test-time noise continues the run's seeded stream.
    """
    rc = recipe or Recipe()
    if inject_mask is not None and (inject_spec is None or len(inject_mask) != len(labels)):
        raise ValueError("inject_mask needs inject_spec = (class, size) and one entry per image")
    rng = np.random.default_rng(seed_value)
    model.to(device)
    nrm = _normaliser(model, device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc.lr, weight_decay=rc.weight_decay)
    spe = int(np.ceil(len(train_idx) / rc.batch))
    steps, warm = rc.epochs * spe, rc.warmup_epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: lr_factor(k, steps, warm))
    cuda = torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    cpu_kind = config if config in ("augmix", "jpeg") else None
    route = {"routeaug": "exact", "routeaug_mm": "mm"}.get(config)
    labels = np.asarray(labels)
    step, history = 0, []
    for _ in range(rc.epochs):
        model.train()
        tot, n = 0.0, 0
        order = rng.permutation(train_idx)
        for k in range(0, len(order), rc.batch):
            b = order[k:k + rc.batch]
            mask = None
            if inject_spec:
                mask = labels[b] == inject_spec[0] if inject_mask is None else np.asarray(inject_mask)[b]
            x = training_views(images[b], rng, rc, cpu_kind, mask, inject_spec[1] if inject_spec else None, route, device)
            t = torch.from_numpy(labels[b]).to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
                loss = train_step(model, x, t, config, rng, nrm, rc, step, steps)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tot += loss.item() * len(b)
            n += len(b)
        history.append(tot / n)
    return model, rng, history


def predict(model, images, test_idx, config, rng, recipe=None, resolutions=None, device="cpu"):
    """Out-of-fold probabilities at each test resolution r (the shrink test applies D_r to the test crop first).

    Canon, FP-canon and the triage view of RDC / RDC-fp are applied after D_r. Two-head models
    also return the outputs of both heads.
    """
    rc = recipe or Recipe()
    res = list(resolutions or rc.test_res)
    nrm = _normaliser(model, device)
    two = config in ("rdc", "rdcfp")
    P = {r: [] for r in res}
    H = {f"{h}_{r}": [] for r in res for h in ("triage", "diag")} if two else {}
    model.eval()
    cuda = torch.device(device).type == "cuda"
    with torch.no_grad(), torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
        for k in range(0, len(test_idx), rc.batch):
            x = test_views(images[test_idx[k:k + rc.batch]], rc, device)
            for r in res:
                xr = degrade(x, r, rc.size)
                if config == "canon":
                    prob = torch.softmax(model(nrm(canon_view(x, r, rc))).float(), 1)
                elif config in ("fpcanon", "fpnopf"):
                    v = fp_canon(xr, rng, False, rc, prefilter=config == "fpcanon")
                    prob = torch.softmax(model(nrm(v)).float(), 1)
                elif config == "canon24":
                    v = degrade(xr, rc.canon24_res, rc.size) if r > rc.canon24_res else xr
                    prob = torch.softmax(model(nrm(v)).float(), 1)
                elif two:
                    v_t = fp_canon(xr, rng, False, rc) if config == "rdcfp" else canon_view(x, r, rc)
                    pt = torch.softmax(model.triage_logits(nrm(v_t)).float(), 1)
                    pd_ = torch.softmax(model.diag_logits(nrm(xr)).float(), 1)
                    prob = combine_heads(pt, pd_, model.flagged, model.n_classes)
                    H[f"triage_{r}"].append(pt.cpu().numpy())
                    H[f"diag_{r}"].append(pd_.cpu().numpy())
                else:
                    prob = torch.softmax(model(nrm(xr)).float(), 1)
                P[r].append(prob.cpu().numpy())
    out = {r: np.concatenate(v) for r, v in P.items()}
    out.update({k: np.concatenate(v) for k, v in H.items()})
    return out


def run_unit(images, labels, folds, fold, seed, config, n_classes, build=None, recipe=None, inject_spec=None,
             flagged=None, backbone="convnext_tiny", device="cpu", inject_mask=None):
    """One seed-fold unit: seed with 1000 * seed + fold, build, train on the other folds, predict the test fold.

    The test resolutions are extended with the injected size so that the chain test can be read off.
    """
    import random

    rc = recipe or Recipe()
    sv = unit_seed(seed, fold)
    random.seed(sv)
    np.random.seed(sv)
    torch.manual_seed(sv)
    folds = np.asarray(folds)
    tr, te = np.where(folds != fold)[0], np.where(folds == fold)[0]
    model = build() if build else build_model(config, n_classes, flagged, backbone)
    model, rng, hist = train_model(model, images, labels, tr, config, sv, rc, inject_spec, device, inject_mask)
    res = list(rc.test_res) + ([inject_spec[1]] if inject_spec and inject_spec[1] not in rc.test_res else [])
    out = predict(model, images, te, config, rng, rc, res, device)
    return dict(idx=te, y=np.asarray(labels)[te], prob=out, train_loss=hist)


def class_recall(prob, y, c):
    """Recall R_c of class c from probabilities (0 when c is absent)."""
    m = np.asarray(y) == c
    return float((np.asarray(prob)[m].argmax(1) == c).mean()) if m.any() else 0.0


def sharp_recall_drop(recall_inj_224, recall_ref_224):
    """Eq. (drop): Delta_c = 100 [R_c^224(M_inj) - R_c^224(M_ref)], per paired unit."""
    return 100.0 * (np.asarray(recall_inj_224, float) - np.asarray(recall_ref_224, float))


def chain_difference(recall_inj_s, recall_inj_224):
    """Eq. (chain): delta_c^chain = 100 |R_c^s(M_inj) - R_c^224(M_inj)|."""
    return 100.0 * np.abs(np.asarray(recall_inj_s, float) - np.asarray(recall_inj_224, float))


def shrink_test_rate(prob, y, lowres_class):
    """Low-resolution attraction: share of test images of other classes predicted as the low-resolution class."""
    a, y = np.asarray(prob).argmax(1), np.asarray(y)
    o = y != lowres_class
    return float((a[o] == lowres_class).mean()) if o.any() else np.nan


def macro_f1(prob, y, n_classes):
    """Macro-F1 over all classes."""
    from sklearn.metrics import f1_score
    return float(f1_score(y, np.asarray(prob).argmax(1), average="macro", labels=range(n_classes), zero_division=0))


def ece(p, y, bins=ECE_BINS):
    """Expected calibration error with equal-width confidence bins."""
    p = np.asarray(p)
    conf, hit = p.max(1), (p.argmax(1) == np.asarray(y)).astype(float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def rng_for(*arrays):
    """Bootstrap generator seeded from the data being resampled, so each comparison's interval stands on its own."""
    h = hashlib.md5(b"".join(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes() for a in arrays)).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def bootstrap_ci(d, n_boot=N_BOOT):
    """95% percentile bootstrap interval of the mean over units, data-seeded."""
    d = np.asarray(d, float)
    bs = rng_for(d).choice(d, (n_boot, len(d))).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def wilcoxon_p(d):
    """Paired Wilcoxon signed-rank p-value (zero differences dropped; 1.0 when every difference is zero)."""
    d = np.asarray(d, float)
    if not np.any(d != 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p-values within one family (missing values count as 1)."""
    p = np.where(np.isnan(np.asarray(p, float)), 1.0, np.asarray(p, float))
    m = len(p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    return out


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = stats.rankdata(np.abs(d))
    return float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum())


def corrected_t_interval(d, n_folds=N_FOLDS, level=0.95):
    """Nadeau-Bengio corrected repeated k-fold interval: variance factor 1/K + 1/(k - 1), K - 1 degrees of freedom."""
    d = np.asarray(d, float)
    K = len(d)
    h = stats.t.ppf(0.5 + level / 2, K - 1) * np.sqrt((1.0 / K + 1.0 / (n_folds - 1)) * d.var(ddof=1))
    return float(d.mean() - h), float(d.mean() + h)


def nadeau_bengio_p(d, n_folds=N_FOLDS):
    """Two-sided p-value of the corrected repeated k-fold t-test."""
    d = np.asarray(d, float)
    K = len(d)
    if K < 2 or np.allclose(d, d[0]):
        return np.nan
    t = d.mean() / np.sqrt((1.0 / K + 1.0 / (n_folds - 1)) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), K - 1))


def paired_summary(d, n_boot=N_BOOT, n_folds=N_FOLDS):
    """Mean paired difference (points) with bootstrap CI, Wilcoxon p, rank-biserial r, corrected interval and p."""
    d = np.asarray(d, float)
    lo, hi = bootstrap_ci(d, n_boot)
    clo, chi = corrected_t_interval(d, n_folds)
    return dict(n_units=len(d), mean_delta=float(d.mean()), ci_lo=lo, ci_hi=hi, p_wilcoxon=wilcoxon_p(d),
                r_rb=rank_biserial(d), ci_corr_lo=clo, ci_corr_hi=chi, p_nb=nadeau_bengio_p(d, n_folds))


def unpaired_summary(a, b, n_boot=N_BOOT):
    """Random vs grouped split: difference of means, independent bootstrap CI, Mann-Whitney U and its rank-biserial r."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = rng_for(a, b)
    bs = g.choice(a, (n_boot, len(a))).mean(1) - g.choice(b, (n_boot, len(b))).mean(1)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return dict(mean_delta=float(a.mean() - b.mean()), ci_lo=float(np.percentile(bs, 2.5)),
                ci_hi=float(np.percentile(bs, 97.5)), p_mannwhitney=float(u.pvalue),
                r_rb=float(2 * u.statistic / (len(a) * len(b)) - 1))


def mcnemar_per_seed(correct_a, correct_b):
    """McNemar's test (chi-square, continuity-corrected) once per seed on out-of-fold correctness; largest p reported."""
    from statsmodels.stats.contingency_tables import mcnemar
    ps = []
    for ca, cb in zip(correct_a, correct_b):
        ca, cb = np.asarray(ca, bool), np.asarray(cb, bool)
        b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
        ps.append(float(mcnemar([[0, b], [c, 0]], exact=False, correction=True).pvalue) if b + c else 1.0)
    return dict(p_mcnemar=max(ps), seeds_significant=int(sum(p < ALPHA for p in ps)))


def friedman(*columns):
    """Friedman's test across configurations on the same units."""
    st = stats.friedmanchisquare(*columns)
    return float(st.statistic), float(st.pvalue)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1)))
    out = np.empty(len(p))
    out[o] = adj
    return out


def page_trend(recall_by_share):
    """Page's test that recall falls as the injected share grows. Input: units x shares, shares in increasing order."""
    R = np.asarray(recall_by_share, float)
    res = stats.page_trend_test(R, predicted_ranks=np.arange(R.shape[1], 0, -1))
    return float(res.statistic), float(res.pvalue)


def patient_recall_drop(correct_inj, correct_ref, patients, n_boot=N_BOOT, seed=0):
    """Sharp-recall drop with an interval that resamples patients.

    correct_*: seeds x images, True where a sharp test image of the injected class is recognised (out of fold);
    patients: patient of each of those images. Returns (drop, lower, upper) in points.
    Interval bounds can differ from the paper's in the first decimal, because the random draws differ.
    """
    d = 100.0 * (np.asarray(correct_inj, float).mean(0) - np.asarray(correct_ref, float).mean(0))
    up, inv = np.unique(np.asarray(patients), return_inverse=True)
    num, den = np.bincount(inv, d), np.bincount(inv).astype(float)
    g = np.random.default_rng(seed)
    bs = [num[b].sum() / den[b].sum() for b in (g.integers(0, len(up), len(up)) for _ in range(n_boot))]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def class_auroc(prob, y, c):
    """Area under the curve of class c against the rest (rank formula, ties count one half; nan when c is absent)."""
    s, pos = np.asarray(prob, float)[:, c], np.asarray(y) == c
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((stats.rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def false_call_rate(prob, y, c):
    """Share of the images of other classes that are predicted as class c."""
    m = np.asarray(y) != c
    return float((np.asarray(prob)[m].argmax(1) == c).mean())


def matched_recall(prob, y, c, n_false):
    """Recall of class c with its threshold set so that n_false images of other classes are called c.

    The threshold lies midway between the n_false-th and the next highest score of the other classes. If those two
    scores are equal, the tied images are not called c and the count falls below n_false. The threshold uses the test
    labels: a diagnostic that splits a recall loss into threshold and ranking, not a usable correction.
    The paper takes n_false from the default decision of the clean run on the same test fold and applies the same
    rule to the clean run and to the injected run.
    """
    s, pos = np.asarray(prob, float)[:, c], np.asarray(y) == c
    neg = np.sort(s[~pos])[::-1]
    if not 0 < n_false < len(neg):
        raise ValueError("n_false must lie between 1 and the number of images of other classes minus 1")
    return float((s[pos] > (neg[n_false - 1] + neg[n_false]) / 2).mean())


def correct_for_share(prob, c, share_sharp):
    """Divide the probability of class c by the share of its training images left sharp, then renormalise.

    Needs that share, which must be above zero, so it is undefined for the full injection.
    """
    if not 0 < share_sharp <= 1:
        raise ValueError("share_sharp must lie in (0, 1]")
    q = np.array(prob, float)
    q[:, c] /= share_sharp
    return q / q.sum(1, keepdims=True)


def exposure_contrast(correct_random, correct_grouped, exposed_random):
    """Accuracy of the images exposed under the random split and of the rest, on both splits (one seed).

    Every image is its own control, because it is also scored under the grouped split, where none is exposed.
    Returns (exposed random, exposed grouped, rest random, rest grouped), in per cent.
    """
    r, g, e = np.asarray(correct_random, float), np.asarray(correct_grouped, float), np.asarray(exposed_random, bool)
    return tuple(100.0 * float(v.mean()) for v in (r[e], g[e], r[~e], g[~e]))


def two_way_interval(values, n_boot=N_BOOT, seed=0, level=0.95):
    """Mean of a runs x images matrix, in per cent, with a percentile interval that resamples runs and images together."""
    V = np.asarray(values, float)
    n_runs, n_img = V.shape
    g = np.random.default_rng(seed)
    bs = []
    for k in range(0, n_boot, 500):
        m = min(500, n_boot - k)
        a = g.multinomial(n_runs, np.full(n_runs, 1 / n_runs), m) / n_runs
        b = g.multinomial(n_img, np.full(n_img, 1 / n_img), m) / n_img
        bs.append(((a @ V) * b).sum(1))
    lo, hi = np.percentile(np.concatenate(bs), [50 * (1 - level), 50 * (1 + level)])
    return 100.0 * float(V.mean()), 100.0 * float(lo), 100.0 * float(hi)


def native_vs_shrunk(prob_native, prob_shrunk, c, n_boot=N_BOOT, seed=0):
    """Trained models on external photographs that all belong to class c, each photograph as its own control.

    prob_*: runs x images x classes, for the photographs at native resolution and after D_r (predict with
    resolutions=(224, r) gives both). Returns the recognised share at native resolution, after shrinking, and the
    change in points, each as (value, lower, upper) from two_way_interval.
    """
    a = np.asarray(prob_native).argmax(-1) == c
    b = np.asarray(prob_shrunk).argmax(-1) == c
    return dict(native=two_way_interval(a, n_boot, seed), shrunk=two_way_interval(b, n_boot, seed),
                change=two_way_interval(b.astype(float) - a, n_boot, seed))


def _verdict(ok):
    return "PASS" if ok else "FAIL"


def phenomenon_rule(drops_and_pbh):
    """Phenomenon: Delta_ACK < -5 with p_BH < 0.05 for both SRC and Res-aug (1 view). Input: [(drop, p_bh), ...]."""
    return _verdict(all(d < PHENOMENON_DROP and p < ALPHA for d, p in drops_and_pbh))


def immunity_rule(drop, drop_ci_lo, f1_drop_ci_lo, ref_recall_224):
    """Immunity on one injection (must pass on both): Delta_c > -5, CI lower bound > -10,
    macro-F1 drop CI lower bound > -5, reference sharp recall >= 0.60."""
    return _verdict(drop > IMMUNITY_DROP and drop_ci_lo > IMMUNITY_CI_LO and f1_drop_ci_lo > IMMUNITY_F1_CI_LO
                    and ref_recall_224 >= REF_RECALL_FLOOR)


def chain_rule(recall_chain, recall_224):
    """Chain independence on one injection (must pass on both), on the mean recalls over units:
    delta_chain < 5 and R_c^224(M_inj) > 0.50."""
    return _verdict(float(chain_difference(recall_chain, recall_224)) < CHAIN_MAX and recall_224 > INJ_RECALL_FLOOR)


def affordability_rule(cost_ci_lo):
    """Cost: affordable only if the CI lower bound of (model - ConvNeXt-T) at 224 px is above -2 points."""
    return _verdict(cost_ci_lo > AFFORDABLE_CI_LO)


def recovery_rule(delta, p_bh):
    """Recovery: the difference is above 0 with p_BH < 0.05."""
    return _verdict(delta > 0 and p_bh < ALPHA)


def kill_rule(cost_points, verdicts):
    """Kill: FAIL (reported as a negative result) if (model - ConvNeXt-T) < -1.0 on either dataset
    or any immunity / chain (RDC: fix) verdict failed; PASS otherwise."""
    return _verdict(not (any(c < KILL_COST for c in cost_points) or any(v != "PASS" for v in verdicts)))


def shrink_rule(diseased_called_normal_32):
    """Shrink test: diseased eyes predicted Normal at 32 px below 1%."""
    return _verdict(diseased_called_normal_32 < SHRINK_MAX)


def rdc_fix_rule(drop_ack, recall_vs_canon_ci_lo, f1_vs_canon_ci_lo):
    """RDC fix: Delta_ACK > -2; CI lower bounds of RDC minus Canon in sharp ACK recall and in macro-F1 > -2."""
    return _verdict(drop_ack > RDC_FIX_DROP and recall_vs_canon_ci_lo > RDC_FIX_CI_LO and f1_vs_canon_ci_lo > RDC_FIX_CI_LO)


def rdc_parity_rule(ci_lows, diseased_called_normal_32):
    """RDC parity: every CI lower bound (vs ConvNeXt-T at 224, vs SRC at 32, both datasets) > -0.5 and shrink rate < 1%."""
    return _verdict(all(c > RDC_PARITY_CI_LO for c in ci_lows) and diseased_called_normal_32 < SHRINK_MAX)


def spectral_routes(x_store, s, recipe=None):
    """Sharp (crop), injected (D_s at the stored size, then crop) and chain (crop, then D_s) routes of a stored batch."""
    rc = recipe or Recipe()
    o = (rc.store - rc.size) // 2

    def crop(x):
        return x[:, :, o:o + rc.size, o:o + rc.size]

    return dict(sharp=crop(x_store), injected=crop(inject(x_store, s, rc.store)), chain=chain_view(crop(x_store), s, rc.size))


def radial_log_power(x):
    """log10 radially averaged power spectrum of the Hann-windowed luminance, bins in cycles per crop (0 .. size/2)."""
    n = x.shape[-1]
    fy = np.fft.fftfreq(n) * n
    rad = np.rint(np.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2)).astype(int)
    nb = n // 2 + 1
    mask = rad < nb
    cnt = np.bincount(rad[mask], minlength=nb)
    hann = torch.from_numpy(np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)).to(x.device)
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]) * 255.0
    g = (g - g.mean(dim=(1, 2), keepdim=True)) * hann
    P = (torch.fft.fft2(g.float()).abs() ** 2).cpu().numpy()
    out = np.stack([np.bincount(rad[mask], weights=p[mask], minlength=nb) / cnt for p in P])
    return np.log10(out + 1e-6)


def patient_bootstrap(n_patients, n_boot=SPECTRUM_BOOT, seed=SPECTRUM_SEED):
    """Patient-level bootstrap resamples (index arrays), shared by the spectral difference and the probe."""
    g = np.random.default_rng(seed)
    return [g.integers(0, n_patients, n_patients) for _ in range(n_boot)]


def spectral_difference_db(S_route, S_sharp, patients, bands=None, boot=None):
    """Route minus sharp power in dB, averaged per patient, per band of cycles per crop, with patient-bootstrap 95% intervals."""
    bands = bands or SPECTRUM_BANDS
    up, inv = np.unique(np.asarray(patients), return_inverse=True)
    boot = boot if boot is not None else patient_bootstrap(len(up))
    d = 10 * (np.asarray(S_route) - np.asarray(S_sharp))
    pm = np.zeros((len(up), d.shape[1]))
    np.add.at(pm, inv, d)
    pm /= np.bincount(inv)[:, None]
    out = {}
    for name, (a, b) in bands.items():
        v = pm[:, a:b + 1].mean(1)
        bv = np.array([v[bb].mean() for bb in boot])
        out[name] = (float(v.mean()), float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5)))
    return out


def linear_probe_auc(S_sharp, S_route, patients, boot=None, n_boot=PROBE_BOOT, n_splits=5):
    """Standardised logistic regression on the log spectrum (DC bin dropped) telling a route from the sharp route,
    five-fold CV grouped by patient; AUC with a patient-bootstrap 95% interval."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    patients = np.asarray(patients)
    up, inv = np.unique(patients, return_inverse=True)
    boot = boot if boot is not None else patient_bootstrap(len(up))
    n = len(patients)
    X = np.concatenate([np.asarray(S_sharp)[:, 1:], np.asarray(S_route)[:, 1:]])
    y = np.r_[np.zeros(n), np.ones(n)]
    g = np.r_[patients, patients]
    oof = np.zeros(2 * n)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    idx = np.r_[inv, inv]
    bauc = [roc_auc_score(y, oof, sample_weight=np.bincount(b, minlength=len(up))[idx].astype(float)) for b in boot[:n_boot]]
    return dict(auc=float(roc_auc_score(y, oof)), auc_ci=(float(np.percentile(bauc, 2.5)), float(np.percentile(bauc, 97.5))))
