"""ImageNet-scale validation (Draft 4, notebook 18): pre-trained 224 px models, nothing is trained.

The quantities measured on CIFAR-10 are measured again on 5,000 ImageNet validation images (5 per class, resized to 256
on the short side and center-cropped to 224):
  - transfer ASR of PGD L-inf, 20 steps of 2/255, no random start, untargeted (same update rule as the official
    attacks.PGDAttacker: sign step, projection on the eps ball, clamp to [0, 1]);
  - smoothness: top input-Hessian eigenvalue (LM, power iteration; 50 steps for CNNs, 100 for ViTs, decision D6);
  - gradient similarity: cosine between input gradients of surrogate and target;
  - LFR: fraction of the perturbation energy at radius <= 28 of the 224x224 spectrum (= radius 4 at 32x32).
Models come from timm (Hugging Face Hub) and from the Madry lab robust ImageNet models (Salman et al., NeurIPS 2020).
Training recipes: timm model cards, ResNet Strikes Back (Wightman et al., 2021, Tables 2 and 10), torchvision v2 recipe.

Decision rules, fixed BEFORE running (23/11/2026; docs/problems_and_decisions.md, section 15). Untargeted ASR, 17
surrogates, 5,000 images:
I1 (two-factor model at 224 px): R2_1 = OLS(ASR ~ -log MS + GS) over the 17 surrogates, for each target in I1_TARGETS
   (VGG16, DenseNet-121, Inception-v3, Swin-T, DeiT-III-S) and eps in {4, 8, 16} (15 cells). SUPPORTED if the median
   R2_1 >= 0.75 and no cell < 0.60; REFUTED if the median < 0.50; INCONCLUSIVE otherwise (the H1 thresholds).
   Reported with it: R2 with a family dummy (CNN/ViT surrogate), leave-one-surrogate-out Q2.
I2 (MixUp breaks gradient similarity, Draft 3 R1): among the ResNet-50 surrogates, dGS(t) = mean GS of the MixUp/CutMix
   group (tv2, a1, a2, a3, c1) - mean GS of the plain group (tv, am, ram, madry0) on target t. Four comparisons, same
   architecture as the reference target: dGS(r101-tv2) and dGS(r101-a1h) vs dGS(r101-tv); dGS(r152-tv2) and
   dGS(r152-a1h) vs dGS(r152-tv). CONFIRMED if dGS on the MixUp/CutMix target is larger in all 4; REFUTED if in <= 1;
   PARTIAL otherwise.
I3 (LFR ranks surrogates, Draft 3 R2): Spearman(LFR, ASR) over the 17 surrogates for each target in I3_TARGETS
   (Swin-T, DeiT-III-S, ConvNeXt-T) and eps (9 cells). RANKS if the median >= 0.6; DOES NOT RANK if the median < 0.3;
   PARTIAL otherwise. Reported with it: the same Spearman with -log MS.
I4 (little robustness helps, the paper's thesis): mean ASR over the 12 targets of the Madry ResNet-50 ladder
   (L2 eps 0, 0.1, 0.5, 3). INVERTED U if max(ASR(0.1), ASR(0.5)) exceeds both ASR(0) and ASR(3) by more than 2 p.p. in
   >= 2 of the 3 attack eps; NO GAIN if ASR(0) >= max(ASR(0.1), ASR(0.5)) in >= 2 of 3; PARTIAL otherwise.
"""
import io
import os
import shutil
import time

import numpy as np
import pandas as pd

import tas_colab as T

KEY = ["surrogate", "eps", "mode", "target"]
SIZE = 224
LFR_RADIUS = 28            # 4 / 32 of the image side, the CIFAR-10 LFR4 band
N_MSGS = 500               # images for smoothness and gradient similarity (same random subset for both)
IMAGENET_REPO = "ILSVRC/imagenet-1k"
MADRY_REPO = "madrylab/robust-imagenet-models"

# name: (source, model id, family, recipe group). Groups: "plain" = no MixUp/CutMix and no adversarial training;
# "mix" = MixUp and/or CutMix; "at" = L2 adversarial training; "strong" = transformer-style recipe (RandAugment,
# MixUp/CutMix, ...), used only descriptively.
SURROGATES = {
    "r50-tv": ("timm", "resnet50.tv_in1k", "CNN", "plain"),               # torchvision v1: SGD, 90 epochs, crop + flip
    "r50-am": ("timm", "resnet50.am_in1k", "CNN", "plain"),               # AugMix + JSD loss (mixes views of ONE image)
    "r50-ram": ("timm", "resnet50.ram_in1k", "CNN", "plain"),             # AugMix + RandAugment
    "r50-madry0": ("madry", "resnet50_l2_eps0.ckpt", "CNN", "plain"),     # standard training, Madry lab code
    "r50-at0.1": ("madry", "resnet50_l2_eps0.1.ckpt", "CNN", "at"),
    "r50-at0.5": ("madry", "resnet50_l2_eps0.5.ckpt", "CNN", "at"),
    "r50-at3": ("madry", "resnet50_l2_eps3.ckpt", "CNN", "at"),
    "r50-tv2": ("timm", "resnet50.tv2_in1k", "CNN", "mix"),               # torchvision v2: MixUp 0.2 + CutMix 1.0
    "r50-a1": ("timm", "resnet50.a1_in1k", "CNN", "mix"),                 # RSB A1: MixUp 0.2 + CutMix 1.0, LAMB, BCE
    "r50-a2": ("timm", "resnet50.a2_in1k", "CNN", "mix"),                 # RSB A2: MixUp 0.1 + CutMix 1.0
    "r50-a3": ("timm", "resnet50.a3_in1k", "CNN", "mix"),                 # RSB A3: MixUp 0.1 + CutMix 1.0, 160 px
    "r50-c1": ("timm", "resnet50.c1_in1k", "CNN", "mix"),                 # RSB C.1: SGD, MixUp 0.2 + CutMix 1.0
    "vitb-sam": ("timm", "vit_base_patch16_224.sam_in1k", "transformer", "plain"),   # SAM, crop + flip only
    "vitb-augreg": ("timm", "vit_base_patch16_224.augreg_in1k", "transformer", "strong"),
    "vits-augreg": ("timm", "vit_small_patch16_224.augreg_in1k", "transformer", "strong"),
    "deitb": ("timm", "deit_base_patch16_224.fb_in1k", "transformer", "strong"),     # DeiT: MixUp 0.8 + CutMix 1.0
    "deits": ("timm", "deit_small_patch16_224.fb_in1k", "transformer", "strong"),
}
TARGETS = {
    "vgg16": ("timm", "vgg16.tv_in1k", "CNN", "plain"),
    "densenet121": ("timm", "densenet121.tv_in1k", "CNN", "plain"),
    "inception_v3": ("timm", "inception_v3.tv_in1k", "CNN", "plain"),     # 299 px: the wrapper upsamples
    "r101-tv": ("timm", "resnet101.tv_in1k", "CNN", "plain"),
    "r101-tv2": ("timm", "resnet101.tv2_in1k", "CNN", "mix"),
    "r101-a1h": ("timm", "resnet101.a1h_in1k", "CNN", "mix"),             # RSB A1 with stronger RandAugment
    "r152-tv": ("timm", "resnet152.tv_in1k", "CNN", "plain"),
    "r152-tv2": ("timm", "resnet152.tv2_in1k", "CNN", "mix"),
    "r152-a1h": ("timm", "resnet152.a1h_in1k", "CNN", "mix"),
    "swin_t": ("timm", "swin_tiny_patch4_window7_224.ms_in1k", "transformer", "strong"),
    "deit3_s": ("timm", "deit3_small_patch16_224.fb_in1k", "transformer", "strong"),
    "convnext_t": ("timm", "convnext_tiny.fb_in1k", "CNN", "strong"),
}
ALL = {**SURROGATES, **TARGETS}
# published top-1 (%) at 224 px (timm results-imagenet.csv; Madry lab README); used only to catch broken loading
REF_TOP1 = {
    "r50-tv": 76.16, "r50-am": 79.00, "r50-ram": 79.03, "r50-madry0": 75.80, "r50-at0.1": 74.78, "r50-at0.5": 73.16,
    "r50-at3": 62.83, "r50-tv2": 80.85, "r50-a1": 80.38, "r50-a2": 79.83, "r50-a3": 78.05, "r50-c1": 79.77,
    "vitb-sam": 80.25, "vitb-augreg": 79.15, "vits-augreg": 78.84, "deitb": 81.98, "deits": 79.86,
    "vgg16": 71.59, "densenet121": 74.75, "inception_v3": 77.47, "r101-tv": 77.40, "r101-tv2": 81.91,
    "r101-a1h": 81.95, "r152-tv": 78.33, "r152-tv2": 82.29, "r152-a1h": 82.82, "swin_t": 81.39, "deit3_s": 81.38,
    "convnext_t": 82.07,
}
CLEAN_TOL = 5.0            # p.p. below the published top-1 = loading/normalization problem: stop

I1_TARGETS = ("vgg16", "densenet121", "inception_v3", "swin_t", "deit3_s")
I2_MIX = ("r50-tv2", "r50-a1", "r50-a2", "r50-a3", "r50-c1")
I2_PLAIN = ("r50-tv", "r50-am", "r50-ram", "r50-madry0")
I2_PAIRS = [("r101-tv2", "r101-tv"), ("r101-a1h", "r101-tv"), ("r152-tv2", "r152-tv"), ("r152-a1h", "r152-tv")]
I3_TARGETS = ("swin_t", "deit3_s", "convnext_t")
I4_LADDER = ("r50-madry0", "r50-at0.1", "r50-at0.5", "r50-at3")


def res(name):
    return T.dfile("results", name)


# ----------------------------------------------------------------------------- data
def _prep(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    return np.asarray(im.crop((left, top, left + SIZE, top + SIZE)), dtype=np.uint8)


def imagenet_val(n_per_class=5, token=None):
    """First n_per_class images of each class in the validation order (uint8 NHWC 224 + labels). Built once from the
    Hugging Face parquet shards (dataset ILSVRC/imagenet-1k: accept its terms on the Hub first) and cached on Drive."""
    name = f"imagenet_val_{n_per_class}pc_{SIZE}.npz"
    local, cache = os.path.join(T.DATA, name), T.dfile("cache", name)
    os.makedirs(T.DATA, exist_ok=True)
    if not os.path.exists(local):
        if os.path.exists(cache):
            shutil.copy(cache, local)
        else:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download
            count, xs, ys, idx, offset = np.zeros(1000, int), [], [], [], 0
            for s in range(14):
                f = hf_hub_download(IMAGENET_REPO, f"data/validation-{s:05d}-of-00014.parquet", repo_type="dataset",
                                    token=token, local_dir="/content/imagenet_tmp")
                lab = pq.read_table(f, columns=["label"]).column("label").to_numpy()
                take = []
                for i, l in enumerate(lab):
                    if count[l] < n_per_class:
                        count[l] += 1
                        take.append(i)
                if take:
                    imgs = pq.read_table(f, columns=["image"]).column("image").take(take).to_pylist()
                    for i, im in zip(take, imgs):
                        xs.append(_prep(im["bytes"])); ys.append(int(lab[i])); idx.append(offset + i)
                offset += len(lab)
                os.remove(f)
                print(f"shard {s + 1}/14: {len(xs)} images", flush=True)
                if count.min() >= n_per_class:
                    break
            order = np.lexsort((np.array(idx), np.array(ys)))
            np.savez(local, x=np.stack(xs)[order], y=np.array(ys, np.int64)[order], idx=np.array(idx)[order])
            shutil.copy(local, cache)
    d = np.load(local)
    print(f"ImageNet val: {len(d['y'])} images, {len(np.unique(d['y']))} classes")
    return d["x"], d["y"]


# ----------------------------------------------------------------------------- models
def _wrap(net, mean, std, size):
    import torch
    import torch.nn.functional as Fn

    class Wrapped(torch.nn.Module):
        """Input in [0, 1] at 224 px; resizes for models with another input size, then normalizes."""
        def __init__(self):
            super().__init__()
            self.net, self.size = net, size
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        def forward(self, x):
            if x.shape[-1] != self.size:
                x = Fn.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
            return self.net((x - self.mean) / self.std)

    return Wrapped()


def load_model(name, device="cuda"):
    import timm
    import torch
    src, mid, _, _ = ALL[name]
    if src == "timm":
        net = timm.create_model(mid, pretrained=True)
        cfg = net.pretrained_cfg
        mean, std = cfg["mean"], cfg["std"]
    else:
        from huggingface_hub import hf_hub_download
        ck = torch.load(hf_hub_download(MADRY_REPO, mid), map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck))
        pre = next((p for p in ("module.model.", "model.", "module.") if any(k.startswith(p) for k in sd)), "")
        net = timm.create_model("resnet50", pretrained=False)
        net.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    # fixed 224 px protocol for every model (some timm configs list their training size, e.g. 160 or 176);
    # Inception-v3 only works at its native 299
    size = 299 if "inception" in mid else SIZE
    m = _wrap(net, mean, std, size).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def clean_check(x, y, names=None, device="cuda"):
    """Top-1 of every model on the 5,000 images; stops if any is CLEAN_TOL p.p. below the published value."""
    import torch
    f = res("in_clean.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["model"])
    rows = []
    for n in names or list(ALL):
        if n in set(old.model):
            continue
        m = load_model(n, device)
        acc = 100 * float((T.predict(m, x, bs=250, device=device) == y).mean())
        rows.append({"model": n, "id": ALL[n][1], "role": "surrogate" if n in SURROGATES else "target",
                     "top1": acc, "top1_published": REF_TOP1[n], "ok": acc >= REF_TOP1[n] - CLEAN_TOL})
        print(f"{n:13s} top-1 {acc:5.2f}% (published {REF_TOP1[n]:.2f}%)", flush=True)
        del m
        torch.cuda.empty_cache()
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
    out.to_csv(f, index=False)
    bad = out[~out.ok.astype(bool)]
    if len(bad):
        raise RuntimeError(f"models far below their published accuracy (loading problem?): {bad.model.tolist()}")
    return out


# ----------------------------------------------------------------------------- attack, spectrum
def pgd_linf(model, x_uint8, y, eps, steps=20, step=2, bs=100, device="cuda"):
    import torch
    out = np.empty_like(x_uint8)
    e, a = eps / 255.0, step / 255.0
    crit = torch.nn.CrossEntropyLoss()
    for i in range(0, len(x_uint8), bs):
        x0 = T.to_tensor(x_uint8[i:i + bs], device)
        yb = torch.from_numpy(y[i:i + bs]).to(device)
        xa = x0.clone()
        for _ in range(steps):
            xa.requires_grad_(True)
            g = torch.autograd.grad(crit(model(xa), yb), xa)[0]
            with torch.no_grad():
                xa = (x0 + (xa + a * g.sign() - x0).clamp(-e, e)).clamp(0, 1)
        out[i:i + bs] = (xa * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    assert np.abs(out.astype(np.int16) - x_uint8.astype(np.int16)).max() <= eps
    return out


def spectrum(adv, x, device="cuda", bs=250):
    """Radial power spectrum of the perturbations (mean over images and channels) and the LFR."""
    import torch
    acc = None
    for i in range(0, len(x), bs):
        d = (torch.from_numpy(adv[i:i + bs]).float() - torch.from_numpy(x[i:i + bs]).float()).to(device) / 255
        p = (torch.fft.fft2(d.permute(0, 3, 1, 2)).abs() ** 2).sum(dim=(0, 1))
        acc = p if acc is None else acc + p
    n = x.shape[1]
    f = torch.fft.fftfreq(n, d=1.0 / n).to(device)
    rr = torch.round(torch.sqrt(f.view(-1, 1) ** 2 + f.view(1, -1) ** 2)).long().flatten()
    en = torch.bincount(rr, weights=acc.flatten().double())         # energy per integer radius
    cnt = torch.bincount(rr).double()
    prof = (en / cnt).cpu().numpy()
    en = en.cpu().numpy()
    return {"lfr": en[:LFR_RADIUS + 1].sum() / en.sum(), "lfr56": en[:2 * LFR_RADIUS + 1].sum() / en.sum(),
            **{f"p{i}": v for i, v in enumerate(prof)}}


def run_attacks(x, y, surrogates=None, targets=None, eps_list=(4, 8, 16), device="cuda", bs=100, n_spec=1000):
    """PGD from each surrogate, evaluated at once on every target (adversarial images are NOT stored: ~0.75 GB per
    surrogate and eps). Idempotent per (surrogate, eps). Writes in_asr.csv and in_spectra.csv."""
    import torch
    surrogates, targets = surrogates or list(SURROGATES), targets or list(TARGETS)
    f_asr, f_sp = res("in_asr.csv"), res("in_spectra.csv")
    want = {"WHITE-BOX", *targets}
    done = set()
    if os.path.exists(f_asr):
        a = pd.read_csv(f_asr)
        done = {k for k, g in a.groupby(["surrogate", "eps"]) if want <= set(g.target)}
    jobs = [(s, e) for s in surrogates for e in eps_list if (s, e) not in done]
    print(f"{len(jobs)} (surrogate, eps) pending", flush=True)
    if not jobs:
        return pd.read_csv(f_asr)
    tg = {t: load_model(t, device) for t in targets}
    clean = {t: T.predict(m, x, bs=250, device=device) for t, m in tg.items()}
    for s in surrogates:
        eps_s = [e for (n, e) in jobs if n == s]
        if not eps_s:
            continue
        sur = load_model(s, device)
        p_sur = T.predict(sur, x, bs=250, device=device)
        for e in eps_s:
            t0 = time.time()
            adv = pgd_linf(sur, x, y, e, bs=bs // 2 if ALL[s][2] == "transformer" else bs, device=device)
            t_gen = time.time() - t0
            p_adv = T.predict(sur, adv, bs=250, device=device)
            rows = [{"surrogate": s, "eps": e, "mode": "untargeted", "target": "WHITE-BOX",
                     **T.asr_metrics(p_adv, p_sur, y, False), "gen_s": t_gen}]
            rows += [{"surrogate": s, "eps": e, "mode": "untargeted", "target": t,
                      **T.asr_metrics(T.predict(m, adv, bs=250, device=device), clean[t], y, False, sur_adv=p_adv,
                                      sur_clean=p_sur), "gen_s": t_gen} for t, m in tg.items()]
            T._append_csv(f_asr, rows, KEY)
            T._append_csv(f_sp, [{"surrogate": s, "eps": e, **spectrum(adv[:n_spec], x[:n_spec], device)}],
                          ["surrogate", "eps"])
            print(f"{s} eps={e}: " + " ".join(f"{r['target']} {r['asr_paper']:.1f}" for r in rows)
                  + f" | {t_gen:.0f}s", flush=True)
        del sur
        torch.cuda.empty_cache()
    return pd.read_csv(f_asr)


# ----------------------------------------------------------------------------- smoothness, gradient similarity
def _subset(x, y, n=N_MSGS):
    idx = np.random.default_rng(0).choice(len(x), n, replace=False)
    return x[idx], y[idx]


def run_ms(x, y, names=None, device="cuda", bs=20):
    import torch
    from timm.layers import set_fused_attn
    f = res("in_ms.csv")
    xs, ys = _subset(x, y)
    done = set(pd.read_csv(f).surrogate) if os.path.exists(f) else set()
    for n in names or list(SURROGATES):
        if n in done:
            continue
        set_fused_attn(False)      # fused attention kernels have no double backward (Hessian-vector products)
        m = load_model(n, device)
        set_fused_attn(True)
        it = 100 if ALL[n][2] == "transformer" else 50
        t0 = time.time()
        ms, ok = T.hessian_top_eig(m, xs, ys, iters=it, bs=bs, device=device, return_conv=True)
        T._append_csv(f, [{"surrogate": n, "ms_mean": float(ms.mean()), "ms_median": float(np.median(ms)),
                           "n": len(xs), "ms_iters": it, "ms_conv": float(ok.mean())}], ["surrogate", "n"])
        print(f"{n}: MS {ms.mean():.4g} (conv {ok.mean():.2f}) | {time.time() - t0:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()
    return pd.read_csv(f)


def _unit_grads(m, xs, ys, device, bs=50):
    """Input gradients normalized to unit norm, kept in fp16 on the CPU (cosine = dot product)."""
    import torch
    out = []
    for i in range(0, len(xs), bs):
        g = T.input_grads(m, T.to_tensor(xs[i:i + bs], device), torch.from_numpy(ys[i:i + bs]).to(device))
        out.append((g / g.norm(dim=1, keepdim=True).clamp_min(1e-30)).half().cpu())
    return torch.cat(out)


def run_gs(x, y, surrogates=None, targets=None, device="cuda"):
    import torch
    f = res("in_gs.csv")
    surrogates, targets = surrogates or list(SURROGATES), targets or list(TARGETS)
    xs, ys = _subset(x, y)
    done = set(map(tuple, pd.read_csv(f)[["surrogate", "target"]].values)) if os.path.exists(f) else set()
    pend = [s for s in surrogates if any((s, t) not in done for t in targets)]
    if not pend:
        return pd.read_csv(f)
    gt = {}
    for t in targets:
        m = load_model(t, device)
        gt[t] = _unit_grads(m, xs, ys, device)
        del m
    for s in pend:
        m = load_model(s, device)
        g = _unit_grads(m, xs, ys, device)
        del m
        torch.cuda.empty_cache()
        rows = [{"surrogate": s, "target": t, "gs_mean": float((g.float() * gt[t].float()).sum(1).mean())}
                for t in targets if (s, t) not in done]
        T._append_csv(f, rows, ["surrogate", "target"])
        print(f"{s}: " + " ".join(f"{r['target']} {r['gs_mean']:.4f}" for r in rows), flush=True)
    return pd.read_csv(f)


# ----------------------------------------------------------------------------- reports (pre-registered rules)
def load_results(R=None):
    R = R or os.path.join(T.ROOT, "results")
    asr = pd.read_csv(f"{R}/in_asr.csv").drop_duplicates(KEY, keep="last")
    ms = pd.read_csv(f"{R}/in_ms.csv").drop_duplicates("surrogate", keep="last")
    gs = pd.read_csv(f"{R}/in_gs.csv").drop_duplicates(["surrogate", "target"], keep="last")
    sp = pd.read_csv(f"{R}/in_spectra.csv").drop_duplicates(["surrogate", "eps"], keep="last")
    mg = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(),
                  on="surrogate", how="left")
    clean = pd.read_csv(f"{R}/in_clean.csv") if os.path.exists(f"{R}/in_clean.csv") else None
    return {"asr": asr, "mg": mg, "sp": sp, "clean": clean}


def _cell(d, t, e):
    """One (target, eps) cell: ASR, -log MS, GS, LFR and family per surrogate."""
    a = d["asr"][(d["asr"].target == t) & (d["asr"].eps == e) & d["asr"].surrogate.isin(SURROGATES)]
    x = a[["surrogate", "asr_paper", "asr_cond"]].merge(d["mg"][["surrogate", "ms_mean", f"gs_{t}"]], on="surrogate")
    x = x.merge(d["sp"][d["sp"].eps == e][["surrogate", "lfr"]], on="surrogate", how="left")
    x["suav"] = -np.log(x.ms_mean)
    x["vit"] = x.surrogate.map(lambda s: float(ALL[s][2] == "transformer"))
    return x.rename(columns={f"gs_{t}": "gs"})


def i1_report(d):
    import draft2_analises as D
    rows = []
    for t in I1_TARGETS:
        for e in (4, 8, 16):
            x = _cell(d, t, e).dropna(subset=["suav", "gs", "asr_paper"])
            if len(x) < 6:
                continue
            yv, X = x.asr_paper.values, [x.suav.values, x.gs.values]
            r2 = D._r2(X, yv)
            n = len(x)
            rows.append({"target": t, "eps": e, "n": n, "R2_1": r2, "R2_1adj": 1 - (1 - r2) * (n - 1) / (n - 3),
                         "R2_family": D._r2(X + [x.vit.values], yv), "Q2_loo": D._q2(X, yv, x.surrogate.values),
                         "R2_smooth_only": D._r2([x.suav.values], yv), "R2_gs_only": D._r2([x.gs.values], yv)})
    r = pd.DataFrame(rows)
    if r.empty:
        return "I1: NO DATA", r
    med, mn = r.R2_1.median(), r.R2_1.min()
    v = "SUPPORTED" if (med >= 0.75 and mn >= 0.60) else ("REFUTED" if med < 0.50 else "INCONCLUSIVE")
    return (f"I1 (two-factor model, {int(r.n.median())} surrogates, {len(r)} cells): {v} | median R2_1 {med:.3f}, "
            f"min {mn:.3f} | median gain of the family dummy {(r.R2_family - r.R2_1).median():+.3f} | "
            f"median Q2 {r.Q2_loo.median():.3f}"), r


def i2_report(d):
    m = d["mg"].set_index("surrogate")
    rows = []
    for t in sorted({t for p in I2_PAIRS for t in p}):
        if f"gs_{t}" not in m.columns:
            continue
        gmix, gplain = m.loc[list(I2_MIX), f"gs_{t}"].mean(), m.loc[list(I2_PLAIN), f"gs_{t}"].mean()
        x = _cell(d, t, 8)
        x = x[x.surrogate.isin(I2_MIX + I2_PLAIN)]
        rows.append({"target": t, "recipe": TARGETS[t][3], "GS_mix": gmix, "GS_plain": gplain, "dGS": gmix - gplain,
                     "r(GS,ASR)_eps8_R50": float(np.corrcoef(x.gs, x.asr_paper)[0, 1])})
    tab = pd.DataFrame(rows)
    if len(tab) < 6:
        return "I2: NO DATA", tab
    dg = tab.set_index("target").dGS
    wins = [bool(dg[a] > dg[b]) for a, b in I2_PAIRS]
    v = "CONFIRMED" if all(wins) else ("REFUTED" if sum(wins) <= 1 else "PARTIAL")
    return (f"I2 (MixUp/CutMix target raises the GS of MixUp/CutMix surrogates): {v} | {sum(wins)}/4 comparisons: "
            + ", ".join(f"{a} {dg[a]:+.4f} vs {b} {dg[b]:+.4f}" for a, b in I2_PAIRS)), tab


def i3_report(d):
    from scipy.stats import spearmanr
    rows = []
    for t in I3_TARGETS:
        for e in (4, 8, 16):
            x = _cell(d, t, e).dropna(subset=["lfr", "suav", "asr_paper"])
            if len(x) < 6:
                continue
            rows.append({"target": t, "eps": e, "n": len(x), "spearman_lfr": spearmanr(x.lfr, x.asr_paper).correlation,
                         "spearman_smooth": spearmanr(x.suav, x.asr_paper).correlation,
                         "pearson_lfr": float(np.corrcoef(x.lfr, x.asr_paper)[0, 1])})
    r = pd.DataFrame(rows)
    if r.empty:
        return "I3: NO DATA", r
    med = r.spearman_lfr.median()
    v = "RANKS" if med >= 0.6 else ("DOES NOT RANK" if med < 0.3 else "PARTIAL")
    return (f"I3 (LFR ranks the surrogates): {v} | median Spearman LFR {med:.3f} | with -log MS "
            f"{r.spearman_smooth.median():.3f}"), r


def i4_report(d):
    a = d["asr"][d["asr"].surrogate.isin(I4_LADDER) & d["asr"].target.isin(TARGETS)]
    piv = a.groupby(["eps", "surrogate"]).asr_paper.mean().unstack().reindex(columns=list(I4_LADDER))
    if piv.isna().any().any() or len(piv) < 3:
        return "I4: NO DATA", piv
    best = piv[["r50-at0.1", "r50-at0.5"]].max(axis=1)
    up = ((best > piv["r50-madry0"] + 2) & (best > piv["r50-at3"] + 2)).sum()
    none = (piv["r50-madry0"] >= best).sum()
    v = "INVERTED U" if up >= 2 else ("NO GAIN" if none >= 2 else "PARTIAL")
    return f"I4 (little robustness helps; mean ASR over the 12 targets): {v} | inverted U in {up}/3 eps", piv.round(2)


def descriptive(d):
    """Mean ASR by surrogate group and target family (untargeted) and the conditional ASR of every pair at eps 8."""
    a = d["asr"][d["asr"].target.isin(TARGETS) & d["asr"].surrogate.isin(SURROGATES)].copy()
    a["sur_group"] = a.surrogate.map(lambda s: f"{ALL[s][2]}/{ALL[s][3]}")
    a["tgt_family"] = a.target.map(lambda t: ALL[t][2])
    g = a.pivot_table(index=["eps", "sur_group"], columns="tgt_family", values="asr_paper").round(1)
    m8 = a[a.eps == 8].pivot_table(index="surrogate", columns="target", values="asr_cond").round(1)
    return g, m8.reindex(index=list(SURROGATES), columns=list(TARGETS))


def report(save=True):
    d = load_results()
    out = []
    if d["clean"] is not None:
        out.append("Clean top-1 on the 5,000 images (%):\n" + d["clean"][["model", "top1", "top1_published"]]
                   .round(2).to_string(index=False))
    for fn in (i1_report, i2_report, i3_report, i4_report):
        txt, tab = fn(d)
        print(txt)
        out += ["", txt, tab.round(3).to_string()]
    g, m8 = descriptive(d)
    out += ["", "Mean ASR (%) by surrogate group and target family:", g.to_string(),
            "", "Conditional ASR (%) at eps 8, surrogate x target:", m8.to_string(),
            "", "Smoothness:", d["mg"][["surrogate", "ms_mean", "ms_conv"]].round(4).to_string(index=False)]
    txt = "\n".join(out)
    if save:
        open(res("in_relatorio.txt"), "w").write(txt + "\n")
    return txt, d
