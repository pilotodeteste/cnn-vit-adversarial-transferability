"""Strengthening experiments for the paper (after Draft 5, notebook 20). CIFAR-10, models trained from scratch.

Two weaknesses of the central claim ("gradient similarity fails when the target is trained with MixUp") are attacked:
  R3: the MixUp x RandAugment factorial was run only on a ResNet-50 target. Here the two missing corners of the same
      factorial are trained on a ViT-S/4 target (MixUp only, RandAugment only); the other two corners already exist
      (vit_s4_cnn: AdamW, nothing; vit_s4_tf: AdamW + MixUp + RandAugment).
  R4: the ResNet-50 factorial used one target per corner. Here seeds 41 and 42 are trained for its four corners, so every
      corner has three seeds (40, 41, 42).
Nothing is attacked again: the 144 saved PGD sets (24 ResNet-18 surrogates x eps {4, 8, 16} x untargeted) are evaluated
on the new targets, and gradient similarity uses the same 1,000 test images as run_ms_gs.

Decision rules, fixed BEFORE training (28/11/2026; docs/problems_and_decisions.md, section 18). The anomaly criterion is
the Draft 3 R1 criterion: on a target, ANOMALY if (a) the mean GS of the MixUp surrogates (MU_p0.9) is the largest among
the 8 original recipes and (b) r(GS, ASR) < 0.3 over the 24 surrogates (untargeted, eps 8).
R3 (ViT factorial): "MIXUP CAUSES" if there is an anomaly on both ViT targets trained with MixUp (vit_s4_mu, vit_s4_tf)
   and on none without it (vit_s4_cnn, vit_s4_ra); "RANDAUGMENT CAUSES" in the symmetric case; "INTERACTION" if only on
   vit_s4_tf; "INCONCLUSIVE" otherwise.
R4 (seeds of the ResNet-50 factorial): the R1 verdict is computed separately for each seed (its four corners). ROBUST if
   "MIXUP CAUSES" holds in 3 of 3 seeds; PARTIAL if in 2; FRAGILE if in at most 1. Reported with it: mean and spread over
   seeds of the MixUp GS, the ST GS and r(GS, ASR) per corner, and the conditional ASR at eps 4 (additivity).
"""
import os
import time

import numpy as np
import pandas as pd

import tas_colab as T

KEY = ["surrogate", "eps", "mode", "target"]
PRE = T.DATASETS["cifar10_d6"]["prefix"]
CORNERS = ("none", "mixup", "randaug", "both")
R50_ARCH = {"none": "resnet50_adamw", "mixup": "resnet50_mu", "randaug": "resnet50_ra", "both": "resnet50_tf"}
VIT_ARCH = {"none": "vit_s4_cnn", "mixup": "vit_s4_mu", "randaug": "vit_s4_ra", "both": "vit_s4_tf"}
RECIPE = {"none": T.TF_RECIPES["cnn_adamw"], "mixup": T.TF_RECIPES["cnn_adamw"] + ["--mixup", "--mixup-prob", "0.5"],
          "randaug": T.TF_RECIPES["cnn_adamw"] + ["--randaug"], "both": T.TF_RECIPES["tf"]}
NEW_SEEDS = (41, 42)


def name(arch, seed):
    return f"{PRE}target-{arch}-s{seed}"


# (arch, run name, recipe args, seed), in priority order: the two ViT corners answer R3; then seed 41, then seed 42.
QUEUE = ([(VIT_ARCH[c], name(VIT_ARCH[c], T.TARGET_SEED), RECIPE[c], T.TARGET_SEED) for c in ("mixup", "randaug")]
         + [(R50_ARCH[c], name(R50_ARCH[c], s), RECIPE[c], s) for s in NEW_SEEDS for c in CORNERS])


def target_id(family, corner, seed):
    """How each (family, corner, seed) target is named in the results files. Seed-40 corners that already existed keep
    their arch name (asr_*_tf.csv, asr_*_d3alvos.csv, gs_cifar10_test.csv); the new ones use their run name (*_d6.csv)."""
    arch = (R50_ARCH if family == "r50" else VIT_ARCH)[corner]
    old = seed == T.TARGET_SEED and not (family == "vit" and corner in ("mixup", "randaug"))
    return arch if old else name(arch, seed)


def done(n):
    return os.path.exists(T.dfile("runs", n, "DONE.json"))


# ----------------------------------------------------------------------------- evaluation (no new attacks)
def evaluate(device="cuda", eps_list=(4, 8, 16)):
    """ASR of the 24 surrogates' saved PGD examples and GS (1,000 fixed test images) on every finished new target."""
    subs = [d["name"] for d in T.done_runs("surrogate")]
    tag = T.asr_tag()
    targets = [n for _, n, _, _ in QUEUE if done(n)]
    if not targets:
        print("no new target finished yet")
        return
    f_asr, f_gs = T.dfile("results", f"asr_{tag}_d6.csv"), T.dfile("results", "gs_cifar10_test_d6.csv")
    a_done = set(map(tuple, pd.read_csv(f_asr)[["surrogate", "target"]].values)) if os.path.exists(f_asr) else set()
    g_done = set(map(tuple, pd.read_csv(f_gs)[["surrogate", "target"]].values)) if os.path.exists(f_gs) else set()
    x, y = T.cifar_test()
    idx = np.random.default_rng(0).choice(len(x), 1000, replace=False)       # = run_ms_gs
    xs, ys = x[idx], y[idx]
    models = {n: T.load_model(T.arch_of(n), n, device, "cifar10") for n in targets}
    clean = {n: T.predict(m, x, device=device) for n, m in models.items()}
    for n in targets:
        print(f"{n}: clean accuracy {100 * (clean[n] == y).mean():.2f}%")
    for k, s in enumerate(subs, 1):
        todo = [n for n in targets if (s, n) not in a_done or (s, n) not in g_done]
        if not todo:
            continue
        t0 = time.time()
        sur = T.load_model(T.arch_of(s), s, device, "cifar10")
        p_sur = T.predict(sur, x, device=device)
        rows = []
        for e in eps_list:
            f = T.dfile("advs", tag, s, f"eps{e}_untargeted.npz")
            if not os.path.exists(f):
                raise FileNotFoundError(f"saved PGD set missing: {f} (run notebook 04 first)")
            adv = np.load(f)["x"]
            p_adv = T.predict(sur, adv, device=device)
            rows += [{"surrogate": s, "eps": e, "mode": "untargeted", "target": n,
                      **T.asr_metrics(T.predict(models[n], adv, device=device), clean[n], y, False, sur_adv=p_adv,
                                      sur_clean=p_sur)} for n in todo if (s, n) not in a_done]
        if rows:
            T._append_csv(f_asr, rows, KEY)
        gs = [{"surrogate": s, "target": n, "gs_mean": float(T.grad_similarity(sur, models[n], xs, ys, device=device).mean())}
              for n in todo if (s, n) not in g_done]
        if gs:
            T._append_csv(f_gs, gs, ["surrogate", "target"])
        print(f"[{k}/{len(subs)}] {s}: {len(todo)} targets | {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- reports (pre-registered rules)
def load(R=None):
    R = R or os.path.join(T.ROOT, "results")
    tag = T.asr_tag()
    read = lambda f: pd.read_csv(f"{R}/{f}").drop_duplicates(KEY, keep="last") if os.path.exists(f"{R}/{f}") else None
    asr = pd.concat([d for d in (read(f"asr_{tag}_tf.csv"), read(f"asr_{tag}_d3alvos.csv"), read(f"asr_{tag}_d6.csv"))
                     if d is not None], ignore_index=True).drop_duplicates(KEY, keep="last")
    gs = pd.concat([pd.read_csv(f"{R}/{f}") for f in ("gs_cifar10_test.csv", "gs_cifar10_test_d6.csv")
                    if os.path.exists(f"{R}/{f}")], ignore_index=True).drop_duplicates(["surrogate", "target"], keep="last")
    return {"asr": asr, "gs": gs, "subs": [d["name"] for d in T.done_runs("surrogate")]}


def corner_stats(d, tid):
    """GS of the MixUp and ST surrogates, whether MixUp has the top GS, r(GS, ASR) at eps 8 and conditional ASR at eps 4."""
    g = d["gs"][(d["gs"].target == tid) & d["gs"].surrogate.isin(d["subs"])].set_index("surrogate").gs_mean
    a = d["asr"][(d["asr"].target == tid) & (d["asr"]["mode"] == "untargeted") & d["asr"].surrogate.isin(d["subs"])]
    if len(g) < len(d["subs"]) or a.empty:
        return None
    by_rec = g.groupby(T.recipe_of).mean().sort_values(ascending=False)
    x = pd.concat([g, a[a.eps == 8].set_index("surrogate").asr_paper], axis=1, join="inner").dropna()
    r = float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1])
    top = by_rec.index[0] == "MU_p0.9"
    return {"GS_MixUp": by_rec["MU_p0.9"], "GS_ST": by_rec["ST"], "MixUp_top_GS": top, "r(GS,ASR)_eps8": r,
            "anomaly": bool(top and r < 0.3), "ASR_cond_eps4": a[a.eps == 4].asr_cond.mean()}


def verdict(an):
    """R1 logic on the four corners: {corner: anomaly}."""
    if any(v is None for v in an.values()):
        return "NO DATA"
    if an["mixup"] and an["both"] and not (an["none"] or an["randaug"]):
        return "MIXUP CAUSES"
    if an["randaug"] and an["both"] and not (an["none"] or an["mixup"]):
        return "RANDAUGMENT CAUSES"
    if an["both"] and not (an["none"] or an["mixup"] or an["randaug"]):
        return "INTERACTION"
    return "INCONCLUSIVE"


def r3_report(d):
    rows, an = [], {}
    for c in CORNERS:
        st = corner_stats(d, target_id("vit", c, T.TARGET_SEED))
        an[c] = None if st is None else st["anomaly"]
        rows.append({"corner": c, "target": VIT_ARCH[c], **(st or {})})
    tab = pd.DataFrame(rows)
    v = verdict(an)
    return f"R3 (MixUp x RandAugment factorial on a ViT-S/4 target): {v}", tab


def r4_report(d):
    rows, per_seed = [], {}
    for s in (T.TARGET_SEED, *NEW_SEEDS):
        an = {}
        for c in CORNERS:
            st = corner_stats(d, target_id("r50", c, s))
            an[c] = None if st is None else st["anomaly"]
            rows.append({"seed": s, "corner": c, **(st or {})})
        per_seed[s] = verdict(an)
    tab = pd.DataFrame(rows)
    n_ok = sum(v == "MIXUP CAUSES" for v in per_seed.values())
    n_data = sum(v != "NO DATA" for v in per_seed.values())
    v = ("NO DATA" if n_data < 3 else "ROBUST" if n_ok == 3 else "PARTIAL" if n_ok == 2 else "FRAGILE")
    summ = (tab.dropna(subset=["GS_MixUp"]).groupby("corner")[["GS_MixUp", "GS_ST", "r(GS,ASR)_eps8", "ASR_cond_eps4"]]
            .agg(["mean", "std"]).reindex(list(CORNERS)))
    txt = (f"R4 (ResNet-50 factorial, seeds 40/41/42): {v} | per seed: "
           + ", ".join(f"{s} {per_seed[s]}" for s in per_seed) + f" ({n_data} seeds with data)")
    return txt, tab, summ


def report(save=True):
    d = load()
    t3, tab3 = r3_report(d)
    t4, tab4, summ = r4_report(d)
    txt = "\n".join([t3, tab3.round(3).to_string(index=False), "", t4, tab4.round(3).to_string(index=False), "",
                     "Mean and std over seeds per corner:", summ.round(3).to_string()])
    if save:
        open(T.dfile("results", "d6_relatorio.txt"), "w").write(txt + "\n")
    return txt


# ----------------------------------------------------------------------------- figure (CPU, reads the CSVs only)
CORNER_LABEL = {"none": "nada", "mixup": "só MixUp", "randaug": "só RandAugment", "both": "MixUp + RandAugment"}
CORNER_SHORT = {"none": "nada", "mixup": "MixUp", "randaug": "RandAug.", "both": "ambos"}
CORNER_COLOR = {"none": "#777777", "mixup": "#E69F00", "randaug": "#0072B2", "both": "#D55E00"}


def _gs_by_recipe(d, tid):
    g = d["gs"][(d["gs"].target == tid) & d["gs"].surrogate.isin(d["subs"])]
    return g.set_index("surrogate").gs_mean.groupby(T.recipe_of).mean()


def figure(out=None):
    """d6_fig1_fatorial_duas_familias: mean GS per surrogate recipe in the four corners of the MixUp x RandAugment
    factorial, on the ResNet-50 target (mean and std over seeds 40-42) and on the ViT-S/4 target (seed 40), plus
    r(GS, ASR) at eps 8 per corner against the 0.3 threshold of the anomaly rule."""
    import figuras_draft as F
    out = out or T.ddir("figuras", "draft5")
    d = load()
    plt = F._plt()
    fig, axs = plt.subplots(1, 3, figsize=(F.DCOL * 0.9, 2.55), gridspec_kw={"width_ratios": [1.3, 1.3, 0.75]})
    recs, w = F.REC_ORDER, 0.2
    x = np.arange(len(recs))
    for ax, fam, seeds, title in ((axs[0], "r50", (T.TARGET_SEED, *NEW_SEEDS), "alvo ResNet-50 (3 sementes)"),
                                  (axs[1], "vit", (T.TARGET_SEED,), "alvo ViT-S/4 (1 semente)")):
        for k, c in enumerate(CORNERS):
            g = pd.concat([_gs_by_recipe(d, target_id(fam, c, s)) for s in seeds], axis=1).reindex(recs)
            ax.bar(x + (k - 1.5) * w, g.mean(axis=1), w * 0.95, color=CORNER_COLOR[c],
                   yerr=g.std(axis=1, ddof=1) if len(seeds) > 1 else None, error_kw={"lw": 0.5, "capsize": 0.8},
                   label=CORNER_LABEL[c])
        ax.set(xticks=x, title=title)
        ax.set_xticklabels([F.REC_LABEL[r] for r in recs], rotation=40, ha="right")
    axs[0].set_ylabel("GS média com o alvo")
    for j, (fam, seeds, mk) in enumerate((("r50", (T.TARGET_SEED, *NEW_SEEDS), "o"), ("vit", (T.TARGET_SEED,), "s"))):
        for k, c in enumerate(CORNERS):
            r = [corner_stats(d, target_id(fam, c, s))["r(GS,ASR)_eps8"] for s in seeds]
            axs[2].errorbar(k + (j - 0.5) * 0.25, np.mean(r), yerr=np.std(r, ddof=1) if len(r) > 1 else None,
                            fmt=mk, ms=3.5, color=CORNER_COLOR[c], mfc=CORNER_COLOR[c] if fam == "r50" else "white",
                            lw=0.6, capsize=1.5)
    axs[2].axhline(0.3, color="k", ls=":", lw=0.7)
    axs[2].text(1.5, 0.33, "limiar da regra (0,3)", fontsize=5.5, ha="center", va="bottom")
    axs[2].axhline(0, color="#bbbbbb", lw=0.5)
    axs[2].set(xticks=range(4), ylim=(-0.8, 1.05), ylabel="r(GS, ASR), ε = 8", title="a GS explica a ASR?")
    axs[2].set_xticklabels([CORNER_SHORT[c] for c in CORNERS], rotation=40, ha="right")
    axs[2].plot([], [], "ko", ms=3.5, label="ResNet-50")
    axs[2].plot([], [], "ks", ms=3.5, mfc="white", label="ViT-S/4")
    axs[2].legend(frameon=False, fontsize=5.5, loc="lower left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.4, 0.0), ncol=4, frameon=False, fontsize=6,
               title="receita do alvo (canto do fatorial)", title_fontsize=6)
    fig.subplots_adjust(bottom=0.34, top=0.9, wspace=0.38)
    F._save(fig, out, "d6_fig1_fatorial_duas_familias")
