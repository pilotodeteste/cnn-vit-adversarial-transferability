"""Figuras e numeros do Draft 4 (notebook 19; le os CSV in_*.csv do Drive, roda em CPU).

d4_fig1_escada_robustez: ASR media nos 12 alvos ao longo da escada de treino adversarial do Madry lab (I4) e a suavidade.
d4_fig2_mixup_gs: GS dos ResNet-50 com e sem MixUp/CutMix nos alvos ResNet-101/152 com e sem MixUp (I2) e a correlacao
GS x ASR que some nos alvos com MixUp.
d4_fig3_dois_fatores_lfr: R2 do modelo de dois fatores por alvo (I1) e, no Swin-T, ASR contra LFR e contra suavidade (I3).
"""
import os

import numpy as np
import pandas as pd

import figuras_draft as F
import imagenet_scale as IN
import tas_colab as T

GROUP_LABEL = {"CNN/plain": "ResNet-50 sem MixUp", "CNN/mix": "ResNet-50 com MixUp/CutMix", "CNN/at": "ResNet-50 AT",
               "transformer/plain": "ViT-B SAM", "transformer/strong": "ViT/DeiT (aug. forte)"}
GROUP_STYLE = {"CNN/plain": ("#000000", "o"), "CNN/mix": ("#E69F00", "s"), "CNN/at": ("#009E73", "D"),
               "transformer/plain": ("#0072B2", "^"), "transformer/strong": ("#56B4E9", "v")}
TGT_LABEL = {"vgg16": "VGG16", "densenet121": "DenseNet-121", "inception_v3": "Inc-v3", "r101-tv": "R101 tv",
             "r101-tv2": "R101 tv2", "r101-a1h": "R101 A1h", "r152-tv": "R152 tv", "r152-tv2": "R152 tv2",
             "r152-a1h": "R152 A1h", "swin_t": "Swin-T", "deit3_s": "DeiT-III-S", "convnext_t": "ConvNeXt-T"}
LADDER_EPS = {"r50-madry0": "0", "r50-at0.1": "0,1", "r50-at0.5": "0,5", "r50-at3": "3"}


def group(s):
    return f"{IN.ALL[s][2]}/{IN.ALL[s][3]}"


def fig_escada(d, out):
    plt = F._plt()
    fig, axs = plt.subplots(1, 2, figsize=(F.DCOL * 0.72, 2.2), gridspec_kw={"width_ratios": [1.5, 1]})
    a = d["asr"][d["asr"].surrogate.isin(IN.I4_LADDER) & d["asr"].target.isin(IN.TARGETS)].copy()
    a["fam"] = a.target.map(lambda t: IN.ALL[t][2])
    x = np.arange(len(IN.I4_LADDER))
    for e, c in zip((4, 8, 16), ("#9ecae1", "#4292c6", "#08519c")):
        m = a[a.eps == e].groupby("surrogate").asr_paper.mean().reindex(IN.I4_LADDER)
        axs[0].plot(x, m.values, "o-", color=c, ms=3.5, label=f"ε = {e}")
    axs[0].set(xticks=x, xticklabels=[LADDER_EPS[s] for s in IN.I4_LADDER], ylim=(0, 100),
               xlabel="ε do treino adversarial L2 (ResNet-50, Madry lab)", ylabel="ASR média nos 12 alvos (%)",
               title="um pouco de robustez ajuda")
    axs[0].legend(frameon=False, loc="lower center", ncol=3)
    ms = d["mg"].set_index("surrogate").ms_mean.reindex(IN.I4_LADDER)
    axs[1].bar(x, ms.values, 0.6, color="#009E73")
    axs[1].set(yscale="log", xticks=x, xticklabels=[LADDER_EPS[s] for s in IN.I4_LADDER],
               xlabel="ε do treino adversarial L2", ylabel="MS (menor = mais suave)", title="suavidade")
    fig.subplots_adjust(bottom=0.24, top=0.86, wspace=0.42)
    F._save(fig, out, "d4_fig1_escada_robustez")


def fig_mixup(d, out):
    plt = F._plt()
    _, tab = IN.i2_report(d)
    order = ["r101-tv", "r101-tv2", "r101-a1h", "r152-tv", "r152-tv2", "r152-a1h"]
    tab = tab.set_index("target").reindex(order)
    fig, axs = plt.subplots(1, 2, figsize=(F.DCOL * 0.86, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    x, w = np.arange(len(order)), 0.38
    axs[0].bar(x - w / 2, tab.GS_plain, w, color="#000000", label="substitutos ResNet-50 sem MixUp")
    axs[0].bar(x + w / 2, tab.GS_mix, w, color="#E69F00", label="substitutos ResNet-50 com MixUp/CutMix")
    for i, t in enumerate(order):
        axs[0].text(i, max(tab.GS_plain[t], tab.GS_mix[t]) + 0.002, f"r={tab['r(GS,ASR)_eps8_R50'][t]:.2f}",
                    ha="center", fontsize=5.5)
    axs[0].axvline(2.5, color="0.6", lw=0.6)
    axs[0].set(xticks=x, ylabel="GS média com o alvo", ylim=(0, 0.082), yticks=np.arange(0, 0.061, 0.02),
               title="alvo sem MixUp (tv) × com MixUp (tv2, A1h)")
    axs[0].set_xticklabels([TGT_LABEL[t] for t in order], rotation=25, ha="right")
    axs[0].legend(frameon=False, fontsize=5.3, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8)
    m = d["mg"].set_index("surrogate")
    a8 = d["asr"][d["asr"].eps == 8]
    for t, ls, mk in (("r101-tv", "-", "o"), ("r101-tv2", "--", "s")):
        subs = list(IN.I2_PLAIN + IN.I2_MIX)
        y = a8[a8.target == t].set_index("surrogate").asr_paper.reindex(subs)
        g = m.loc[subs, f"gs_{t}"]
        for s in subs:
            c = GROUP_STYLE[group(s)][0]
            axs[1].scatter(g[s], y[s], s=13, marker=mk, color=c if t == "r101-tv" else "none", edgecolors=c, lw=0.7)
        b = np.polyfit(g.values, y.values, 1)
        xs = np.linspace(g.min(), g.max(), 20)
        axs[1].plot(xs, np.polyval(b, xs), color="0.4", ls=ls, lw=0.8,
                    label=f"{TGT_LABEL[t]}: r = {np.corrcoef(g, y)[0, 1]:.2f}")
    axs[1].set(xlabel="GS com o alvo", ylabel="ASR (%), ε = 8", title="9 substitutos ResNet-50")
    axs[1].legend(frameon=False, fontsize=5.5, loc="upper left",
                  title="cheio: alvo tv; vazado: alvo tv2", title_fontsize=5.5)
    fig.subplots_adjust(bottom=0.27, top=0.87, wspace=0.32)
    F._save(fig, out, "d4_fig2_mixup_gs")


def fig_dois_fatores(d, out, eps=8):
    plt = F._plt()
    _, r1 = IN.i1_report(d)
    fig, axs = plt.subplots(1, 3, figsize=(F.DCOL, 2.35), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    tg = list(IN.I1_TARGETS)
    w = 0.26
    for j, (e, c) in enumerate(zip((4, 8, 16), ("#9ecae1", "#4292c6", "#08519c"))):
        r = r1[r1.eps == e].set_index("target").reindex(tg)
        xx = np.arange(len(tg)) + (j - 1) * w
        axs[0].bar(xx, r.R2_1, w * 0.95, color=c, label=f"ε = {e}")
        axs[0].plot(xx, r.R2_family, "k_", ms=5, mew=1.0, label="com a família" if e == 4 else None)
    axs[0].axhline(0.75, color="r", ls="--", lw=0.7)
    axs[0].set(xticks=range(len(tg)), ylim=(0, 1.28), yticks=np.arange(0, 1.01, 0.2), ylabel="$R^2_1$ (suavidade + GS)",
               title="modelo de dois fatores")
    axs[0].set_xticklabels([TGT_LABEL[t] for t in tg], rotation=25, ha="right")
    axs[0].legend(frameon=False, fontsize=5.2, ncol=4, loc="upper center", handlelength=1.0, columnspacing=0.6)
    x = IN._cell(d, "swin_t", eps)
    for gname, (c, mk) in GROUP_STYLE.items():
        g = x[x.surrogate.map(group) == gname]
        for ax, col in ((axs[1], "lfr"), (axs[2], "suav")):
            ax.scatter(g[col], g.asr_paper, s=14, color=c, marker=mk, label=GROUP_LABEL[gname] if ax is axs[1] else None)
    from scipy.stats import spearmanr
    axs[1].set(xlabel="LFR (raio ≤ 28 em 224 px)", ylabel=f"ASR no Swin-T (%), ε = {eps}",
               title=f"LFR: Spearman {spearmanr(x.lfr, x.asr_paper).correlation:.2f}")
    axs[2].set(xlabel="suavidade (−log MS)", title=f"suavidade: Spearman {spearmanr(x.suav, x.asr_paper).correlation:.2f}")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.6, 0.0))
    fig.subplots_adjust(bottom=0.33, top=0.88, wspace=0.34)
    F._save(fig, out, "d4_fig3_dois_fatores_lfr")


def numeros(d):
    L = []
    for fn in (IN.i1_report, IN.i2_report, IN.i3_report, IN.i4_report):
        txt, tab = fn(d)
        L += [txt, tab.round(3).to_string(), ""]
    _, r1 = IN.i1_report(d)
    for nome, ts in (("alvos CNN", ("vgg16", "densenet121", "inception_v3")), ("Swin-T", ("swin_t",)),
                     ("DeiT-III-S", ("deit3_s",))):
        r = r1[r1.target.isin(ts)]
        L.append(f"I1 {nome}: R2_1 {r.R2_1.min():.3f}-{r.R2_1.max():.3f} (mediana {r.R2_1.median():.3f}); com familia "
                 f"{r.R2_family.min():.3f}-{r.R2_family.max():.3f}; so suavidade {r.R2_smooth_only.median():.3f}, "
                 f"so GS {r.R2_gs_only.median():.3f}")
    g, m8 = IN.descriptive(d)
    L += ["", "ASR media por grupo de substituto e familia do alvo:", g.to_string(), "",
          "ASR condicional em eps 8:", m8.to_string()]
    ms = d["mg"].set_index("surrogate").ms_mean
    vit_strong = ms[[s for s in IN.SURROGATES if group(s) == "transformer/strong"]]
    L.append(f"\nMS: ViT-B SAM {ms['vitb-sam']:.1f}; ViT/DeiT com aug. forte {vit_strong.min():.0f}-{vit_strong.max():.0f} "
             f"({vit_strong.min() / ms['vitb-sam']:.0f}x a {vit_strong.max() / ms['vitb-sam']:.0f}x); ResNet-50 sem MixUp "
             + ", ".join(f"{s} {ms[s]:.1f}" for s in IN.I2_PLAIN) + "; com MixUp "
             + ", ".join(f"{s} {ms[s]:.1f}" for s in IN.I2_MIX) + "; AT " + ", ".join(f"{s} {ms[s]:.3g}" for s in IN.I4_LADDER))
    c = d["clean"]
    L.append("top-1 (5.000 imagens): " + ", ".join(f"{r.model} {r.top1:.2f} ({r.top1_published:.2f})" for r in c.itertuples())
             + f" | maior desvio abaixo do publicado: {(c.top1_published - c.top1).max():.2f} p.p.")
    return "\n".join(L)


def gerar_tudo(out=None):
    out = out or T.ddir("figuras", "draft4")
    d = IN.load_results()
    fig_escada(d, out)
    fig_mixup(d, out)
    fig_dois_fatores(d, out)
    txt = numeros(d)
    open(os.path.join(out, "numeros_draft4.txt"), "w").write(txt + "\n")
    print(txt)
    return d
