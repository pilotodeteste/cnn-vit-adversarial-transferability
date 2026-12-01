"""Figuras finais (relatorio final em portugues e versao IJCNN em ingles), no padrao das figuras de artigos aceitos.

Regras de estilo (ver docs/problems_and_decisions.md, secao 21):
- desenhadas na largura final do IEEEtran (COL = 3,5 pol., DCOL = 7,16 pol.) e incluidas sem reescala, para que o texto
  saia com o tamanho do codigo: 8 pt nos rotulos, 7 pt em ticks, legendas e anotacoes, nunca abaixo de 6,5 pt;
- fontes TrueType embutidas (pdf.fonttype 42): o IEEE PDF eXpress rejeita fontes Type 3;
- cor sempre acompanhada de forma (Okabe-Ito sem o amarelo claro), incerteza como ponto + intervalo, legenda acima dos
  eixos, rotulos de painel (a), (b), ...;
- idioma por variavel de ambiente: FIG_LANG=pt (virgula decimal, padrao) ou FIG_LANG=en (ponto decimal); a saida vai para
  <out>/pt/ ou <out>/en/.
Le so os CSV/JSON/NPZ de results/ (roda em CPU). Os scripts figuras_draft*.py continuam gerando as figuras dos Drafts 1-4.
Uso: FIG_LANG=pt python figuras_final.py <pasta de saida>   (com TAS_ROOT apontando para a pasta que contem results/)
"""
import os
import sys

import numpy as np
import pandas as pd

import factorial_checks as FC
import figuras_draft as F
import figuras_draft2 as G
import imagenet_scale as IN
import tas_colab as T

LANG = os.environ.get("FIG_LANG", "pt")
DEC = "," if LANG == "pt" else "."
COL, DCOL = 3.5, 7.16

REC_ORDER = F.REC_ORDER
REC_COLOR = {**F.REC_COLOR, "IR": "#B8A200"}          # o amarelo Okabe-Ito some no branco e no cinza
REC_MARKER = {"ST": "o", "MU_p0.9": "s", "SAM": "^", "AT_l2_0.03": "D", "IR": "v", "JR": "P", "SAM_IR": "X",
              "SAM_JR": "*"}
C_SMOOTH, C_GS, C_MIX, C_GRAY = "#E69F00", "#0072B2", "#E69F00", "#9a9a9a"


def tr(pt, en):
    return pt if LANG == "pt" else en


def num(x, nd=2):
    """Numero no idioma da figura, com sinal de menos tipografico: num(-0.41) -> '−0,41' (pt) / '−0.41' (en)."""
    return f"{x:.{nd}f}".replace("-", "−").replace(".", DEC)


IEEE_RC = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "figure.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3.5, "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.5, "errorbar.capsize": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2.0, "axes.titlepad": 3.0,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "legend.frameon": False, "legend.handlelength": 1.3, "legend.handletextpad": 0.4, "legend.columnspacing": 0.9,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25, "legend.borderpad": 0.2,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.hspace": 0.02,
    "figure.constrained_layout.wspace": 0.02,
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "standard", "savefig.pad_inches": 0.01,
    "axes.unicode_minus": True, "image.cmap": "viridis",
}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(IEEE_RC)
    return plt


def _decimal_axes(fig):
    """Virgula decimal nos ticks dos eixos lineares (pt)."""
    if DEC == ".":
        return
    from matplotlib import ticker

    class _Dec(ticker.ScalarFormatter):
        def __call__(self, x, pos=None):
            return super().__call__(x, pos).replace(".", DEC)

    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear" and type(axis.get_major_formatter()) is ticker.ScalarFormatter:
                axis.set_major_formatter(_Dec())


def _panel(ax, letter):
    """Rotulo de painel acima do canto esquerdo dos eixos (nao colide com os ticks)."""
    ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)


def _save(fig, out, name):
    import matplotlib.pyplot as plt
    _decimal_axes(fig)
    w = fig.get_size_inches()[0]
    if min(abs(w - COL), abs(w - DCOL)) > 0.01:
        print(f"[aviso] {name}: largura {w:.2f} pol. diferente de 3,5/7,16")
    d = os.path.join(out, LANG)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f"{name}.pdf"), metadata={"CreationDate": None})   # sem data: saida reprodutivel
    fig.savefig(os.path.join(d, f"{name}.png"), dpi=300)
    plt.close(fig)
    print("figura:", name)


def _legend_top(fig, handles, labels, ncol):
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol)


# ----------------------------------------------------------------------------- dados
def load():
    R = os.path.join(T.ROOT, "results")
    G.RNG = np.random.default_rng(0)            # mesma sequencia do notebook 14 (IC citados no texto)
    d2 = G.load()
    return {"d1": F.load(R), "d2": d2, "fc": FC.load(R), "in": IN.load_results(R),
            "boot": G.bootstrap_fatores(d2, d2["pgd"], d2["subs24"], G.ALVOS)}


# ----------------------------------------------------------------------------- CIFAR-10
def fig_replicacao(D, out):
    """ASR reproduzida x publicada (192 celulas): o desvio se concentra no ResNet-50 e no AT."""
    plt = _plt()
    cmp = F._cmp(D["d1"])
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    band = ax.fill_between([0, 100], [-5, 95], [5, 105], color="0.9", lw=0)
    ax.plot([0, 100], [0, 100], "k-", lw=0.5)
    for at, c, lab in ((False, "#555555", tr("outras receitas", "other recipes")), (True, "#009E73", "AT")):
        for mode, mk in (("untargeted", "o"), ("targeted", "^")):
            s = cmp[((cmp.recipe == "AT_l2_0.03") == at) & (cmp["mode"] == mode)]
            r50 = s.target == "resnet50"
            kw = dict(color=c, ms=3.2, capsize=0, elinewidth=0.5, alpha=0.9)
            ax.errorbar(s[~r50].asr_mean, s[~r50]["mean"], yerr=s[~r50]["std"], fmt=mk, mec="none", **kw)
            ax.errorbar(s[r50].asr_mean, s[r50]["mean"], yerr=s[r50]["std"], fmt=mk, mfc="white", mew=0.7, **kw)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    # cor = receita, forma = modo do ataque, vazado = modelo-alvo ResNet-50 (dois sentidos de "alvo" separados)
    leg = [(band, "±5 p.p." if LANG == "pt" else "±5 pp"),
           (Line2D([], [], ls="", marker="o", color="k", mec="none", ms=3.2), tr("ataque sem alvo", "untargeted attack")),
           (Patch(color="#555555"), tr("outras receitas", "other recipes")),
           (Line2D([], [], ls="", marker="^", color="k", mec="none", ms=3.2), tr("ataque com alvo", "targeted attack")),
           (Patch(color="#009E73"), "AT"),
           (Line2D([], [], ls="", marker="o", color="k", mfc="white", mew=0.7, ms=3.2),
            tr("modelo-alvo ResNet-50", "ResNet-50 target model"))]
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel=tr("ASR publicada (%)", "Published ASR (%)"),
           ylabel=tr("ASR reproduzida (%)", "Reproduced ASR (%)"))
    ax.set_aspect("equal")
    _legend_top(fig, [h for h, _ in leg], [l for _, l in leg], 3)
    _save(fig, out, "final_replicacao")


def fig_matriz(D, out, eps=8):
    """Matriz de transferencia (ASR condicional, sem alvo, eps 8) por grupo de substituto e alvo."""
    plt = _plt()
    d = D["d2"]
    a = G._sel(d["pgd"], d["subs24"] + d["subsf2"], G.ALVOS, eps).copy()
    a["grupo"] = a.surrogate.map(G._grupo)
    linhas = [f"R18 {F.REC_LABEL[r]}" for r in REC_ORDER] + ["R18 ST (AdamW)"] + [G.VIT_LABEL[r] for r in G.REC_VIT]
    M = a.pivot_table(index="grupo", columns="target", values="asr_cond").reindex(index=linhas, columns=G.ALVOS)
    M = M.dropna(how="all")
    fig, ax = plt.subplots(figsize=(COL, 2.95))
    im = ax.imshow(M.values, cmap="magma", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="w" if v < 60 else "k")
    lab_t = {**G.LAB, "resnet50_tf": "R50+tf", "convnext_n2_tf": "ConvNeXt+tf", "densenet121": "DenseNet",
             "inceptionv3": "Inc-v3"}
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([lab_t[t] for t in M.columns], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([r.replace("R18 ", "") if r.startswith("R18") else r for r in M.index])
    nv = sum(1 for r in M.index if r.startswith("ViT"))
    ax.axhline(M.shape[0] - nv - 0.5, color="w", lw=1.5)
    ax.axvline(len(G.CNN_T) + 1.5, color="w", lw=1.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(tr(f"alvo (caixa-preta), ε = {eps}/255", f"black-box target, ε = {eps}/255"))
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, aspect=30)
    cb.set_label(tr("ASR condicional (%)", "Conditional ASR (%)"))
    cb.outline.set_linewidth(0.4)
    _save(fig, out, "final_matriz")


def fig_um_fator(D, out):
    """Uma mensagem: nos transformers "tf" a suavidade explica a ASR e a GS nao. (a) R2 de um fator com IC 95% por alvo
    em eps 4 (o padrao se repete em eps 8); (b) o mesmo nos tres ataques, eps 8."""
    plt = _plt()
    boot, d = D["boot"], D["d2"]
    fig, axs = plt.subplots(1, 2, figsize=(DCOL, 2.2), gridspec_kw={"width_ratios": [2.4, 1]})
    alvos = [t for t in G.ALVOS if t in set(boot.alvo)]
    x = np.arange(len(alvos))
    lab_t = {**G.LAB, "resnet50_tf": "R50+tf", "densenet121": "DenseNet", "inceptionv3": "Inc-v3"}
    ax = axs[0]
    b = boot[boot.eps == 4].set_index("alvo").reindex(alvos)
    for k, (col, lab, c, mk) in enumerate((("suav", tr("só suavidade (−log MS)", "smoothness only (−log MS)"), C_SMOOTH, "o"),
                                           ("gs", tr("só similaridade de gradientes (GS)", "gradient similarity (GS) only"),
                                            C_GS, "s"))):
        y = b[f"R2_{col}"]
        ax.errorbar(x + (k - 0.5) * 0.26, y, yerr=[(y - b[f"R2_{col}_lo"]).clip(lower=0),
                                                    (b[f"R2_{col}_hi"] - y).clip(lower=0)],
                    fmt=mk, color=c, ms=4, elinewidth=0.8, label=lab)
    sep = len(G.CNN_T) + 1.5
    ax.axvspan(sep, len(alvos) - 0.5, color="0.93", lw=0, zorder=0)
    ax.text((sep + len(alvos) - 0.5) / 2, 1.01, tr("alvos transformer", "transformer targets"), ha="center",
            va="bottom", fontsize=7, color="0.35", transform=ax.get_xaxis_transform())
    ax.set(xticks=x, ylim=(-0.02, 1.02), xlim=(-0.6, len(alvos) - 0.4),
           ylabel=tr("$R^2$ de um fator (24 substitutos)", "single-factor $R^2$ (24 surrogates)"))
    ax.set_xticklabels([lab_t[t] for t in alvos], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_title(tr("qual fator explica a ASR? (ε = 4/255)", "which factor explains ASR? (ε = 4/255)"), pad=14)
    _panel(ax, "a")
    _, r2a = G.ataques_resumo(d)
    grupos = [(tr("alvos CNN", "CNN targets"), G.CNN_T), (tr("ViT/Swin+tf", "ViT/Swin+tf"), G.TF_T)]
    amk = {"pgd": "o", "mifgsm": "s", "difgsm": "^"}
    for j, (gl, ts) in enumerate(grupos):
        for k, atk in enumerate(("pgd", "mifgsm", "difgsm")):
            r = r2a[(r2a.ataque == atk) & r2a.alvo.isin(ts)]
            xs = j + (k - 1) * 0.13
            axs[1].plot(xs - 0.05, r.R2_suav.mean(), amk[atk], color=C_SMOOTH, ms=4)
            axs[1].plot(xs + 0.05, r.R2_gs.mean(), amk[atk], color=C_GS, ms=4)
    for atk in ("pgd", "mifgsm", "difgsm"):
        axs[1].plot([], [], amk[atk], color="0.3", ms=4, label=G.ATK_LABEL[atk])
    axs[1].set(xticks=[0, 1], xlim=(-0.5, 1.5), ylim=(-0.02, 1.02))
    axs[1].set_xticklabels([g for g, _ in grupos])
    axs[1].legend(loc="center right", fontsize=6.5, handletextpad=0.2, title=tr("ataque", "attack"), title_fontsize=6.5)
    axs[1].set_title(tr("depende do ataque? (ε = 8/255)", "does it depend on the attack? (ε = 8/255)"), pad=14)
    _panel(axs[1], "b")
    h, l = axs[0].get_legend_handles_labels()
    _legend_top(fig, h, l, 2)
    _save(fig, out, "final_um_fator")


def fig_fatorial(D, out):
    """Fatorial MixUp x RandAugment no alvo: GS de cada receita de substituto nos 4 cantos (ResNet-50, 3 seeds; ViT-S/4,
    1 seed), com o substituto MixUp em destaque, e r(GS, ASR) em eps 8 com o limiar da regra de anomalia."""
    plt = _plt()
    d = D["fc"]
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.2), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    corners = FC.CORNERS
    clab = {"none": tr("nada", "none"), "mixup": "MixUp", "randaug": "RandAug.", "both": tr("ambos", "both")}
    x = np.arange(len(corners))
    for ax, fam, seeds, title, letter in (
            (axs[0], "r50", (T.TARGET_SEED, *FC.NEW_SEEDS), tr("alvo ResNet-50 (3 sementes)", "ResNet-50 target (3 seeds)"), "a"),
            (axs[1], "vit", (T.TARGET_SEED,), tr("alvo ViT-S/4 (1 semente)", "ViT-S/4 target (1 seed)"), "b")):
        g = {c: pd.concat([FC._gs_by_recipe(d, FC.target_id(fam, c, s)) for s in seeds], axis=1) for c in corners}
        for rec in REC_ORDER:
            m = np.array([g[c].loc[rec].mean() for c in corners])
            sd = np.array([g[c].loc[rec].std(ddof=1) if len(seeds) > 1 else 0 for c in corners])
            if rec == "MU_p0.9":
                ax.errorbar(x, m, yerr=sd if len(seeds) > 1 else None, color=C_MIX, marker="s", ms=4, lw=1.6,
                            elinewidth=0.8, zorder=3, label=tr("substituto MixUp", "MixUp surrogate"))
            else:
                ax.plot(x, m, color=C_GRAY, marker=".", ms=3, lw=0.7, zorder=2,
                        label=tr("outras 7 receitas", "other 7 recipes") if rec == "ST" else None)
        mx = np.array([g[c].loc["MU_p0.9"].mean() for c in corners])
        if fam == "r50":
            ax.annotate(tr("substituto MixUp", "MixUp surrogate"), xy=(1, mx[1]), xytext=(1.25, mx[1]), fontsize=6.5,
                        color=C_MIX, va="center", ha="left", fontweight="bold")
        ax.axvspan(0.5, 1.5, color="0.94", lw=0, zorder=0)
        ax.axvspan(2.5, 3.5, color="0.94", lw=0, zorder=0)
        ax.set(xticks=x, xlim=(-0.4, 3.4), title=title)
        ax.set_xticklabels([clab[c] for c in corners])
        _panel(ax, letter)
    axs[0].set_ylabel(tr("GS média com o alvo", "mean GS with the target"))
    for j, (fam, seeds, mk) in enumerate((("r50", (T.TARGET_SEED, *FC.NEW_SEEDS), "o"), ("vit", (T.TARGET_SEED,), "s"))):
        r = np.array([[FC.corner_stats(d, FC.target_id(fam, c, s))["r(GS,ASR)_eps8"] for s in seeds] for c in corners])
        axs[2].errorbar(x + (j - 0.5) * 0.18, r.mean(1), yerr=r.std(1, ddof=1) if len(seeds) > 1 else None, fmt=mk,
                        color="k", mfc="k" if fam == "r50" else "white", ms=4.5, elinewidth=0.8,
                        label="ResNet-50" if fam == "r50" else "ViT-S/4")
    axs[2].axvspan(0.5, 1.5, color="0.94", lw=0, zorder=0)
    axs[2].axvspan(2.5, 3.5, color="0.94", lw=0, zorder=0)
    axs[2].axhspan(-0.8, 0.3, color="#D55E00", alpha=0.07, lw=0, zorder=0)
    axs[2].text(1.5, -0.74, tr("a GS não explica (r < 0,3)", "GS does not explain (r < 0.3)"), ha="center", va="bottom",
                fontsize=6.5, color="#A04000")
    axs[2].axhline(0.3, color="k", ls="--", lw=0.6)
    axs[2].axhline(0, color="0.75", lw=0.5)
    axs[2].text(3.35, 0.33, tr("limiar 0,3", "threshold 0.3"), ha="right", va="bottom", fontsize=6.5)
    axs[2].set(xticks=x, xlim=(-0.4, 3.4), ylim=(-0.8, 1.05), ylabel=tr("r(GS, ASR), ε = 8", "r(GS, ASR), ε = 8"),
               title=tr("a GS explica a ASR?", "does GS explain ASR?"))
    axs[2].set_xticklabels([clab[c] for c in corners])
    axs[2].legend(loc="upper center", fontsize=6.5, bbox_to_anchor=(0.37, 0.98))
    _panel(axs[2], "c")
    h, l = axs[0].get_legend_handles_labels()
    h.append(__import__("matplotlib.patches", fromlist=["Patch"]).Patch(color="0.94"))
    l.append(tr("alvo treinado com MixUp", "target trained with MixUp"))
    _legend_top(fig, h, l, 3)
    _save(fig, out, "final_fatorial")


# ----------------------------------------------------------------------------- ImageNet
IN_TGT = {"vgg16": "VGG16", "densenet121": "DenseNet-121", "inception_v3": "Inc-v3", "r101-tv": "R101 tv",
          "r101-tv2": "R101 tv2", "r101-a1h": "R101 A1h", "r152-tv": "R152 tv", "r152-tv2": "R152 tv2",
          "r152-a1h": "R152 A1h", "swin_t": "Swin-T", "deit3_s": "DeiT-III-S", "convnext_t": "ConvNeXt-T"}
IN_GROUP = {"CNN/plain": (tr("ResNet-50 sem MixUp", "ResNet-50 w/o MixUp"), "#000000", "o"),
            "CNN/mix": (tr("ResNet-50 com MixUp/CutMix", "ResNet-50 w/ MixUp/CutMix"), C_MIX, "s"),
            "CNN/at": ("ResNet-50 AT", "#009E73", "D"),
            "transformer/plain": ("ViT-B SAM", "#0072B2", "^"),
            "transformer/strong": (tr("ViT/DeiT (aug. forte)", "ViT/DeiT (strong aug.)"), "#56B4E9", "v")}


def _ingroup(s):
    return f"{IN.ALL[s][2]}/{IN.ALL[s][3]}"


DODGE = 0.09          # deslocamento horizontal dos dois grupos de substitutos na Fig. 6a


def fig_mixup_imagenet(D, out):
    """ImageNet: GS dos ResNet-50 sem e com MixUp nos alvos sem (tv) e com MixUp (tv2, A1h), e ASR x GS nos R101."""
    plt = _plt()
    d = D["in"]
    _, tab = IN.i2_report(d)
    order = ["r101-tv", "r101-tv2", "r101-a1h", "r152-tv", "r152-tv2", "r152-a1h"]
    tab = tab.set_index("target").reindex(order)
    fig, axs = plt.subplots(1, 2, figsize=(DCOL, 2.1), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(order))
    for i, t in enumerate(order):
        if not t.endswith("-tv"):
            axs[0].axvspan(i - 0.5, i + 0.5, color="0.94", lw=0, zorder=0)
        axs[0].plot([i - DODGE, i + DODGE], [tab.GS_plain[t], tab.GS_mix[t]], color="0.6", lw=0.8, zorder=1)
        axs[0].text(i, max(tab.GS_plain[t], tab.GS_mix[t]) + 0.003, f"r = {num(tab['r(GS,ASR)_eps8_R50'][t])}",
                    ha="center", va="bottom", fontsize=6.5)
    axs[0].plot(x - DODGE, tab.GS_plain, "o", color="k", ms=4, zorder=2, label=IN_GROUP["CNN/plain"][0])
    axs[0].plot(x + DODGE, tab.GS_mix, "s", color=C_MIX, ms=4, zorder=2, label=IN_GROUP["CNN/mix"][0])
    axs[0].axvline(2.5, color="0.5", lw=0.5)
    axs[0].set(xticks=x, ylabel=tr("GS média com o alvo", "mean GS with the target"), ylim=(0, 0.068), xlim=(-0.5, 5.5))
    axs[0].set_xticklabels([IN_TGT[t] for t in order])
    axs[0].set_title(tr("a vantagem de GS some?", "does the GS advantage vanish?"))
    _panel(axs[0], "a")
    m = d["mg"].set_index("surrogate")
    a8 = d["asr"][d["asr"].eps == 8]
    subs = list(IN.I2_PLAIN + IN.I2_MIX)
    for t, ls, filled in (("r101-tv", "-", True), ("r101-tv2", "--", False)):
        y = a8[a8.target == t].set_index("surrogate").asr_paper.reindex(subs)
        g = m.loc[subs, f"gs_{t}"]
        for s in subs:
            _, c, mk = IN_GROUP[_ingroup(s)]
            axs[1].plot(g[s], y[s], mk, color=c, mfc=c if filled else "white", ms=4, mew=0.8)
        b = np.polyfit(g.values, y.values, 1)
        xs = np.linspace(g.min(), g.max(), 20)
        axs[1].plot(xs, np.polyval(b, xs), color="0.35", ls=ls, lw=0.8)
        axs[1].plot([], [], "o", color="0.3", mfc="0.3" if filled else "white", ls=ls, lw=0.8, ms=4,
                    label=(tr("alvo R101 tv (sem MixUp)", "R101 tv target (no MixUp)") if filled else
                           tr("alvo R101 tv2 (com MixUp)", "R101 tv2 target (MixUp)"))
                    + f": r = {num(np.corrcoef(g, y)[0, 1])}")
    axs[1].legend(loc="lower right", fontsize=6.5, handlelength=2.2)
    axs[1].set(xlabel=tr("GS com o alvo", "GS with the target"), ylabel=tr("ASR (%), ε = 8", "ASR (%), ε = 8"))
    axs[1].set_title(tr("a GS ainda ordena?", "does GS still rank?"))
    _panel(axs[1], "b")
    h, l = axs[0].get_legend_handles_labels()
    h.append(__import__("matplotlib.patches", fromlist=["Patch"]).Patch(color="0.94"))
    l.append(tr("alvo treinado com MixUp", "target trained with MixUp"))
    _legend_top(fig, h, l, 3)
    _save(fig, out, "final_mixup_imagenet")


def _rho_intra_grupo(x, col="lfr"):
    """Spearman(col, ASR) depois de centrar col e ASR na media de cada grupo de substituto (ResNet-50 sem MixUp, com
    MixUp, AT e transformers juntos): a mesma conta de posthoc_draft4.lfr_dentro_dos_grupos ("intra (centrado)"),
    repetida aqui porque o notebook 21 nao embute o posthoc_draft4.py."""
    from scipy.stats import spearmanr
    x = x.dropna(subset=[col, "asr_paper"])
    grp = x.surrogate.map(lambda s: "transformer" if IN.ALL[s][2] == "transformer" else _ingroup(s))
    c = x[col] - x.groupby(grp)[col].transform("mean")
    a = x.asr_paper - x.groupby(grp).asr_paper.transform("mean")
    return spearmanr(c, a).correlation


def fig_dois_fatores_imagenet(D, out, eps=8):
    """ImageNet: R2 dos dois fatores por alvo e eps (com e sem a familia do substituto) e, no Swin-T, ASR x LFR e x
    suavidade por grupo de substituto."""
    plt = _plt()
    from scipy.stats import spearmanr
    d = D["in"]
    _, r1 = IN.i1_report(d)
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    tg = list(IN.I1_TARGETS)
    xx = np.arange(len(tg))
    piv1 = r1.pivot_table(index="target", columns="eps", values="R2_1").reindex(tg)
    pivf = r1.pivot_table(index="target", columns="eps", values="R2_family").reindex(tg)
    for k, (pv, lab, c, mk, mfc) in enumerate(((piv1, tr("suavidade + GS", "smoothness + GS"), "0.2", "o", "white"),
                                               (pivf, tr("+ família do substituto", "+ surrogate family"), "#CC79A7",
                                                "P", "#CC79A7"))):
        xo = xx + (k - 0.5) * 0.22
        axs[0].vlines(xo, pv.min(axis=1), pv.max(axis=1), color=c, lw=0.8, alpha=0.6)
        axs[0].plot(xo, pv.median(axis=1), mk, color=c, mfc=mfc, ms=4.2, mew=0.9, label=lab)
    axs[0].axhline(0.75, color="k", ls="--", lw=0.6)
    axs[0].text(len(tg) - 0.55, 0.77, tr("limiar 0,75", "threshold 0.75"), ha="right", va="bottom", fontsize=6.5)
    axs[0].set(xticks=xx, ylim=(0, 1.02), xlim=(-0.5, len(tg) - 0.5),
               ylabel=tr("$R^2$ (mediana e faixa nos 3 ε)", "$R^2$ (median and range over 3 ε)"))
    axs[0].set_xticklabels([IN_TGT[t] for t in tg], rotation=30, ha="right", rotation_mode="anchor")
    axs[0].legend(loc="lower left", fontsize=6.5)
    axs[0].set_title(tr("os dois fatores bastam?", "are two factors enough?"))
    _panel(axs[0], "a")
    x = IN._cell(d, "swin_t", eps)
    for gname, (lab, c, mk) in IN_GROUP.items():
        g = x[x.surrogate.map(_ingroup) == gname]
        for ax, col in ((axs[1], "lfr"), (axs[2], "suav")):
            ax.plot(g[col], g.asr_paper, mk, color=c, ms=4, label=lab if ax is axs[1] else None)
    for ax, col, lab, letter in ((axs[1], "lfr", tr("LFR (raio ≤ 28 em 224 px)", "LFR (radius ≤ 28 at 224 px)"), "b"),
                                 (axs[2], "suav", tr("suavidade (−log MS)", "smoothness (−log MS)"), "c")):
        rho = spearmanr(x[col], x.asr_paper).correlation
        if col == "lfr":
            ax.text(0.03, 0.97, tr(f"ρ (todos) = {num(rho)}", f"ρ (all) = {num(rho)}"), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7)
            ax.text(0.03, 0.86, tr(f"ρ intra-grupo = {num(_rho_intra_grupo(x))}",
                                   f"within-group ρ = {num(_rho_intra_grupo(x))}"),
                    transform=ax.transAxes, ha="left", va="top", fontsize=7)
        else:
            ax.text(0.03, 0.97, f"ρ = {num(rho)}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
        ax.set(xlabel=lab)
        _panel(ax, letter)
    axs[1].set_title(tr("a LFR ordena?", "does LFR rank?"))
    axs[2].set_title(tr("a suavidade ordena?", "does smoothness rank?"))
    axs[1].set_ylabel(tr(f"ASR no Swin-T (%), ε = {eps}", f"ASR on Swin-T (%), ε = {eps}"))
    h, l = axs[1].get_legend_handles_labels()
    _legend_top(fig, h, l, 5)
    _save(fig, out, "final_dois_fatores_imagenet")


def fig_escada(D, out):
    """ImageNet: ASR media nos 12 alvos e suavidade ao longo da escada de treino adversarial do Madry lab."""
    plt = _plt()
    d = D["in"]
    lad = list(IN.I4_LADDER)
    xl = ["0", num(0.1, 1), num(0.5, 1), "3"]
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.05), gridspec_kw={"width_ratios": [1.45, 1]})
    a = d["asr"][d["asr"].surrogate.isin(lad) & d["asr"].target.isin(IN.TARGETS)]
    x = np.arange(len(lad))
    for e, c, mk in ((4, "#9ecae1", "o"), (8, "#4292c6", "s"), (16, "#08519c", "^")):
        m = a[a.eps == e].groupby("surrogate").asr_paper.mean().reindex(lad)
        axs[0].plot(x, m.values, marker=mk, color=c, ms=3.5, label=tr(f"ataque ε = {e}", f"attack ε = {e}"))
    axs[0].set(xticks=x, ylim=(0, 100), ylabel=tr("ASR média, 12 alvos (%)", "mean ASR, 12 targets (%)"))
    axs[0].set_xticklabels(xl)
    axs[0].set_title(tr("a robustez leve ajuda?", "does mild robustness help?"))
    _panel(axs[0], "a")
    ms = d["mg"].set_index("surrogate").ms_mean.reindex(lad)
    axs[1].plot(x, ms.values, "D-", color="#009E73", ms=3.5)
    axs[1].set(yscale="log", xticks=x, ylabel=tr("MS (menor = mais suave)", "MS (lower = smoother)"))
    axs[1].set_xticklabels(xl)
    axs[1].set_title(tr("fica mais suave?", "smoother?"))
    _panel(axs[1], "b")
    fig.supxlabel(tr("ε$_{\\mathrm{AT}}$ do treino adversarial L2 do substituto ResNet-50",
                     "L2 adversarial-training ε$_{\\mathrm{AT}}$ of the ResNet-50 surrogate"),
                  fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    _legend_top(fig, h, l, 3)
    _save(fig, out, "final_escada")


# ----------------------------------------------------------------------------- qualitativas
def fig_saliencia(D, out, imgs=(0, 1, 2)):
    """Mapas de saliencia (|grad| somado nos canais, percentil 99) de tres das seis imagens em cada modelo."""
    plt = _plt()
    q, meta = D["d2"]["quali"]
    mods = meta["modelos"]
    nome = {"ResNet-18 ST": "R18 ST", "ResNet-18 SAM&IR": "R18 SAM&IR", "ResNet-18 MixUp": "R18 MixUp",
            "ViT-S/4 ST (subst.)": tr("ViT ST (subst.)", "ViT ST (surr.)")}
    ncol = len(mods) + 1
    fig, axs = plt.subplots(len(imgs), ncol, figsize=(DCOL, DCOL / ncol * len(imgs) + 0.25),
                            layout="constrained")
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, wspace=0.01, hspace=0.01)
    for i, k in enumerate(imgs):
        axs[i, 0].imshow(q["x"][k])
        for j in range(len(mods)):
            axs[i, j + 1].imshow(G._norm_mapa(q["grad"][j, k]), cmap="inferno", vmin=0, vmax=1)
    for j, lab in enumerate([tr("imagem", "image"), *mods]):
        axs[0, j].set_title(nome.get(lab, lab), fontsize=7)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    _save(fig, out, "final_saliencia")


def fig_perturbacoes(D, out):
    """Perturbacoes PGD (eps 8) de quatro substitutos nas seis imagens, uma imagem por linha; abaixo de cada uma, os
    alvos enganados (R = ResNet-50, V = ViT+tf, S = Swin+tf; x = enganado, traco = nao enganado)."""
    plt = _plt()
    q, meta = D["d2"]["quali"]
    P, alvos, eps = meta["perturbacoes"], meta["alvos"], meta["eps"]
    n, ncol = len(q["x"]), len(P) + 1
    fig, axs = plt.subplots(n, ncol, figsize=(COL, COL / ncol * n * 1.2 + 0.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, wspace=0.02, hspace=0.03)
    sig = {a: a[0] for a in alvos}
    for k in range(n):
        axs[k, 0].imshow(q["x"][k])
        for j in range(len(P)):
            ax = axs[k, j + 1]
            ax.imshow(np.clip(0.5 + q["pert"][j, k] / (2.0 * eps), 0, 1))
            fooled = [q["pred"][j, t, k] != q["y"][k] for t in range(len(alvos))]
            ax.set_xlabel(" ".join(sig[a] + ("×" if f else "–") for a, f in zip(alvos, fooled)), fontsize=6.5,
                          labelpad=1)
    for j, lab in enumerate([tr("imagem", "image"), *P]):
        axs[0, j].set_title(lab, fontsize=7)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
    _save(fig, out, "final_perturbacoes")


def fig_espectro(D, out, eps=8):
    """Espectro radial das perturbacoes (4 substitutos representativos) e LFR x ASR no ViT+tf."""
    plt = _plt()
    d = D["d2"]
    e = d["espectros"][d["espectros"].eps == eps].copy()
    e["grupo"] = e.surrogate.map(G._grupo)
    pcols = [c for c in e.columns if c.startswith("p") and c[1:].isdigit()]
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.35))
    sel = [("R18 ST", "ST", REC_COLOR["ST"], "-"), ("R18 MixUp", "MixUp", REC_COLOR["MU_p0.9"], "-"),
           ("R18 SAM&IR", "SAM&IR", REC_COLOR["SAM_IR"], "-"), ("ViT ST", "ViT ST", "0.5", "--")]
    for gname, lab, c, ls in sel:
        prof = e[e.grupo == gname][pcols].mean().values
        axs[0].plot(range(len(prof)), prof / prof.sum(), color=c, ls=ls, lw=1.0, label=lab)
    axs[0].set(yscale="log", xlabel=tr("frequência (raio)", "frequency (radius)"),
               ylabel=tr("potência relativa", "relative power"))
    axs[0].legend(loc="upper right", fontsize=6.5)
    _panel(axs[0], "a")
    a = G._sel(d["pgd"], d["subs24"], ["vit_s4_tf"], eps)
    m = a.set_index("surrogate").asr_cond.to_frame().join(e.set_index("surrogate").lfr4).dropna()
    for n_, row in m.iterrows():
        rec = T.recipe_of(n_)
        axs[1].plot(row.lfr4, row.asr_cond, REC_MARKER[rec], color=REC_COLOR[rec], ms=3.3)
    r = np.corrcoef(m.lfr4, m.asr_cond)[0, 1]
    hh = [axs[1].plot([], [], REC_MARKER[k], color=REC_COLOR[k], ms=3.3)[0] for k in REC_ORDER]
    _legend_top(fig, hh, [F.REC_LABEL[k] for k in REC_ORDER], 4)
    axs[1].text(0.04, 0.97, f"r = {num(r)}", transform=axs[1].transAxes, ha="left", va="top", fontsize=7)
    axs[1].set(xlabel=tr("LFR (raio ≤ 4)", "LFR (radius ≤ 4)"),
               ylabel=tr("ASR cond. no ViT+tf (%), ε = 8", "cond. ASR on ViT+tf (%), ε = 8"))
    _panel(axs[1], "b")
    _save(fig, out, "final_espectro")


def gerar_tudo(out):
    D = load()
    for f in (fig_replicacao, fig_matriz, fig_um_fator, fig_fatorial, fig_mixup_imagenet, fig_dois_fatores_imagenet,
              fig_escada, fig_saliencia, fig_perturbacoes, fig_espectro):
        f(D, out)
    return D


if __name__ == "__main__":
    gerar_tudo(sys.argv[1] if len(sys.argv) > 1 else T.ddir("figuras", "final"))
