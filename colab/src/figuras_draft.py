"""Figuras, tabelas e numeros do Draft 1 (le so os CSV/JSON do Drive; roda em CPU, sem o repositorio oficial).

Uso (notebook 11):  import figuras_draft as F; F.gerar_tudo()
Saida em <TAS_ROOT>/figuras/: figN_*.pdf e .png (300 dpi), t1..t4_*.tex (tabelas LaTeX, usadas com \\input no relatorio) e
numeros_draft1.txt (todos os numeros citados no texto). As analises de robustez da H1 (secao 'robustez') sao POST HOC:
nao substituem a regra pre-registrada, so mostram se o veredito se sustenta com n efetivo pequeno.
"""
import json
import os

import numpy as np
import pandas as pd

import tas_colab as T

COL, DCOL = 3.5, 7.16      # largura de uma e de duas colunas do IEEEtran (polegadas)
KEY = ["surrogate", "eps", "mode", "target"]
REC_ORDER = ["ST", "MU_p0.9", "SAM", "AT_l2_0.03", "IR", "JR", "SAM_IR", "SAM_JR"]
REC_LABEL = {"ST": "ST", "MU_p0.9": "MixUp", "SAM": "SAM", "AT_l2_0.03": "AT", "IR": "IR", "JR": "JR",
             "SAM_IR": "SAM&IR", "SAM_JR": "SAM&JR"}
# Okabe-Ito (seguro para daltonismo) + 1 cinza
REC_COLOR = {"ST": "#000000", "MU_p0.9": "#E69F00", "SAM": "#56B4E9", "AT_l2_0.03": "#009E73", "IR": "#F0E442",
             "JR": "#0072B2", "SAM_IR": "#D55E00", "SAM_JR": "#CC79A7"}
NEW = ["vit_s4_tf", "swin_t2_tf", "vit_s4_cnn", "convnext_n2_tf"]
TGT_LABEL = {"resnet50": "ResNet-50", "vgg16": "VGG16", "inceptionv3": "Inc-v3", "densenet121": "DenseNet-121",
             "vit_s4_tf": "ViT+tf", "swin_t2_tf": "Swin+tf", "vit_s4_cnn": "ViT+CNN", "convnext_n2_tf": "ConvNeXt+tf"}
MODE_LABEL = {"untargeted": "sem alvo", "targeted": "com alvo"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "lines.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150})
    return plt


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("figura:", name)


# ----------------------------------------------------------------------------- dados
def load(R=None):
    R = R or os.path.join(T.ROOT, "results")
    runs = T.done_runs("surrogate")
    subs = [d["name"] for d in runs]
    asr = pd.read_csv(f"{R}/asr_cifar10_test_passo2.csv").drop_duplicates(KEY, keep="last")
    asr = asr[asr.surrogate.isin(subs) & asr.target.isin([*T.TARGETS, "WHITE-BOX"])].copy()
    tf = pd.read_csv(f"{R}/asr_cifar10_test_passo2_tf.csv").drop_duplicates(KEY, keep="last")
    tf = tf[tf.surrogate.isin(subs) & tf.target.isin([*NEW, "WHITE-BOX"])].copy()
    for d in (asr, tf):
        d["recipe"] = d.surrogate.map(T.recipe_of)
    ms = pd.read_csv(f"{R}/ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
    gs = pd.read_csv(f"{R}/gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
    mg = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(),
                  on="surrogate")
    mg = mg[mg.surrogate.isin(subs)].reset_index(drop=True)
    mg["recipe"] = mg.surrogate.map(T.recipe_of)
    paper = pd.DataFrame(T.paper_asr(os.path.join(os.path.dirname(os.path.abspath(T.__file__)), "paper_cifar10_asr.csv")))
    paper["eps"] = paper.eps.astype(int)
    paper[["asr_mean", "asr_std"]] = paper[["asr_mean", "asr_std"]].astype(float)
    targets = {d["arch"]: d for d in T.done_runs("target")}
    return {"asr": asr, "tf": tf, "mg": mg, "runs": runs, "targets": targets, "paper": paper, "subs": subs}


def _cmp(d):
    """Media +- desvio das seeds x artigo, por (modo, receita, eps, alvo CNN)."""
    a = d["asr"][d["asr"].target.isin(T.TARGETS)]
    ours = a.groupby(["mode", "recipe", "eps", "target"]).asr_paper.agg(["mean", "std", "count"]).reset_index()
    cmp = ours.merge(d["paper"], on=["mode", "recipe", "eps", "target"], how="left").dropna(subset=["asr_mean"])
    cmp["delta"] = cmp["mean"] - cmp.asr_mean
    return cmp


# ----------------------------------------------------------------------------- figuras
def fig_asr_vs_artigo(d, out):
    """F2: ASR reproduzida x publicada, uma celula (modo, receita, eps, alvo) por ponto."""
    plt = _plt()
    cmp = _cmp(d)
    fig, ax = plt.subplots(figsize=(COL, COL * 0.92))
    ax.fill_between([0, 100], [-5, 95], [5, 105], color="0.9", lw=0, label="±5 p.p.")
    ax.plot([0, 100], [0, 100], "k-", lw=0.6)
    for rec in REC_ORDER:
        for mode, mk in (("untargeted", "o"), ("targeted", "^")):
            s = cmp[(cmp.recipe == rec) & (cmp["mode"] == mode)]
            r50 = s.target == "resnet50"
            kw = dict(color=REC_COLOR[rec], ms=3.2, lw=0.4, capsize=0, elinewidth=0.4, alpha=0.9)
            ax.errorbar(s[~r50].asr_mean, s[~r50]["mean"], yerr=s[~r50]["std"], fmt=mk, mec="none",
                        label=REC_LABEL[rec] if mode == "untargeted" else None, **kw)
            ax.errorbar(s[r50].asr_mean, s[r50]["mean"], yerr=s[r50]["std"], fmt=mk, mfc="none", mew=0.6, **kw)
    mae, mae5 = cmp.delta.abs().mean(), cmp[cmp.target != "resnet50"].delta.abs().mean()
    ax.text(2, 97, f"erro médio $|\\Delta|$ = {mae:.2f} p.p.\nsem ResNet-50: {mae5:.2f} p.p.\n"
            f"círculo: sem alvo; triângulo: com alvo\nvazado: ResNet-50", va="top", fontsize=6.5)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="ASR publicada (%)", ylabel="ASR reproduzida (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False, handletextpad=0.2, columnspacing=0.7)
    _save(fig, out, "fig2_asr_reproduzida_vs_artigo")
    return cmp


def fig_vgg16_eps(d, out, recs=("ST", "MU_p0.9", "SAM", "AT_l2_0.03", "SAM_JR")):
    """F3: ASR x eps no VGG16 (nosso: linha cheia; artigo: tracejada)."""
    plt = _plt()
    cmp = _cmp(d)
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 1.9), sharey=True)
    for ax, mode in zip(axs, ("untargeted", "targeted")):
        for rec in recs:
            s = cmp[(cmp.recipe == rec) & (cmp["mode"] == mode) & (cmp.target == "vgg16")].sort_values("eps")
            ax.errorbar(s.eps, s["mean"], yerr=s["std"], color=REC_COLOR[rec], marker="o", ms=3, lw=1,
                        capsize=1.5, label=REC_LABEL[rec])
            ax.plot(s.eps, s.asr_mean, color=REC_COLOR[rec], ls="--", lw=0.8, marker="x", ms=3)
        ax.set(xticks=[4, 8, 16], xlabel="ε (×1/255)", title=f"VGG16, {MODE_LABEL[mode]}", ylim=(0, 102))
    axs[0].set_ylabel("ASR (%)")
    axs[1].plot([], [], "k-", label="reproduzida"); axs[1].plot([], [], "k--", marker="x", ms=3, label="artigo")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=7, frameon=False, handletextpad=0.3, columnspacing=0.8)
    _save(fig, out, "fig3_vgg16_asr_por_eps")


def fig_ms_gs(d, out):
    """F4: o trade-off do artigo. Suavidade (MS, escala log) x GS, por substituto; (a) alvos CNN; (b) transformers+tf."""
    plt = _plt()
    mg = d["mg"]
    grupos = [("(a) média dos 4 alvos CNN", T.TARGETS), ("(b) média de ViT+tf e Swin+tf", ["vit_s4_tf", "swin_t2_tf"])]
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 2.0))
    for ax, (tit, ts) in zip(axs, grupos):
        cols = [f"gs_{t}" for t in ts if f"gs_{t}" in mg.columns]
        y = mg[cols].mean(axis=1)
        for rec in REC_ORDER:
            m = mg.recipe == rec
            ax.scatter(mg.ms_mean[m], y[m], s=12, color=REC_COLOR[rec], edgecolor="k", lw=0.3, label=REC_LABEL[rec])
        ax.set(xscale="log", title=tit)
        from matplotlib.ticker import NullFormatter
        ax.xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel("similaridade de gradientes (GS)")
    fig.supxlabel("MS: autovalor dominante da Hessiana na entrada (escala log; menor = mais suave)", fontsize=8, y=0.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=8, frameon=False, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    _save(fig, out, "fig4_suavidade_vs_similaridade")


def _regs(d, mode="untargeted"):
    r_cnn = T.regression(pd.concat([d["asr"]]), d["mg"], mode=mode, paper_stats=T.PAPER_STATS)
    r_new = T.regression(d["tf"], d["mg"], mode=mode)
    return pd.concat([r_cnn, r_new], ignore_index=True)


def fig_r2(d, out):
    """F5: R2_1 por alvo e eps (sem alvo): nosso (barras) x artigo (x), com o limiar da H1."""
    plt = _plt()
    reg = _regs(d)
    order = [*T.TARGETS, *NEW]
    fig, ax = plt.subplots(figsize=(DCOL * 0.62, 1.9))
    w = 0.26
    shades = {4: "#9ecae1", 8: "#4292c6", 16: "#08519c"}
    for i, t in enumerate(order):
        for j, e in enumerate((4, 8, 16)):
            r = reg[(reg.alvo == t) & (reg.eps == e)]
            if not len(r):
                continue
            x = i + (j - 1) * w
            ax.bar(x, r.R2_1.iloc[0], w * 0.95, color=shades[e], label=f"ε = {e}" if i == 0 else None)
            if "artigo R2_1" in r and not np.isnan(r["artigo R2_1"].iloc[0]):
                ax.plot(x, r["artigo R2_1"].iloc[0], "kx", ms=4, mew=0.8, label="artigo" if (i == 0 and e == 4) else None)
    ax.axhline(T.H1_REGRA["apoia_mediana"], color="r", ls="--", lw=0.7, label="limiar H1 (0,75)")
    ax.axvline(3.5, color="0.5", lw=0.6)
    ax.text(1.5, 1.04, "reprodução (alvos CNN)", ha="center", fontsize=6.5)
    ax.text(5.5, 1.04, "extensão (alvos novos)", ha="center", fontsize=6.5)
    ax.set(xticks=range(len(order)), ylim=(0, 1.1), ylabel="$R^2_1$ (suavidade + GS)")
    ax.set_xticklabels([TGT_LABEL[t] for t in order], rotation=25, ha="right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), frameon=False, ncol=5, fontsize=6.5)
    _save(fig, out, "fig5_r2_por_alvo")
    return reg


def fig_familias(d, out):
    """F6: ASR condicional (so amostras que o alvo acerta no limpo) por familia de alvo, x eps."""
    plt = _plt()
    both = pd.concat([d["asr"], d["tf"]], ignore_index=True)
    both = both[both.target != "WHITE-BOX"]
    grupos = [("CNN da reprodução (média de 4)", T.TARGETS, "k", "-"), ("ConvNeXt+tf", ["convnext_n2_tf"], "#009E73", "-."),
              ("Swin+tf", ["swin_t2_tf"], "#D55E00", "-"), ("ViT+tf", ["vit_s4_tf"], "#0072B2", "-"),
              ("ViT+CNN", ["vit_s4_cnn"], "#56B4E9", "--")]
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 1.9), sharey=True)
    for ax, mode in zip(axs, ("untargeted", "targeted")):
        for lab, ts, c, ls in grupos:
            s = both[(both["mode"] == mode) & both.target.isin(ts)].groupby("eps").asr_cond.mean()
            ax.plot(s.index, s.values, color=c, ls=ls, marker="o", ms=3, label=lab)
        ax.set(xticks=[4, 8, 16], xlabel="ε (×1/255)", title=MODE_LABEL[mode], ylim=(0, 100))
    axs[0].set_ylabel("ASR condicional (%)")
    h, l = axs[0].get_legend_handles_labels()   # legenda fora dos eixos: dentro, cobria a curva das CNNs
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, handletextpad=0.3, columnspacing=0.9)
    _save(fig, out, "fig6_familias_asr_condicional")


def fig_correlacoes(d, out):
    """F7: correlacao da ASR com a suavidade e com a GS em cada alvo (sem alvo; barra = media nos 3 eps, traco = faixa)."""
    plt = _plt()
    reg = _regs(d)
    order = [*T.TARGETS, *NEW]
    fig, ax = plt.subplots(figsize=(DCOL * 0.62, 1.9))
    w = 0.38
    for k, (col, lab, c) in enumerate((("r(smooth)", "suavidade (−log MS)", "#E69F00"), ("r(GS)", "similaridade (GS)", "#0072B2"))):
        g = reg.groupby("alvo")[col].agg(["mean", "min", "max"]).reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * w
        ax.bar(x, g["mean"], w * 0.95, color=c, label=lab)
        ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(3.5, color="0.5", lw=0.6)
    ax.set(xticks=range(len(order)), ylim=(-0.4, 1.05), ylabel="r de Pearson com a ASR")
    ax.set_xticklabels([TGT_LABEL[t] for t in order], rotation=25, ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    _save(fig, out, "fig7_correlacoes_por_alvo")


def fig_gs_heatmap(d, out):
    """F8: GS media (3 seeds) por receita do substituto e alvo."""
    plt = _plt()
    mg = d["mg"]
    order = [*T.TARGETS, *NEW]
    M = mg.groupby("recipe")[[f"gs_{t}" for t in order]].mean().reindex(REC_ORDER)
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    im = ax.imshow(M.values, cmap="viridis", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.5, color="w" if v < M.values.max() * 0.6 else "k")
    ax.axvline(3.5, color="w", lw=1)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([TGT_LABEL[t] for t in order], rotation=30, ha="right")
    ax.set_yticks(range(len(REC_ORDER))); ax.set_yticklabels([REC_LABEL[r] for r in REC_ORDER])
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
    _save(fig, out, "fig8_gs_receita_x_alvo")


def fig_curvas(d, out):
    """F9: curvas de treino dos alvos novos (teste: cheia; treino com augmentation: tracejada)."""
    plt = _plt()
    cores = {"vit_s4_tf": "#0072B2", "swin_t2_tf": "#D55E00", "vit_s4_cnn": "#56B4E9", "convnext_n2_tf": "#009E73"}
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for t in NEW:
        f = os.path.join(T.ROOT, "runs", T.target_name(t), "metrics.csv")
        if not os.path.exists(f):
            continue
        m = pd.read_csv(f)
        ax.plot(m.epoch, 100 * m.test_acc, color=cores[t], lw=1, label=f"{TGT_LABEL[t]} ({100 * m.test_acc.iloc[-1]:.1f}%)")
        ax.plot(m.epoch, 100 * m.train_acc, color=cores[t], lw=0.7, ls="--")
    ax.set(xlabel="época", ylabel="acurácia (%)", ylim=(0, 101))
    ax.plot([], [], "k-", label="teste"); ax.plot([], [], "k--", label="treino (com augmentation)")
    ax.legend(loc="lower right", frameon=False, ncol=2)
    _save(fig, out, "fig9_curvas_alvos_novos")


# ----------------------------------------------------------------------------- robustez da H1 (post hoc)
def _ols_fit_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(ytr)), *Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte[0])), *Xte]) @ beta


def robustez(d, mode="untargeted"):
    """Por (alvo, eps): R2_1 com os 24 substitutos; R2 so com suavidade e so com GS; R2_1 nas MEDIAS das 8 receitas
    (n = 8, tira o efeito das seeds quase identicas); e Q2 deixando uma receita de fora (ajusta em 7 receitas e preve
    as 3 seeds da oitava; Q2 = 1 - soma dos erros de previsao^2 / soma dos desvios^2)."""
    rows = []
    for src, alvos in ((d["asr"], T.TARGETS), (d["tf"], NEW)):
        a = src[(src.target != "WHITE-BOX") & (src["mode"] == mode)]
        for (t, e), g in a.groupby(["target", "eps"]):
            if t not in alvos:
                continue
            x = g.merge(d["mg"][["surrogate", "recipe", "ms_mean", f"gs_{t}"]], on=["surrogate", "recipe"])
            sm, gs, y = -np.log(x.ms_mean.values), x[f"gs_{t}"].values, x.asr_paper.values
            r2 = T._ols_r2([sm, gs], y)
            mm = x.assign(sm=sm).groupby("recipe")[["sm", f"gs_{t}", "asr_paper"]].mean()
            r2_rec = T._ols_r2([mm.sm.values, mm[f"gs_{t}"].values], mm.asr_paper.values)
            pred = np.empty_like(y)
            for rec in x.recipe.unique():
                te = (x.recipe == rec).values
                pred[te] = _ols_fit_predict([sm[~te], gs[~te]], y[~te], [sm[te], gs[te]])
            q2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rows.append({"alvo": t, "eps": e, "R2_1 (24)": r2, "R2 so suav.": T._ols_r2([sm], y),
                         "R2 so GS": T._ols_r2([gs], y), "R2_1 medias (8)": r2_rec, "Q2 deixa-1-receita": q2})
    return pd.DataFrame(rows)


def fig_explicar_prever(rob, out):
    """F10: R2_1 dentro da amostra x Q2 deixando uma receita de fora, uma celula (alvo, eps) por ponto."""
    plt = _plt()
    grupos = {"CNN da reprodução": (T.TARGETS, "k"), "ViT+tf": (["vit_s4_tf"], "#0072B2"), "Swin+tf": (["swin_t2_tf"], "#D55E00"),
              "ViT+CNN": (["vit_s4_cnn"], "#56B4E9"), "ConvNeXt+tf": (["convnext_n2_tf"], "#009E73")}
    mk = {4: "o", 8: "s", 16: "^"}
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    ax.axhspan(-1.6, 0, color="0.92", lw=0)
    ax.axhline(0, color="k", lw=0.5)
    ax.plot([0, 1], [0, 1], color="0.5", ls=":", lw=0.8)
    for lab, (ts, c) in grupos.items():
        for e, m in mk.items():
            r = rob[rob.alvo.isin(ts) & (rob.eps == e)]
            ax.scatter(r["R2_1 (24)"], r["Q2 deixa-1-receita"], marker=m, s=16, color=c, edgecolor="k", lw=0.3,
                       label=lab if e == 4 else None)
    for e, m in mk.items():
        ax.scatter([], [], marker=m, s=16, color="w", edgecolor="k", lw=0.5, label=f"ε = {e}")
    ax.text(0.705, -1.5, "abaixo de 0: prevê pior que a média", fontsize=6, va="bottom")
    ax.set(xlim=(0.7, 1.0), ylim=(-1.6, 1.05), xlabel="$R^2_1$ dentro da amostra (24 substitutos)",
           ylabel="$Q^2$ (deixa uma receita de fora)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.8)
    _save(fig, out, "fig10_explicar_vs_prever")


# ----------------------------------------------------------------------------- tabelas e numeros
def _pm(m, s):
    return f"{m:.1f}" + (f"$\\pm${s:.1f}" if not np.isnan(s) else "")


def tabelas(d, cmp, reg, rob):
    """Devolve ({nome: trecho LaTeX}, texto com os numeros). Cada tabela vira figuras/<nome>.tex."""
    TB, N = {}, []
    L = []
    # T1: acuracia limpa dos substitutos
    acc = pd.DataFrame([{"recipe": T.recipe_of(r["name"]), "acc": 100 * r["final_test_acc"], "h": r["gpu_hours"]} for r in d["runs"]])
    g = acc.groupby("recipe").agg(m=("acc", "mean"), s=("acc", "std"), h=("h", "mean")).reindex(REC_ORDER)
    L.append("% T1: acuracia limpa dos substitutos ResNet-18 (3 seeds) x apendice do artigo; GPU-h medio por modelo (A100)")
    L.append("\\begin{tabular}{lccc}\\toprule Receita & Nossa (\\%) & Artigo (\\%) & GPU-h \\\\ \\midrule")
    for rec, r in g.iterrows():
        L.append(f"{REC_LABEL[rec].replace('&', chr(92) + '&')} & {r.m:.2f}$\\pm${r.s:.2f} & {T.PAPER_CLEAN_ACC[rec]:.2f} & {r.h:.2f} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    TB["t1_acuracia"], L = "\n".join(L), []
    N.append("acuracia limpa por receita:\n" + g.round(2).to_string())
    tg = pd.DataFrame([{"alvo": TGT_LABEL[a], "acc": 100 * v["final_test_acc"], "GPU-h": v["gpu_hours"]} for a, v in d["targets"].items()])
    N.append("alvos:\n" + tg.round(2).to_string(index=False))
    # T2: ASR nossa (artigo) para cada modo
    for mode in ("untargeted", "targeted"):
        c = cmp[cmp["mode"] == mode]
        L.append(f"% T2-{mode}: ASR (%) reproduzida, media das 3 seeds, com o valor do artigo entre parenteses")
        L.append("\\begin{tabular}{l" + "ccc" * 4 + "}\\toprule")
        L.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{TGT_LABEL[t]}}}" for t in T.TARGETS) + " \\\\")
        L.append("Receita & " + " & ".join(["$\\epsilon$=4", "8", "16"] * 4) + " \\\\ \\midrule")
        for rec in REC_ORDER:
            cells = []
            for t in T.TARGETS:
                for e in (4, 8, 16):
                    r = c[(c.recipe == rec) & (c.target == t) & (c.eps == e)]
                    cells.append(f"{r['mean'].iloc[0]:.1f} ({r.asr_mean.iloc[0]:.1f})" if len(r) else "--")
            L.append(f"{REC_LABEL[rec].replace('&', chr(92) + '&')} & " + " & ".join(cells) + " \\\\")
        L.append("\\bottomrule\\end{tabular}")
        TB[f"t2_asr_{mode}"], L = "\n".join(L), []
    # criterios de reproducao (C1-C3), como no notebook 08
    from scipy.stats import spearmanr
    c1 = cmp.groupby(["mode", "eps", "target"]).apply(lambda g: spearmanr(g["mean"], g.asr_mean).correlation)
    c2 = cmp[(cmp["mode"] == "untargeted") & (cmp.eps == 4) & cmp.recipe.isin(["ST", "SAM", "MU_p0.9"])]
    piv = cmp.pivot_table(index=["mode", "eps", "target"], columns="recipe", values="mean")
    N.append(f"C1 (Spearman >= 0,8 entre receitas): {int((c1 >= 0.8).sum())} de {len(c1)}; abaixo: {c1[c1 < 0.8].round(3).to_dict()}"
             f"; mediana {c1.median():.3f}")
    N.append("C2 |delta| > 5 (ST/SAM/MU, sem alvo, eps 4): " + str(c2[c2.delta.abs() > 5][["recipe", "target", "delta"]].round(1).values.tolist()))
    N.append(f"C3a SAM>ST>MU em todas as celulas: {bool(((piv.SAM > piv.ST) & (piv.ST > piv['MU_p0.9'])).all())}; "
             f"C3b SAM_JR>=SAM: {bool((piv.SAM_JR >= piv.SAM).all())}")
    N.append(f"erro medio |delta|: geral {cmp.delta.abs().mean():.2f}; sem ResNet-50 {cmp[cmp.target != 'resnet50'].delta.abs().mean():.2f}; "
             f"por alvo {cmp.delta.abs().groupby(cmp.target).mean().round(2).to_dict()}; por receita {cmp.delta.abs().groupby(cmp.recipe).mean().round(2).to_dict()}; "
             f"por modo {cmp.delta.abs().groupby(cmp['mode']).mean().round(2).to_dict()}")
    N.append(f"vies medio (nosso - artigo) por receita: {cmp.groupby('recipe').delta.mean().round(2).to_dict()}")
    # T3: Tab. VI (sem alvo)
    r = reg[reg.alvo.isin(T.TARGETS)]
    L.append("% T3: Tab. VI do artigo (sem alvo): correlacoes com a ASR e R2 do modelo de dois fatores; nosso / artigo")
    L.append("\\begin{tabular}{llccc}\\toprule Alvo & $\\epsilon$ & $r$(suav.) & $r$(GS) & $R^2_1$ \\\\ \\midrule")
    for _, x in r.iterrows():
        L.append(f"{TGT_LABEL[x.alvo]} & {x.eps} & {x['r(smooth)']:.2f} / {x['artigo r(MS)']:.2f} & "
                 f"{x['r(GS)']:.2f} / {x['artigo r(GS)']:.2f} & {x.R2_1:.2f} / {x['artigo R2_1']:.2f} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    TB["t3_tabvi"], L = "\n".join(L), []
    N.append("Tab. VI completa (sem alvo):\n" + reg.round(3).to_string(index=False))
    rt = _regs(d, "targeted")
    N.append("Tab. VI completa (com alvo):\n" + rt.round(3).to_string(index=False))
    # T4: extensao
    L.append("% T4: alvos novos (sem alvo): acuracia limpa e modelo de dois fatores por eps")
    L.append("\\begin{tabular}{lcccccc}\\toprule Alvo & Acc. (\\%) & $\\epsilon$ & $r$(suav.) & $r$(GS) & $R^2_1$ & $Q^2$ \\\\ \\midrule")
    for t in NEW:
        for e in (4, 8, 16):
            x = reg[(reg.alvo == t) & (reg.eps == e)]
            q = rob[(rob.alvo == t) & (rob.eps == e)]
            if not len(x):
                continue
            x, q = x.iloc[0], q.iloc[0]
            acc_t = f"{100 * d['targets'][t]['final_test_acc']:.1f}" if e == 4 and t in d["targets"] else ""
            L.append(f"{TGT_LABEL[t] if e == 4 else ''} & {acc_t} & {e} & {x['r(smooth)']:.2f} & {x['r(GS)']:.2f} & "
                     f"{x.R2_1:.2f} & {q['Q2 deixa-1-receita']:.2f} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    TB["t4_extensao"], L = "\n".join(L), []
    # ASR condicional por grupo
    both = pd.concat([d["asr"], d["tf"]], ignore_index=True)
    both = both[both.target != "WHITE-BOX"]
    rows = []
    for mode in ("untargeted", "targeted"):
        for e in (4, 8, 16):
            s = both[(both["mode"] == mode) & (both.eps == e)]
            r_ = {"modo": mode, "eps": e, "CNN(4)": s[s.target.isin(T.TARGETS)].asr_cond.mean()}
            for t in NEW:
                r_[TGT_LABEL[t]] = s[s.target == t].asr_cond.mean()
            rows.append(r_)
    N.append("ASR condicional media (%):\n" + pd.DataFrame(rows).round(1).to_string(index=False))
    N.append("robustez da H1 (post hoc; sem alvo):\n" + rob.round(3).to_string(index=False))
    for lab, col in (("24 substitutos", "R2_1 (24)"), ("medias das receitas (n=8)", "R2_1 medias (8)"), ("Q2 deixa-1-receita", "Q2 deixa-1-receita")):
        h = rob[rob.alvo.isin(T.H1_ALVOS)][col]
        N.append(f"H1 com {lab}: mediana {h.median():.3f}, min {h.min():.3f}")
    return TB, "\n\n".join(N)


def gerar_tudo(out=None):
    out = out or T.ddir("figuras")
    d = load()
    print(f"{len(d['subs'])} substitutos | alvos: {sorted(d['targets'])} | linhas ASR: {len(d['asr'])} + {len(d['tf'])}")
    cmp = fig_asr_vs_artigo(d, out)
    fig_vgg16_eps(d, out)
    fig_ms_gs(d, out)
    reg = fig_r2(d, out)
    fig_familias(d, out)
    fig_correlacoes(d, out)
    fig_gs_heatmap(d, out)
    fig_curvas(d, out)
    rob = robustez(d)
    fig_explicar_prever(rob, out)
    tbs, num = tabelas(d, cmp, reg, rob)
    for nome, tex in tbs.items():
        import re
        corpo = "\n".join(l if l.startswith("%") else re.sub(r"(?<![\w$])-(\d)", r"$-$\1", re.sub(r"(\d)\.(\d)", r"\1{,}\2", l)) for l in tex.splitlines()).replace("$-$0{,}00 ", "0{,}00 ")
        open(os.path.join(out, f"{nome}.tex"), "w").write(corpo + "\n")   # virgula decimal (texto em portugues)
        print("tabela:", nome)
    open(os.path.join(out, "numeros_draft1.txt"), "w").write(num)
    print("\n" + num)
    print("\nsalvo em", out)
    return d
