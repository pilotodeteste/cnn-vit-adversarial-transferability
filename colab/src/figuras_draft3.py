"""Figuras e numeros do Draft 3 (notebook 16; le os CSV do Drive, roda em CPU).

d3_fig1_fatorial: ASR condicional nas 5 variantes do ResNet-50 e GS por receita nos 4 cantos do fatorial (R1).
d3_fig2_lfr_fora_da_amostra: LFR (e suavidade) contra a ASR nos transformers "tf", com a reta ajustada nos 24 substitutos
originais e os 12 substitutos novos fora da amostra (R2).
"""
import os

import numpy as np
import pandas as pd

import draft2_analises as D
import draft3_analises as D3
import figuras_draft as F
import tas_colab as T

KEY = F.KEY
R50 = ["resnet50", "resnet50_adamw", "resnet50_mu", "resnet50_ra", "resnet50_tf"]
R50_LABEL = {"resnet50": "SGD (original)", "resnet50_adamw": "AdamW", "resnet50_mu": "AdamW + MixUp",
             "resnet50_ra": "AdamW + RandAugment", "resnet50_tf": "AdamW + MixUp + RandAugment"}
R50_STYLE = {"resnet50": ("#000000", "-"), "resnet50_adamw": ("#777777", "-"), "resnet50_mu": ("#E69F00", "--"),
             "resnet50_ra": ("#0072B2", "--"), "resnet50_tf": ("#D55E00", "-")}
NEW_LABEL = {"MU_p0.1": "MixUp 0,1", "CM_p0.9": "CutMix 0,9", "LS_0.1": "label smoothing", "CO_M24": "Cutout 24"}
NEW_MARK = {"MU_p0.1": "^", "CM_p0.9": "v", "LS_0.1": "D", "CO_M24": "P"}


def load():
    R = os.path.join(T.ROOT, "results")
    ler = lambda f: (pd.read_csv(f"{R}/{f}").drop_duplicates(KEY, keep="last") if os.path.exists(f"{R}/{f}")
                     else pd.DataFrame(columns=KEY + ["asr_paper", "asr_cond"]))
    tag = T.asr_tag()
    asr = pd.concat([ler(f"asr_{tag}.csv"), ler(f"asr_{tag}_tf.csv"), ler(f"asr_{tag}_d3alvos.csv"),
                     ler(f"asr_{tag}_d3.csv")], ignore_index=True).drop_duplicates(KEY, keep="last")
    ms = pd.read_csv(f"{R}/ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
    gs = pd.read_csv(f"{R}/gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
    mg = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(),
                  on="surrogate", how="left")
    esp = pd.read_csv(f"{R}/espectros_pert.csv").drop_duplicates(["surrogate", "eps"], keep="last")
    return {"asr": asr, "mg": mg, "esp": esp, "subs24": [d["name"] for d in T.done_runs("surrogate")],
            "new": [d["name"] for d in T.done_runs("surrogate", "cifar10_d3")],
            "acc": {d["name"]: 100 * d["final_test_acc"] for d in T.done_runs("all") + T.done_runs("all", "cifar10_d3")}}


def fig_fatorial(d, out):
    plt = F._plt()
    fig, axs = plt.subplots(1, 2, figsize=(F.DCOL * 0.82, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    a = D3._sel(d["asr"], d["subs24"], R50, None)
    for t in R50:
        s = a[a.target == t].groupby("eps").asr_cond.mean()
        c, ls = R50_STYLE[t]
        axs[0].plot(s.index, s.values, color=c, ls=ls, marker="o", ms=3, label=R50_LABEL[t])
    axs[0].set(xticks=[4, 8, 16], xlabel="ε (×1/255)", ylabel="ASR condicional (%)", ylim=(0, 100),
               title="alvo ResNet-50, 24 substitutos CNN")
    axs[0].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    m = d["mg"].set_index("surrogate")
    recs = F.REC_ORDER
    w = 0.2
    for k, t in enumerate(D3.FATORIAL):
        g = m.loc[m.index.isin(d["subs24"]), f"gs_{t}"].groupby(T.recipe_of).mean().reindex(recs)
        x = D3._sel(d["asr"], d["subs24"], [t], 8).set_index("surrogate").asr_paper
        z = pd.concat([m.loc[m.index.isin(d["subs24"]), f"gs_{t}"], x], axis=1, join="inner").dropna()
        r = np.corrcoef(z.iloc[:, 0], z.iloc[:, 1])[0, 1]
        axs[1].bar(np.arange(len(recs)) + (k - 1.5) * w, g.values, w * 0.95, color=R50_STYLE[t][0],
                   label=f"{R50_LABEL[t]} (r = {r:.2f})")
    axs[1].set(xticks=range(len(recs)), ylabel="GS média com o alvo", title="similaridade de gradientes por receita")
    axs[1].set_xticklabels([F.REC_LABEL[r] for r in recs], rotation=40, ha="right")
    axs[1].legend(frameon=False, fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2,
                  title="alvo (r = correlação GS × ASR, ε = 8)", title_fontsize=5.5)
    fig.subplots_adjust(bottom=0.36, top=0.88, wspace=0.32)
    F._save(fig, out, "d3_fig1_fatorial")


def fig_lfr(d, out, eps=8):
    plt = F._plt()
    ms = d["mg"].set_index("surrogate").ms_mean
    x = D3._sel(d["asr"], d["subs24"] + d["new"], ["vit_s4_tf", "swin_t2_tf"], eps).pivot_table(
        index="surrogate", columns="target", values="asr_paper")
    x = x.join(d["esp"][d["esp"].eps == eps].set_index("surrogate").lfr4).join((-np.log(ms)).rename("suav")).dropna()
    x["rec"] = x.index.map(T.recipe_of)
    tr, te = x[x.index.isin(d["subs24"])], x[x.index.isin(d["new"])]
    paineis = [("lfr4", "vit_s4_tf", "LFR (raio ≤ 4)"), ("lfr4", "swin_t2_tf", "LFR (raio ≤ 4)"),
               ("suav", "vit_s4_tf", "suavidade (−log MS)")]
    fig, axs = plt.subplots(1, 3, figsize=(F.DCOL, 2.55))
    for ax, (col, t, xl) in zip(axs, paineis):
        ax.scatter(tr[col], tr[t], c=[F.REC_COLOR[r] for r in tr.rec], s=11, lw=0)
        A, b = D._ols([tr[col].values], tr[t].values)
        xs = np.linspace(min(x[col]), max(x[col]), 50)
        ax.plot(xs, b[0] + b[1] * xs, "k:", lw=0.8)
        for rec, g in te.groupby("rec"):
            ax.scatter(g[col], g[t], marker=NEW_MARK[rec], s=16, facecolors="none", edgecolors="k", lw=0.7,
                       label=NEW_LABEL[rec])
        r_new = np.corrcoef(te[col], te[t])[0, 1]
        ax.set(xlabel=xl, title=f"{F.TGT_LABEL[t]}: r nos novos = {r_new:.2f}")
    axs[0].set_ylabel(f"ASR (%), ε = {eps}")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=6,
               title="substitutos novos (fora da amostra); pontos cheios: 24 originais; pontilhado: reta dos originais",
               title_fontsize=6)
    fig.subplots_adjust(bottom=0.36, top=0.88, wspace=0.3)
    F._save(fig, out, "d3_fig2_lfr_fora_da_amostra")


def gerar_tudo(out=None):
    out = out or T.ddir("figuras", "draft3")
    d = load()
    L = []
    t1, tab1 = D3.r1_report(d["asr"], d["mg"], d["subs24"])
    t2, tab2 = D3.r2_report(d["asr"], d["esp"], d["mg"], d["subs24"], d["new"])
    t3, cmp = D3.replicacao_novas(d["asr"][d["asr"].surrogate.isin(d["new"])])
    L += [t1, tab1.round(3).to_string(index=False), "", t2, tab2.round(3).to_string(index=False), "", t3]
    a = D3._sel(d["asr"], d["subs24"], R50, None)
    L.append("\nASR condicional dos 24 substitutos nas variantes do ResNet-50:\n" +
             a.pivot_table(index="eps", columns="target", values="asr_cond").reindex(columns=R50).round(1).to_string())
    L.append("acuracias: " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(d["acc"].items())
                                      if n.startswith("d3-") or "resnet50" in n))
    fig_fatorial(d, out)
    fig_lfr(d, out)
    txt = "\n".join(L)
    open(os.path.join(out, "numeros_draft3.txt"), "w").write(txt + "\n")
    print(txt)
    return d
