"""Figuras e numeros do Draft 2 (notebook 14; le so os CSV/JSON/NPZ do Drive, roda em CPU).

Uso:  import figuras_draft2 as G; G.gerar_tudo()
Saida em <TAS_ROOT>/figuras/draft2/: d2_*.pdf/.png e numeros_draft2.txt (tudo o que o texto cita, mais os vereditos das
regras pre-registradas, recalculados aqui a partir dos CSV). Intervalos de confianca: bootstrap por RECEITA (sorteia as
receitas com reposicao, levando as 3 seeds de cada uma), porque as seeds de uma receita nao sao independentes.
"""
import json
import os

import numpy as np
import pandas as pd

import draft2_analises as D
import figuras_draft as F
import tas_colab as T

KEY = F.KEY
COL, DCOL = F.COL, F.DCOL
CNN_T = list(T.TARGETS)
NOVOS = ["resnet50_tf", "convnext_n2_tf", "vit_s4_cnn", "vit_s4_tf", "swin_t2_tf"]
ALVOS = CNN_T + NOVOS
TF_T = ["vit_s4_tf", "swin_t2_tf"]                       # transformers com receita "tf" (onde a GS falhou no Draft 1)
TRANSF_T = ["vit_s4_cnn", "vit_s4_tf", "swin_t2_tf"]
LAB = {**F.TGT_LABEL, "resnet50_tf": "ResNet-50+tf"}
REC_VIT = ["vit-ST", "vit-SAM", "vit-MU_p0.9"]
VIT_LABEL = {"vit-ST": "ViT ST", "vit-SAM": "ViT SAM", "vit-MU_p0.9": "ViT MixUp"}
ATK_LABEL = {"pgd": "PGD", "mifgsm": "MI-FGSM", "difgsm": "DI-FGSM"}
RNG = np.random.default_rng(0)


def _grupo(n):
    """Rotulo do substituto para figuras: receita e familia."""
    r = T.recipe_of(n)
    if r in VIT_LABEL:
        return VIT_LABEL[r]
    if r == "r18adamw-ST":
        return "R18 ST (AdamW)"
    return "R18 " + F.REC_LABEL.get(r, r)


def _fam(n):
    return "ViT" if n.startswith("f2-vit") else "CNN"


# ----------------------------------------------------------------------------- dados
def load():
    R = os.path.join(T.ROOT, "results")
    ler = lambda f: (pd.read_csv(f"{R}/{f}").drop_duplicates(KEY, keep="last") if os.path.exists(f"{R}/{f}")
                     else pd.DataFrame(columns=KEY + ["asr_paper", "asr_cond"]))
    tag = T.asr_tag()
    d = {"pgd": pd.concat([ler(f"asr_{tag}.csv"), ler(f"asr_{tag}_tf.csv"), ler(f"asr_{tag}_f2.csv")], ignore_index=True)
         .drop_duplicates(KEY, keep="last")}
    for k in ("mifgsm", "difgsm"):
        d[k] = ler(f"asr_cifar10_test_{k}.csv")
    d["subs24"] = [r["name"] for r in T.done_runs("surrogate")]
    d["subsf2"] = [r["name"] for r in T.done_runs("surrogate", "cifar10_f2")]
    d["vit"] = [n for n in d["subsf2"] if n.startswith("f2-vit")]
    d["runs"] = {r["name"]: r for r in T.done_runs("all") + T.done_runs("all", "cifar10_f2")}
    ms = pd.read_csv(f"{R}/ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
    gs = pd.read_csv(f"{R}/gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
    d["mg"] = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(),
                       on="surrogate", how="left")
    d["bandas"] = (pd.read_csv(f"{R}/gs_bandas_cifar10_test.csv").drop_duplicates(["surrogate", "target", "banda"], keep="last")
                   if os.path.exists(f"{R}/gs_bandas_cifar10_test.csv") else None)
    d["espectros"] = pd.read_csv(f"{R}/espectros_pert.csv") if os.path.exists(f"{R}/espectros_pert.csv") else None
    d["quali"] = (dict(np.load(f"{R}/qualitativo.npz")), json.load(open(f"{R}/qualitativo.json"))) \
        if os.path.exists(f"{R}/qualitativo.npz") else None
    d["relatorio_nb13"] = open(f"{R}/draft2_relatorio.txt").read() if os.path.exists(f"{R}/draft2_relatorio.txt") else ""
    return d


def _sel(df, subs=None, targets=None, eps=None, mode="untargeted"):
    a = df[(df["mode"] == mode) & (df.target != "WHITE-BOX")]
    if subs is not None:
        a = a[a.surrogate.isin(subs)]
    if targets is not None:
        a = a[a.target.isin(targets)]
    if eps is not None:
        a = a[a.eps == eps]
    return a


# ----------------------------------------------------------------------------- estatistica
def _r2(x_list, y):
    return D._r2(x_list, y)


def _pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def bootstrap_fatores(d, asr, subs, targets, eps_list=(4, 8, 16), B=2000):
    """R2 com um fator so (suavidade, GS) e com os dois, por (alvo, eps), com IC 95% por bootstrap de receitas."""
    mg = d["mg"].set_index("surrogate")
    rows = []
    for t in targets:
        if f"gs_{t}" not in mg.columns:
            continue
        for e in eps_list:
            a = _sel(asr, subs, [t], e).set_index("surrogate")
            a = a.join(mg[["ms_mean", f"gs_{t}"]], how="inner").dropna(subset=["ms_mean", f"gs_{t}", "asr_paper"])
            if len(a) < 6:
                continue
            a["rec"] = a.index.map(T.recipe_of)
            sm, gs, y = -np.log(a.ms_mean.values), a[f"gs_{t}"].values, a.asr_paper.values
            est = {"suav": _r2([sm], y), "gs": _r2([gs], y), "dois": _r2([sm, gs], y)}
            recs = a.rec.unique()
            idx = {r: np.where(a.rec.values == r)[0] for r in recs}
            boot = {k: [] for k in est}
            for _ in range(B):
                ii = np.concatenate([idx[r] for r in RNG.choice(recs, len(recs), replace=True)])
                if len(np.unique(a.rec.values[ii])) < 3:
                    continue
                boot["suav"].append(_r2([sm[ii]], y[ii])); boot["gs"].append(_r2([gs[ii]], y[ii]))
                boot["dois"].append(_r2([sm[ii], gs[ii]], y[ii]))
            row = {"alvo": t, "eps": e, "n": len(a)}
            for k, v in est.items():
                lo, hi = np.percentile(boot[k], [2.5, 97.5])
                row.update({f"R2_{k}": v, f"R2_{k}_lo": lo, f"R2_{k}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figuras
def fig_matriz(d, out, eps=8):
    """Matriz de transferencia: ASR condicional (sem alvo) por grupo de substituto x alvo."""
    plt = F._plt()
    a = _sel(d["pgd"], d["subs24"] + d["subsf2"], ALVOS, eps).copy()
    a["grupo"] = a.surrogate.map(_grupo)
    linhas = [f"R18 {F.REC_LABEL[r]}" for r in F.REC_ORDER] + ["R18 ST (AdamW)"] + [VIT_LABEL[r] for r in REC_VIT]
    M = a.pivot_table(index="grupo", columns="target", values="asr_cond").reindex(index=linhas, columns=ALVOS)
    M = M.dropna(how="all")
    fig, ax = plt.subplots(figsize=(DCOL * 0.78, 3.1))
    im = ax.imshow(M.values, cmap="magma", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="w" if v < 55 else "k")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([LAB[t] for t in M.columns], rotation=30, ha="right")
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    nv = sum(1 for r in M.index if r.startswith("ViT"))
    ax.axhline(M.shape[0] - nv - 0.5, color="w", lw=1.2)
    ax.axvline(len(CNN_T) + 1.5, color="w", lw=1.2)        # CNN (inclui R50+tf e ConvNeXt) | transformers
    ax.set_xlabel(f"alvo (caixa-preta), ε = {eps}/255")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("ASR condicional (%)")
    F._save(fig, out, "d2_fig1_matriz_transferencia")
    return M


def fig_inversao_ic(boot, out):
    """R2 com um fator so, com IC 95% (bootstrap por receita), por alvo: a inversao dos fatores com incerteza."""
    plt = F._plt()
    eps_l = sorted(boot.eps.unique())[:2]
    fig, axs = plt.subplots(1, len(eps_l), figsize=(DCOL, 2.1), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, e in zip(axs, eps_l):
        b = boot[boot.eps == e].set_index("alvo").reindex([t for t in ALVOS if t in set(boot.alvo)])
        x = np.arange(len(b)); w = 0.38
        for k, (col, lab, c) in enumerate((("suav", "só suavidade (−log MS)", "#E69F00"), ("gs", "só similaridade (GS)", "#0072B2"))):
            ax.bar(x + (k - 0.5) * w, b[f"R2_{col}"], w * 0.95, color=c, label=lab)
            ax.errorbar(x + (k - 0.5) * w, b[f"R2_{col}"], yerr=[(b[f"R2_{col}"] - b[f"R2_{col}_lo"]).clip(lower=0), (b[f"R2_{col}_hi"] - b[f"R2_{col}"]).clip(lower=0)],
                        fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
        ax.axvline(len(CNN_T) + 1.5, color="0.5", lw=0.6)
        ax.set(xticks=x, ylim=(0, 1.05), title=f"ε = {e}/255")
        ax.set_xticklabels([LAB[t] for t in b.index], rotation=35, ha="right")
    axs[0].set_ylabel("R² (24 substitutos CNN)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    F._save(fig, out, "d2_fig2_inversao_com_ic")


def fig_h2(d, out):
    """H2: suavidade, GS e ASR dos substitutos ViT por receita, com os ResNet-18 das mesmas receitas como referencia."""
    plt = F._plt()
    mg = d["mg"].set_index("surrogate")
    pares = [("ST", "vit-ST"), ("SAM", "vit-SAM"), ("MU_p0.9", "vit-MU_p0.9")]
    cores = {"ST": "#000000", "SAM": "#56B4E9", "MU_p0.9": "#E69F00"}
    fig, axs = plt.subplots(1, 4, figsize=(DCOL, 1.85))
    gs_cnn = mg[[f"gs_{t}" for t in CNN_T if f"gs_{t}" in mg.columns]].mean(axis=1)
    for k, (rc, rv) in enumerate(pares):
        for fam, rec, mk, xo in (("R18", rc, "s", -0.15), ("ViT", rv, "o", 0.15)):
            subs = [n for n in (d["subs24"] if fam == "R18" else d["vit"]) if T.recipe_of(n) == rec]
            if not subs:
                continue
            for ax, v in ((axs[0], mg.ms_mean.reindex(subs)), (axs[1], gs_cnn.reindex(subs))):
                ax.scatter(np.full(len(v), k + xo), v, marker=mk, s=12, color=cores[rc],
                           facecolors="none" if fam == "R18" else cores[rc], lw=0.7)
    for ax, t, yl in ((axs[0], "suavidade (MS, log)", "MS médio"), (axs[1], "GS com alvos CNN", "GS média")):
        ax.set(xticks=range(3), title=t, ylabel=yl); ax.set_xticklabels(["ST", "SAM", "MixUp"])
    axs[0].set_yscale("log")
    for ax, alvos, tit in ((axs[2], CNN_T, "ViT → alvos CNN"), (axs[3], TRANSF_T, "ViT → transformers")):
        a = _sel(d["pgd"], d["vit"], alvos)
        for rv in REC_VIT:
            g = a[a.surrogate.map(T.recipe_of) == rv].groupby(["eps", "surrogate"]).asr_cond.mean().groupby("eps")
            m, s = g.mean(), g.std()
            if len(m):
                c = cores[dict((v, c_) for c_, v in pares)[rv]]
                ax.errorbar(m.index, m.values, yerr=s.values, color=c, marker="o", ms=3, capsize=1.5, label=VIT_LABEL[rv])
        ax.set(xticks=[4, 8, 16], xlabel="ε (×1/255)", title=tit, ylim=(0, None))
    axs[2].set_ylabel("ASR condicional (%)")
    axs[3].legend(frameon=False, loc="lower right")
    axs[0].scatter([], [], marker="s", facecolors="none", color="k", s=12, label="ResNet-18")
    axs[0].scatter([], [], marker="o", color="k", s=12, label="ViT-S/4")
    axs[0].legend(frameon=False, loc="best", handletextpad=0.1)
    fig.tight_layout(w_pad=0.6)
    F._save(fig, out, "d2_fig3_h2_substituto_vit")


def fig_conjunta(h1, d, out, alvo="resnet50", eps=8):
    """H1 ViT->CNN: R2 com 2 fatores x com a familia, e um exemplo de observado x previsto."""
    plt = F._plt()
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.85, 2.0), gridspec_kw={"width_ratios": [1.6, 1]})
    h = h1.sort_values(["alvo", "eps"]).reset_index(drop=True)
    x = np.arange(len(h)); w = 0.4
    axs[0].bar(x - w / 2, h.R2_1, w * 0.95, color="#0072B2", label="suavidade + GS")
    axs[0].bar(x + w / 2, h.R2_familia, w * 0.95, color="#999999", label="+ família do substituto")
    axs[0].plot(x, h.Q2, "kD", ms=2.5, label="Q² (deixa 1 receita de fora)")
    axs[0].axhline(0.75, color="r", lw=0.6, ls="--")
    axs[0].set(xticks=x, ylim=(min(0, h.Q2.min() - 0.05), 1.02), ylabel="R² / Q²")
    axs[0].set_xticklabels([f"{LAB[a]} {e}" for a, e in zip(h.alvo, h.eps)], rotation=60, ha="right", fontsize=5.5)
    axs[0].legend(frameon=False, loc="lower left", fontsize=5.5)
    subs = d["subs24"] + d["vit"]
    a = _sel(d["pgd"], subs, [alvo], eps).merge(d["mg"][["surrogate", "ms_mean", f"gs_{alvo}"]], on="surrogate").dropna()
    sm, gs, y = -np.log(a.ms_mean.values), a[f"gs_{alvo}"].values, a.asr_paper.values
    A, beta = D._ols([sm, gs], y)
    fam = a.surrogate.map(_fam).values
    for f_, c, mk in (("CNN", "#0072B2", "s"), ("ViT", "#D55E00", "o")):
        m = fam == f_
        axs[1].scatter((A @ beta)[m], y[m], s=10, color=c, marker=mk, label=f"substituto {f_}")
    lim = [min(y.min(), (A @ beta).min()) - 3, max(y.max(), (A @ beta).max()) + 3]
    axs[1].plot(lim, lim, "k:", lw=0.6)
    axs[1].set(xlabel="ASR prevista (2 fatores)", ylabel="ASR observada (%)", title=f"{LAB[alvo]}, ε = {eps}")
    axs[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(w_pad=0.8)
    F._save(fig, out, "d2_fig4_h1_conjunta")


def fig_controle(d, out):
    """Controle arquitetura x receita: ASR condicional dos 24 substitutos CNN por alvo e eps."""
    plt = F._plt()
    a = _sel(d["pgd"], d["subs24"])
    estilos = [("resnet50", "#000000", "-"), ("resnet50_tf", "#000000", "--"), ("convnext_n2_tf", "#009E73", "-."),
               ("vit_s4_cnn", "#56B4E9", "--"), ("vit_s4_tf", "#0072B2", "-"), ("swin_t2_tf", "#D55E00", "-")]
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.8, 2.6))
    for t, c, ls in estilos:
        s = a[a.target == t].groupby("eps").asr_cond.mean()
        if len(s):
            axs[0].plot(s.index, s.values, color=c, ls=ls, marker="o", ms=3, label=LAB[t])
    axs[0].set(xticks=[4, 8, 16], xlabel="ε (×1/255)", ylabel="ASR condicional (%)", ylim=(0, 100),
               title="24 substitutos ResNet-18")
    axs[0].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    mg = d["mg"].set_index("surrogate")
    recs = F.REC_ORDER
    w = 0.27
    for k, (t, c) in enumerate((("resnet50", "#000000"), ("resnet50_tf", "#888888"), ("vit_s4_tf", "#0072B2"))):
        if f"gs_{t}" not in mg.columns:
            continue
        g = mg.loc[mg.index.isin(d["subs24"]), f"gs_{t}"].groupby(lambda n: T.recipe_of(n)).mean().reindex(recs)
        axs[1].bar(np.arange(len(recs)) + (k - 1) * w, g.values, w * 0.95, color=c, label=LAB[t])
    axs[1].set(xticks=range(len(recs)), ylabel="GS média")
    axs[1].set_xticklabels([F.REC_LABEL[r] for r in recs], rotation=40, ha="right")
    axs[1].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    axs[1].set_title("similaridade de gradientes (GS)")
    fig.subplots_adjust(bottom=0.40, top=0.84, wspace=0.38)
    F._save(fig, out, "d2_fig5_controle_arquitetura_receita")


def ataques_resumo(d, eps=8):
    """ASR media por ataque e alvo (24 substitutos CNN) e R2 de um fator por ataque e grupo de alvo."""
    mg = d["mg"].set_index("surrogate")
    asr_rows, r2_rows = [], []
    for k in ("pgd", "mifgsm", "difgsm"):
        a = _sel(d[k], d["subs24"], ALVOS, eps)
        if a.empty:
            continue
        for t, g in a.groupby("target"):
            asr_rows.append({"ataque": k, "alvo": t, "asr_cond": g.asr_cond.mean()})
            if f"gs_{t}" in mg.columns:
                x = g.set_index("surrogate").join(mg[["ms_mean", f"gs_{t}"]]).dropna(subset=["ms_mean", f"gs_{t}"])
                sm, gs, y = -np.log(x.ms_mean.values), x[f"gs_{t}"].values, x.asr_paper.values
                r2_rows.append({"ataque": k, "alvo": t, "R2_suav": _r2([sm], y), "R2_gs": _r2([gs], y), "R2_dois": _r2([sm, gs], y)})
    return pd.DataFrame(asr_rows), pd.DataFrame(r2_rows)


def fig_ataques(asr_a, r2_a, out, eps=8):
    plt = F._plt()
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.85, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    atks = [k for k in ("pgd", "mifgsm", "difgsm") if k in set(asr_a.ataque)]
    cores = {"pgd": "#000000", "mifgsm": "#0072B2", "difgsm": "#D55E00"}
    w = 0.8 / max(1, len(atks))
    alvos = [t for t in ALVOS if t in set(asr_a.alvo)]
    for k, atk in enumerate(atks):
        s = asr_a[asr_a.ataque == atk].set_index("alvo").asr_cond.reindex(alvos)
        axs[0].bar(np.arange(len(alvos)) + (k - (len(atks) - 1) / 2) * w, s.values, w * 0.95, color=cores[atk], label=ATK_LABEL[atk])
    axs[0].axvline(len(CNN_T) + 1.5, color="0.5", lw=0.6)
    axs[0].set(xticks=range(len(alvos)), ylabel="ASR condicional (%)", ylim=(0, 100), title=f"24 substitutos CNN, ε = {eps}")
    axs[0].set_xticklabels([LAB[t] for t in alvos], rotation=35, ha="right")
    axs[0].legend(frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42))
    grupos = [("CNN", CNN_T), ("ViT/Swin +tf", TF_T)]
    for k, atk in enumerate(atks):
        r = r2_a[r2_a.ataque == atk]
        for j, (gl, ts) in enumerate(grupos):
            g = r[r.alvo.isin(ts)]
            xs = j * 3 + k * 0.8
            axs[1].bar(xs - 0.2, g.R2_suav.mean(), 0.38, color="#E69F00", edgecolor=cores[atk], lw=0.8)
            axs[1].bar(xs + 0.2, g.R2_gs.mean(), 0.38, color="#0072B2", edgecolor=cores[atk], lw=0.8)
    axs[1].set(xticks=[0.8, 3.8], ylim=(0, 1.05), ylabel="R² de um fator (média)",
               title="preenchimento: laranja = suavidade, azul = GS\nborda: ataque (cores da legenda)")
    axs[1].set_xticklabels([g for g, _ in grupos])
    fig.subplots_adjust(bottom=0.40, top=0.84, wspace=0.3)
    F._save(fig, out, "d2_fig6_outros_ataques")


def _norm_mapa(g):
    m = np.abs(g).sum(axis=0)
    return np.clip(m / (np.percentile(m, 99) + 1e-12), 0, 1)


def fig_saliencia(d, out):
    """Mapas de saliencia (|grad| somado nos canais, normalizado no percentil 99) das mesmas imagens em cada modelo."""
    if d["quali"] is None:
        return None
    plt = F._plt()
    q, meta = d["quali"]
    n, mods = len(q["x"]), meta["modelos"]
    fig, axs = plt.subplots(n, len(mods) + 1, figsize=(DCOL, DCOL * n / (len(mods) + 1) * 1.02))
    axs = np.atleast_2d(axs)
    for i in range(n):
        axs[i, 0].imshow(q["x"][i])
        for j in range(len(mods)):
            axs[i, j + 1].imshow(_norm_mapa(q["grad"][j, i]), cmap="inferno", vmin=0, vmax=1)
    for j, lab in enumerate(["imagem", *mods]):
        axs[0, j].set_title(lab.replace(" (subst.)", "\n(substituto)").replace("ResNet-18 ", "R18\n"), fontsize=6)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    F._save(fig, out, "d2_fig7_saliencia")
    # similaridade entre os mapas (o que a GS mede, so que nestas imagens): bruto e passa-baixa r = 4
    import torch
    G = torch.tensor(q["grad"], dtype=torch.float32)            # [modelos, img, 3, 32, 32]
    out_c = {}
    for nome, r in (("bruto", None), ("passa-baixa r=4", 4)):
        Gf = torch.stack([D.passa_baixa(G[j], r) for j in range(G.shape[0])]).flatten(2)
        C = torch.nn.functional.cosine_similarity(Gf[:, None], Gf[None, :], dim=-1).mean(-1).numpy()
        out_c[nome] = pd.DataFrame(C, index=mods, columns=mods)
    return out_c


def fig_perturbacoes(d, out):
    """Perturbacoes PGD (eps 8, sem alvo) de cada substituto nas mesmas imagens; abaixo, quem foi enganado."""
    if d["quali"] is None:
        return
    plt = F._plt()
    q, meta = d["quali"]
    n, P, alvos = len(q["x"]), meta["perturbacoes"], meta["alvos"]
    eps = meta["eps"]
    fig, axs = plt.subplots(n, len(P) + 1, figsize=(COL * 1.25, COL * 1.25 * n / (len(P) + 1) * 1.12))
    axs = np.atleast_2d(axs)
    sig = {a: a[0] for a in alvos}
    for i in range(n):
        axs[i, 0].imshow(q["x"][i])
        for j in range(len(P)):
            axs[i, j + 1].imshow(np.clip(0.5 + q["pert"][j, i] / (2.0 * eps), 0, 1))
            txt = " ".join(sig[a] + ("×" if q["pred"][j, k, i] != q["y"][i] else "·") for k, a in enumerate(alvos))
            axs[i, j + 1].set_xlabel(txt, fontsize=5, labelpad=1)
    for j, lab in enumerate(["imagem", *P]):
        axs[0, j].set_title(lab, fontsize=6)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(wspace=0.05, hspace=0.35)
    F._save(fig, out, "d2_fig8_perturbacoes")


def fig_espectros(d, out, eps=8):
    """Espectro radial das perturbacoes (eps 8) e fracao em baixa frequencia x ASR nos alvos ViT+tf e ResNet-50."""
    if d["espectros"] is None:
        return None
    plt = F._plt()
    e = d["espectros"][d["espectros"].eps == eps].copy()
    e["grupo"] = e.surrogate.map(_grupo)
    pcols = [c for c in e.columns if c.startswith("p") and c[1:].isdigit()]
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.8, 2.7))
    cores = {**{f"R18 {F.REC_LABEL[r]}": F.REC_COLOR[r] for r in F.REC_ORDER}, "ViT ST": "#666666", "ViT SAM": "#999999",
             "ViT MixUp": "#BBBBBB", "R18 ST (AdamW)": "#444444"}
    for gname, g in e.groupby("grupo"):
        prof = g[pcols].mean().values
        prof = prof / prof.sum()
        axs[0].plot(range(len(prof)), prof, color=cores.get(gname, "k"), lw=1.0 if gname.startswith("R18") else 0.8,
                    ls="-" if gname.startswith("R18") else "--", label=gname)
    axs[0].set(yscale="log", xlabel="frequência espacial (raio)", ylabel="potência relativa", title=f"perturbações, ε = {eps}")
    axs[0].legend(frameon=False, fontsize=4.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.42))
    a = _sel(d["pgd"], d["subs24"], ["vit_s4_tf", "resnet50"], eps)
    m = a.pivot_table(index="surrogate", columns="target", values="asr_cond").join(e.set_index("surrogate").lfr4).dropna()
    rs = {}
    for t, mk in (("vit_s4_tf", "o"), ("resnet50", "s")):
        if t in m.columns:
            cs = [F.REC_COLOR[T.recipe_of(n)] for n in m.index]
            if t == "vit_s4_tf":
                axs[1].scatter(m.lfr4, m[t], c=cs, marker=mk, s=10, lw=0.6)
            else:
                axs[1].scatter(m.lfr4, m[t], marker=mk, s=10, facecolors="none", edgecolors=cs, lw=0.7)
            rs[t] = _pearson(m.lfr4.values, m[t].values)
    axs[1].scatter([], [], marker="o", color="k", s=10, label="alvo ViT+tf")
    axs[1].scatter([], [], marker="s", facecolors="none", color="k", s=10, label="alvo ResNet-50")
    axs[1].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    axs[1].set(xlabel="fração da energia em baixa frequência (raio ≤ 4)", ylabel="ASR condicional (%)",
               title=" | ".join(f"{LAB[t]}: r = {v:.2f}" for t, v in rs.items()))
    fig.subplots_adjust(bottom=0.40, top=0.84, wspace=0.38)
    F._save(fig, out, "d2_fig9_espectros")
    return rs


def gs_bandas_resumo(d, eps=8):
    """Correlacao de Pearson da ASR com a GS de cada banda, por alvo (24 substitutos CNN, sem alvo). Protocolo: a banda
    e escolhida no ViT+tf (maior r) e avaliada nos demais alvos, que nao participam da escolha."""
    if d["bandas"] is None:
        return None, None
    b = d["bandas"]
    a = _sel(d["pgd"], d["subs24"], None, eps)
    rows = []
    for (t, banda), g in b[b.surrogate.isin(d["subs24"])].groupby(["target", "banda"]):
        x = a[a.target == t].set_index("surrogate").asr_paper.to_frame().join(g.set_index("surrogate").gs).dropna()
        if len(x) > 5:
            rows.append({"alvo": t, "banda": banda, "r": _pearson(x.gs.values, x.asr_paper.values),
                         "R2": _r2([x.gs.values], x.asr_paper.values)})
    r = pd.DataFrame(rows)
    if r.empty:
        return r, None
    ordem = [s for s in ("2", "4", "8", "16", "todas") if s in set(r.banda)]
    tab = r.pivot(index="banda", columns="alvo", values="r").reindex(index=ordem, columns=[t for t in ALVOS if t in set(r.alvo)])
    escolha = tab["vit_s4_tf"].drop("todas", errors="ignore").idxmax() if "vit_s4_tf" in tab else None
    return tab, escolha


def fig_gs_bandas(tab, escolha, out):
    if tab is None or tab.empty:
        return
    plt = F._plt()
    fig, ax = plt.subplots(figsize=(DCOL * 0.62, 1.7))
    im = ax.imshow(tab.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="w" if abs(v) > 0.6 else "k")
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels([("raio ≤ " + s if s != "todas" else "sem filtro (GS do artigo)") + (" ←" if s == escolha else "")
                        for s in tab.index])
    ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels([LAB[t] for t in tab.columns], rotation=30, ha="right")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("r(GS da banda, ASR)")
    F._save(fig, out, "d2_fig10_gs_por_banda")


# ----------------------------------------------------------------------------- texto
def _f(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def gerar_tudo(out=None):
    out = out or T.ddir("figuras", "draft2")
    d = load()
    L = []
    sec = lambda t: L.extend(["", f"===== {t} ====="])
    print(f"{len(d['subs24'])} substitutos CNN, {len(d['vit'])} ViT, {len(d['subsf2']) - len(d['vit'])} controle(s) f2")

    sec("1. Treinos novos (acuracia limpa, GPU-h)")
    for n, r in sorted(d["runs"].items()):
        if n.startswith("f2-") or n.endswith("resnet50_tf-s40"):
            L.append(f"{n:24s} {r['arch']:12s} acc {100 * r['final_test_acc']:.2f}%  {r['gpu_hours']:.2f} GPU-h ({r.get('gpu', '?')})")
    acc = pd.Series({n: 100 * d["runs"][n]["final_test_acc"] for n in d["vit"]}).groupby(T.recipe_of)
    L.append("ViT por receita (media +- desvio): " + "; ".join(f"{VIT_LABEL[k]} {v.mean():.2f} +- {v.std():.2f}" for k, v in acc))

    sec("2. Relatorio do notebook 13 (como foi gravado)")
    L.append(d["relatorio_nb13"].strip() or "(draft2_relatorio.txt ausente)")

    sec("3. Regras pre-registradas recalculadas aqui")
    mgf = d["mg"][d["mg"].surrogate.isin(d["vit"])]
    L.append(D.h2_report(d["pgd"], mgf)[0])
    t33, h33 = D.h1_conjunta(d["pgd"], d["mg"], d["subs24"] + d["vit"])
    t34, h34 = D.h1_conjunta(d["pgd"], d["mg"], d["subs24"] + d["subsf2"])
    L.append("[pre-registrado: 24 CNN + 9 ViT] " + t33)
    L.append("[como rodou no nb 13: + ResNet-18 AdamW] " + t34)
    if len(h33):
        L.append(h33.round(3).to_string(index=False))
    L.append(D.controle_report(d["pgd"], d["subs24"])[0])
    fig_h2(d, out)
    if len(h33):
        fig_conjunta(h33, d, out)
    fig_controle(d, out)

    sec("4. Suavidade dos substitutos novos (MS) e convergencia")
    cols = [c for c in ("ms_mean", "ms_median", "ms_iters", "ms_conv") if c in d["mg"].columns]
    L.append(d["mg"][d["mg"].surrogate.isin(d["subsf2"])].set_index("surrogate")[cols].round(4).to_string())
    m24 = d["mg"][d["mg"].surrogate.isin(d["subs24"])]
    L.append(f"referencia ResNet-18 (24): MS medio de {m24.ms_mean.min():.4g} a {m24.ms_mean.max():.4g}; "
             f"mediana por modelo de {m24.ms_median.min():.4g} a {m24.ms_median.max():.4g}")

    sec("5. Matriz de transferencia (ASR condicional, sem alvo)")
    for e in (4, 8, 16):
        a = _sel(d["pgd"], d["subs24"] + d["subsf2"], ALVOS, e).copy()
        a["grupo"] = a.surrogate.map(_grupo)
        L.append(f"--- eps {e} ---")
        L.append(a.pivot_table(index="grupo", columns="target", values="asr_cond").reindex(columns=ALVOS).round(1).to_string())
    M = fig_matriz(d, out)

    sec("6. Inversao dos fatores com IC 95% (bootstrap por receita, 24 substitutos CNN)")
    boot = bootstrap_fatores(d, d["pgd"], d["subs24"], ALVOS)
    L.append(boot.round(3).to_string(index=False))
    fig_inversao_ic(boot, out)

    sec("7. GS media por receita (substitutos CNN) com ResNet-50, ResNet-50+tf e ViT+tf")
    mg = d["mg"].set_index("surrogate")
    gcols = [f"gs_{t}" for t in ALVOS if f"gs_{t}" in mg.columns]
    L.append(mg.loc[mg.index.isin(d["subs24"] + d["subsf2"]), gcols].groupby(_grupo).mean().round(4).to_string())

    sec("8. Outros ataques (24 substitutos CNN, sem alvo, eps 8)")
    asr_a, r2_a = ataques_resumo(d)
    if len(asr_a):
        L.append(asr_a.pivot(index="alvo", columns="ataque", values="asr_cond").reindex(ALVOS).round(1).to_string())
        L.append(r2_a.round(3).to_string(index=False))
        fig_ataques(asr_a, r2_a, out)
    for k in ("mifgsm", "difgsm"):
        if len(d[k]):
            v = _sel(d[k], d["vit"], CNN_T + TRANSF_T)
            if len(v):
                L.append(f"{ATK_LABEL[k]} dos substitutos ViT (ASR cond. media): " +
                         v.groupby(["eps"]).asr_cond.mean().round(1).to_string().replace("\n", "; "))

    sec("9. Espectro das perturbacoes")
    rs = fig_espectros(d, out)
    if d["espectros"] is not None:
        e8 = d["espectros"][d["espectros"].eps == 8].assign(g=lambda x: x.surrogate.map(_grupo))
        L.append(e8.groupby("g")[["lfr4", "lfr8"]].mean().round(3).to_string())
        L.append(f"r(LFR4, ASR condicional) eps 8: {rs}")

    sec("10. GS por banda de frequencia (r de Pearson com a ASR, 24 substitutos CNN, eps 8)")
    tab, escolha = gs_bandas_resumo(d)
    if tab is not None and len(tab):
        L.append(tab.round(3).to_string())
        L.append(f"banda escolhida no ViT+tf (maior r): raio <= {escolha}. Avaliacao nos alvos que nao participaram: " +
                 ", ".join(f"{LAB[t]} {tab.loc[escolha, t]:.2f} (sem filtro {tab.loc['todas', t]:.2f})"
                           for t in tab.columns if t != "vit_s4_tf"))
        fig_gs_bandas(tab, escolha, out)
        bv = d["bandas"][d["bandas"].surrogate.isin(d["vit"])]
        if len(bv) and escolha is not None:
            a = _sel(d["pgd"], d["vit"], CNN_T, 8)
            rr = []
            for t in CNN_T:
                for banda in (escolha, "todas"):
                    x = a[a.target == t].set_index("surrogate").asr_paper.to_frame().join(
                        bv[(bv.target == t) & (bv.banda == banda)].set_index("surrogate").gs).dropna()
                    if len(x) > 3:
                        rr.append(f"{LAB[t]}@{banda}: r={_pearson(x.gs.values, x.asr_paper.values):.2f}")
            L.append("substitutos ViT (9) -> alvos CNN, eps 8 (fora da escolha): " + "; ".join(rr))
    else:
        L.append("(sem gs_bandas)")

    sec("11. Analise qualitativa")
    sims = fig_saliencia(d, out)
    fig_perturbacoes(d, out)
    if sims:
        q, meta = d["quali"]
        L.append(f"imagens: {q['idx'].tolist()} (classes {q['y'].tolist()})")
        for k, v in sims.items():
            L.append(f"--- cosseno medio entre mapas de saliencia ({k}) ---")
            L.append(v.round(3).to_string())
        L.append("perturbacoes x alvos enganados (1 = enganou):")
        for j, p in enumerate(meta["perturbacoes"]):
            L.append(f"  {p:8s} " + " | ".join(f"{a}: {(q['pred'][j, k] != q['y']).mean():.2f}" for k, a in enumerate(meta["alvos"])))

    txt = "\n".join(L)
    open(os.path.join(out, "numeros_draft2.txt"), "w").write(txt + "\n")
    print(txt)
    print("\nfiguras e numeros em", out)
    return d
