"""Analises POST HOC do Draft 4 (feitas depois de ver os resultados; NAO substituem as regras I1-I4 pre-registradas).
So CPU, a partir de results/in_*.csv. Perguntas:
  1. LFR: a ordenacao (I3) vem de dentro dos grupos de substitutos ou so da separacao entre grupos?
  2. Incerteza: IC 95% por bootstrap de substitutos para o R2_1 (I1) e teste de permutacao para o efeito do MixUp (I2).
  3. Escada de robustez (I4): o U invertido aparece em cada alvo ou so na media?
Uso: python posthoc_draft4.py  (com TAS_ROOT apontando para a pasta que contem results/)
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import draft2_analises as D
import imagenet_scale as IN
import tas_colab as T

GROUPS = {"ResNet-50 sem MixUp": IN.I2_PLAIN, "ResNet-50 com MixUp": IN.I2_MIX,
          "ResNet-50 AT": ("r50-at0.1", "r50-at0.5", "r50-at3"),
          "ViT": ("vitb-sam", "vitb-augreg", "vits-augreg", "deitb", "deits")}
N_BOOT = 2000


def lfr_dentro_dos_grupos(d):
    """Spearman(LFR, ASR) dentro de cada grupo e depois de tirar a media de cada grupo (LFR e ASR centradas por grupo)."""
    rows = []
    gof = {s: g for g, ss in GROUPS.items() for s in ss}
    for t in IN.I3_TARGETS:
        for e in (4, 8, 16):
            x = IN._cell(d, t, e).dropna(subset=["lfr", "asr_paper"])
            x["grp"] = x.surrogate.map(gof)
            row = {"target": t, "eps": e, "todos": spearmanr(x.lfr, x.asr_paper).correlation}
            for g, gx in x.groupby("grp"):
                row[g] = spearmanr(gx.lfr, gx.asr_paper).correlation
            c = x.assign(lfr=x.lfr - x.groupby("grp").lfr.transform("mean"),
                         asr=x.asr_paper - x.groupby("grp").asr_paper.transform("mean"))
            row["intra (centrado)"] = spearmanr(c.lfr, c.asr).correlation
            # parte da ordenacao explicada so pelas medias dos grupos
            gm = x.groupby("grp")[["lfr", "asr_paper"]].transform("mean")
            row["so medias de grupo"] = spearmanr(gm.lfr, gm.asr_paper).correlation
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_i1(d, seed=0):
    """IC 95% do R2_1 por celula, reamostrando os 17 substitutos com reposicao, e da mediana nas 15 celulas."""
    rng = np.random.default_rng(seed)
    cells = {(t, e): IN._cell(d, t, e).dropna(subset=["suav", "gs", "asr_paper"]).reset_index(drop=True)
             for t in IN.I1_TARGETS for e in (4, 8, 16)}
    n = len(next(iter(cells.values())))
    boots = np.empty((N_BOOT, len(cells)))
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)          # mesma reamostragem em todas as celulas (os substitutos sao os mesmos)
        for j, x in enumerate(cells.values()):
            xb = x.iloc[idx]
            boots[b, j] = D._r2([xb.suav.values, xb.gs.values], xb.asr_paper.values) if xb.surrogate.nunique() > 3 else np.nan
    rows = []
    for j, ((t, e), x) in enumerate(cells.items()):
        lo, hi = np.nanpercentile(boots[:, j], [2.5, 97.5])
        rows.append({"target": t, "eps": e, "R2_1": D._r2([x.suav.values, x.gs.values], x.asr_paper.values),
                     "IC_lo": lo, "IC_hi": hi})
    med = np.nanmedian(boots, axis=1)
    return pd.DataFrame(rows), np.nanpercentile(med, [2.5, 97.5]), float(np.mean(med >= 0.75))


def permutacao_i2(d):
    """Estatistica: media, nas 4 comparacoes, de dGS(alvo com MixUp) - dGS(alvo tv). Distribuicao nula exata trocando
    os rotulos com/sem MixUp entre os 9 ResNet-50 (C(9,5) = 126 particoes)."""
    m = d["mg"].set_index("surrogate")
    subs = list(IN.I2_PLAIN + IN.I2_MIX)

    def stat(mix):
        plain = [s for s in subs if s not in mix]
        dg = {t: m.loc[list(mix), f"gs_{t}"].mean() - m.loc[plain, f"gs_{t}"].mean() for p in IN.I2_PAIRS for t in p}
        return np.mean([dg[a] - dg[b] for a, b in IN.I2_PAIRS])
    obs = stat(IN.I2_MIX)
    null = np.array([stat(c) for c in itertools.combinations(subs, len(IN.I2_MIX))])
    # tamanho do efeito na escala da GS: quanto a vantagem dos sem MixUp encolhe nos alvos com MixUp
    tv = {t: m.loc[list(IN.I2_PLAIN), f"gs_{t}"].mean() - m.loc[list(IN.I2_MIX), f"gs_{t}"].mean()
          for t in ("r101-tv", "r152-tv")}
    return obs, float(np.mean(null >= obs - 1e-12)), len(null), tv


def escada_por_alvo(d):
    """Por alvo e eps: o U invertido (melhor entre AT 0,1 e 0,5 acima do padrao e do AT 3 por mais de 2 p.p.)."""
    a = d["asr"][d["asr"].surrogate.isin(IN.I4_LADDER) & d["asr"].target.isin(IN.TARGETS)]
    piv = a.pivot_table(index=["eps", "target"], columns="surrogate", values="asr_paper")
    best = piv[["r50-at0.1", "r50-at0.5"]].max(axis=1)
    up = (best > piv["r50-madry0"] + 2) & (best > piv["r50-at3"] + 2)
    gain = best - piv["r50-madry0"]
    return up.groupby(level="eps").agg(["sum", "count"]), gain.groupby(level="eps").agg(["min", "median", "max"])


def gerar(out=None):
    d = IN.load_results()
    L = ["ANALISES POST HOC DO DRAFT 4 (nao substituem as regras I1-I4 pre-registradas)", ""]
    lf = lfr_dentro_dos_grupos(d)
    L += ["1. LFR: Spearman com a ASR dentro dos grupos de substitutos (alvos de I3)", lf.round(2).to_string(index=False),
          f"mediana: todos {lf.todos.median():.2f} | intra (centrado por grupo) {lf['intra (centrado)'].median():.2f} | "
          f"so medias de grupo {lf['so medias de grupo'].median():.2f} | "
          + " | ".join(f"{g} {lf[g].median():.2f}" for g in GROUPS), ""]
    r1, ic_med, p75 = bootstrap_i1(d)
    L += ["2a. I1: IC 95% do R2_1 (bootstrap de substitutos, 2000 reamostragens)", r1.round(3).to_string(index=False),
          f"mediana nas 15 celulas: IC 95% de {ic_med[0]:.3f} a {ic_med[1]:.3f}; fracao das reamostragens com mediana >= 0,75: "
          f"{p75:.2f}", ""]
    obs, p, nperm, tv = permutacao_i2(d)
    L += ["2b. I2: teste de permutacao exato dos rotulos com/sem MixUp entre os 9 ResNet-50",
          f"estatistica (media nas 4 comparacoes de dGS com MixUp - dGS tv) = {obs:+.4f}; p unilateral = {p:.3f} "
          f"({nperm} particoes; o menor p possivel e {1 / nperm:.3f})",
          "vantagem de GS dos sem MixUp nos alvos tv: " + ", ".join(f"{t} {v:+.4f}" for t, v in tv.items()), ""]
    up, gain = escada_por_alvo(d)
    L += ["3. I4: alvos com U invertido (de 12) e ganho do melhor AT leve sobre o padrao (p.p.)",
          pd.concat([up, gain], axis=1).round(1).to_string()]
    txt = "\n".join(L)
    if out:
        open(os.path.join(out, "posthoc_draft4.txt"), "w").write(txt + "\n")
    return txt


if __name__ == "__main__":
    print(gerar(T.ddir("figuras", "draft4")))
