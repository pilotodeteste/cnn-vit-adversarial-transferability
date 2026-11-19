"""Relatorios do Draft 3 (notebook 15): regras R1 (MixUp x RandAugment) e R2 (LFR fora da amostra), fixadas antes de rodar
em tas_colab ("Regras do Draft 3"), e a replicacao das receitas novas contra o artigo. So pandas/numpy (CPU)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import draft2_analises as D
import tas_colab as T

KEY = ["surrogate", "eps", "mode", "target"]
FATORIAL = ["resnet50_adamw", "resnet50_mu", "resnet50_ra", "resnet50_tf"]
FAT_LABEL = {"resnet50_adamw": "AdamW (nada)", "resnet50_mu": "AdamW + MixUp", "resnet50_ra": "AdamW + RandAugment",
             "resnet50_tf": "AdamW + MixUp + RandAugment"}


def _sel(asr, subs, targets, eps, mode="untargeted"):
    a = asr[(asr["mode"] == mode) & asr.surrogate.isin(subs) & asr.target.isin(targets)]
    return a[a.eps == eps] if eps is not None else a


def r1_report(asr, mg, subs24):
    """Anomalia da GS por alvo do fatorial e veredito da R1."""
    rows = []
    m = mg.set_index("surrogate")
    for t in FATORIAL:
        if f"gs_{t}" not in m.columns:
            continue
        gs = m.loc[m.index.isin(subs24), f"gs_{t}"]
        por_rec = gs.groupby(T.recipe_of).mean().sort_values(ascending=False)
        a = _sel(asr, subs24, [t], 8).set_index("surrogate").asr_paper
        x = pd.concat([gs, a], axis=1, join="inner").dropna()
        r = float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1]) if len(x) > 3 else np.nan
        c4 = _sel(asr, subs24, [t], 4).asr_cond.mean()
        rows.append({"alvo": t, "receita": FAT_LABEL[t], "MixUp_1o_em_GS": por_rec.index[0] == "MU_p0.9",
                     "GS_MixUp": por_rec.get("MU_p0.9"), "GS_ST": por_rec.get("ST"), "r(GS,ASR)_eps8": r,
                     "anomalia": bool(por_rec.index[0] == "MU_p0.9" and r < 0.3), "ASR_cond_eps4": c4})
    tab = pd.DataFrame(rows)
    if len(tab) < 4:
        return "R1: SEM DADOS (faltam alvos do fatorial)", tab
    an = dict(zip(tab.alvo, tab.anomalia))
    com_mu, sem_mu = [an["resnet50_mu"], an["resnet50_tf"]], [an["resnet50_adamw"], an["resnet50_ra"]]
    com_ra, sem_ra = [an["resnet50_ra"], an["resnet50_tf"]], [an["resnet50_adamw"], an["resnet50_mu"]]
    if all(com_mu) and not any(sem_mu):
        v = "MIXUP causa"
    elif all(com_ra) and not any(sem_ra):
        v = "RANDAUGMENT causa"
    elif an["resnet50_tf"] and not any([an["resnet50_adamw"], an["resnet50_mu"], an["resnet50_ra"]]):
        v = "INTERACAO"
    else:
        v = "INCONCLUSIVO"
    return f"R1 (anomalia da GS): {v}", tab


def _r2_oos(y_true, y_pred):
    return 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()


def r2_report(asr, espectros, mg, subs24, subs_new, alvos=("vit_s4_tf", "swin_t2_tf"), eps_list=(4, 8, 16)):
    """LFR fora da amostra (e -log MS para comparar): ajusta nos 24 originais, preve os novos."""
    e = espectros.drop_duplicates(["surrogate", "eps"], keep="last")
    ms = mg.set_index("surrogate").ms_mean
    rows = []
    for t in alvos:
        for eps in eps_list:
            a = _sel(asr, subs24 + subs_new, [t], eps).set_index("surrogate").asr_paper.rename("asr")
            x = a.to_frame().join(e[e.eps == eps].set_index("surrogate").lfr4).join((-np.log(ms)).rename("suav")).dropna()
            tr, te = x[x.index.isin(subs24)], x[x.index.isin(subs_new)]
            if len(tr) < 6 or len(te) < 3:
                continue
            row = {"alvo": t, "eps": eps, "n_novos": len(te)}
            for col in ("lfr4", "suav"):
                A, beta = D._ols([tr[col].values], tr.asr.values)
                pred = beta[0] + beta[1] * te[col].values
                obs_rec = te.asr.groupby(te.index.map(T.recipe_of)).mean()
                pred_rec = pd.Series(pred, index=te.index).groupby(te.index.map(T.recipe_of)).mean()
                row[f"R2oos_{col}"] = _r2_oos(te.asr.values, pred)
                row[f"MAE_{col}"] = float(np.abs(te.asr.values - pred).mean())
                row[f"spearman_{col}"] = spearmanr(pred_rec.reindex(obs_rec.index), obs_rec).correlation if len(obs_rec) > 2 else np.nan
            rows.append(row)
    tab = pd.DataFrame(rows)
    if tab.empty:
        return "R2 (LFR fora da amostra): SEM DADOS", tab
    med_r2, med_sp = tab.R2oos_lfr4.median(), tab.spearman_lfr4.median()
    v = ("VALIDADA" if (med_r2 >= T.D3_R2_OOS_MIN and med_sp >= T.D3_SPEARMAN_MIN) else
         "REFUTADA" if med_r2 < 0 else "PARCIAL")
    txt = (f"R2 (LFR fora da amostra, {int(tab.n_novos.median())} substitutos novos): {v} | mediana R2_oos {med_r2:.3f}, "
           f"Spearman {med_sp:.2f} | com -log MS: R2_oos {tab.R2oos_suav.median():.3f}, Spearman {tab.spearman_suav.median():.2f}")
    return txt, tab


def replicacao_novas(asr_new):
    """ASR das receitas novas nos 4 alvos CNN contra a publicada (media das 3 seeds)."""
    a = asr_new[asr_new.target.isin([*T.TARGETS, "WHITE-BOX"])].assign(recipe=lambda x: x.surrogate.map(T.recipe_of))
    cmp = T.compare_with_paper(a)
    cmp = cmp.dropna(subset=["asr_mean"])
    if cmp.empty:
        return "Replicacao das receitas novas: SEM DADOS", cmp
    por = cmp.groupby("recipe").delta.agg(lambda d: d.abs().mean())
    return ("Replicacao (receitas novas x artigo, 4 alvos CNN): erro medio " + f"{cmp.delta.abs().mean():.2f} p.p. | por receita: "
            + ", ".join(f"{k} {v:.2f}" for k, v in por.items())), cmp
