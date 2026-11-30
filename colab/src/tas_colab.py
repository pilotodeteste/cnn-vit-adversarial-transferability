"""Utilitarios compartilhados pelos notebooks de reproducao (Colab).

Reproducao de: Zhang et al., "Why Does Little Robustness Help?", IEEE S&P 2024.
Tudo roda no Colab: dados em /content (rapido), resultados e checkpoints no Google Drive.
Decisoes e ambiguidades estao documentadas em docs/problems_and_decisions.md.
"""
import csv
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- caminhos
REPO_URL = "https://github.com/CGCL-codes/TransferAttackSurrogates.git"
PINNED_COMMIT = "6fed370305aa19291c86168c616870a4b8f4914a"
REPO = "/content/TransferAttackSurrogates"
CIFAR_TRAIN = f"{REPO}/TransferAttack/CIFAR_Train"
DATA = "/content/data"
LOCAL_RUNS = "/content/runs"
ROOT = os.environ.get("TAS_ROOT", "/content/drive/MyDrive/CIn-DL/adv-transfer")


def ddir(*p):
    """Diretorio no Drive (criado se faltar). Nomes como 'MU_p0.9-s0' tem ponto, por isso
    diretorio e arquivo tem funcoes separadas."""
    path = os.path.join(ROOT, *p)
    os.makedirs(path, exist_ok=True)
    return path


def dfile(*p):
    """Arquivo no Drive (cria so o diretorio pai)."""
    path = os.path.join(ROOT, *p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


# ----------------------------------------------------------------------------- receitas
# Hiperparametros: Tabela de hiperparametros do apendice (valores em negrito = Tab. CIFAR-10).
# Comuns: ResNet-18, 200 epocas, batch 128, SGD lr 0.1, cosseno com 10 epocas de warm-up.
COMMON = ["--batch-size", "128", "--optim", "sgd", "--lr", "0.1", "--warm-up", "--warm-up-epoch", "10"]

# Dominios. CIFAR-10 = reproducao do artigo. PathMNIST = extensao medica (MedMNIST v2, histologia
# colorretal, 9 classes; o teste vem de OUTRO centro clinico). Mesmas receitas e arquiteturas 32x32.
DATASETS = {
    "cifar10": {"n_classes": 10, "prefix": ""},
    "pathmnist": {"n_classes": 9, "prefix": "path-"},
    # ablacoes no CIFAR-10 (prefixo "abl-"): ficam FORA de done_runs("surrogate", "cifar10"), entao nao entram nas
    # tabelas e regressoes principais. Ao carregar/atacar, passe dataset="cifar10" (normalizacao e dados do CIFAR).
    "cifar10_abl": {"n_classes": 10, "prefix": "abl-"},
    # Fase 2 (Draft 2, prefixo "f2-"): substitutos ViT e o controle ResNet-18 com AdamW. Tambem ficam fora das tabelas da
    # reproducao (24 substitutos). Ao carregar/atacar, passe dataset="cifar10".
    "cifar10_f2": {"n_classes": 10, "prefix": "f2-"},
    # Draft 3 (prefixo "d3-"): substitutos ResNet-18 com receitas NOVAS, usados so para validar a LFR fora da amostra.
    "cifar10_d3": {"n_classes": 10, "prefix": "d3-"},
    # Pos-Draft 5 (prefixo "d6-"): alvos extras do fatorial (cantos ViT e seeds 41/42 do ResNet-50), fora das tabelas.
    "cifar10_d6": {"n_classes": 10, "prefix": "d6-"},
}

RECIPES = {
    "ST": [],
    "SAM": ["--sam", "--rho", "0.1"],
    "MU_p0.9": ["--mixup", "--mixup-prob", "0.9"],           # tau=5 -> p=0.9 (5o valor da lista)
    "AT_l2_0.03": ["--robust", "--pgd-norm-type", "l2", "--pgd-radius", "0.03", "--pgd-steps", "10",
                   "--pgd-step-size", "0.0075", "--pgd-random-start", "--no-robust-eval"],
    # D3: lambda do artigo (negrito) vs README (0.1 / 0.05); ver docs/problems_and_decisions.md
    "IR": ["--reg", "--reg-type", "ig", "--ig-beta", "0.5"],
    "JR": ["--reg", "--reg-type", "jr", "--jr-beta", "1e-4"],
    "SAM_IR": ["--sam", "--rho", "0.1", "--reg", "--reg-type", "ig", "--ig-beta", "0.5"],
    "SAM_JR": ["--sam", "--rho", "0.1", "--reg", "--reg-type", "jr", "--jr-beta", "1e-4"],
}

# acuracia limpa (teste) relatada no apendice, seed fixa -- usada para calibrar D3
PAPER_CLEAN_ACC = {"ST": 94.40, "MU_p0.9": 96.13, "AT_l2_0.03": 94.30, "IR": 92.76, "JR": 94.46,
                   "SAM": 95.20, "SAM_IR": 92.72, "SAM_JR": 95.16}

TARGETS = ["resnet50", "vgg16", "inceptionv3", "densenet121"]
TARGET_SEED = 40          # forge_attack.py carrega '{arch}-seed-40'
SURROGATE_ARCH = "resnet18"
SURROGATE_SEEDS = [0, 1, 2]

# Ordem de prioridade: nucleo da reproducao primeiro (ver docs/problems_and_decisions.md, "Orcamento")
TIERS = {
    1: [("ST", s) for s in SURROGATE_SEEDS] + [("SAM", s) for s in SURROGATE_SEEDS] +
       [("MU_p0.9", s) for s in SURROGATE_SEEDS],
    2: [("SAM_JR", 0), ("IR", 0), ("JR", 0), ("SAM_IR", 0), ("AT_l2_0.03", 0)],
    3: [("SAM_JR", 1), ("SAM_JR", 2), ("IR", 1), ("IR", 2), ("JR", 1), ("JR", 2),
        ("SAM_IR", 1), ("SAM_IR", 2), ("AT_l2_0.03", 1), ("AT_l2_0.03", 2)],
}

# ----------------------------------------------------------------------------- extensao (H1/H2); ver docs/extension_plan.md
# Modelos novos em colab/src/tas_transformers.py (copiados pelo patch, X1). Os argumentos abaixo vem DEPOIS do COMMON
# no train_run, entao sobrepoem --optim/--lr (argparse: vale o ultimo); batch 128, 200 epocas e cosseno com 10 de
# warm-up continuam os do artigo.
# "tf" (receita de transformer): AdamW lr 5e-4, wd 0,05, RandAugment(2, 9) + MixUp p 0,5. lr 5e-4 e nao 1e-3: com
#   batch 128, 12 blocos e sem gradient clipping (o --clip oficial nao faz nada), 1e-3 arrisca divergir. Sem label
#   smoothing: o LabelSmoothingLoss oficial nao aceita o rotulo suave do MixUp.
# "cnn_adamw": a receita do artigo (so crop + flip), trocando apenas o otimizador (o ViT nao treina com SGD lr 0,1).
# --tf32 (X3): TF32 nas matmuls, como as convolucoes ja usam por padrao no PyTorch; so nos modelos novos.
TF_RECIPES = {
    "tf": ["--tf32", "--optim", "adamw", "--lr", "5e-4", "--weight-decay", "0.05", "--randaug",
           "--mixup", "--mixup-prob", "0.5"],
    "cnn_adamw": ["--tf32", "--optim", "adamw", "--lr", "5e-4", "--weight-decay", "0.05"],
}
# alvos da Fase 1 -> receita. Ordem = prioridade (se o saldo acabar no meio, o mais importante ja esta treinado).
TF_TARGETS = {"vit_s4_tf": "tf", "convnext_n2_tf": "tf", "swin_t2_tf": "tf", "vit_s4_cnn": "cnn_adamw"}
# familia de arquitetura (ConvNeXt e CNN: com a receita de transformer ele separa arquitetura de receita)
FAMILY = {"resnet18": "CNN", "resnet50": "CNN", "vgg16": "CNN", "inceptionv3": "CNN", "densenet121": "CNN",
          "convnext_n2_tf": "CNN", "vit_s4_tf": "transformer", "vit_s4_cnn": "transformer", "swin_t2_tf": "transformer",
          "resnet50_tf": "CNN", "vit_s4": "transformer"}

# ----------------------------------------------------------------------------- Fase 2 (Draft 2); ver docs/extension_plan.md
# Substitutos ViT-S/4 x {ST, SAM, MixUp p 0,9} x 3 seeds: mesmas 200 epocas, batch 128, cosseno com warm-up e crop+flip
# do artigo; a unica troca e o otimizador (AdamW lr 5e-4, wd 0,05: o ViT nao treina com SGD lr 0,1). SAM com rho 0,1 e
# MixUp p 0,9 = os valores dos substitutos CNN, para comparar receita com receita. Controle: ResNet-18 ST com AdamW
# (sem --tf32, como os ResNet-18 da reproducao), que separa o efeito do otimizador do efeito da arquitetura.
F2_RECIPES = {
    "vit-ST": ("vit_s4", TF_RECIPES["cnn_adamw"]),
    "vit-SAM": ("vit_s4", TF_RECIPES["cnn_adamw"] + ["--sam", "--rho", "0.1"]),
    "vit-MU_p0.9": ("vit_s4", TF_RECIPES["cnn_adamw"] + ["--mixup", "--mixup-prob", "0.9"]),
    "r18adamw-ST": ("resnet18", ["--optim", "adamw", "--lr", "5e-4", "--weight-decay", "0.05"]),
}
# ordem = prioridade: seed 0 de tudo primeiro (se o saldo acabar, cada receita ja tem um modelo), depois seeds 1 e 2
F2_QUEUE = [(r, 0) for r in F2_RECIPES] + [(r, s) for s in (1, 2) for r in F2_RECIPES if r.startswith("vit-")]
# controle de alvo: ResNet-50 com a receita de transformer (arquitetura do alvo resnet50, receita do vit_s4_tf)
CTRL_TARGETS = {"resnet50_tf": "tf"}
# todos os alvos avaliados no Draft 2 (CNN da reproducao + extensao da Fase 1 + controle)
ALL_TARGETS = [*TARGETS, *TF_TARGETS, *CTRL_TARGETS]
MS_ITERS_VIT = 100   # D6: no ViT a iteracao de potencia com 50 passos nao convergiu em 1/20 amostras


def f2_name(recipe, seed):
    return run_name(recipe, seed, "cifar10_f2")      # 'f2-vit-SAM-s0' -> recipe_of = 'vit-SAM'


# Regras do Draft 2, fixadas ANTES de rodar a Fase 2 (06/11/2026). Ver docs/problems_and_decisions.md, secao 11.
# H2 (receita no substituto ViT), sem alvo, ASR media nos 4 alvos CNN, 3 seeds por receita, em cada eps:
#   ruido = max(2 p.p., 2 x desvio entre seeds combinado das duas receitas comparadas)
#   H2a (SAM suaviza e transfere): MS(vit-SAM) < MS(vit-ST) e ASR(vit-SAM) - ASR(vit-ST) > ruido em >= 2 dos 3 eps
#   H2b (MixUp desalinha e transfere menos): GS(vit-MU) < GS(vit-ST) (media nos 4 alvos CNN) e
#        ASR(vit-ST) - ASR(vit-MU) > ruido em >= 2 dos 3 eps
#   APOIADA se H2a e H2b; REFUTADA se nenhuma vale e ao menos uma tem o sinal oposto acima do ruido; PARCIAL nos demais.
# H1 no sentido ViT->CNN: regressao conjunta com os 24 substitutos CNN + 9 ViT (33), por alvo CNN e eps (12 celulas),
#   sem alvo: APOIADA se a mediana de R2_1 >= 0,75 e nenhuma celula < 0,60; REFUTADA se a mediana < 0,50.
#   Relatado junto: o ganho de R2 ao acrescentar a familia do substituto (se > 0,05, os dois fatores nao bastam).
# Controle arquitetura x receita (alvo resnet50_tf, 24 substitutos CNN, ASR condicional sem alvo, eps 4):
#   ARQUITETURA domina se |ASR(R50+tf) - ASR(R50)| < 1/3 de |ASR(R50) - ASR(ViT+tf)|; RECEITA domina se
#   |ASR(R50+tf) - ASR(ViT+tf)| < 1/3 da mesma lacuna; MISTO nos demais casos.
H2_RUIDO_MIN = 2.0

# ----------------------------------------------------------------------------- Draft 3 (24/11/2026)
# (1) Fatorial MixUp x RandAugment no alvo ResNet-50, todos com AdamW lr 5e-4 wd 0,05 (= receita do resnet50_tf sem um ou
#     sem os dois componentes). O 4o canto (MixUp + RandAugment) e o resnet50_tf da Fase 2.
D3_TARGETS = {
    "resnet50_adamw": TF_RECIPES["cnn_adamw"],
    "resnet50_mu": TF_RECIPES["cnn_adamw"] + ["--mixup", "--mixup-prob", "0.5"],
    "resnet50_ra": TF_RECIPES["cnn_adamw"] + ["--randaug"],
}
# (2) Substitutos ResNet-18 com receitas novas (valores publicados no artigo: MixUp p 0,1; CutMix p 0,9; label smoothing
#     0,1; Cutout 24), protocolo identico ao dos 24 substitutos (SGD 0,1, 200 epocas). Servem para validar a LFR fora da
#     amostra em que ela foi descoberta e como pontos extras de replicacao (o artigo publica a ASR delas).
D3_RECIPES = {
    "MU_p0.1": ["--mixup", "--mixup-prob", "0.1"],
    "CM_p0.9": ["--cutmix", "--cutmix-prob", "0.9"],
    "LS_0.1": ["--label-smoothing", "--smoothing", "0.1"],
    "CO_M24": ["--cutout", "--cutout-size", "24"],
}
D3_QUEUE = [("alvo", a) for a in D3_TARGETS] + [(r, s) for s in (0, 1, 2) for r in D3_RECIPES]


def d3_name(recipe, seed):
    return run_name(recipe, seed, "cifar10_d3")       # 'd3-CM_p0.9-s0' -> recipe_of = 'CM_p0.9'


FAMILY.update({a: "CNN" for a in D3_TARGETS})


# Regras do Draft 3, fixadas ANTES de rodar (19/11/2026). Ver docs/problems_and_decisions.md, secao 13.
# R1 (o que causa a anomalia da GS): num alvo t, ha ANOMALIA se (a) a GS media dos substitutos MixUp (MU_p0.9) e a maior
#   entre as 8 receitas originais e (b) r(GS, ASR) < 0,3 (sem alvo, eps 8, 24 substitutos). Alvos: resnet50_adamw (nada),
#   resnet50_mu (MixUp), resnet50_ra (RandAugment), resnet50_tf (os dois).
#   "MIXUP causa" se ha anomalia nos dois alvos com MixUp e em nenhum sem MixUp; "RANDAUGMENT causa" no caso simetrico;
#   "INTERACAO" se so no resnet50_tf; "INCONCLUSIVO" nos demais.
# R2 (LFR fora da amostra): para cada alvo transformer "tf" (ViT+tf, Swin+tf) e eps (4, 8, 16), ajusta ASR ~ LFR4 nos 24
#   substitutos originais e preve os 12 novos. LFR VALIDADA se a mediana do R2 fora da amostra (R2_oos = 1 - SSE/SST, SST
#   em torno da media dos novos) nas 6 celulas for >= 0,5 E a mediana da correlacao de Spearman entre as medias por
#   receita previstas e observadas for >= 0,8; REFUTADA se a mediana do R2_oos < 0; PARCIAL nos demais. Relatado junto: o
#   mesmo teste com -log MS no lugar da LFR (qual dos dois generaliza melhor).
D3_R2_OOS_MIN, D3_SPEARMAN_MIN = 0.5, 0.8
# Tab. VI (CIFAR-10), por (alvo, eps): Pearson da ASR com Acc (acuracia limpa do substituto), FP (fooling
# probability = ASR white-box no proprio substituto), MS e GS; R2_1 = OLS(ASR ~ MS + GS); R2_2 = OLS com os 4 fatores.
PAPER_STATS_COLS = ("r(Acc)", "r(FP)", "r(MS)", "r(GS)", "R2_1", "R2_2")
PAPER_STATS = {
    ("resnet50", 4): (0.121, 0.118, 0.540, 0.912, 0.909, 0.943),
    ("resnet50", 8): (-0.049, 0.106, 0.662, 0.837, 0.885, 0.892),
    ("resnet50", 16): (-0.255, 0.055, 0.753, 0.759, 0.879, 0.894),
    ("vgg16", 4): (0.032, 0.197, 0.614, 0.924, 0.917, 0.931),
    ("vgg16", 8): (-0.095, 0.164, 0.700, 0.878, 0.906, 0.907),
    ("vgg16", 16): (-0.259, 0.098, 0.774, 0.816, 0.893, 0.913),
    ("inceptionv3", 4): (0.211, 0.105, 0.478, 0.864, 0.870, 0.911),
    ("inceptionv3", 8): (0.028, 0.091, 0.630, 0.743, 0.827, 0.843),
    ("inceptionv3", 16): (-0.187, 0.040, 0.732, 0.653, 0.838, 0.852),
    ("densenet121", 4): (0.286, 0.051, 0.418, 0.875, 0.880, 0.926),
    ("densenet121", 8): (0.130, 0.008, 0.581, 0.710, 0.773, 0.823),
    ("densenet121", 16): (-0.107, -0.033, 0.701, 0.585, 0.765, 0.799),
}


def run_name(recipe, seed, dataset="cifar10"):
    return f"{DATASETS[dataset]['prefix']}{recipe}-s{seed}"


def target_name(arch, dataset="cifar10"):
    return f"{DATASETS[dataset]['prefix']}target-{arch}-s{TARGET_SEED}"


def recipe_of(name):
    """'path-SAM-s0' -> 'SAM'; 'MU_p0.9-s1' -> 'MU_p0.9'"""
    for pre in sorted({v["prefix"] for v in DATASETS.values() if v["prefix"]}, key=len, reverse=True):
        if name.startswith(pre):
            name = name[len(pre):]
    return name.rsplit("-s", 1)[0]


def arch_of(name):
    """Arquitetura de um modelo treinado (DONE.json). Os substitutos da reproducao sao todos resnet18."""
    f = os.path.join(ROOT, "runs", name, "DONE.json")
    return json.load(open(f))["arch"] if os.path.exists(f) else SURROGATE_ARCH


def dataset_of(name):
    for ds, v in DATASETS.items():
        if v["prefix"] and name.startswith(v["prefix"]):
            return ds
    return "cifar10"


def paper_asr(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_cifar10_asr.csv")
    return list(csv.DictReader(open(path)))


# ----------------------------------------------------------------------------- setup
def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"falhou ({r.returncode}): {cmd}")
    return r.returncode


def setup_repo():
    if not os.path.exists(REPO):
        sh(f"git clone -q {REPO_URL} {REPO}")
    sh(f"git -C {REPO} checkout -q {PINNED_COMMIT}")
    import patch_oficial
    patch_oficial.apply(REPO, verbose=False)
    # ORDEM IMPORTA: TransferAttack/ e CIFAR_Train/ tem, cada um, um pacote chamado "models".
    # Precisamos do CIFAR_Train/models (arquiteturas 32x32), entao CIFAR_Train vem primeiro.
    for p in (f"{REPO}/TransferAttack", CIFAR_TRAIN):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    print("repositorio pronto e corrigido em", PINNED_COMMIT[:7])


def setup_cifar():
    """CIFAR-10 em /content/data; o tar.gz fica em cache no Drive para nao baixar toda sessao."""
    os.makedirs(DATA, exist_ok=True)
    tgz_local = f"{DATA}/cifar-10-python.tar.gz"
    tgz_drive = dfile("cache", "cifar-10-python.tar.gz")
    if not os.path.exists(f"{DATA}/cifar-10-batches-py"):
        if os.path.exists(tgz_drive):
            shutil.copy(tgz_drive, tgz_local)
        import torchvision
        torchvision.datasets.CIFAR10(DATA, train=True, download=True)  # verifica md5 / baixa se faltar
        if not os.path.exists(tgz_drive):
            shutil.copy(tgz_local, tgz_drive)
    print("CIFAR-10 em", DATA)


def setup_pathmnist():
    """PathMNIST (MedMNIST v2, CC BY 4.0) 28x28 -> 32x32 bicubico, salvo como /content/data/pathmnist32.npz.
    O npz original (~206 MB) fica em cache no Drive. Treino e teste no mesmo formato do CIFAR (uint8 NHWC)."""
    out = f"{DATA}/pathmnist32.npz"
    out_drive = dfile("cache", "pathmnist32.npz")
    if os.path.exists(out):
        print("PathMNIST 32x32 em", out); return out
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(out_drive):
        shutil.copy(out_drive, out); print("PathMNIST 32x32 (cache do Drive) em", out); return out
    raw_local, raw_drive = f"{DATA}/pathmnist.npz", dfile("cache", "pathmnist.npz")
    if os.path.exists(raw_drive) and not os.path.exists(raw_local):
        shutil.copy(raw_drive, raw_local)
    if not os.path.exists(raw_local):
        from medmnist import PathMNIST
        PathMNIST(split="train", download=True, root=DATA, size=28)
        shutil.copy(raw_local, raw_drive)
    from PIL import Image
    d = np.load(raw_local)
    arrs = {}
    for split in ("train", "val", "test"):
        x = d[f"{split}_images"]
        arrs[f"x_{split}"] = np.stack([np.asarray(Image.fromarray(im).resize((32, 32), Image.BICUBIC)) for im in x])
        arrs[f"y_{split}"] = d[f"{split}_labels"].ravel().astype(np.int64)
        print(split, arrs[f"x_{split}"].shape, np.bincount(arrs[f"y_{split}"]))
    np.savez(out, **arrs)
    shutil.copy(out, out_drive)
    return out


def registrar_ambiente():
    """Acrescenta as versoes do ambiente desta sessao (Python, torch, timm, CUDA, GPU) a results/ambiente.jsonl, para que
    os pesos salvos possam ser carregados depois com as mesmas bibliotecas."""
    import importlib.metadata as md
    import platform
    vers = {}
    for pkg in ("torch", "torchvision", "timm", "numpy", "scipy", "pandas", "torchattacks"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    try:
        import torch
        cuda = torch.version.cuda
    except ImportError:
        cuda = None
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(), "cuda": cuda,
           "gpu": gpu_name() if cuda else "cpu", **vers}
    with open(dfile("results", "ambiente.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- fila de treino
STALE_HOURS = 3.0
# Modo so-leitura (notebook 12, "notebook completo"): nada e treinado nem medido de novo; train_run so confirma o que ja
# existe e bench_train devolve o benchmark ja salvo, de qualquer GPU. Evita gastar unidades ao reexecutar tudo.
# Ligado pela variavel de ambiente (sobrevive a importlib.reload nas celulas copiadas de outros notebooks).
SOMENTE_LEITURA = os.environ.get("TAS_SOMENTE_LEITURA") == "1"


def _run_state(ckpt_dir):
    if os.path.exists(os.path.join(ckpt_dir, "DONE.json")):
        return "done"
    lock = os.path.join(ckpt_dir, "LOCK.json")
    if os.path.exists(lock):
        # vivo se o lock ou o checkpoint foram tocados ha menos de STALE_HOURS
        stamps = [os.path.getmtime(p) for p in (lock, os.path.join(ckpt_dir, "ckpt-last.pt")) if os.path.exists(p)]
        if time.time() - max(stamps) < STALE_HOURS * 3600:
            return "locked:" + json.load(open(lock)).get("who", "?")
    return "pending"


def _fmt_h(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def _stream(cmd, cwd, env, epochs=None, keep=("[patch]", "Traceback", "Error", "error:", "retomando", "Killed")):
    """Roda o subprocesso mostrando o progresso NA CELULA do Colab.
    (subprocess.run sem captura manda a saida para o log do servidor: a celula fica 'muda'.)
    Mostra so as linhas uteis (uma por epoca); as barras do tqdm sao descartadas, mas as
    ultimas 60 linhas sao impressas se o processo falhar."""
    import collections
    import re
    tail = collections.deque(maxlen=60)
    stamps = collections.deque(maxlen=6)  # (epoca, instante) para estimar o tempo restante
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, errors="replace")  # text=True: '\r' do tqdm vira quebra de linha
    try:
        for line in p.stdout:
            line = line.rstrip()
            if not line or "it/s]" in line or "s/it]" in line:   # barras do tqdm
                continue
            tail.append(line)
            if any(k in line for k in keep):
                msg = line[line.find("[patch]"):] if "[patch]" in line else line
                m = re.search(r"\[patch\] epoca (\d+)", msg)
                if m and epochs:
                    stamps.append((int(m.group(1)), time.time()))
                    if len(stamps) >= 2:
                        (e0, t0), (e1, t1) = stamps[0], stamps[-1]
                        per = (t1 - t0) / max(1, e1 - e0)
                        msg += f"  | {per:.0f}s/epoca, faltam ~{_fmt_h(per * (epochs - 1 - e1))}"
                print(msg, flush=True)
        rc = p.wait()
    except KeyboardInterrupt:
        p.terminate(); p.wait()
        print("interrompido; o ultimo checkpoint (a cada 5 epocas) esta no Drive e sera retomado", flush=True)
        raise
    if rc != 0:
        print("\n".join(tail), flush=True)
    return rc


def train_run(arch, recipe_args, name, seed, who, epochs=200, extra=(), ckpt_every=5, dataset="cifar10"):
    """Treina (ou retoma) um modelo com o train.py oficial corrigido. Idempotente."""
    ckpt_dir = ddir("runs", name)
    state = _run_state(ckpt_dir)
    if state == "done":
        print(f"[{name}] ja concluido"); return True
    if SOMENTE_LEITURA:
        print(f"[{name}] NAO concluido e modo so-leitura ligado: treino pulado"); return False
    if state.startswith("locked") and not state.endswith(who):
        print(f"[{name}] em execucao por outra pessoa ({state}); pulando"); return False
    json.dump({"who": who, "host": socket.gethostname(), "t": time.time(), "gpu": gpu_name(), "epochs": epochs},
              open(os.path.join(ckpt_dir, "LOCK.json"), "w"))
    save_dir = os.path.join(LOCAL_RUNS, name)
    cmd = ["python", "train.py", "--arch", arch, "--dataset", dataset, *COMMON, *recipe_args, "--seed", str(seed),
           "--epoch", str(epochs), "--data-dir", DATA, "--save-dir", save_dir,
           "--ckpt-dir", ckpt_dir, "--ckpt-every", str(ckpt_every), *extra]
    print("$", " ".join(cmd), flush=True)
    env = dict(os.environ, WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
               TAS_NUM_WORKERS=os.environ.get("TAS_NUM_WORKERS", str(max(2, (os.cpu_count() or 2)))))
    t0 = time.time()
    rc = _stream(cmd, cwd=CIFAR_TRAIN, env=env, epochs=epochs)
    if rc != 0:
        raise RuntimeError(f"[{name}] treino falhou (codigo {rc}); o checkpoint em {ckpt_dir} permite retomar")
    import torch
    fin = torch.load(os.path.join(save_dir, "model-fin-model.pkl"), map_location="cpu", weights_only=False)
    torch.save({"model_state_dict": fin["model_state_dict"]}, os.path.join(ckpt_dir, "model-fin-model.pkl"))
    times = json.load(open(os.path.join(ckpt_dir, "times.json")))
    done = {"name": name, "dataset": dataset, "arch": arch, "seed": seed, "args": recipe_args, "epochs": epochs,
            "gpu": times["gpu"], "gpu_hours": sum(e["total_s"] for e in times["epochs"]) / 3600,
            "final_test_acc": times["epochs"][-1]["test_acc"], "wall_this_session_h": (time.time() - t0) / 3600}
    tmp = os.path.join(ckpt_dir, "DONE.json.tmp")   # escrita atomica: DONE.json marca o treino como concluido
    json.dump(done, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(ckpt_dir, "DONE.json"))
    ck = os.path.join(ckpt_dir, "ckpt-last.pt")
    if os.path.exists(ck):
        os.remove(ck)  # libera ~2x o tamanho do modelo no Drive
    print(f"[{name}] concluido: acc {done['final_test_acc']:.4f}, {done['gpu_hours']:.2f} GPU-h")
    ref = PAPER_CLEAN_ACC.get(recipe_of(name)) if dataset == "cifar10" and "target-" not in name else None
    if ref is not None:
        diff = 100 * done["final_test_acc"] - ref
        flag = "OK" if abs(diff) <= 1.5 else "ATENCAO: confira (ver D3 em docs/problems_and_decisions.md)"
        print(f"   acuracia limpa vs apendice do artigo: {100 * done['final_test_acc']:.2f}% vs {ref:.2f}% "
              f"(diferenca {diff:+.2f} p.p.) -> {flag}")
    return True


BENCH_DIR = "/content/bench"


def bench_train(arch, recipe_args, label, iters=150, epochs=4, dataset="cifar10", n_train=50000, full_epochs=200,
                refazer=False):
    """Fase 0 da extensao: mede o custo de (arquitetura, receita) com o train.py oficial corrigido, FORA de runs/
    (nao cria DONE.json nem entra nas tabelas). epochs epocas curtas de iters iteracoes, com warm-up de 1 epoca:
    a 1a epoca (lr 0) so aquece a GPU e o carregador; as demais dao o tempo por iteracao e se a perda cai.
    4 epocas = 3 medidas: a mediana descarta um soluco da maquina (no teste local uma avaliacao levou 174 s em vez
    de 1,5 s e, com 2 medidas, inflou a projecao 6x).
    A avaliacao no teste inteiro roda a cada epoca, como no treino real, e entra na projecao.
    Cache em results/bench_fase0.json (por GPU e rotulo): rodar de novo nao gasta GPU."""
    import math
    f = dfile("results", "bench_fase0.json")
    cache = json.load(open(f)) if os.path.exists(f) else {}
    key = f"{gpu_name()}|{label}"
    if key in cache and not refazer:
        return cache[key]
    if SOMENTE_LEITURA:
        salvos = [v for k, v in cache.items() if k.endswith(f"|{label}")]
        if salvos:
            return salvos[0]
        raise RuntimeError(f"[{label}] sem benchmark salvo e modo so-leitura ligado")
    ck = os.path.join(BENCH_DIR, label)
    shutil.rmtree(ck, ignore_errors=True)
    cmd = ["python", "train.py", "--arch", arch, "--dataset", dataset, *COMMON, *recipe_args, "--warm-up-epoch", "1",
           "--seed", "0", "--epoch", str(epochs), "--max-iters", str(iters), "--data-dir", DATA,
           "--save-dir", ck, "--ckpt-dir", ck, "--ckpt-every", "1000"]
    env = dict(os.environ, WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
               TAS_NUM_WORKERS=os.environ.get("TAS_NUM_WORKERS", str(max(2, (os.cpu_count() or 2)))))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=CIFAR_TRAIN, env=env, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        print("$", " ".join(cmd))
        print((r.stdout + r.stderr)[-4000:])
        raise RuntimeError(f"[{label}] benchmark falhou (codigo {r.returncode})")
    ep = json.load(open(os.path.join(ck, "times.json")))["epochs"]
    later = ep[1:] or ep
    s_it = float(np.median([e["train_s"] for e in later])) / iters
    eval_s = float(np.median([e["total_s"] - e["train_s"] for e in later]))
    epoch_s = s_it * math.ceil(n_train / 128) + eval_s
    out = {"label": label, "arch": arch, "args": list(recipe_args), "gpu": gpu_name(), "iters": iters,
           "ms_per_it": 1000 * s_it, "eval_s": eval_s, "epoch_s": epoch_s, "proj_gpu_h": epoch_s * full_epochs / 3600,
           "train_loss": [e.get("train_loss") for e in ep], "test_acc": [e["test_acc"] for e in ep],
           "lr": [e["lr"] for e in ep], "wall_s": time.time() - t0}
    cache[key] = out
    json.dump(cache, open(f + ".tmp", "w"), indent=1)
    os.replace(f + ".tmp", f)
    return out


def done_runs(kind="surrogate", dataset="cifar10"):
    """Lista os DONE.json concluidos de um dominio. kind: 'surrogate' | 'target' | 'all'.
    (glob direto em ROOT: dfile() criaria uma pasta chamada '*')"""
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "DONE.json"))):
        d = json.load(open(f))
        if dataset_of(d["name"]) != dataset:
            continue
        is_t = "target-" in d["name"]
        if kind == "all" or (kind == "target") == is_t:
            out.append(d)
    return out


def require_targets(dataset="cifar10", archs=None):
    ok = {d["arch"] for d in done_runs("target", dataset)}
    falta = [a for a in (archs or TARGETS) if a not in ok]
    if falta:
        raise RuntimeError(f"alvos ainda nao treinados em {dataset}: {falta} -> treine-os primeiro")


def _last_epoch(run_dir):
    """Ultima linha de metrics.csv (escrito a cada epoca pelo train.py corrigido) ou None."""
    f = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(f):
        return None
    lines = open(f).read().strip().splitlines()
    if len(lines) < 2:
        return None
    return dict(zip(lines[0].split(","), lines[-1].split(",")))


def queue_status(runs, epochs=200):
    """Estado de cada execucao: concluida / em andamento (epoca, acuracia) / pendente."""
    rows = []
    for arch, name in runs:
        d = os.path.join(ROOT, "runs", name)
        st = _run_state(d) if os.path.isdir(d) else "pending"
        ep, acc = "-", "-"
        if st == "done":
            dj = json.load(open(os.path.join(d, "DONE.json")))
            ep, acc = f"{dj['epochs']}/{dj['epochs']}", f"{100 * dj['final_test_acc']:.2f}%"
        else:
            last = _last_epoch(d) if os.path.isdir(d) else None
            if last:
                ep, acc = f"{int(last['epoch']) + 1}/{_total_epochs(d, epochs)}", f"{100 * float(last['test_acc']):.2f}%"
        rows.append((name, arch, st, ep, acc))
    print("%-24s %-12s %-18s %-9s %s" % ("execucao", "arquitetura", "estado", "epocas", "acc teste"))
    for r in rows:
        print("%-24s %-12s %-18s %-9s %s" % r)
    return rows


def _total_epochs(run_dir, default=200):
    for f in ("DONE.json", "LOCK.json"):
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            e = json.load(open(p)).get("epochs")
            if e:
                return int(e)
    return default


def painel(epochs=200):
    """Tudo o que existe no Drive: treinos (progresso, acuracia vs artigo, GPU-h) e resultados ja gerados.
    Leve: so le CSV/JSON (nao precisa de GPU nem do repositorio)."""
    import pandas as pd
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*"))):
        name = os.path.basename(d)
        st = _run_state(d)
        last = _last_epoch(d)
        ep = int(last["epoch"]) + 1 if last else 0
        tot = _total_epochs(d, epochs)
        gpu_h = None
        if os.path.exists(os.path.join(d, "metrics.csv")):
            m = pd.read_csv(os.path.join(d, "metrics.csv"))
            gpu_h = m.total_s.sum() / 3600
            per = m.total_s.tail(5).mean()
        acc = 100 * float(last["test_acc"]) if last else None
        nota = ""
        if st == "done":   # execucoes antigas (sem metrics.csv) tem tudo no DONE.json
            dj = json.load(open(os.path.join(d, "DONE.json")))
            ep, tot, acc, gpu_h = dj["epochs"], dj["epochs"], 100 * dj["final_test_acc"], dj["gpu_hours"]
        elif not last and st.startswith("locked"):
            nota = "rodando; sem metrics.csv ainda (1a epoca em curso ou notebook antigo)"
        ref = PAPER_CLEAN_ACC.get(recipe_of(name)) if dataset_of(name) == "cifar10" and "target-" not in name else None
        rows.append({"execucao": name, "estado": st, "epoca": f"{ep}/{tot}",
                     "acc_teste_%": acc, "acc_artigo_%": ref, "GPU-h": gpu_h,
                     "falta_h": (per * (tot - ep) / 3600) if (last and st != "done") else None, "obs": nota})
    df = pd.DataFrame(rows)
    if len(df):
        try:
            from IPython.display import display
            display(df.round(2))
        except ImportError:
            print(df.round(2).to_string())
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "*.csv"))):
        print("resultado:", os.path.basename(f), "-", sum(1 for _ in open(f)) - 1, "linhas")
    return df


# ----------------------------------------------------------------------------- modelos e dados
def load_model(arch, name, device="cuda", dataset=None):
    """Carrega model-fin do Drive dentro do WrapModel oficial (normalizacao do dominio embutida)."""
    dataset = dataset or dataset_of(name)
    import torch
    import models  # CIFAR_Train/models (oficial)
    assert os.path.dirname(models.__file__).endswith("CIFAR_Train/models"), models.__file__
    from utils import WrapModel, get_normalize
    net = getattr(models, arch)(DATASETS[dataset]["n_classes"])
    st = torch.load(dfile("runs", name, "model-fin-model.pkl"), map_location="cpu", weights_only=False)
    net.load_state_dict(st["model_state_dict"])
    m = WrapModel(model=net, normalizer=get_normalize(dataset)).to(device)
    m.eval()
    m.model.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_set(dataset="cifar10", split="test"):
    """uint8 NHWC + rotulos, sem augmentation. split: 'test' (o ataque e feito no teste, como o --on-test-set),
    'train' (so para comparar MS/GS; ver D14) ou, no PathMNIST,
    'val' (mesmo centro do treino; o 'test' vem de outro centro)."""
    if dataset == "cifar10":
        assert split in ("test", "train"), split
        return cifar_test() if split == "test" else cifar_train()
    d = np.load(f"{DATA}/pathmnist32.npz")
    return d[f"x_{split}"], d[f"y_{split}"]


def cifar_test():
    """Conjunto de teste inteiro como uint8 NHWC + rotulos (o artigo ataca o teste: --on-test-set)."""
    import torchvision
    ds = torchvision.datasets.CIFAR10(DATA, train=False, download=False)
    return np.asarray(ds.data, dtype=np.uint8), np.asarray(ds.targets, dtype=np.int64)


def cifar_train():
    """Treino inteiro (50 mil) como uint8 NHWC + rotulos, sem augmentation."""
    import torchvision
    ds = torchvision.datasets.CIFAR10(DATA, train=True, download=False)
    return np.asarray(ds.data, dtype=np.uint8), np.asarray(ds.targets, dtype=np.int64)


def to_tensor(x_uint8, device="cuda"):
    import torch
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div(255.).to(device)


# ----------------------------------------------------------------------------- ataque
# D4 resolvida com evidencia: a ablacao 2b (01/10/2026) deu passo FIXO de 2/255 mais perto do artigo (erro medio
# 2,26 p.p. contra 3,55 com passo eps/4), e e o que o new_attack.sh usa. A 1a rodada completa (03/10/2026) usou
# eps/4 e fica relatada como esta em asr_<dominio>_<split>.csv; o padrao agora e 2/255 (asr_<dominio>_<split>_passo2.csv).
# step="eps/4" reproduz a regra antiga.
PGD_STEP = 2


def asr_tag(dataset="cifar10", split="test", step=PGD_STEP):
    return f"{dataset}_{split}" + ("" if step == "eps/4" else f"_passo{step:g}")


def asr_file(dataset="cifar10", split="test", step=PGD_STEP):
    return dfile("results", f"asr_{asr_tag(dataset, split, step)}.csv")


def pgd_official(model, x_uint8, y, eps, targeted, steps=20, bs=250, device="cuda", n_classes=10, step=PGD_STEP):
    """PGD L-inf do repositorio (attacks.PGDAttacker), como em new_attack.sh:
    20 passos de PGD_STEP (eps/4 ou fixo em 2/255; ver D4), sem inicio aleatorio, CE; com alvo -> y+1 mod C.
    Retorna uint8 (o forge_attack.py tambem quantiza o ruido para inteiros 0-255)."""
    import torch
    from attacks.pgd_attacker import PGDAttacker
    atk = PGDAttacker(radius=eps, steps=steps, step_size=(eps / 4 if step == "eps/4" else step), random_start=False,
                      norm_type="l-infty", ascending=not targeted)
    crit = torch.nn.CrossEntropyLoss()
    out = np.empty_like(x_uint8)
    yt = (y + 1) % n_classes if targeted else y
    for i in range(0, len(x_uint8), bs):
        xb = to_tensor(x_uint8[i:i + bs], device)
        yb = torch.from_numpy(yt[i:i + bs]).to(device)
        adv = atk.perturb(model, crit, xb, yb)
        out[i:i + bs] = (adv * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    delta = np.abs(out.astype(np.int16) - x_uint8.astype(np.int16)).max()
    assert delta <= eps, f"perturbacao {delta} > eps {eps}"
    return out


def predict(model, x_uint8, bs=500, device="cuda"):
    import torch
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_uint8), bs):
            preds.append(model(to_tensor(x_uint8[i:i + bs], device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def asr_metrics(pred_adv, pred_clean, y, targeted, n_classes=10, sur_adv=None, sur_clean=None):
    """asr_paper: definicao do forge_attack.py (sobre TODO o teste, inclui erros ja existentes no limpo).
    asr_cond: so sobre amostras que o alvo acerta no limpo (definicao mais comum na literatura).
    asr_def3: Def. 3 do artigo (transferibilidade de Yang et al. 2021): sucesso so se substituto E alvo acertam o
    limpo e os DOIS erram o adversarial (com alvo: os dois dao a classe-alvo). A Def. 3 e por instancia; agregamos
    como fracao entre as amostras em que os dois acertam o limpo (D15)."""
    ok = pred_clean == y
    t = (y + 1) % n_classes
    hit = (pred_adv == t) if targeted else (pred_adv != y)
    out = {"asr_paper": 100 * hit.mean(), "asr_cond": 100 * hit[ok].mean(), "clean_acc": 100 * ok.mean()}
    if sur_adv is not None and sur_clean is not None:
        both = ok & (sur_clean == y)
        sur_hit = (sur_adv == t) if targeted else (sur_adv != y)
        out["asr_def3"] = 100 * (hit & sur_hit)[both].mean()
    return out


# ----------------------------------------------------------------------------- suavidade e similaridade
def input_grads(model, x, y):
    import torch
    x = x.clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    return torch.autograd.grad(loss, x)[0].flatten(1)


def grad_similarity(m1, m2, x_uint8, y, bs=250, device="cuda"):
    """Cosseno entre gradientes de entrada (Def. 'Gradient similarity'; = hessian.get_cosine_similarity)."""
    import torch
    cos = []
    for i in range(0, len(x_uint8), bs):
        xb = to_tensor(x_uint8[i:i + bs], device)
        yb = torch.from_numpy(y[i:i + bs]).to(device)
        cos.append(torch.nn.functional.cosine_similarity(input_grads(m1, xb, yb), input_grads(m2, xb, yb)).cpu().numpy())
    return np.concatenate(cos)


def hessian_top_eig(model, x_uint8, y, iters=50, bs=100, device="cuda", seed=0, return_conv=False, tol=1e-3):
    """Autovalor dominante (em modulo) da Hessiana da CE em relacao a entrada, POR AMOSTRA.
    Iteracao de potencia em lote: com o modelo em eval (BN congelado) as amostras nao interagem,
    entao a HVP da perda somada e bloco-diagonal. Para redes ReLU a Hessiana na entrada e
    J^T (diag(p)-pp^T) J (PSD), logo 'LA' e 'LM' coincidem. Conferir com lanczos_check()."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    out, conv = [], []
    for i in range(0, len(x_uint8), bs):
        xb = to_tensor(x_uint8[i:i + bs], device).requires_grad_(True)
        yb = torch.from_numpy(y[i:i + bs]).to(device)
        loss = torch.nn.functional.cross_entropy(model(xb), yb, reduction="sum")
        grad = torch.autograd.grad(loss, xb, create_graph=True)[0]
        v = torch.randn(xb.shape, generator=g).to(device)
        v = v / v.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        lam, prev = None, None
        for _ in range(iters):
            hv = torch.autograd.grad((grad * v).sum(), xb, retain_graph=True)[0]
            prev, lam = lam, (hv * v).flatten(1).sum(1)
            v = hv / (hv.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        out.append(lam.abs().detach().cpu().numpy())
        # convergiu se |lambda| mudou menos que tol (relativo) na ultima iteracao (D6: no ViT, 1/20 nao convergia com 50)
        conv.append(((lam.abs() - prev.abs()).abs() <= tol * lam.abs().clamp_min(1e-12)).cpu().numpy()
                    if prev is not None else np.zeros(len(lam), bool))
    vals = np.concatenate(out)
    return (vals, np.concatenate(conv)) if return_conv else vals


def lanczos_check(model, x_uint8, y, n=5, device="cuda", which="LM"):
    """Compara a iteracao de potencia com a funcao oficial (hessian.get_hessian_eigenvalues_from_sample,
    Lanczos via scipy) em n amostras, uma por vez (batch 1: com batch > 1 a oficial mede o maximo do lote).
    which="LM" (maior modulo; devolve |lambda|, comparavel a iteracao de potencia) ou "LA" (maior algebrico, como no
    notebook oficial; devolve com sinal). Em redes ReLU a Hessiana na entrada e PSD e os dois coincidem; no ViT nao
    precisa ser (D6), por isso a checagem roda nos dois."""
    import copy
    import torch
    from hessian import get_hessian_eigenvalues_from_sample
    ours = hessian_top_eig(model, x_uint8[:n], y[:n], iters=100, bs=n)
    m = copy.deepcopy(model)  # a funcao oficial desliga requires_grad dos parametros e nao religa
    theirs = []
    for i in range(n):
        xb = to_tensor(x_uint8[i:i + 1], device)
        yb = torch.from_numpy(y[i:i + 1]).to(device)
        ev = get_hessian_eigenvalues_from_sample(m, torch.nn.CrossEntropyLoss(), xb, yb, neigs=1, which=which)
        theirs.append(abs(ev[0].item()) if which == "LM" else ev[0].item())
    return np.array(ours), np.array(theirs)


# ----------------------------------------------------------------------------- pipelines (usados pelos notebooks)
def run_attacks(subs, targets, dataset="cifar10", split="test", eps_list=(4, 8, 16),
                modes=("untargeted", "targeted"), tag=None, device="cuda", step=PGD_STEP, out=None):
    """Gera (ou reaproveita do Drive) o PGD de cada substituto e mede a ASR em cada alvo.
    Idempotente POR (substituto, eps, modo, alvo): alvos treinados depois sao avaliados nos
    mesmos exemplos adversariais ja salvos, sem regerar. Retorna o DataFrame completo.
    out: grava a ASR em asr_<out>.csv em vez de asr_<tag>.csv, mas reaproveita os exemplos de advs/<tag>/
    (a extensao usa isso para nao misturar alvos novos nas tabelas da reproducao)."""
    import pandas as pd
    nc = DATASETS[dataset]["n_classes"]
    tag = tag or asr_tag(dataset, split, step)
    res = dfile("results", f"asr_{out or tag}.csv")
    x, y = test_set(dataset, split)
    done = set()
    if os.path.exists(res):
        old = pd.read_csv(res)
        if "asr_def3" in old.columns:   # linhas sem a Def. 3 (versao anterior) sao recalculadas, sem regerar o PGD
            old = old[old.asr_def3.notna() | (old.target == "WHITE-BOX")]
        else:
            old = old[old.target == "WHITE-BOX"]
        done = set(map(tuple, old[["surrogate", "eps", "mode", "target"]].astype(str).values))
    want = ["WHITE-BOX", *targets]
    jobs = [(n, e, m) for n in subs for e in eps_list for m in modes
            if any((n, str(e), m, t) not in done for t in want)]
    if not jobs:
        print("nada pendente: todos os pares ja avaliados")
    else:
        alvos = {a: load_model(a, target_name(a, dataset), device, dataset) for a in targets}
        limpo = {a: predict(m, x, device=device) for a, m in alvos.items()}
        for a in targets:
            print(f"alvo {a:12s} acc limpa ({dataset}/{split}) {100 * (limpo[a] == y).mean():.2f}%")
        print(f"{len(jobs)} combinacoes (substituto, eps, modo) com algo pendente", flush=True)
        cur, sur, p_sur = None, None, None
        for k, (name, eps, mode) in enumerate(jobs, 1):
            if name != cur:
                cur, sur = name, load_model(arch_of(name), name, device, dataset)
                p_sur = predict(sur, x, device=device)
            f = dfile("advs", tag, name, f"eps{eps}_{mode}.npz")
            t0 = time.time()
            if os.path.exists(f):
                adv = np.load(f)["x"]
            else:
                adv = pgd_official(sur, x, y, eps, targeted=(mode == "targeted"), device=device, n_classes=nc, step=step)
                np.savez_compressed(f, x=adv)
            t_gen = time.time() - t0
            tg = mode == "targeted"
            p_sur_adv = predict(sur, adv, device=device)
            rows = []
            if (name, str(eps), mode, "WHITE-BOX") not in done:
                rows.append({"surrogate": name, "eps": eps, "mode": mode, "target": "WHITE-BOX",
                             **asr_metrics(p_sur_adv, p_sur, y, tg, nc), "gen_s": t_gen})
            for a, m in alvos.items():
                if (name, str(eps), mode, a) not in done:
                    rows.append({"surrogate": name, "eps": eps, "mode": mode, "target": a,
                                 **asr_metrics(predict(m, adv, device=device), limpo[a], y, tg, nc, p_sur_adv, p_sur),
                                 "gen_s": t_gen})
            if rows:
                _append_csv(res, rows, ["surrogate", "eps", "mode", "target"])
            print(f"[{k}/{len(jobs)}] {name} eps={eps} {mode}: " +
                  " ".join(f"{r['target']} {r['asr_paper']:.1f}%" for r in rows) + f" | {t_gen:.0f}s", flush=True)
    df = pd.read_csv(res)
    df = df.drop_duplicates(subset=["surrogate", "eps", "mode", "target"], keep="last")
    df["recipe"] = df.surrogate.map(recipe_of)
    return df


def _append_csv(path, rows, key):
    """Acrescenta linhas reescrevendo o arquivo inteiro (de forma atomica): colunas novas, como a asr_def3,
    nao desalinham um CSV antigo, e uma linha recalculada substitui a anterior com a mesma chave."""
    import pandas as pd
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new[key[1]] = new[key[1]].astype(old[key[1]].dtype)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset=key, keep="last")
    new.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def compare_with_paper(df, csv_path=None):
    """Media +- desvio por receita (nossa) lado a lado com a Tab. CIFAR-10 do artigo."""
    import pandas as pd
    d = df[df.target != "WHITE-BOX"]
    ours = d.groupby(["mode", "recipe", "eps", "target"]).asr_paper.agg(["mean", "std", "count"]).reset_index()
    paper = pd.DataFrame(paper_asr(csv_path))
    paper["eps"] = paper["eps"].astype(int)
    paper[["asr_mean", "asr_std"]] = paper[["asr_mean", "asr_std"]].astype(float)
    cmp = ours.merge(paper, on=["mode", "recipe", "eps", "target"], how="left")
    cmp["delta"] = cmp["mean"] - cmp["asr_mean"]
    return cmp


def run_ms_gs(subs, targets, dataset="cifar10", split="test", n=1000, tag=None, device="cuda", iters=None):
    """Suavidade (autovalor dominante da Hessiana na entrada, por substituto) e similaridade de gradientes
    (por par substituto-alvo), nas mesmas n imagens fixas. Padrao: amostras do TESTE, como no notebook oficial
    model_smoothness_imagentte.ipynb (imagenette/test-val, batch 1). O texto do artigo diz "sample from S", mas no
    treino o modelo tem perda ~0 e o MS degenera (~1 contra ~300 no teste); ver D14. split="train" fica disponivel.
    Guarda em formato longo (ms_*.csv e gs_*.csv), entao alvos/substitutos novos sao so acrescentados.
    Retorna tabela larga: ms_mean, ms_median, gs_<alvo>.
    iters: passos da iteracao de potencia (padrao 50; MS_ITERS_VIT nos substitutos ViT). ms_conv = fracao das amostras
    que convergiram (variacao relativa <= 1e-3 no ultimo passo); linhas antigas ficam sem essa coluna."""
    import pandas as pd
    tag = tag or f"{dataset}_{split}"
    f_ms, f_gs = dfile("results", f"ms_{tag}.csv"), dfile("results", f"gs_{tag}.csv")
    x, y = test_set(dataset, split)
    idx = np.random.default_rng(0).choice(len(x), min(n, len(x)), replace=False)
    xs, ys = x[idx], y[idx]
    ms_done = set(pd.read_csv(f_ms).surrogate) if os.path.exists(f_ms) else set()
    gs_done = set(map(tuple, pd.read_csv(f_gs)[["surrogate", "target"]].values)) if os.path.exists(f_gs) else set()
    alvos = {}
    for k, name in enumerate(subs, 1):
        need_ms = name not in ms_done
        need_gs = [a for a in targets if (name, a) not in gs_done]
        if not need_ms and not need_gs:
            continue
        sur = load_model(arch_of(name), name, device, dataset)
        t0 = time.time()
        if need_ms:
            it = iters or (MS_ITERS_VIT if FAMILY.get(arch_of(name)) == "transformer" else 50)
            ms, ok = hessian_top_eig(sur, xs, ys, iters=it, device=device, return_conv=True)
            _append_csv(f_ms, [{"surrogate": name, "ms_mean": float(ms.mean()), "ms_median": float(np.median(ms)),
                                "n": len(xs), "ms_iters": it, "ms_conv": float(ok.mean())}], ["surrogate", "n"])
        rows = []
        for a in need_gs:
            if a not in alvos:
                alvos[a] = load_model(a, target_name(a, dataset), device, dataset)
            rows.append({"surrogate": name, "target": a, "gs_mean": float(grad_similarity(sur, alvos[a], xs, ys, device=device).mean())})
        if rows:
            pd.DataFrame(rows).to_csv(f_gs, mode="a", header=not os.path.exists(f_gs), index=False)
        print(f"[{k}/{len(subs)}] {name}: " + (f"MS {ms.mean():.5f} " if need_ms else "") +
              " ".join(f"GS[{r['target']}] {r['gs_mean']:.4f}" for r in rows) + f" | {time.time() - t0:.0f}s", flush=True)
    ms_df = pd.read_csv(f_ms).drop_duplicates("surrogate", keep="last")
    gs_df = pd.read_csv(f_gs).drop_duplicates(["surrogate", "target"], keep="last")
    wide = gs_df.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index()
    out = ms_df.merge(wide, on="surrogate", how="left")
    return out[out.surrogate.isin(subs)].reset_index(drop=True), (xs, ys)


def _ols_r2(X, yv):
    X = np.column_stack([np.ones(len(yv)), *X])
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return 1 - ((yv - X @ beta) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()


def _pearson(a, b):
    from scipy.stats import pearsonr
    return pearsonr(a, b)[0] if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def regression(asr_df, msgs_df, mode="untargeted", paper_stats=None, metric="asr_paper", dataset="cifar10"):
    """Tab. VI do artigo, por (alvo, eps): Pearson da ASR com Acc (acuracia limpa do substituto), FP (fooling
    probability = ASR white-box no proprio substituto, mesmo eps e modo), suavidade (-log MS) e GS;
    R2_1 = OLS(ASR ~ -log MS + GS) e R2_2 = OLS(ASR ~ Acc + FP + -log MS + GS), com os R2 ajustados.
    metric: 'asr_paper' (a do codigo oficial, padrao), 'asr_cond' ou 'asr_def3'."""
    import pandas as pd
    from scipy.stats import spearmanr
    acc = {d["name"]: 100 * d["final_test_acc"] for d in done_runs("surrogate", dataset)}
    wb = asr_df[(asr_df.target == "WHITE-BOX") & (asr_df["mode"] == mode)][["surrogate", "eps", "asr_paper"]] \
        .rename(columns={"asr_paper": "fp"})
    a = asr_df[(asr_df.target != "WHITE-BOX") & (asr_df["mode"] == mode)]
    rows = []
    for (tgt, eps), g in a.groupby(["target", "eps"]):
        if f"gs_{tgt}" not in msgs_df.columns:
            continue
        d = g.merge(msgs_df, on="surrogate").merge(wb, on=["surrogate", "eps"], how="left")
        d["acc"] = d.surrogate.map(acc)
        d = d.dropna(subset=["ms_mean", f"gs_{tgt}", metric])
        if len(d) < 4:
            continue
        smooth, gs, yv = -np.log(d.ms_mean.values), d[f"gs_{tgt}"].values, d[metric].values
        if np.ptp(yv) == 0 or np.ptp(smooth) == 0 or np.ptp(gs) == 0:
            print(f"[{tgt}, eps={eps}] ASR, MS ou GS constante entre substitutos: regressao indefinida (pulado)")
            continue
        n = len(d)
        r2_1 = _ols_r2([smooth, gs], yv)
        row = {"alvo": tgt, "eps": eps, "n_subst": n,
               "r(Acc)": _pearson(d.acc.values, yv), "r(FP)": _pearson(d.fp.values, yv),
               "r(smooth)": _pearson(smooth, yv), "rho(-MS)": spearmanr(-d.ms_mean, yv).correlation,
               "r(GS)": _pearson(gs, yv),
               "R2_1": r2_1, "R2_1aj": 1 - (1 - r2_1) * (n - 1) / (n - 3) if n > 3 else np.nan}
        if d.acc.notna().all() and d.fp.notna().all() and n > 5:
            r2_2 = _ols_r2([d.acc.values, d.fp.values, smooth, gs], yv)
            row["R2_2"], row["R2_2aj"] = r2_2, 1 - (1 - r2_2) * (n - 1) / (n - 5)
        if paper_stats:
            for col, v in zip(PAPER_STATS_COLS, paper_stats.get((tgt, eps), (np.nan,) * len(PAPER_STATS_COLS))):
                row["artigo " + col] = v
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- extensao, Fase 1 (H1: CNN -> transformer)
# Regra da H1, fixada ANTES de rodar (notebook 10): nas 9 celulas sem alvo (3 alvos de outra familia x 3 eps), com os 24
# substitutos ResNet-18, R2_1 = OLS(ASR ~ suavidade + GS).
#   APOIADA se a mediana de R2_1 >= 0,75 (o artigo da 0,77-0,92 em CNN) e nenhuma celula < 0,60;
#   REFUTADA se a mediana < 0,50; INCONCLUSIVA nos demais casos. Com alvo e o ConvNeXt sao relatados, fora da regra.
H1_ALVOS = ("vit_s4_tf", "vit_s4_cnn", "swin_t2_tf")
H1_REGRA = {"apoia_mediana": 0.75, "apoia_minimo": 0.60, "refuta_mediana": 0.50}


def h1_verdict(reg):
    d = reg[reg.alvo.isin(H1_ALVOS)] if len(reg) else reg
    if len(d) == 0:
        return "SEM DADOS", np.nan, np.nan, 0
    med, mn = float(d.R2_1.median()), float(d.R2_1.min())
    if med >= H1_REGRA["apoia_mediana"] and mn >= H1_REGRA["apoia_minimo"]:
        v = "APOIADA"
    elif med < H1_REGRA["refuta_mediana"]:
        v = "REFUTADA"
    else:
        v = "INCONCLUSIVA"
    return v, med, mn, len(d)


def h1_report(asr_tf, asr_cnn, mg, dataset="cifar10"):
    """Relatorio da Fase 1 em texto puro (impresso na celula e salvo em results/fase1_relatorio.txt).
    asr_tf: ASR nos alvos novos (asr_<tag>_tf.csv); asr_cnn: ASR da reproducao (4 alvos CNN); mg: MS + GS (run_ms_gs).
    Devolve (texto, {modo: (regressao alvos novos, regressao alvos CNN)})."""
    import pandas as pd
    L = []

    def sec(t):
        L.extend(["", f"===== {t} ====="])

    def tab(df, index=True):
        L.append(df.to_string(index=index) if len(df) else "(sem dados)")

    sec("1. Alvos (seed 40): acuracia limpa e custo")
    tab(pd.DataFrame([{"alvo": d["arch"], "familia": FAMILY.get(d["arch"], "?"),
                       "receita": TF_TARGETS.get(d["arch"], "artigo (SGD)"), "acc_limpa_%": 100 * d["final_test_acc"],
                       "GPU_h": d["gpu_hours"]} for d in done_runs("target", dataset)]).round(2), index=False)

    asr_cnn = asr_cnn[asr_cnn.target.isin([*TARGETS, "WHITE-BOX"])]
    tf_alvos = [a for a in TF_TARGETS if a in set(asr_tf.target)]
    alvos = [a for a in TARGETS if a in set(asr_cnn.target)] + tf_alvos
    both = pd.concat([asr_cnn[asr_cnn.target != "WHITE-BOX"], asr_tf[asr_tf.target.isin(tf_alvos)]], ignore_index=True)
    both["recipe"] = both.surrogate.map(recipe_of)
    L.append(f"alvos com ASR: {alvos} | substitutos: {both.surrogate.nunique()}")

    sec("2. ASR (asr_paper, %, media das seeds) por receita do substituto ResNet-18 e alvo")
    for mode in ("untargeted", "targeted"):
        L.append(f"--- {mode} ---")
        tab(both[both["mode"] == mode].pivot_table(index=["eps", "recipe"], columns="target", values="asr_paper")
            .reindex(columns=alvos).round(1))

    sec("3. Mesma familia x outra familia (ASR media dos substitutos, %)")
    grupos = {"CNN reproducao (4)": list(TARGETS), "ConvNeXt+tf (controle)": ["convnext_n2_tf"],
              "ViT+tf": ["vit_s4_tf"], "ViT+CNN": ["vit_s4_cnn"], "Swin+tf": ["swin_t2_tf"]}
    rows = []
    for (mode, eps), g in both.groupby(["mode", "eps"]):
        r = {"mode": mode, "eps": eps}
        for k, ts in grupos.items():
            gg = g[g.target.isin(ts)]
            r[k] = gg.asr_paper.mean() if len(gg) else np.nan
        rows.append(r)
    tab(pd.DataFrame(rows).round(1), index=False)
    L.append("Leitura: ConvNeXt+tf perto dos transformers -> a lacuna vem da receita do alvo; perto das CNN -> vem da "
             "arquitetura. ViT+tf x ViT+CNN isola a receita do alvo com a arquitetura fixa.")

    sec("4. Similaridade de gradientes (GS) media por receita do substituto e alvo")
    gs_cols = [f"gs_{a}" for a in alvos if f"gs_{a}" in mg.columns]
    g = mg.assign(recipe=mg.surrogate.map(recipe_of)).groupby("recipe")[gs_cols].mean()
    g.columns = [c[3:] for c in g.columns]
    tab(g.round(4))
    L.append("media geral: " + ", ".join(f"{c} {v:.4f}" for c, v in g.mean().items()))

    sec("5. Tab. VI: alvos novos x alvos CNN da reproducao (asr_paper; MS/GS nas 1000 imagens do teste)")
    cols = ["alvo", "eps", "n_subst", "r(Acc)", "r(FP)", "r(smooth)", "rho(-MS)", "r(GS)", "R2_1", "R2_1aj", "R2_2", "R2_2aj"]
    regs = {}
    for mode in ("untargeted", "targeted"):
        r_tf = regression(asr_tf, mg, mode=mode, dataset=dataset)
        r_cnn = regression(asr_cnn, mg, mode=mode, dataset=dataset)
        regs[mode] = (r_tf, r_cnn)
        for rot, r in (("alvos novos", r_tf), ("alvos CNN", r_cnn)):
            L.append(f"--- {mode}: {rot} ---")
            tab(r[[c for c in cols if c in r.columns]].round(3) if len(r) else r, index=False)
    p = [v[4] for v in PAPER_STATS.values()]
    L.append(f"artigo (alvos CNN, sem alvo): R2_1 de {min(p):.2f} a {max(p):.2f}")

    sec("6. Ordem das receitas do artigo (SAM > ST > MixUp), sem alvo")
    piv = both[both["mode"] == "untargeted"].pivot_table(index="eps", columns=["target", "recipe"], values="asr_paper")
    rows = []
    for a in alvos:
        try:
            sub = piv[a]
            rows.append({"alvo": a, **{f"eps{e}": bool(sub.loc[e, "SAM"] > sub.loc[e, "ST"] > sub.loc[e, "MU_p0.9"])
                                       for e in sub.index}})
        except KeyError:
            pass
    tab(pd.DataFrame(rows), index=False)

    sec("7. H1 (CNN -> transformer): regra fixada antes de rodar")
    L.append(f"celulas: alvos {list(H1_ALVOS)} x eps {{4, 8, 16}}, sem alvo. APOIADA se mediana(R2_1) >= "
             f"{H1_REGRA['apoia_mediana']} e min >= {H1_REGRA['apoia_minimo']}; REFUTADA se mediana < "
             f"{H1_REGRA['refuta_mediana']}; senao INCONCLUSIVA.")
    for mode in ("untargeted", "targeted"):
        v, med, mn, n = h1_verdict(regs[mode][0])
        ref = regs[mode][1]
        cnn = f"(nas CNN da reproducao: mediana {ref.R2_1.median():.3f}, min {ref.R2_1.min():.3f})" if len(ref) else ""
        L.append(f"{'PRINCIPAL ' if mode == 'untargeted' else 'secundario'} [{mode}] {n} celulas: mediana R2_1 "
                 f"{med:.3f}, min {mn:.3f} -> {v if mode == 'untargeted' else '(fora da regra) ' + v} {cnn}")
    if len(tf_alvos) < len(TF_TARGETS):
        L.append(f"ATENCAO: faltam alvos {sorted(set(TF_TARGETS) - set(tf_alvos))}; o veredito usa so os presentes.")
    texto = "\n".join(L)
    return texto, regs
