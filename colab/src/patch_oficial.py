"""Correções mínimas no código oficial de "Why Does Little Robustness Help?" (S&P 2024).

Repositório: https://github.com/CGCL-codes/TransferAttackSurrogates, commit fixado 6fed370.
Cada substituição tem de casar exatamente uma vez; se o upstream mudar, o script falha
em vez de gerar um arquivo meio corrigido. Todas as mudanças estão justificadas em
docs/problems_and_decisions.md (seção "Bugs do código oficial").

Uso: python patch_oficial.py /content/TransferAttackSurrogates
"""
import difflib
import os
import sys

PINNED_COMMIT = "6fed370305aa19291c86168c616870a4b8f4914a"

# (arquivo relativo ao repositório, texto antigo, texto novo, motivo)
PATCHES = [
    # ---------------- train.py ----------------
    ("TransferAttack/CIFAR_Train/train.py",
     "import math\n",
     "import math\nimport time\nimport json\nimport random\nimport numpy as np\n",
     "imports usados pelo checkpoint/retomada"),
    ("TransferAttack/CIFAR_Train/train.py",
     "from trade_loss import trades_loss\n",
     "",
     "B2: modulo trade_loss nao existe no repositorio (ImportError); TRADES nao e usado no artigo"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    parser.add_argument('--seed', type=int, default=42)\n",
     "    parser.add_argument('--seed', type=int, default=42)\n"
     "    # [patch] argumentos lidos no codigo mas ausentes do argparse (AttributeError)\n"
     "    parser.add_argument('--wsam', action='store_true')\n"
     "    parser.add_argument('--constant', action='store_true')\n"
     "    parser.add_argument('--setting-lr', action='store_true')\n"
     "    parser.add_argument('--remain-constant', action='store_true')\n"
     "    parser.add_argument('--swa-start-coeff', type=float, default=0.75)\n"
     "    # [patch] checkpoint completo + retomada (sessoes do Colab caem)\n"
     "    parser.add_argument('--ckpt-dir', type=str, default=None)\n"
     "    parser.add_argument('--ckpt-every', type=int, default=5)\n"
     "    parser.add_argument('--no-robust-eval', action='store_true')\n"
     "    parser.add_argument('--max-iters', type=int, default=0, help='so para smoke test')\n"
     "    # [patch] X2: RandAugment (receita de transformer da extensao; desligado por padrao)\n"
     "    parser.add_argument('--randaug', action='store_true')\n"
     "    # [patch] X3: TF32 nas matmuls (as convolucoes ja usam TF32 por padrao no PyTorch); so nos modelos novos\n"
     "    parser.add_argument('--tf32', action='store_true')\n",
     "B3: args.wsam/constant/setting_lr referenciados sem definicao"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    return parser.parse_args()\n",
     "    args = parser.parse_args()\n"
     "    if args.randaug:  # [patch] X2: o get_transforms oficial nao recebe args; avisa por variavel de ambiente\n"
     "        os.environ['TAS_RANDAUG'] = '1'\n"
     "    if args.tf32:  # [patch] X3\n"
     "        torch.backends.cuda.matmul.allow_tf32 = True\n"
     "        torch.backends.cudnn.allow_tf32 = True\n"
     "    return args\n",
     "X2/X3: repassar --randaug ao get_transforms; --tf32"),
    ("TransferAttack/CIFAR_Train/train.py",
     "def train(model, normalize, optim, criterion, train_loader, test_loader1):\n",
     "def _rng_state():\n"
     "    st = {'py': random.getstate(), 'np': np.random.get_state(), 'torch': torch.get_rng_state()}\n"
     "    if torch.cuda.is_available():\n"
     "        st['cuda'] = torch.cuda.get_rng_state_all()\n"
     "    return st\n"
     "\n\n"
     "def _set_rng_state(st):\n"
     "    random.setstate(st['py']); np.random.set_state(st['np']); torch.set_rng_state(st['torch'])\n"
     "    if 'cuda' in st and torch.cuda.is_available():\n"
     "        torch.cuda.set_rng_state_all(st['cuda'])\n"
     "\n\n"
     "def _save_full_ckpt(path, epoch, model, optim, scheduler, log, best_acc, best_robust_acc, times):\n"
     "    st = {'epoch': epoch, 'model': utils.get_model_state(model), 'optim': optim.state_dict(),\n"
     "          'sched': scheduler.state_dict() if scheduler is not None else None,\n"
     "          'log': log, 'best_acc': best_acc, 'best_robust_acc': best_robust_acc,\n"
     "          'rng': _rng_state(), 'times': times}\n"
     "    # o SAM guarda o momentum no base_optimizer, fora do state_dict() do wrapper\n"
     "    if hasattr(optim, 'base_optimizer'):\n"
     "        st['base_optim'] = optim.base_optimizer.state_dict()\n"
     "    tmp = path + '.tmp'\n"
     "    torch.save(st, tmp)\n"
     "    os.replace(tmp, path)  # escrita atomica: queda no meio nao corrompe o checkpoint\n"
     "\n\n"
     "def train(model, normalize, optim, criterion, train_loader, test_loader1):\n",
     "funcoes auxiliares de checkpoint"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    for epoch in tqdm(range(args.epoch)):\n"
     "        acc_meter = AverageMeter()\n",
     "    # [patch] retomada a partir do checkpoint completo\n"
     "    start_epoch, times = 0, []\n"
     "    if not args.robust:\n"
     "        best_robust_acc = None\n"
     "    ckpt_path = os.path.join(args.ckpt_dir, 'ckpt-last.pt') if args.ckpt_dir else None\n"
     "    if args.ckpt_dir:\n"
     "        os.makedirs(args.ckpt_dir, exist_ok=True)\n"
     "    if ckpt_path and os.path.exists(ckpt_path):\n"
     "        st = torch.load(ckpt_path, map_location='cpu', weights_only=False)\n"
     "        model.load_state_dict(st['model'])\n"
     "        optim.load_state_dict(st['optim'])\n"
     "        if 'base_optim' in st:\n"
     "            optim.base_optimizer.load_state_dict(st['base_optim'])\n"
     "            optim.param_groups = optim.base_optimizer.param_groups\n"
     "        if scheduler is not None and st['sched'] is not None:\n"
     "            scheduler.load_state_dict(st['sched'])\n"
     "        log, best_acc, times = st['log'], st['best_acc'], st['times']\n"
     "        if args.robust:\n"
     "            best_robust_acc = st['best_robust_acc']\n"
     "        _set_rng_state(st['rng'])\n"
     "        start_epoch = st['epoch'] + 1\n"
     "        print('[patch] retomando da epoca', start_epoch, flush=True)\n"
     "        del st\n"
     "    for epoch in tqdm(range(start_epoch, args.epoch)):\n"
     "        t_epoch = time.time()\n"
     "        lr_used = optim.param_groups[0]['lr']  # LR efetivo desta epoca (antes do scheduler.step)\n"
     "        acc_meter = AverageMeter()\n",
     "retomada de epoca/otimizador/scheduler/RNG"),
    ("TransferAttack/CIFAR_Train/train.py",
     "        for x, y in pbar:\n"
     "            if not args.cpu:\n",
     "        for it, (x, y) in enumerate(pbar):\n"
     "            if args.max_iters and it >= args.max_iters:\n"
     "                break\n"
     "            if not args.cpu:\n",
     "limite de iteracoes para o smoke test (0 = desligado)"),
    ("TransferAttack/CIFAR_Train/train.py",
     "            if not args.sam\n",
     "            if not args.sam:\n",
     "B1: SyntaxError (falta ':') -- o train.py publicado nao executa"),
    ("TransferAttack/CIFAR_Train/train.py",
     "            if isinstance(criterion,utils.losses.CutMixCrossEntropyLoss):\n"
     "                y = torch.max(y.data, 1)[1]\n",
     "            # [patch] com MixUp o rotulo e one-hot suave; sem reg o criterio vira nn.CrossEntropyLoss\n"
     "            # e o isinstance abaixo nunca dispara -> (predicted == y) quebra por shape [B] vs [B,10]\n"
     "            if y.dim() == 2:\n"
     "                y = torch.max(y.data, 1)[1]\n",
     "B6: MixUp sem regularizacao quebra no calculo da acuracia"),
    ("TransferAttack/CIFAR_Train/train.py",
     "        test_acc, test_loss = utils.evaluate(wrap_model, torch.nn.CrossEntropyLoss(), test_loader1, args.cpu)\n"
     "        if args.robust:\n",
     "        # [patch] B4: o scheduler nunca era chamado (removido no commit 6183f2f); a versao\n"
     "        # original (261a982) chamava scheduler.step() aqui. Sem isso o LR fica constante\n"
     "        # (ou ZERO com --warm-up, pois LambdaLR(0) = 0/warm_up_epoch).\n"
     "        if scheduler is not None:\n"
     "            scheduler.step()\n"
     "        t_train = time.time() - t_epoch\n"
     "        test_acc, test_loss = utils.evaluate(wrap_model, torch.nn.CrossEntropyLoss(), test_loader1, args.cpu)\n"
     "        if args.robust and not args.no_robust_eval:\n",
     "B4: scheduler.step() ausente; --no-robust-eval evita PGD no teste a cada epoca"),
    ("TransferAttack/CIFAR_Train/train.py",
     "        save_checkpoint(args.save_dir, 'model-fin', model, optim, log)\n"
     "    return model, optim, log\n",
     "        save_checkpoint(args.save_dir, 'model-fin', model, optim, log)\n"
     "        times.append({'epoch': epoch, 'train_s': t_train, 'total_s': time.time() - t_epoch,\n"
     "                      'test_acc': test_acc, 'test_loss': test_loss, 'lr': lr_used,\n"
     "                      'train_acc': acc_meter.mean, 'train_loss': loss_meter.mean})\n"
     "        print('[patch] epoca %d/%d  test_acc %.4f  train_acc %.4f  lr %.5f  treino %.1fs' % (epoch, args.epoch - 1, test_acc, acc_meter.mean, lr_used, t_train), flush=True)\n"
     "        if args.ckpt_dir:  # metricas por epoca em CSV no Drive (reescrito inteiro: coerente apos retomada)\n"
     "            with open(os.path.join(args.ckpt_dir, 'metrics.csv.tmp'), 'w') as f:\n"
     "                f.write('epoch,lr,train_acc,train_loss,test_acc,test_loss,train_s,total_s\\n')\n"
     "                for e in times:\n"
     "                    f.write('%d,%.6f,%.5f,%.5f,%.5f,%.5f,%.2f,%.2f\\n' % (e['epoch'], e['lr'], e.get('train_acc', float('nan')), e.get('train_loss', float('nan')), e['test_acc'], e.get('test_loss', float('nan')), e['train_s'], e['total_s']))\n"
     "            os.replace(os.path.join(args.ckpt_dir, 'metrics.csv.tmp'), os.path.join(args.ckpt_dir, 'metrics.csv'))\n"
     "        if ckpt_path and ((epoch + 1) % args.ckpt_every == 0 or epoch + 1 == args.epoch):\n"
     "            _save_full_ckpt(ckpt_path, epoch, model, optim, scheduler, log, best_acc, best_robust_acc, times)\n"
     "    if args.ckpt_dir:\n"
     "        with open(os.path.join(args.ckpt_dir, 'times.json'), 'w') as f:\n"
     "            json.dump({'epochs': times, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, f)\n"
     "    return model, optim, log\n",
     "tempo por epoca (metrica de custo) e checkpoint periodico"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    elif args.dataset == 'imagenette':\n",
     "    elif args.dataset == 'imagenett':\n",
     "B7: nome do dataset errado -> AssertionError ao treinar no Imagenette"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    except Exception as e:\n"
     "        print(e)\n",
     "    except Exception as e:\n"
     "        print(e)\n"
     "        raise  # [patch] B5: o original engolia qualquer erro e o processo terminava 'com sucesso'\n",
     "B5: excecoes silenciadas"),
    # ---------------- models/__init__.py ----------------
    ("TransferAttack/CIFAR_Train/models/__init__.py",
     "from .IFP import *\n",
     "# [patch] removido 'from .IFP import *' (models/IFP.py nao existe no repositorio)\n"
     "from .tas_transformers import *  # [patch] X1: ViT/Swin/ConvNeXt 32x32 da extensao (timm importado sob demanda)\n",
     "B8: models/IFP.py nao existe -> 'import models' falha (ImportError)"),
    # ---------------- utils/data.py ----------------
    ("TransferAttack/CIFAR_Train/utils/data.py",
     "        self.loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)\n",
     "        # [patch] C9: o Colab gratuito tem 2 vCPUs; runtimes maiores tem mais. Padrao original = 2.\n"
     "        num_workers = int(os.environ.get('TAS_NUM_WORKERS', num_workers))\n"
     "        self.loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers, persistent_workers=num_workers > 0)\n",
     "C9: numero de workers do DataLoader configuravel (nao muda a metodologia)"),
    ("TransferAttack/CIFAR_Train/utils/data.py",
     "    cut_w = np.int(W * cut_rat)\n"
     "    cut_h = np.int(H * cut_rat)\n",
     "    cut_w = int(W * cut_rat)  # [patch] B14: np.int foi removido no NumPy 1.24 (AttributeError no CutMix)\n"
     "    cut_h = int(H * cut_rat)\n",
     "B14: CutMix quebra na 1a iteracao com NumPy >= 1.24 (np.int nao existe mais); int() e o mesmo valor"),
    # ================= EXTENSAO (nao e bug): suporte ao PathMNIST 32x32, 9 classes =================
    ("TransferAttack/CIFAR_Train/train.py",
     "choices=['cifar10', 'cifar100', 'cifar10-vit', 'imagenett', 'tiny-imagenet', 'GTSRB', 'imagenet-10'],",
     "choices=['cifar10', 'cifar100', 'cifar10-vit', 'imagenett', 'tiny-imagenet', 'GTSRB', 'imagenet-10', 'pathmnist'],",
     "E1: aceitar --dataset pathmnist"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    if args.dataset == 'cifar10' or args.dataset == 'cifar100' or args.dataset=='GTSRB':\n",
     "    if args.dataset in ('cifar10', 'cifar100', 'GTSRB', 'pathmnist'):  # [patch] E1\n",
     "E1: PathMNIST usa o mesmo carregador do CIFAR"),
    ("TransferAttack/CIFAR_Train/train.py",
     "    elif args.dataset == 'GTSRB':\n        project_name = 'TransferAttack-GTSRB'\n",
     "    elif args.dataset == 'pathmnist':  # [patch] E1\n        project_name = 'TransferAttack-PathMNIST'\n"
     "    elif args.dataset == 'GTSRB':\n        project_name = 'TransferAttack-GTSRB'\n",
     "E1: sem isso cai no assert de tiny-imagenet"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "        if dataset == 'cifar10' or dataset == 'cifar100':\n"
     "            comp1 = [\n"
     "                transforms.RandomHorizontalFlip(),\n"
     "                transforms.RandomCrop(32, padding=4), ]\n",
     "        if dataset in ('cifar10', 'cifar100', 'pathmnist'):  # [patch] E2: mesma augmentation do CIFAR\n"
     "            comp1 = [\n"
     "                transforms.RandomHorizontalFlip(),\n"
     "                transforms.RandomCrop(32, padding=4), ]\n"
     "            if os.environ.get('TAS_RANDAUG'):  # [patch] X2: RandAugment(2, 9) depois de crop+flip, so no treino\n"
     "                comp1.append(transforms.RandAugment(num_ops=2, magnitude=9))\n",
     "E2: flip + crop 32 com padding 4, igual ao CIFAR (comparabilidade entre dominios)"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "    elif dataset == 'GTSRB':\n        mean = torch.Tensor([0, 0, 0])\n",
     "    elif dataset == 'pathmnist':  # [patch] E3: media/desvio do treino do PathMNIST (28px, MedMNIST v2)\n"
     "        mean = torch.Tensor([0.7405, 0.5330, 0.7058])\n"
     "        std = torch.Tensor([0.1237, 0.1768, 0.1244])\n"
     "    elif dataset == 'GTSRB':\n        mean = torch.Tensor([0, 0, 0])\n",
     "E3: normalizacao do PathMNIST"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "    elif dataset == 'GTSRB':\n        target_set = data.datasetGTSRB(root=root, train=train, transform=transform)\n",
     "    elif dataset == 'pathmnist':  # [patch] E4: npz 32x32 gerado por tas_colab.setup_pathmnist()\n"
     "        _d = np.load(os.path.join(root, 'pathmnist32.npz'))\n"
     "        _split = 'train' if train else os.environ.get('TAS_EVAL_SPLIT', 'test')\n"
     "        x, y = _d['x_' + _split], [int(v) for v in _d['y_' + _split]]\n"
     "    elif dataset == 'GTSRB':\n        target_set = data.datasetGTSRB(root=root, train=train, transform=transform)\n",
     "E4: carregar PathMNIST"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "        target_set = data.CutMix(dataset=target_set, num_class=10, prob=cutmix_prob)\n"
     "    elif use_mixup:\n"
     "        target_set = data.MixUp(dataset=target_set, num_class=10, prob=mixup_prob)\n"
     "    elif use_same_mixup:\n"
     "        target_set = data.SameMixUp(dataset=target_set, num_class=10, prob=mixup_prob)\n",
     "        target_set = data.CutMix(dataset=target_set, num_class=_n_classes(dataset), prob=cutmix_prob)\n"
     "    elif use_mixup:\n"
     "        target_set = data.MixUp(dataset=target_set, num_class=_n_classes(dataset), prob=mixup_prob)\n"
     "    elif use_same_mixup:\n"
     "        target_set = data.SameMixUp(dataset=target_set, num_class=_n_classes(dataset), prob=mixup_prob)\n",
     "E5: num_class=10 fixo no MixUp/CutMix (tambem errado para cifar100 no original)"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "def get_clean_loader(",
     "def _n_classes(dataset):  # [patch] E5\n"
     "    return {'cifar10': 10, 'cifar100': 100, 'GTSRB': 43, 'pathmnist': 9}.get(dataset, 10)\n\n\n"
     "def get_clean_loader(",
     "E5: helper de numero de classes"),
    ("TransferAttack/CIFAR_Train/utils/generic.py",
     "    elif dataset == 'cifar10' or dataset=='cifar100' or dataset == 'GTSRB':\n"
     "        if dataset == 'cifar10':\n"
     "            num_class = 10\n",
     "    elif dataset in ('cifar10', 'cifar100', 'GTSRB', 'pathmnist'):  # [patch] E6\n"
     "        if dataset == 'cifar10':\n"
     "            num_class = 10\n"
     "        elif dataset == 'pathmnist':\n"
     "            num_class = 9\n",
     "E6: arquiteturas 32x32 oficiais com 9 saidas"),
]


# Arquivos NOVOS (extensao, nao sao correcoes): copiados de junto deste script para dentro do repositorio.
NEW_FILES = {
    "TransferAttack/CIFAR_Train/models/tas_transformers.py": "tas_transformers.py",   # X1
}

PATCH_VERSION = "v7-vit-factorial"   # v7: tas_transformers ganhou vit_s4_mu e vit_s4_ra


def apply(repo_dir, verbose=True):
    head = os.popen(f"git -C '{repo_dir}' rev-parse HEAD").read().strip()
    if head != PINNED_COMMIT:
        raise RuntimeError(f"repositorio em {head}, esperado {PINNED_COMMIT} (rode git checkout)")
    stamp = os.path.join(repo_dir, ".tas_patch_version")
    if os.path.exists(stamp) and open(stamp).read().strip() == PATCH_VERSION:
        if verbose:
            print("patch", PATCH_VERSION, "ja aplicado")
        return
    # versao diferente (ou nenhuma): volta ao codigo original e aplica tudo de novo
    os.system(f"git -C '{repo_dir}' checkout -q -- .")
    by_file = {}
    for rel, old, new, why in PATCHES:
        by_file.setdefault(rel, []).append((old, new, why))
    for rel, items in by_file.items():
        path = os.path.join(repo_dir, rel)
        src = open(path, encoding="utf-8").read()
        orig = src
        for old, new, why in items:
            n = src.count(old)
            if n != 1:
                raise RuntimeError(f"{rel}: trecho casou {n} vezes (esperado 1) -- {why}")
            src = src.replace(old, new)
        compile(src, path, "exec")  # garante que o resultado e Python valido
        open(path, "w", encoding="utf-8").write(src)
        if verbose:
            print(f"corrigido: {rel} ({len(items)} trechos)")
            diff = difflib.unified_diff(orig.splitlines(), src.splitlines(), lineterm="", n=0)
            print("\n".join(list(diff)[:400]))
    here = os.path.dirname(os.path.abspath(__file__))
    for rel, src_name in NEW_FILES.items():
        body = open(os.path.join(here, src_name), encoding="utf-8").read()
        compile(body, src_name, "exec")
        open(os.path.join(repo_dir, rel), "w", encoding="utf-8").write(body)
        if verbose:
            print(f"novo arquivo: {rel}")
    open(stamp, "w").write(PATCH_VERSION)


if __name__ == "__main__":
    apply(sys.argv[1])
