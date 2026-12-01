# Reprodução no Colab: problemas encontrados e decisões

Artigo: Zhang et al., *Why Does Little Robustness Help?*, IEEE S&P 2024 ([arXiv 2307.07873](https://arxiv.org/abs/2307.07873)).
Código: [CGCL-codes/TransferAttackSurrogates](https://github.com/CGCL-codes/TransferAttackSurrogates), fixado no commit `6fed370` (22/08/2024).
Auditoria feita em 29/09/2026, lendo o código e o LaTeX do arXiv.
Os relatórios da disciplina (`report/`) ficam fora do repositório público; os caminhos `report/...` abaixo referem-se à
cópia local dos autores.

**Legenda.**
- **B**: bug no código oficial. Todos têm correção em `src/patch_oficial.py`.
- **D**: ambiguidade entre artigo, README e código, junto com a decisão que tomamos.
- **C**: problema prático do Colab.

---

## 1. Bugs do código oficial

Todos foram **verificados**: o `train.py` corrigido rodou as 8 receitas num smoke test em CPU com dados sintéticos.

| # | Onde | Problema | Efeito | Correção |
|---|---|---|---|---|
| **B1** | `train.py:213` | `if not args.sam` sem `:` | `SyntaxError`: o script publicado **não executa**. Isso vale também para os commits `6183f2f`, `322da8a` e `f6601b3`; só o primeiro envio (`261a982`) compila | adicionar `:` |
| **B2** | `train.py:18` | `from trade_loss import trades_loss`, mas o módulo não existe no repositório | `ImportError` | remover (TRADES não é usado no artigo) |
| **B3** | `train.py` | lê `args.wsam`, `args.constant` e `args.setting_lr`, que não existem no argparse (foram removidos no commit `6183f2f`) | `AttributeError` | declarar com o padrão desligado |
| **B4** | `train.py` | **o `scheduler.step()` foi removido no commit `6183f2f`**. A primeira versão enviada (`261a982`) o chamava a cada época | sem `--warm-up`, LR fica **constante em 0,1** por 200 épocas; com `--warm-up` (que o artigo diz usar), `LambdaLR(0) = 0/10`, então **LR = 0 o tempo todo** e o modelo não treina | restaurar `scheduler.step()` no fim da época, como em `261a982` |
| **B5** | `train.py`, fim | `try: main(args) except Exception as e: print(e)` | qualquer erro vira um print e o processo sai com código 0. Um treino quebrado parece concluído | re-lançar a exceção |
| **B6** | `train.py`, laço de treino | com MixUp e sem regularização, o critério vira `nn.CrossEntropyLoss` e o `isinstance(criterion, CutMixCrossEntropyLoss)` nunca dispara; `(predicted == y)` compara `[B]` com `[B,10]` | `RuntimeError` na 1ª iteração (confirmado) | converter `y` one-hot para índice quando `y.dim() == 2` |
| **B7** | `train.py`, `__main__` | o código compara com `'imagenette'`, mas o argparse aceita `'imagenett'` | `AssertionError` ao treinar no Imagenette (extensão) | corrigir o nome |
| **B8** | `models/__init__.py` | `from .IFP import *`, mas `IFP.py` não existe | `import models` falha, e com ele treino e ataque | remover a linha |
| B9 | `forge_attack.py:5` | `os.environ['CUDA_VISIBLE_DEVICES'] = '1'` fixo | no Colab (1 GPU) a GPU some e o `.cuda()` falha | não usamos o `forge_attack.py`; o notebook 04 (via `tas_colab.run_attacks`) chama o `PGDAttacker` oficial diretamente |
| B10 | `new_attack.sh` / `forge_attack.py` | `--arch ResNet18`, mas `models` só define `resnet18` | `AttributeError` | idem B9 |
| B11 | `hessian.get_hessian_eigenvalues_from_sample` | desliga `requires_grad` dos parâmetros e não religa; com batch > 1 mede a Hessiana do lote inteiro, que é bloco-diagonal, e devolve o **máximo** do lote, não a média por amostra | um modelo reusado depois treina "congelado"; o MS muda com o batch size | usamos cópia do modelo e batch 1 na checagem; o cálculo principal usa iteração de potência por amostra (ver D6) |
| B12 | `utils/generic.py` | `import pretrainedmodels`, e esse pacote depende de `six`, que não está declarado | `ModuleNotFoundError: six` em ambiente limpo | `pip install six` |
| B13 | `train.py` | `wandb.init(entity='aisp2020')`, a conta dos autores | no Colab pede login interativo e trava a célula | `WANDB_MODE=disabled` |
| **B14** | `utils/data.py`, `rand_bbox` | o CutMix usa `np.int`, removido no NumPy 1.24 | `AttributeError` na 1ª iteração com CutMix (achado no Draft 3) | `int(...)`, mesmo valor (patch v6) |

**B4 é o bug mais importante para a reprodução.** O apêndice relata 94,40% de acurácia limpa para o ST. Isso é típico de ResNet-18 com cosseno e bem acima do que se espera com LR constante em 0,1.
Nossa leitura, que é uma inferência e não algo confirmado pelos autores: os números do artigo vieram de uma versão **com** scheduler, como a `261a982`. Restaurar o scheduler é a escolha fiel ao artigo.
Vale abrir uma *issue* no repositório. A única issue aberta hoje pergunta onde está o código de data augmentation.

**Acrescentado pelo patch, sem alterar a metodologia:**
- checkpoint completo (modelo, otimizador **incluindo o `base_optimizer` do SAM**, scheduler, RNG) a cada 5 épocas, com escrita atômica;
- retomada automática;
- tempo por época (métrica de custo);
- `--max-iters` para o smoke test;
- `--no-robust-eval`, que desliga o PGD sobre o teste inteiro a cada época do AT. Essa avaliação só escolhia o checkpoint `best-robust`, que não usamos.

Detalhe que o smoke test revelou: o SAM guarda o momentum **só** no `base_optimizer` (62 buffers lá, 0 no wrapper). Um checkpoint com `optim.state_dict()` apenas perderia o momentum a cada queda de sessão.

---

## 2. Ambiguidades e decisões

| # | Ambiguidade | Decisão | Como verificar depois |
|---|---|---|---|
| **D1** | Norma do AT. O artigo não diz; o README usa `--pgd-norm-type l2 --pgd-radius 0.5`. A tabela do apêndice lista ε ∈ {0.01, **0.03**, …, 1} no CIFAR-10 | **ℓ2, ε = 0,03**, 10 passos de 0,0075 (= 0,25ε, como na tabela). Motivo: a acurácia limpa relatada para o AT (94,30%) é quase igual à do ST, o que só é plausível com um orçamento ℓ2 minúsculo. Com ℓ∞ 0,03 (≈ 8/255) ela cairia bastante | acurácia limpa do AT ≈ 94% |
| **D2** | O que é "τ" nas tabelas | τ = posição na lista de hiperparâmetros: MU τ=5 → `--mixup-prob 0.9`; τ=1 → 0,1 | acurácia limpa do MU τ=5 = 96,13% no apêndice |
| **D3** | λ do IR/JR: o artigo (valores em negrito) diz **IR 0,5 e JR 1e-4**; o README usa `--ig-beta 0.1` e `--jr-beta 0.05`. Além disso, o código soma a perda no batch e divide por B **depois** de somar a regularização, e o `JacobianReg` já faz média no batch. O λ efetivo do JR vira λ/B | usar os **valores do artigo**; a tabela de hiperparâmetros diz que os valores em negrito correspondem à Tab. CIFAR-10 | acurácia limpa: IR ≈ 92,76% e SAM&IR ≈ 92,72% (bem abaixo do ST), o que é sensível a λ; checar no fim do notebook 03 |
| **D4** | Passo do PGD para ε = 4 e 16. O `new_attack.sh` só tem ε = 8 (passo 2/255, 20 passos) | **resolvida com evidência (01/10/2026)**: a ablação 2b no VGG16 deu erro médio de 2,26 p.p. com passo fixo de 2/255 contra 3,55 p.p. com ε/4. O padrão passou a ser **2/255** (`T.PGD_STEP = 2`). A 1ª rodada completa (03/10/2026) usou ε/4 e fica relatada como está (seção 8) | a etapa 4 do notebook único mostra o erro médio vs. artigo das duas regras, por alvo |
| **D5** | Definição da ASR sem alvo. O `forge_attack.py` calcula `1 − acc(alvo, x_adv)` **sobre o teste inteiro**, contando como sucesso imagens que o alvo já erra sem ataque (~5%) | reportar as duas: `asr_paper` (a do código, para comparar) e `asr_cond` (só onde o alvo acerta no limpo) | — |
| **D6** | Suavidade: (a) o artigo diz "autovalor dominante", o README diz `which='LM'` (maior módulo) e o notebook oficial usa `'LA'` (maior algébrico); (b) quantas amostras; (c) no texto, menor σ = mais suave, mas a tabela de correlação dá r(MS, ASR) **positivo**, então alguma transformação de sinal foi aplicada | (a) para redes ReLU a Hessiana na entrada é J^T(diag(p) − pp^T)J, que é PSD, então LA = LM (vale para os 5 modelos da reprodução, mas **não para ViT**, na extensão); (b) N = 1000 imagens fixas do teste (ver D14); (c) usar `−log σ` e reportar também Spearman | checagem Lanczos oficial × iteração de potência no notebook 05 |
| D7 | Seed dos alvos: o comentário no `train.py` diz 12; o `forge_attack.py` carrega `seed-40` | 40 | — |
| D8 | Seeds dos substitutos não informadas | 0, 1, 2 | — |
| D9 | Weight decay não aparece na tabela de hiperparâmetros | padrão do código (1e-4) | — |
| D10 | A regressão OLS do artigo usa **todos** os substitutos da grade de hiperparâmetros (5 valores × vários mecanismos × 3 seeds, dezenas de modelos). Com ~20 modelos, o R² fica instável | reportar R² ajustado e **não** tratar a divergência de R² como falha se n < 15. Se sobrar orçamento, um "nível 4" com varredura barata de 1 seed (ρ do SAM, p do MU, ε do AT) aumenta o n | — |
| D11 | Qual checkpoint usar: o código salva `best-clean-eval`, escolhido **no conjunto de teste** (vazamento), e `model-fin` | `model-fin`, que também é o que o `forge_attack.py` carrega | — |
| D12 | Receita dos alvos não descrita | a mesma do ST (SGD, cosseno, 200 épocas) | — |
| D13 | O warm-up do código dá LR = 0 na época 0 | manter (é o comportamento do código original) | — |
| **D14** | Em que amostras medir MS e GS. O texto das Def. 1–2 fala em amostrar do conjunto de treino S; o **notebook oficial** `model_smoothness_imagentte.ipynb` mede em 100 imagens do **teste** (`imagenette/test-val`), batch 1, `which='LA'` | **teste** (revisado em 05/10/2026). Tentamos o treino na rodada 2: o MS do ST caiu de ~300 para ~1 (mediana ~0,03), porque o modelo tem perda ≈ 0 nas imagens de treino e a Hessiana da CE quase zera. A medida degenera e deixa de separar as receitas. Seguimos o código, que é o que gerou os números do artigo. Os valores do treino ficam em `ms_/gs_cifar10_train.csv` só como registro. Usamos 1000 imagens em vez de 100 (menos ruído) | MS/GS não dependem do passo do PGD, então os arquivos `ms_/gs_cifar10_test.csv` da 1ª rodada continuam válidos |
| **D15** | Como agregar a Def. 3 (transferibilidade). Ela é um indicador **por instância**: sucesso só se substituto e alvo acertam o limpo e **os dois** erram o adversarial (com alvo: os dois dão a classe-alvo) | `asr_def3` = fração de sucessos **entre as amostras em que os dois acertam o limpo**. É reportada ao lado da `asr_paper`, que continua sendo a métrica principal porque é a do código oficial e a das tabelas | — |
| **D16** | Fórmulas de IR e JR no artigo vs. no código (`train.py`, `--reg` usa `CrossEntropyLoss(reduction='sum')`). **IR**: o artigo usa a média por amostra de ℓᵢ + λ‖∇ₓℓᵢ‖; o código soma a CE no lote, soma λ·‖∇ₓ(Σℓᵢ)‖₂ (uma norma do **lote inteiro**, √Σ‖gᵢ‖²) e divide tudo por B. Com normas parecidas entre amostras, o λ efetivo fica ≈ λ/√B (0,5/√128 ≈ 0,044). **JR**: o artigo usa ‖∇ₓf(xᵢ)‖_F (sem quadrado); o `JacobianReg` (facebookresearch) devolve ½·média no lote da norma de Frobenius **ao quadrado**, estimada com 1 projeção aleatória, e o código ainda divide por B: λ efetivo = λ/(2B) sobre ‖J‖²_F | **manter o código oficial**. É o que gerou os números do artigo, e a acurácia limpa de IR (93,15%) e JR (94,45%) bate com o apêndice (92,76% e 94,46%). As diferenças ficam declaradas | — |
| **D17** | MixUp do código (`utils/data.py`, `MixUp(num_mix=2)`): cada imagem passa por **duas** tentativas de mistura, cada uma com probabilidade p e λ ~ Beta(1, 1). Com p = 0,9, ~81% das imagens são misturadas duas vezes. O artigo descreve o MixUp padrão (uma mistura) | **manter o código oficial** (acurácia limpa 95,89–96,02% vs. 96,13% no apêndice) e declarar | — |

---

## 3. Problemas práticos do Colab

| # | Problema | Mitigação nos notebooks |
|---|---|---|
| C1 | Sessões caem: ~12 h no plano gratuito, inatividade, falta de GPU | checkpoint no Drive a cada 5 épocas e retomada automática; basta rodar a célula de novo. **Não mude `--epoch` entre retomadas**: o LR restaurado segue a agenda original |
| C2 | Drive lento para escrita frequente | treino grava em `/content/runs` (disco local); só o checkpoint periódico e o modelo final vão para o Drive |
| C3 | Cota de 15 GB do Drive gratuito | `ckpt-last.pt` é apagado quando o treino termina; os exemplos adversariais vão em `.npz` comprimido (uint8). Estimativa: ~2 GB de modelos e ~2–3 GB de exemplos adversariais |
| C4 | GPU varia (T4, L4, A100) e isso muda a métrica "GPU-hora" | o nome da GPU é gravado por modelo; compare custos relativos (razão ao ST na mesma GPU), não horas absolutas |
| C5 | Três contas, três Drives | pasta compartilhada + "Adicionar atalho ao Drive"; `LOCK.json` com dono e horário evita treino duplicado; uma trava sem atualização por 3 h é tratada como abandonada |
| C6 | Nome de pacote duplicado: `TransferAttack/models` (ViT, 224 px) e `CIFAR_Train/models` (32 px) | `setup_repo()` põe `CIFAR_Train` na frente do `sys.path` e `load_model()` confere qual pacote foi importado (erro encontrado e corrigido no teste local) |
| C7 | Versões de biblioteca mudam | commit do repositório fixado; `torchattacks==3.5.1` fixado; o patch falha se algum trecho não casar exatamente uma vez |
| C8 | Determinismo | `cudnn.deterministic = True` (código oficial); mesmo assim, execuções em GPUs diferentes não são bit a bit iguais. Por isso usamos 3 seeds e comparamos médias ± desvio |

---

## 4. Orçamento

A **estimativa de ordem de grandeza** abaixo é nossa e ainda não foi medida; o notebook 00 mede na GPU real e recalcula.
Numa T4, uma ResNet-18 no CIFAR-10 leva algo como 1–2 h por 200 épocas. O custo relativo das receitas:

| Receita | Custo relativo (por construção do algoritmo) |
|---|---|
| ST, MU | 1× |
| SAM | ~2× (duas passadas por iteração) |
| IR, JR | ~2–3× (*double backprop*) |
| SAM&IR, SAM&JR | ~4–6× |
| AT (PGD-10) | ~11× (10 passos de ataque + 1 de treino) |
| Alvos ResNet-50 / DenseNet121 / InceptionV3 | vários × ResNet-18 |

O **AT com 3 seeds é o item mais caro**. Por isso ele está no nível 2 com 1 seed e só completa as seeds no nível 3.
Se não couber, registre como desvio da reprodução.

---

## 5. Validação local feita antes da entrega

Tudo abaixo foi rodado em **CPU com dados sintéticos**, num venv temporário no scratchpad, apagado em seguida. Nenhum treino real foi feito localmente.
- `patch_oficial.py` aplica os 14 trechos (em `train.py`, `models/__init__.py` e `utils/data.py`) no commit `6fed370`, é idempotente e o resultado compila.
- As 8 receitas (ST, SAM, MU, AT, IR, JR, SAM&IR, SAM&JR) completam 2 épocas sem erro.
- Agenda de LR com warm-up 1 e 3 épocas: `[0.0, 0.1, 0.05]`, como esperado.
- Retomada do SAM: retoma na época certa e o checkpoint contém os 62 buffers de momentum do `base_optimizer`.
- B6 confirmado: `RuntimeError: The size of tensor a (16) must match the size of tensor b (10)`.
- `pgd_official`: a perturbação respeita o L∞ exato (máximo = ε em 4 e 8). No ataque com alvo, a CE para o rótulo-alvo cai (2,48 → 2,39).
  A ASR com alvo baixa nesse teste vem do modelo sintético, que prevê quase sempre a mesma classe; não é defeito do ataque.
- `grad_similarity(m, m)` = 1,0000 em todas as amostras.
- `hessian_top_eig` (iteração de potência em lote) × Hessiana **densa** 3072×3072 calculada com autograd: coincide até ~1e-10.
  O menor autovalor denso ≈ −1e-10 confirma que a Hessiana na entrada de uma ResNet ReLU é PSD (D6: LA = LM).
- Conflito de nomes `models` (C6) encontrado neste teste e corrigido.
- **Teste de ponta a ponta (01/10/2026)**, em CPU, com as mesmas funções que os notebooks chamam:
  `train_run` (alvo VGG16 + ST, MixUp, SAM, SAM&JR) → `run_attacks` (PGD ε = 4, com e sem alvo) → `run_ms_gs` → `regression` → `compare_with_paper`.
  Rodou nos **dois domínios**: CIFAR-10 sintético e **PathMNIST real**, com 90 mil imagens de treino e 9 classes, incluindo o MixUp com 9 classes (E5). Terminou com código 0.
  Os números desse teste não significam nada (modelos com 2 iterações de treino); o objetivo era só exercitar o código.


---

## 6. Extensão médica (PathMNIST)

**Por que PathMNIST.** É o MedMNIST v2 (*Scientific Data* 2023, [PubMed 36658144](https://pubmed.ncbi.nlm.nih.gov/36658144/)), sob CC BY 4.0, instalável com `pip install medmnist`.
- 89.996 imagens de treino, 10.004 de validação e 7.180 de teste, com 9 classes.
- O teste vem de **outro centro clínico** (CRC-VAL-HE-7K), o que dá um teste natural de *domain shift*.
- Na versão 28×28 reamostrada para 32×32, **as arquiteturas e receitas oficiais rodam sem mudança**. No benchmark do MedMNIST v2, a ResNet-18 tem ACC de 0,907 a 28 px e 0,909 a 224 px, então a baixa resolução não custa desempenho.
- O custo por época é ~1,8× o do CIFAR-10.

**Literatura médica que motiva as hipóteses** (verificada no PubMed e nos repositórios):
- **Bortsova et al., *Med. Image Anal.* 2021** ([PMID 34246850](https://pubmed.ncbi.nlm.nih.gov/34246850/)): fatores do substituto (pré-treino, dados, arquitetura) mudam a transferência.
  O código é TF 1.4/Keras 2.2.4, sem licença; não roda no Colab atual, então serve **só como referência**.
- **Ghaffari Laleh et al., *Nat. Commun.* 2022** ([PMID 36175413](https://pubmed.ncbi.nlm.nih.gov/36175413/)): ViTs bem mais robustos que a ResNet-50 em patologia.
  O único ataque caixa-preta usado é o Square, que consulta o alvo; **não há ataque por transferência**. O texto não descreve o pré-treino; o README usa `pytorch_pretrained_vit`.

**Extensões ao código oficial** (em `patch_oficial.py`, versão `v2-pathmnist`; não são correções de bug):

| # | Mudança |
|---|---|
| E1 | `train.py` aceita `--dataset pathmnist` (choices, carregador, nome do projeto; sem isso cai no `assert` de tiny-imagenet) |
| E2 | mesma augmentation do CIFAR (flip + crop 32 com padding 4), para comparar domínios |
| E3 | normalização com média [0,7405, 0,5330, 0,7058] e desvio [0,1237, 0,1768, 0,1244], calculados por nós no treino 28 px |
| E4 | carregar `pathmnist32.npz` gerado por `tas_colab.setup_pathmnist()`; a avaliação por época usa o `test` (outro centro); `TAS_EVAL_SPLIT=val` troca |
| E5 | **o `num_class=10` fixo no MixUp/CutMix** viraria one-hot de 10 classes com 9 saídas. No original isso também está errado para o CIFAR-100. Agora depende do dataset |
| E6 | `get_arch` cria as arquiteturas 32×32 oficiais com 9 saídas |

**Cuidados.**
- A distribuição de classes do teste difere muito da do treino (ex.: classe 2 tem 339 imagens no teste e 10.360 no treino). Reporte também a acurácia balanceada.
- A ASR com alvo usa `y+1 mod 9`.
- Os nomes das execuções têm prefixo `path-`, então os resultados nunca se misturam com os do CIFAR.

---

## 7. Revisão completa do código (01/10/2026)

**Fidelidade ao protocolo oficial: confirmada no `new_attack.sh` e no `forge_attack.py`.**
- O PGD não usa início aleatório (nenhum dos 98 comandos usa `--pgd-random-start`).
- O ataque roda sempre no conjunto de teste (`--on-test-set`), com o checkpoint `model-fin`.
- Com alvo, o rótulo é `y+1 mod C`. O ruído é quantizado para inteiros 0–255 e a ASR é calculada sobre o teste inteiro.
- O treino segue o `train.py` oficial com as correções da seção 1.

**Bugs de coerência encontrados e corrigidos (eram meus, nos notebooks):**

| # | Problema | Efeito | Correção |
|---|---|---|---|
| R1 | `run_attacks` marcava como feito por (substituto, ε, modo), sem olhar o alvo | No notebook único, depois da etapa mínima (só VGG16), os substitutos ST/SAM/MixUp seed 0 **nunca seriam avaliados** nos outros 3 alvos, e a tabela final sairia incompleta | Pendências por (substituto, ε, modo, **alvo**). Alvos novos reaproveitam os exemplos adversariais já salvos, sem regerar |
| R2 | `run_ms_gs` gravava uma coluna fixa por alvo | Incluir alvos depois deixava o CSV com cabeçalhos inconsistentes, e a similaridade dos alvos novos nunca era calculada | Formato longo (`ms_*.csv` por substituto e `gs_*.csv` por par substituto-alvo), com cálculo incremental |
| R3 | `subprocess.run` sem capturar a saída | No Colab a célula ficava "muda" durante horas de treino | Saída transmitida para a célula, uma linha por época, com **tempo restante estimado** |
| R4 | O notebook único preparava o PathMNIST (206 MB) em toda sessão | Minutos perdidos a cada retomada | Só prepara quando a etapa está ligada; a versão 32×32 fica em cache no Drive |
| R5 | `queue_status` abria checkpoints de ~100 MB no Drive | Lento | Lê o `metrics.csv` |

**Acompanhamento (acrescentado):**
- O `train.py` grava `metrics.csv` no Drive **a cada época**: lr, acurácia e perda de treino e de teste, tempos. É a dica do enunciado da disciplina ("salve as métricas ao longo das épocas em csv").
- A linha de cada época mostra `epoca N/199`, acurácia de teste e de treino, lr, s/época e tempo restante.
- Ao fim de cada substituto, a acurácia limpa é comparada com o apêndice do artigo (alerta se |Δ| > 1,5 p.p.).
- `T.painel()` mostra tudo o que existe no Drive, e o notebook `07_painel_acompanhamento` roda em CPU numa segunda aba enquanto o treino usa a GPU.
- O patch subiu para `v3-monitor`. Num repositório com versão antiga, ele volta ao código original e reaplica. **Treinos em andamento retomam normalmente**, porque o formato do checkpoint não mudou.

**Validado em CPU (dados sintéticos):**
- O patch é reaplicado ao trocar de versão.
- O `metrics.csv` é gravado a cada época.
- Ao acrescentar o alvo ResNet-50, só as 4 combinações novas foram avaliadas, sem regerar o PGD; uma terceira chamada não fez nada.
- Suavidade e similaridade foram acrescentadas para o alvo novo.
- O painel e o status foram conferidos.


---

## 8. Resultados da 1ª rodada completa e escopo (03/10/2026)

Configuração: 4 alvos, 14 substitutos (níveis 1 e 2: ST, SAM e MixUp × 3 seeds; SAM&JR, IR, JR, SAM&IR e AT × 1 seed), passo do PGD = ε/4,
MS/GS em 1000 imagens do **teste**. Os resultados estão em `results/asr_cifar10_test.csv`, `ms_cifar10_test.csv` e `gs_cifar10_test.csv`.

**Critérios fixados antes de rodar:**

| Critério | Resultado |
|---|---|
| C1: ordem das receitas, Spearman ≥ 0,8 em cada (modo, ε, alvo) | **falhou**: 23 de 24 passam; a exceção é ResNet-50, com alvo, ε = 4 (0,79) |
| C2: \|Δ\| ≤ 5 p.p. em ε = 4 sem alvo, para ST, SAM e MixUp | **falhou**: ResNet-50 (ST +15,0; SAM +16,0), SAM no InceptionV3 (+8,5) e no DenseNet121 (+5,6). VGG16 e MixUp passam em todos os alvos |
| C3a: SAM > ST > MixUp | **passou** em todos os alvos, ε e modos |
| C3b: SAM&JR ≥ SAM | **passou** em todos |

**Diagnóstico do ResNet-50.** Para os mesmos substitutos, a similaridade de gradientes com o nosso ResNet-50 é bem maior do que com o VGG16
(SAM 0,29 vs. 0,17; SAM&JR 0,28 vs. 0,19; ST 0,20 vs. 0,14). O excesso de ASR aparece justamente nessas receitas (+11 a +16 p.p.);
em IR e SAM&IR, cuja GS é igual para os dois alvos (0,10–0,12), a ASR bate com o artigo (±1 p.p.). É o mecanismo que o próprio artigo propõe.
A explicação mais provável é que o nosso alvo ResNet-50 é mais parecido com a ResNet-18 do que o deles (a receita dos alvos não é descrita, D12).
Não temos a GS do ResNet-50 do artigo para confirmar.

**Validação das medidas.**
- Hessiana: a iteração de potência coincide com o Lanczos oficial (546,49 vs. 546,84; 0,0099 = 0,0099).
- GS de ST → VGG16 = 0,144 / 0,149 / 0,141 nas 3 seeds; o artigo dá 0,141.

**Regressão (Tab. VI).** r(GS, ASR) e r(suavidade, ASR) ficaram próximos do artigo nos 12 casos (ex.: ResNet-50 ε = 4: 0,94 / 0,40 vs. 0,91 / 0,54).
A relevância da GS cai com ε e a da suavidade sobe de ε = 4 para 8, como no artigo; de 8 para 16 a nossa fica estável, a do artigo continua subindo.
R²₁ entre 0,80 e 0,97 (ajustado 0,77–0,96), com 14 substitutos (D10).

**Mudanças para a rodada seguinte** (só ataques e métricas; nenhum treino): passo de 2/255 (D4), ASR da Def. 3 (D15),
colunas r(Acc), r(FP) e R²₂ da Tab. VI. As decisões D16 e D17 só documentam o código oficial, sem mudar nada.

**Escopo da reprodução (o que fica de fora).**
- Só o CIFAR-10. O ImageNette fica fora por custo.
- Só as receitas da Tab. CIFAR-10 em negrito (ST, SAM, MixUp τ = 5, AT ℓ2 0,03, IR, JR, SAM&IR, SAM&JR). As outras (CutMix, Cutout, label smoothing, ER e as varreduras de τ/ρ/ε) ficam fora; por isso a regressão usa bem menos substitutos que a do artigo (D10).
- Só PGD. O AutoAttack (Tab. XIII) e as seções de geração de exemplos e ensembles ficam fora.
- Os alvos são treinados por nós com a receita do ST (D12); os do artigo não estão disponíveis.

### Rodada 2 (05/10/2026): passo de 2/255, Def. 3 e MS/GS no treino

Mesmos 14 substitutos e 4 alvos; só ataques e métricas foram refeitos. Resultados em `asr_cifar10_test_passo2.csv`, `ms_/gs_cifar10_train.csv`.

| Critério | Rodada 1 (ε/4) | Rodada 2 (2/255) |
|---|---|---|
| C1 (Spearman ≥ 0,8) | 23 de 24 | **24 de 24 (passou)** |
| C2 (\|Δ\| ≤ 5 p.p., ε = 4, sem alvo) | falhou em 4 casos | falhou em 3: ResNet-50 ST +11,7 e SAM +12,6; InceptionV3 SAM +5,2 |
| C3a / C3b | passaram | passaram |
| Erro absoluto médio vs. artigo | 5,19 p.p. | **4,44 p.p.** (melhor nos 4 alvos: DenseNet 3,60 → 2,64; Inception 4,88 → 4,31; ResNet-50 8,65 → 7,74; VGG16 3,62 → 3,08) |

- **D4 confirmada na tabela completa.** O excesso do MixUp em ε = 16 (sem alvo) caiu de +12,5–24,8 p.p. para +3,6–16,1 p.p.
- **Desvios que sobram:** o alvo ResNet-50 (explicado pela GS, ver acima) e o AT, que fica 6–20 p.p. acima do artigo, sobretudo com alvo. O AT tem 1 seed, e o desvio do próprio artigo para ele é de 2–8 p.p.
- **Def. 3:** a ordem das receitas é a mesma da `asr_paper`; as conclusões não dependem da definição de ASR.
- **MS/GS no treino (descartado, D14):** o MS degenera (ST ≈ 1,07, medianas de 0,002–0,3). A ordem fica implausível: SAM&IR (2,5) aparece menos suave que o ST (1,07). No teste, SAM&IR é o mais suave (10) e o ST fica em ~318. A GS de ST → VGG16 no treino (0,116–0,121) se afasta do 0,141 do artigo; no teste ela bate (0,141–0,149). Isso é coerente com o notebook oficial, que mede no teste.

### Resultado final da reprodução (14/10/2026): 24 substitutos (8 receitas × 3 seeds), passo 2/255, MS/GS no teste

Fonte: `08_resumo_final_texto.ipynb`. Integridade: 24 substitutos e 4 alvos concluídos. `asr_cifar10_test_passo2.csv` tem 720 linhas (30 por substituto), sem duplicatas; MS/GS têm 24 e 96 linhas.
Acurácia limpa: as 24 ficam a até 0,72 p.p. do apêndice.

| Critério | Resultado |
|---|---|
| C1 (Spearman ≥ 0,8) | 22 de 24. As duas exceções são ResNet-50 com alvo, ε = 4 e 8 (≈ 0,79, no limite). Conta feita a partir da tabela arredondada a 0,1 |
| C2 (\|Δ\| ≤ 5 p.p., ε = 4, sem alvo) | falhou em 3 casos: ResNet-50 ST +11,7 e SAM +12,6; InceptionV3 SAM +5,2 |
| C3a SAM > ST > MixUp / C3b SAM&JR ≥ SAM | passaram nos 24 casos |
| Erro absoluto médio vs. artigo | 4,38 p.p. no total; 3,26 sem o ResNet-50. Por alvo: DenseNet 2,56, VGG16 2,94, Inception 4,28, ResNet-50 7,75 |
| Erro por receita | SAM&IR 1,05; IR 1,74; SAM&JR 3,68; MixUp 4,26; JR 4,45; ST 5,04; SAM 5,26; **AT 9,58** |

- **Viés:** 145 dos 192 Δ são positivos. Os nossos ataques transferem um pouco mais que os do artigo, concentrado no ResNet-50 (GS maior, ver diagnóstico) e no AT.
- **AT:** com 3 seeds o desvio continua (+7 a +21 p.p. com alvo), e o desvio entre as nossas seeds é pequeno (0,3–1,0). O desvio é **sistemático, não ruído**. Hipótese em aberto: a interpretação do ε do AT (D1: ℓ2 = 0,03 no espaço [0, 1]); o desvio do próprio artigo para o AT é grande (2–8 p.p.). Não resolvido.
- **MixUp em ε = 16:** continua +3,6 a +16 p.p. acima do artigo.
- **Def. 3:** a ordem das receitas é a mesma da `asr_paper`.

**Tab. VI (sem alvo, 24 substitutos)** — a afirmação estatística central se reproduz:
- R²₁ (MS + GS): 0,75–0,94, contra 0,77–0,92 no artigo. A maior diferença é ResNet-50 ε = 16 (0,78 vs. 0,88).
- r(GS, ASR) cai com ε nos 4 alvos, como no artigo (ex.: ResNet-50 0,88 → 0,64 → 0,60; artigo 0,91 → 0,84 → 0,76).
- r(suavidade, ASR) sobe de ε = 4 para 8 nos 4 alvos e fica estável de 8 para 16. Em ε = 4 fica abaixo do artigo (0,25–0,28 vs. 0,42–0,54), exceto no VGG16 (0,62 vs. 0,61).
- r(FP, ASR) é fraco (−0,21 a 0,18), como no artigo.
- **r(Acc, ASR) diverge:** −0,46 a −0,53 em ε = 8 e 16, contra −0,26 a +0,13 no artigo. Por isso R²₂ (0,91–0,98) fica bem acima de R²₁. Interpretação: com só 8 receitas, a acurácia limpa fica confundida com a receita (IR/SAM&IR têm a menor acurácia e ASR alta; MixUp, a maior acurácia e a menor ASR). O artigo tem dezenas de modelos e não sofre esse efeito (D10).

### Investigação do desvio do AT (14/10/2026)

Pergunta: o excesso de ASR do AT (+7 a +21 p.p., seeds estáveis) vem de uma interpretação errada do ε?

| Verificação | Resultado |
|---|---|
| Treino do AT no código oficial (`train.py`, igual nos commits 261a982 e 6fed370) | `torchattacks.PGDL2(model=wrap_model, eps=args.pgd_radius, alpha=args.pgd_step_size, ...)`: ε ℓ2 **no espaço [0, 1]**, antes da normalização (que está dentro do `WrapModel`); `model.eval()` durante o ataque. **Igual ao nosso** |
| Grade do artigo (Tab. de hiperparâmetros) | ε ∈ {0,01, **0,03**, 0,05, 0,1, 0,2, 0,5, 1}, 10 passos de 0,25ε → 0,03 e 0,0075. **Igual ao nosso** |
| Ataque sobre o AT (`new_attack.sh`) | mesmo comando dos outros substitutos (ε = 8, 20 × 2/255) sobre `resnet18-adv-0.03/model-fin`. **Igual ao nosso** |
| `--no-robust-eval` (acrescentado por nós) | o `robust_evaluate` oficial é só avaliação (`model.eval()`, `no_grad`), sem atualizar pesos nem BatchNorm. **Sem efeito no modelo** |
| Geometria do substituto | GS(AT → VGG16) = 0,137, contra 0,139 no artigo (Tab. VII); ST → VGG16 = 0,145 vs. 0,141. **Bate** |
| Versão do torchattacks (não fixada pelos autores) | Achado: no `PGDL2` até a v3.2.6 o início aleatório é calculado mas **nunca somado** à imagem (não faz nada). Corrigido na v3.3.0 (out/2022). Nós usamos a 3.5.1. Se os autores usaram ≤ 3.2.x, o AT deles treinou sem início aleatório |

**Conclusão:** o ε está correto; não é a causa. A única diferença de implementação encontrada é o início aleatório do torchattacks antigo. Com ε = 0,03 (bola minúscula) e 10 passos que chegam à borda, o efeito esperado é pequeno, então provavelmente não explica +7–21 p.p. O desvio do AT fica **registrado como não explicado**. O desvio do próprio artigo para o AT é alto (2–8 p.p. entre seeds, contra 0,3–1,0 nas nossas), o que sugere algo não documentado na execução deles. Teste possível (não feito): treinar 1 seed do AT sem `--pgd-random-start` (~2,2 GPU-h).

**Teste preparado (`09_teste_at_sem_inicio_aleatorio.ipynb`).** Treina o AT ε = 0,03, seed 0, **sem** `--pgd-random-start`, e o ataca com o protocolo principal. A regra de decisão foi fixada antes de rodar (EXPLICA / DESCARTADA / PARCIAL; ver o topo do notebook). O modelo usa o prefixo `abl-` (domínio `cifar10_abl` em `tas_colab.DATASETS`), e os resultados vão para `*_abl.csv`. Assim a ablação fica fora das tabelas e regressões principais. **Use só notebooks regerados depois disto:** um `tas_colab.py` antigo não conhece o prefixo `abl-` e trataria a ablação como um 25º substituto.

**Resultado do teste (14/10/2026): hipótese DESCARTADA** pela regra fixada antes de rodar.
- AT sem início aleatório (`abl-AT_l2_0.03_norand-s0`): acurácia limpa 94,77%, contra 94,63–94,69% nas nossas 3 seeds.
- Erro médio contra o artigo: 9,23 p.p. no AT novo, contra 9,59 no nosso AT. Viés: +9,23 contra +9,59.
- Mudança média em relação ao nosso AT: −0,37 p.p. A maior em módulo é −1,26, dentro da faixa de ruído de ±2 p.p.
- Ficou mais perto do artigo em 19 de 24 células, mas sempre por menos de 1,3 p.p.
- FP (ASR white-box) igual (ex.: 86,4 vs. 87,3 em ε = 4 sem alvo).
- MS = 53,9, contra 31–51 nas seeds. GS → VGG16 = 0,135, contra 0,137 (artigo 0,139).
- **Conclusão:** o início aleatório do torchattacks antigo não explica o desvio do AT. Junto com a verificação do ε, da receita, do ataque e do checkpoint, o desvio do AT fica registrado como **limitação não explicada** da reprodução. Ele não depende de nada que consigamos identificar no código ou no artigo. Candidatos não testáveis com o material publicado: versões de PyTorch/cuDNN e detalhes não documentados das execuções dos autores (o desvio entre seeds deles para o AT é 3–10× o nosso).

## 9. Extensão, Fases 0 e 1 (preparado em 14/10/2026)

Plano e custos em `extension_plan.md`; notebook `10_extensao_fase0_fase1.ipynb`. O que a extensão **acrescenta** ao código oficial (não são correções, por isso usam o prefixo X):

| Id | O quê | Onde | Por quê |
|---|---|---|---|
| **X1** | Quatro arquiteturas novas para 32 px, treinadas do zero e sem dropout/drop-path: `vit_s4_*` (ViT-S, patch 4, 21,3M), `swin_t2_tf` (Swin-T, patch 2, janela 4, 27,5M) e `convnext_n2_tf` (ConvNeXt-Nano, stem de passo 2, 15,0M) | `src/tas_transformers.py`, copiado pelo patch para `CIFAR_Train/models/` | o `train.py` e o `load_model` oficiais acham o modelo pelo nome. O sufixo (`_tf` ou `_cnn`) só dá a cada alvo um diretório próprio; a arquitetura é a mesma para o mesmo prefixo. Sem regularização na arquitetura, para não misturar arquitetura com receita (H2) |
| **X2** | `--randaug`: RandAugment(2, 9) depois de crop + flip, só no treino | `train.py` + `utils/generic.py` | é parte da receita de transformer. O `get_transforms` oficial não recebe `args`, então o aviso vai por variável de ambiente |
| **X3** | `--tf32`: TF32 nas matmuls | `train.py` | as convoluções já usam TF32 por padrão no PyTorch (os ResNets da reprodução treinaram assim). No ViT o custo é dominado por matmuls em FP32 puro. Só nos modelos novos; a análise (MS, GS, ataques) continua em FP32 |
| — | Atenção "fundida" (SDPA) desligada no ViT e no Swin | `tas_transformers.py` | não tem derivada segunda, e o MS e a IR/JR precisam de duplo backward. A conta é a mesma. Fica desligada no treino e na análise, para o modelo ser idêntico nas duas fases |

**Receitas dos alvos novos** (`tas_colab.TF_RECIPES`). Batch 128, 200 épocas, cosseno com 10 de warm-up, como no artigo; os argumentos vêm depois do `COMMON` e sobrepõem `--optim`/`--lr`.
- `tf`: AdamW, lr 5e-4, weight decay 0,05, RandAugment + MixUp p = 0,5.
  - lr 5e-4 e não 1e-3: com batch 128, 12 blocos e sem *gradient clipping* (o `--clip` oficial é declarado e nunca usado), 1e-3 arrisca divergir.
  - Sem label smoothing: o `LabelSmoothingLoss` oficial não aceita o rótulo suave do MixUp.
- `cnn_adamw`: a receita do artigo (só crop + flip), trocando apenas o otimizador, porque o ViT não treina com SGD lr 0,1.

**Isolamento.** A ASR dos alvos novos vai para `asr_cifar10_test_passo2_tf.csv`; os exemplos adversariais são os mesmos de `advs/cifar10_test_passo2/`, então não há PGD novo. A GS dos pares novos entra em `gs_cifar10_test.csv`, só como linhas a mais, e as regressões da reprodução só usam os alvos da ASR principal. O MS dos 24 substitutos é reaproveitado.

**Regra da H1 (fixada antes de rodar).** Nas 9 células sem alvo (ViT+tf, ViT+CNN, Swin+tf × ε ∈ {4, 8, 16}), com os 24 substitutos:
- APOIADA se a mediana de R²₁ ≥ 0,75 e nenhuma célula < 0,60;
- REFUTADA se a mediana < 0,50;
- INCONCLUSIVA nos demais casos.
O modo com alvo e o ConvNeXt (controle arquitetura × receita) ficam fora da regra.

**D6 no ViT.** A Hessiana na entrada não precisa ser PSD: quando o autovalor de maior módulo é negativo, LA < LM. Isso apareceu no teste local, com pesos aleatórios, em 2 de 5 amostras (7–8%). O notebook 10 compara LA, LM e a iteração de potência em 20 amostras no `vit_s4_tf`. Como o MS entra na regressão como média, a regra é: se as médias de LA e LM diferirem ≤ 5%, a iteração de potência serve; senão, a escolha é feita antes da Fase 2. A versão inicial da regra usava a mediana por amostra, que dava "serve" mesmo com 2 de 5 amostras divergindo, e foi trocada antes de qualquer execução real.

**Validação local (CPU, 14/10/2026).**
- O `train.py` oficial com o patch v5 rodou 2 épocas com as 4 arquiteturas novas × {`tf`, `cnn_adamw`, SAM sobre AdamW, MixUp 0,9}, e com o ResNet-18 ST. O checkpoint confirma AdamW (wd 0,05) e SAM com ρ = 0,1. RandAugment aparece só no treino.
- O notebook 10 rodou de ponta a ponta em CPU (15/10/2026), com Drive falso, 24 substitutos e alvos com pesos aleatórios e os exemplos adversariais já salvos:
  - o benchmark rodou o `train.py` real nas 7 configurações e, na segunda execução, saiu do cache;
  - a trava disparou (em CPU tudo fica caro e nada aprende) e liberou com `CONFIRMAR_ACIMA_DO_LIMITE`;
  - o treino retomável respondeu "já concluído";
  - a ASR nos 4 alvos novos não precisou de PGD novo, e a GS foi calculada;
  - LA × LM rodaram com o Lanczos oficial, e a iteração de potência coincide com o LM;
  - o relatório e o veredito saíram e foram salvos em `results/fase1_relatorio.txt`;
  - o CSV principal ficou intocado (720 linhas, só os alvos CNN).
- Dois ajustes saíram desse teste:
  - o benchmark passou a usar 4 épocas curtas, porque uma pausa da máquina numa única avaliação inflava a projeção 6×;
  - a regra LA × LM passou a usar as médias de 20 amostras.
- Limitação do teste: o Lanczos oficial cria tensores em `cuda` direto no código, então em CPU foi preciso um ajuste só no teste. No Colab ele roda como está.
- **Use só notebooks regerados depois disto:** um `tas_colab.py` antigo não conhece os modelos novos nem o `out=` do `run_attacks`.

### Resultado das Fases 0 e 1 (15/10/2026, A100 80 GB)

**Custo.** Fase 0: 0,09 h. Treino dos 4 alvos: 4,03 GPU-h, contra 4,3 projetados (fator de calibração 0,94). Ataques e GS: ~25 min. Total ≈ 4,6 GPU-h, ou ~50–60 unidades.

**Acurácia limpa dos alvos novos:**
- ViT+tf: 92,20%.
- Swin+tf: 91,98%.
- ViT+CNN: 85,86%. Sobreajusta: treino chega a 100%.
- **ConvNeXt+tf: 82,83%, abaixo da faixa esperada (92–95%).** Treino e teste ficam iguais (~83%), o que indica subajuste com essa receita.

**H1 (regra pré-registrada): APOIADA.**
- Sem alvo: mediana de R²₁ 0,871, mínimo 0,717 (Swin, ε = 16). Nos alvos CNN da reprodução: 0,881 e 0,750. No artigo: 0,77–0,92.
- Com alvo (fora da regra): mediana 0,902, mínimo 0,862.

**Ressalvas que acompanham o veredito:**
1. **O mecanismo muda.**
   - Nos alvos treinados com a receita de transformer (ViT+tf, Swin+tf), r(GS) ≈ 0 (de −0,20 a 0,22). O R² vem quase só da suavidade: r(smooth) de 0,85 a 0,98.
   - Em ViT+CNN e ConvNeXt+tf, os dois fatores contam: r(GS) de 0,89 a 0,95.
   - Nos alvos CNN da reprodução acontece o contrário: a GS domina (0,48–0,88) e a suavidade pesa menos (0,25–0,72).
   - Causa provável: os substitutos MixUp têm a **maior** GS com os alvos treinados com MixUp (0,064 com ViT+tf, 0,074 com Swin+tf; 0,010 com ViT+CNN), mas a **menor** ASR. Nesses alvos a GS mede o alinhamento de receita, não a transferência. Isso é relevante para a H2.
2. **Lacuna entre famílias.** A `asr_paper` inclui os erros que o alvo já comete no limpo. Descontando esse piso (aproximação pela `asr_cond`), ε = 4 sem alvo fica: CNN ~61%, Swin+tf ~25%, ViT+tf ~13%, ViT+CNN ~10%, ConvNeXt+tf ~6%. O R² não muda com o desconto, porque sem alvo a `asr_paper` é aproximadamente uma função afim da `asr_cond` em cada alvo.
3. **O controle ConvNeXt é inconclusivo**, por dois confundidores: ele subajustou (82,8%), e o próprio ConvNeXt é uma CNN "modernizada" (stem em patches, LayerNorm, GELU, kernel 7×7). Mantendo a arquitetura fixa, a receita do alvo muda pouco no ViT (ViT+tf ≈ ViT+CNN). Separar arquitetura de receita pede um alvo CNN clássico com a receita de transformer.
4. **n efetivo pequeno.** São 24 substitutos, mas 8 receitas × 3 seeds quase idênticas, então o n efetivo fica perto de 8. Isso vale igualmente para o artigo e para a reprodução.
5. **Ranking dos substitutos.**
   - Contra transformers, os melhores são os de regularização do gradiente de entrada (SAM_IR > IR), que são os mais suaves.
   - Contra CNNs, os melhores são SAM_JR e SAM.
   - A ordem SAM > ST > MixUp vale nos 8 alvos (no ConvNeXt, ST e MixUp ficam praticamente no piso).

**D6 no ViT: LA e LM DIFEREM.**
- A diferença entre as médias é de 13%, com 4 de 20 amostras acima de 5%. Quem puxa a média é uma amostra: LM 430,7 contra LA 89,6.
- A iteração de potência coincide com o LM em 18 de 20 amostras. Numa (a 14) ela não convergiu: 5,8 contra 13,2.
- Antes da Fase 2 é preciso decidir a definição do MS para substitutos ViT e melhorar a convergência.

**Cosmético.** Na saída das células 11–13 cada linha aparece duas vezes. Os CSVs são deduplicados por chave, então os resultados no Drive não são afetados.

**Robustez da H1, post hoc (notebook 11, 15/10/2026).** Não substitui a regra pré-registrada.
- **R² com um fator só:**
  - nos alvos CNN em ε = 4, a GS sozinha dá 0,66–0,78 e a suavidade sozinha 0,06–0,38;
  - no ViT+tf e no Swin+tf, a suavidade sozinha dá 0,72–0,95 e a GS sozinha ≤ 0,04;
  - isso confirma a inversão dos fatores.
- **R²₁ nas médias das 8 receitas (n = 8):** praticamente igual (mediana 0,877 na H1). As seeds não inflam o ajuste.
- **Q² deixando uma receita de fora:**
  - bom em ViT+CNN e ConvNeXt+tf (0,78–0,96) e nos alvos CNN em ε = 4 (0,52–0,81);
  - ruim nos alvos CNN em ε = 16 (−0,45 a 0,25), no Swin+tf (todos os ε) e no ViT+tf com ε ≥ 8 (−1,26 a −0,03);
  - mediana nas 9 células da H1: −0,03.
- **Leitura:** o modelo de dois fatores descreve as receitas observadas, mas não prevê com segurança uma receita nova. Isso vale também para a reprodução do artigo, que só reporta R² dentro da amostra. O veredito pré-registrado (APOIADA) se mantém com essa ressalva, registrada no Draft 1.

## 10. Entrega do Draft 1 em Word + notebook completo (19/10/2026)
- **`src/relatorio_word.py`** gera `figuras/Draft1_relatorio_completo.docx` no Drive (python-docx): solução proposta,
  metodologia detalhada (8 arquiteturas com texto + tabela de blocos extraída dos próprios modelos por hooks num lote
  1×3×32×32: kernel/passo, filtros, ramos, formato de saída, parâmetros), receitas/hiperparâmetros, ataque, métricas,
  correções B1–B8, resultados (fig2–fig10 + diagramas), tabelas completas de ASR em paisagem, discussão, referências,
  **Anexo A: memorial de dúvidas** (18 itens + 6 perguntas ao professor) e Anexo B: notebooks. Números todos dos CSV/JSON.
- **Notebook 12** (`12_draft1_notebook_completo.ipynb`): REPRODUCAO_TUDO_EM_UM (sem PathMNIST) + 09 + 10 + 11 + Word, em
  **modo só-leitura** (`TAS_SOMENTE_LEITURA=1` → `T.SOMENTE_LEITURA`): `train_run` não treina o que falta, `bench_train`
  devolve o benchmark salvo de qualquer GPU; ataques/MS/GS já seguem o cache. Roda de verdade só as checagens rápidas e os
  Lanczos. T4, ~20–40 min.
- **Achado da extração (X4):** o ConvNeXt-Nano/2 do timm com stem de passo 2 reduz a resolução também no 1º estágio
  (32→16→8→4→2→1); os 10 últimos blocos (96% dos parâmetros) operam em mapas 2×2 e 1×1, menores que o kernel 7×7.
  Causa provável do subajuste (82,8%). Correção candidata: stem de passo 1 (ou alvo de controle ResNet-50 + receita tf).
- Teste local (venv temporário, Drive falso sintético, repositório oficial corrigido): gerou o .docx sem erros; venv e
  dados apagados depois.

## 11. Draft 2: Fase 2, controles e análise qualitativa (regras fixadas em 06/11/2026, ANTES de rodar)
Pedido do professor: evolução dos resultados, figuras melhores, discussões, análise qualitativa e quantitativa.
Notebook `13_draft2_fase2_e_analises.ipynb`; código em `tas_colab.py` (bloco "Fase 2" e "Regras do Draft 2") e
`draft2_analises.py`. Custo previsto: ~13–14 GPU-h de treino + ~2 GPU-h de análises (~175–210 unidades A100).

**Decisão D6 (suavidade no ViT): MS = autovalor de maior MÓDULO (LM).** É a definição do README oficial, é o que a
iteração de potência calcula e coincide com o LA nas CNNs (Hessiana PSD). No ViT a iteração passa de 50 para 100 passos
(`MS_ITERS_VIT`) e o CSV registra a fração de amostras que convergiram (`ms_conv`, variação relativa ≤ 1e-3 no último
passo). O LA entra como análise de sensibilidade (Lanczos oficial, 20 amostras do ViT ST seed 0).

**Fase 2 (prefixo `f2-`, fora das tabelas da reprodução):** ViT-S/4 × {ST, SAM ρ 0,1, MixUp p 0,9} × seeds 0–2 com a
receita do artigo trocando só o otimizador (AdamW lr 5e-4, wd 0,05; o ViT não treina com SGD 0,1); controle ResNet-18 ST
com AdamW (seed 0). SAM com base AdamW conferido no código oficial (`get_optim`). **Controle de alvo:** `resnet50_tf` =
ResNet-50 do repositório com a receita de transformer. Teste local (CPU, dados sintéticos, train.py oficial corrigido):
as 5 configurações rodam; o SAM envolve o AdamW; `resnet50_tf` tem os mesmos 23,5 M parâmetros do `resnet50`.

**Regras pré-registradas** (texto completo em `tas_colab.py`):
- **H2** (receita no substituto ViT; sem alvo; ASR média nos 4 alvos CNN; ruído = máx(2 p.p., 2 × desvio entre seeds)):
  H2a SAM: MS(SAM) < MS(ST) e ASR(SAM) − ASR(ST) > ruído em ≥ 2 dos 3 ε; H2b MixUp: GS(MU) < GS(ST) e ASR(ST) − ASR(MU) >
  ruído em ≥ 2 dos 3 ε. APOIADA se H2a e H2b; REFUTADA se nenhuma e ao menos uma com sinal oposto; PARCIAL nos demais.
- **H1 ViT→CNN:** regressão conjunta 24 CNN + 9 ViT por alvo CNN e ε (12 células, sem alvo): APOIADA se mediana de
  R²₁ ≥ 0,75 e nenhuma < 0,60; REFUTADA se mediana < 0,50. Relatados junto: ganho de R² ao incluir a família (> 0,05 =
  os dois fatores não bastam) e Q² deixando uma receita de fora.
- **Controle arquitetura × receita** (ASR condicional, ε 4, sem alvo, 24 substitutos CNN): ARQUITETURA domina se
  |R50+tf − R50| < 1/3 de |R50 − ViT+tf|; RECEITA domina se |R50+tf − ViT+tf| < 1/3 da mesma lacuna; MISTO nos demais.

**Análises novas (exploratórias, rotuladas como tal no texto):**
- MI-FGSM (μ = 1) e DI-FGSM (input diversity 28–32 px, p 0,5), sem alvo, 20 × 2/255: o achado vale além do PGD?
- Espectro radial das perturbações PGD salvas e fração de energia em baixa frequência (raio ≤ 4 e ≤ 8).
- **GS por banda de frequência** (gradientes com passa-baixa de raio 2, 4, 8, 16 e sem filtro): candidata a
  contribuição metodológica (sugestão da Prof. Teresa: "contribuição metodológica original"). Hipótese: o componente de
  baixa frequência do gradiente é o que transfere entre famílias, e uma GS restrita a ele volta a explicar a ASR nos
  transformers. Protocolo para não superajustar: o raio é escolhido no alvo ViT+tf e avaliado nos demais alvos
  transformer e nos substitutos ViT da Fase 2, que não participam da escolha.
- Análise qualitativa: mapas de saliência e perturbações das mesmas imagens (classes distintas, acertadas por todos os
  modelos) em substitutos CNN, ViT e alvos; predição dos alvos sobre cada perturbação.

## 12. Resultados do Draft 2 (notebook 13 rodado em 18/11/2026; análise e texto em 18/11/2026)
Treino: ViT ST 85,69 ± 0,27%, ViT SAM 85,72 ± 0,46%, ViT MixUp 89,69 ± 0,22%, ResNet-18 AdamW 94,38%, ResNet-50+tf
96,40% (ResNet-50 original 95,29%); 14,7 GPU-h (A100 e uma sessão em L4). D6: potência 747,5 × Lanczos LM 747,2 × LA 659
(11,8%); 0/20 amostras com a potência a > 5% do LM; ms_conv 0,94–0,99 nos ViT.

**Vereditos (regras da seção 11):**
- **H2: PARCIAL.** SAM mais suave (MS 109 × 242), mas ASR nos alvos CNN só +0,1 / +1,3 / +2,8 p.p. (ruído 2,0 / 2,0 / 2,2):
  H2a não vale. MixUp: GS menor (0,018 × 0,024) e ASR menor (2,1 e 4,4 p.p. em ε 8 e 16): H2b vale.
- **H1 ViT→CNN (33 substitutos, como pré-registrado): APOIADA**, mediana R²₁ 0,897, mínimo 0,773; ganho mediano da
  família +0,071 (> 0,05: os dois fatores não bastam), até 0,195; Q² mediano 0,81. O notebook 13 rodou com 34 (incluiu o
  ResNet-18 AdamW): 0,851 / 0,713, mesmo veredito. Ambos relatados.
- **Controle: MISTO.** ASR condicional ε 4 (24 CNN): ResNet-50 66,8%, ResNet-50+tf 37,7%, ViT+tf 13,3%: a receita do alvo
  responde por 54% da lacuna. Revisa o Draft 1 ("arquitetura pesa mais que a receita").
- Erro meu corrigido antes de reportar: o recálculo do controle em `figuras_draft2` misturava os substitutos ViT na média
  (dava "RECEITA domina"); `controle_report` agora recebe `subs` (os 24 CNN, como na regra).

**Achados novos:** (1) a falha da GS segue a receita do alvo, não a família: com o ResNet-50+tf os substitutos MixUp têm a
maior GS (0,146 × 0,024 do ST) e r(GS, ASR) = −0,59; no ViT+CNN a GS explica 0,89–0,90. (2) Inversão robusta a MI/DI-FGSM e
com IC por bootstrap (ViT+tf, suavidade 0,95 [0,80; 0,99]); IC de um fator nos alvos CNN largos. (3) Assimetria: ViT→CNN
6–9% em ε 4. (4) Frequência: LFR4 vai de 0,08 (ST) a 0,20 (SAM&IR), r = 0,89 com −log MS, r = 0,89 com a ASR no ViT+tf e
0,29–0,42 nas CNNs; ordena as receitas ViT fora da amostra. (5) GS por banda (candidata metodológica): resultado
NEGATIVO nos alvos "tf" (ViT+tf 0,13→0,26, Swin 0,06, R50+tf −0,54); ajuda nos alvos CNN. Nova direção de contribuição:
LFR como preditor sem consultar o alvo (exploratória; Q² 0,68 × 0,79 da suavidade no ViT+tf).

Texto: `report/draft2.tex` (6 p., 11 figuras em `report/figures/draft2/`, macro `\novo{}` para a entrega seguinte).

## 13. Draft 3: fatorial MixUp × RandAugment e LFR fora da amostra (regras fixadas em 19/11/2026, ANTES de rodar)
Notebook `15_draft3_fatorial_e_lfr.ipynb`; código em `tas_colab.py` (bloco "Draft 3") e `draft3_analises.py`.
Custo previsto: ~9–10 GPU-h de treino + ~0,7 GPU-h de avaliação (~115–135 unidades A100).

**Desenho.** (1) Fatorial no alvo ResNet-50, todos com AdamW lr 5e-4 wd 0,05: `resnet50_adamw` (nada), `resnet50_mu`
(MixUp p 0,5), `resnet50_ra` (RandAugment 2,9); o 4º canto é o `resnet50_tf` da Fase 2. (2) 12 substitutos ResNet-18
(prefixo `d3-`, fora das tabelas da reprodução) com receitas novas e valores publicados no artigo: MixUp p 0,1, CutMix
p 0,9, label smoothing 0,1, Cutout 24 × seeds 0–2, protocolo idêntico ao dos 24 substitutos. Servem para validar a LFR
fora da amostra em que ela foi descoberta (Draft 2) e como pontos extras de replicação.

**B14 (bug novo do código oficial):** `utils/data.py`, `rand_bbox` do CutMix usa `np.int`, removido no NumPy 1.24 →
AttributeError na 1ª iteração com CutMix. Correção mínima: `int(...)` (mesmo valor). Patch v6 (`v6-cutmix-npint`).
Achado no teste local das 7 configurações novas (todas rodam depois da correção).

**Regras pré-registradas** (texto completo em `tas_colab.py`):
- **R1 (o que causa a anomalia da GS):** há anomalia num alvo se a GS média dos substitutos MixUp (MU_p0.9) é a maior entre
  as 8 receitas e r(GS, ASR) < 0,3 (sem alvo, ε 8, 24 substitutos). "MixUp causa" se há anomalia nos dois alvos com MixUp e
  em nenhum sem; "RandAugment causa" no caso simétrico; "interação" se só no `resnet50_tf`; "inconclusivo" nos demais.
- **R2 (LFR fora da amostra):** para ViT+tf e Swin+tf em ε 4, 8 e 16, ajusta ASR ~ LFR4 nos 24 substitutos originais e
  prevê os 12 novos. VALIDADA se a mediana de R²_oos ≥ 0,5 e a mediana do Spearman entre médias por receita (prevista ×
  observada) ≥ 0,8; REFUTADA se a mediana de R²_oos < 0; PARCIAL nos demais. Relatado junto: o mesmo teste com −log MS.

## 14. Resultados do Draft 3 (notebook 15 rodado em 19/11/2026)
Treino: 11,7 GPU-h (A100). Alvos: ResNet-50 AdamW 95,02%, +MixUp 96,40%, +RandAugment 95,81% (ResNet-50+tf 96,40%; SGD
95,29%). Substitutos novos: CutMix 95,8–96,2%, Cutout 95,5–95,8%, label smoothing 94,8–95,0%, MixUp 0,1 95,4–95,7%.

- **R1: MIXUP causa.** GS dos substitutos MixUp: 0,026 (AdamW), 0,207 (MixUp), 0,028 (RandAugment), 0,146 (os dois); r(GS,
  ASR) em ε 8: 0,68 / −0,44 / 0,68 / −0,59. ASR condicional ε 4: SGD 66,8; AdamW 63,4; +MixUp 52,3; +RandAugment 49,5;
  os dois 37,7 (efeitos quase aditivos: −11,1 e −13,9 contra −25,7). O RandAugment reduz a transferência sem quebrar a GS.
- **R2: REFUTADA** (pré-registro). Mediana R²_oos −1,70 (LFR) e −0,38 (−log MS). Post hoc (rotulado como tal no texto):
  nos 12 novos a LFR correlaciona 0,99 (ViT+tf) e 0,98 (Swin+tf) com a ASR e ordena as 4 receitas sem erro (Spearman 1,0;
  suavidade 0,4), mas a reta dos originais as superestima em 6,7 e 12,7 p.p.; a reta é puxada por IR/SAM&IR e a família SAM
  transfere mais que outras de mesma LFR. Label smoothing: suave pelo MS, mas transfere pouco. Conclusão: a LFR é um
  ordenador de substitutos de receitas parecidas, não um preditor calibrado da ASR.
- Replicação das receitas novas (4 alvos CNN): erro médio 4,87 p.p. (CutMix 1,91; Cutout 4,13; LS 7,27; MixUp 0,1 6,17).

Texto: `report/draft3.tex` (9 p., conteúdo novo em vermelho com `\novo{}`), figuras em `report/figures/draft3/`
(geradas por `figuras_draft3.py`; notebook 16 regenera no Drive).

## 15. Draft 4: validação em ImageNet com modelos pré-treinados (regras fixadas em 23/11/2026, ANTES de rodar)
Pergunta: os achados do CIFAR-10 (32 px, modelos treinados do zero) valem para modelos reais em 224 px? Nada é treinado.
Notebook `18_imagenet_pretrained_validation.ipynb`, código em `src/imagenet_scale.py` (comentários em inglês).

**Protocolo.** 5.000 imagens da validação do ImageNet (as 5 primeiras de cada classe na ordem oficial; lado menor
redimensionado para 256 e recorte central de 224), baixadas uma vez do Hugging Face (`ILSVRC/imagenet-1k`, termos
aceitos pela conta do token) e guardadas em `cache/` no Drive. PGD L∞ igual ao do artigo (20 passos de 2/255, sem início
aleatório, CE, sem alvo; mesma regra de atualização do `PGDAttacker` oficial), ε ∈ {4, 8, 16}. Os exemplos adversariais
NÃO são salvos (0,75 GB por substituto e ε): cada alvo é avaliado na hora. MS (LM, iteração de potência; 50 passos nas
CNN, 100 nos ViT, D6) e GS em 500 imagens sorteadas com semente 0; no MS a *fused attention* do timm é desligada (sem
segunda derivada). LFR = fração da energia da perturbação com raio ≤ 28 no espectro 224×224 (= raio 4 em 32×32).
Protocolo fixo de 224 px para todos (Inception-v3 recebe a imagem ampliada para 299 dentro do wrapper). Checagem de
carregamento: a acurácia de cada modelo nas 5.000 imagens não pode ficar mais de 5 p.p. abaixo da publicada.

**Modelos** (receitas pelos cartões do timm, Tabelas 2 e 10 do *ResNet Strikes Back* e receita v2 do torchvision):

| Papel | Grupo | Modelos |
|---|---|---|
| Substituto ResNet-50 | sem MixUp/CutMix, sem AT | `resnet50.tv_in1k` (SGD, 90 épocas), `.am_in1k` (AugMix), `.ram_in1k` (AugMix+RandAugment), Madry L2 ε=0 |
| Substituto ResNet-50 | AT L2 (Salman et al., 2020) | Madry L2 ε = 0,1; 0,5; 3 |
| Substituto ResNet-50 | MixUp/CutMix | `.tv2_in1k`, `.a1_in1k`, `.a2_in1k`, `.a3_in1k`, `.c1_in1k` |
| Substituto ViT | SAM / augmentation forte | `vit_base_patch16_224.sam_in1k`; `.augreg_in1k` (B e S); DeiT-B e DeiT-S |
| Alvo CNN clássico | sem MixUp | VGG16, DenseNet-121, Inception-v3 (torchvision) |
| Alvo do contraste MixUp | mesma arquitetura | ResNet-101 e ResNet-152: `tv` (sem) × `tv2` e `a1h` (com MixUp/CutMix) |
| Alvo moderno | augmentation forte | Swin-T, DeiT-III-S, ConvNeXt-T |

Limitações declaradas: um modelo por receita (sem seeds); as receitas diferem também em épocas, otimizador e perda.

**Regras pré-registradas** (texto completo em `imagenet_scale.py`), ASR sem alvo, 17 substitutos:
- **I1 (dois fatores em 224 px):** R²₁ = OLS(ASR ~ −log MS + GS) em VGG16, DenseNet-121, Inception-v3, Swin-T e
  DeiT-III-S × ε (15 células). APOIADA se mediana ≥ 0,75 e nenhuma célula < 0,60; REFUTADA se mediana < 0,50;
  INCONCLUSIVA nos demais. Relatados junto: R² com a família do substituto e Q² deixando um substituto de fora.
- **I2 (MixUp quebra a GS, R1 do Draft 3):** ΔGS(alvo) = GS média dos ResNet-50 MixUp/CutMix − GS média dos ResNet-50
  sem MixUp (tv, am, ram, Madry ε=0). Quatro comparações com a mesma arquitetura: ΔGS(R101-tv2) e ΔGS(R101-a1h) contra
  ΔGS(R101-tv); idem para R152. CONFIRMADA se ΔGS for maior no alvo com MixUp nas 4; REFUTADA se em ≤ 1; PARCIAL nos demais.
- **I3 (LFR ordena substitutos, R2 do Draft 3):** Spearman(LFR, ASR) nos 17 substitutos para Swin-T, DeiT-III-S e
  ConvNeXt-T × ε (9 células). ORDENA se mediana ≥ 0,6; NÃO ORDENA se mediana < 0,3; PARCIAL nos demais. Relatado junto:
  o mesmo com −log MS.
- **I4 (um pouco de robustez ajuda, tese do artigo):** ASR média nos 12 alvos da escada Madry (L2 ε = 0; 0,1; 0,5; 3).
  U INVERTIDO se max(ASR(0,1), ASR(0,5)) supera ASR(0) e ASR(3) em mais de 2 p.p. em ≥ 2 dos 3 ε de ataque; SEM GANHO
  se ASR(0) ≥ max(ASR(0,1), ASR(0,5)) em ≥ 2 de 3; PARCIAL nos demais.

Custo previsto (A100): ~4–6 h, sem treino. Saídas em `results/in_*.csv` e `results/in_relatorio.txt`.

## 16. Resultados do Draft 4 (notebook 18 rodado em 23/11/2026, A100)
Checagem de carregamento: os 29 modelos ficaram de 1,07 p.p. abaixo (Inception-v3, ampliado de 224 para 299) a 1,38 p.p.
acima do top-1 publicado (r50-at0.5; corrigido em 30/11, antes dizia 1,1); nenhum falhou. Saídas em `data/results/in_*.csv` e `in_relatorio.txt`; números do texto em
`report/figures/draft4/numeros_draft4.txt`.

- **I1: INCONCLUSIVA.** Mediana de R²₁ nas 15 células = 0,750 (exatamente no limiar), mínimo 0,330. Alvos CNN: 0,62–0,90
  (suavidade sozinha 0,68; GS sozinha 0,43). DeiT-III-S: 0,90–0,93 (pela GS). Swin-T: 0,33–0,37, que sobe para 0,63–0,87
  com a família do substituto. Ganho mediano da família +0,089 (Draft 2: +0,071); Q² mediano 0,59. Os ViTs com
  augmentation forte são muito mais curvos (MS 1685–3806) que os ResNet-50 (37–389) e mesmo assim transferem mais para
  transformers.
- **I2: CONFIRMADA (4/4), com outra forma.** Nos alvos tv, GS dos ResNet-50 sem MixUp ≈ 2× a dos com MixUp (0,055 × 0,028
  no R101; 0,053 × 0,030 no R152) e r(GS, ASR) = 0,97 e 0,95; nos alvos com MixUp a diferença some (+0,0001 a +0,002) e a
  correlação cai para −0,02/0,06 (tv2) e 0,56/0,64 (A1h). No CIFAR-10 o MixUp do alvo INVERTIA a GS; em ImageNet ele a
  IGUALA. Ressalva: R50-tv e R101-tv vêm do mesmo pipeline do torchvision (ASR condicional 73,2% em ε 8).
- **I3: ORDENA.** Spearman mediano 0,846 (suavidade 0,208). Swin-T e DeiT-III-S 0,67–0,96; ConvNeXt-T 0,15–0,55 (aí a
  suavidade ordena melhor, 0,46–0,77).
- **I4: U INVERTIDO (3/3).** ASR média nos 12 alvos, ε 4/8/16: Madry ε=0 36,7/51,6/65,6; ε=0,1 60,3/81,2/92,7;
  ε=0,5 54,1/84,5/97,4; ε=3 32,5/59,1/92,7. O MS cai de forma monótona (107; 3,6; 0,64; 0,072): a suavidade sozinha não
  ordena a escada.
- Descritivo: ResNet-50 com MixUp transferem menos que sem MixUp para alvos CNN (32,6 × 37,3 em ε 4; 56,0 × 66,9 em ε 16).
  ViT-B SAM (MS 69, 24–55× mais suave que AugReg/DeiT) é o substituto ViT que mais transfere (71,8 × 54,6 em alvos
  transformer, ε 8), mas SAM e ausência de augmentation forte estão confundidos nesse modelo. O ResNet-50 AT ε=0,5 supera
  todos os substitutos sem AT em 11 dos 12 alvos (ε 8, ASR condicional); a exceção é o DeiT-III-S (ViT-SAM).

Texto: `report/draft4.tex` (12 p., conteúdo novo em vermelho), figuras em `report/figures/draft4/` (`figuras_draft4.py`;
notebook 19 regenera no Drive).

**Análises post hoc do Draft 4 (28/11/2026; `src/posthoc_draft4.py`, saída em `report/figures/draft4/posthoc_draft4.txt`).**
Feitas depois de ver os resultados, para medir a incerteza e testar se os vereditos se sustentam; não substituem I1–I4.
- **LFR (I3):** centrando LFR e ASR na média de cada grupo (ResNet-50 sem/com MixUp, AT, ViT), o Spearman mediano cai de
  0,85 para 0,06; só as médias dos grupos dão 1,00. Em ImageNet a LFR separa grupos de receita, mas NÃO ordena
  substitutos dentro de um grupo. O texto do Draft 4 foi corrigido; para o artigo, a LFR deixa de ser contribuição
  preditiva e vira descrição do mecanismo (AT e ViTs geram perturbações de baixa frequência).
- **I1:** bootstrap dos 17 substitutos: IC 95% da mediana de R²₁ de 0,68 a 0,90 (81% das reamostragens ≥ 0,75); Swin-T
  de 0,05 a 0,81. "Inconclusiva" se sustenta.
- **I2:** permutação exata dos rótulos com/sem MixUp entre os 9 ResNet-50 (126 partições): p = 0,032 (4/126). O efeito
  é pequeno na escala da GS (vantagem de 0,023–0,026 que some), mas não é acaso.
- **I4:** U invertido em 12/12 alvos em ε 4 e 8 e em 9/12 em ε 16 (teto); ganho mediano do AT leve sobre o padrão de
  23, 35 e 34 p.p.
- Implicação para o artigo: mensagem central = a GS falha quando o alvo foi treinado com MixUp (causal no CIFAR,
  replicado em ImageNet com p = 0,03) e a família do substituto é um terceiro fator; robustez leve como conclusão
  prática; LFR só como mecanismo.

## 17. Relatório final (Draft 5, 28/11/2026)
`report/draft5.tex` (7 p., PT-BR, novidades em relação ao Draft 4 em vermelho; `\marcarnovofalse` gera a versão limpa).
Reorganizado em torno da mensagem que os dados sustentam: a GS falha quando o alvo é treinado com MixUp (causal no
CIFAR-10, replicado em ImageNet com p = 0,032); a família do substituto é um terceiro fator; um pouco de robustez
transfere mais nas duas escalas; a LFR só descreve o mecanismo. Novos: título, resumo, contribuições, figura do pipeline
nas duas escalas, tabela com as 11 regras e vereditos, ameaças à validade e seção de código e dados. Saíram para caber em
8 páginas: H2 em detalhe, GS por banda, intervalos por ataque e o espectro (o resultado da LFR fica no texto e na Fig. 6).
A auditoria confere 21 números do Draft 5 contra os mesmos valores recalculados.
*Atualizado depois (ver seções 19–23):* o relatório final tem 8 páginas, 13 regras e 11 figuras, e a auditoria confere
28 números do Draft 5. A frase abaixo sobre a "Tab. VIII" e a "exceção" está **corrigida na seção 20**: são as Tabs. 7–8
da versão estendida, e os autores não comentam o caso.

**Revisão do Draft 5 (28/11/2026): aulas do professor, artigo base e novidade.**
- Aulas ("8. Storytelling Papers"): resumo de 200–300 palavras (agora 231), introdução em funil de 4–5 parágrafos,
  discussão em 5 movimentos (acrescentado "Relação com a literatura"), limitações como escopo ("Escopo e limitações"),
  título que revela o resultado com os termos buscáveis nas 8 primeiras palavras. Citado o trabalho do grupo do professor
  (Santos e Zanchettin, ICCVW 2023) na análise qualitativa. Relatório final usa as 8 páginas: voltaram o controle
  arquitetura × receita, os IC por bootstrap, MI/DI-FGSM e o espectro.
- **Novidade:** o artigo base (Zhang et al., Tab. VII–VIII, v8 do arXiv) já registra, num único par ResNet-18→VGG16 no
  CIFAR-10, que o substituto MixUp tem a maior GS com um alvo MixUp (+0,122 sobre o ST) e transfere menos (54,4% contra
  69,3%, sem alvo); os autores o tratam como exceção. Não descobrimos o fenômeno: mostramos que é sistemático (24
  substitutos, correlação GS–ASR invertida), isolamos a causa no fatorial, verificamos que independe da família e o
  replicamos em ImageNet. O texto cita a Tab. VIII deles e evita linguagem de descoberta. Busca nas 47 citações do artigo
  base (Semantic Scholar) não achou estudo sistemático do efeito; as citações de Demontis et al. não foram varridas.
- A faixa 0,77–0,92 de R² do artigo base vale só no CIFAR-10 (no ImageNette, 0,69–0,85). Título do TRS na NeurIPS usa
  "Promoting".

## 18. Fortalecimento para o artigo: fatorial com alvo ViT (R3) e seeds do fatorial (R4) (regras fixadas em 28/11/2026, ANTES de treinar)
Motivo: a revisão de novidade mostrou que o artigo base já registra o caso MixUp→GS num único par; a contribuição
defensável é mostrar que o efeito é sistemático e causal. Duas fraquezas: o fatorial usou um só alvo (ResNet-50) e uma
seed por canto. Notebook `20_factorial_vit_and_seeds.ipynb`, código em `src/factorial_checks.py`, modelos com prefixo
`d6-` (fora das tabelas da reprodução; a auditoria passou a conferir os números do nb20 no Draft 5, seção 23). Nada é atacado de novo: avaliam-se os 144 conjuntos PGD já salvos dos 24
substitutos; a GS usa as mesmas 1.000 imagens de `run_ms_gs`.

**Treino** (200 épocas, AdamW lr 5e-4, wd 0,05, `--tf32`, como os alvos do fatorial): ViT-S/4 só com MixUp (p 0,5) e só
com RandAugment (seed 40); ResNet-50 nos 4 cantos (nada, MixUp, RandAugment, os dois) com seeds 41 e 42. Custo previsto
~12–14 GPU-h. Patch v7 (`v7-vit-factorial`): `tas_transformers.py` ganhou `vit_s4_mu` e `vit_s4_ra` (aliases do vit_s4).

**Regras** (critério de anomalia = R1 do Draft 3: os substitutos MixUp têm a maior GS entre as 8 receitas E r(GS, ASR)
< 0,3 com os 24 substitutos, sem alvo, ε 8):
- **R3 (ViT):** "MIXUP CAUSA" se há anomalia nos dois alvos ViT com MixUp (vit_s4_mu, vit_s4_tf) e em nenhum sem
  (vit_s4_cnn, vit_s4_ra); "RANDAUGMENT CAUSA" no caso simétrico; "INTERAÇÃO" se só no vit_s4_tf; "INCONCLUSIVO" nos demais.
- **R4 (seeds):** o veredito da R1 é calculado em cada seed (40, 41, 42) com os seus 4 cantos. ROBUSTO se "MIXUP CAUSA"
  em 3 de 3; PARCIAL em 2; FRÁGIL em ≤ 1. Relatados junto: média e desvio entre seeds da GS do MixUp, da GS do ST, de
  r(GS, ASR) e da ASR condicional em ε 4 por canto.
- Checagem antes de rodar: com os dados existentes, o código reproduz a R1 da seed 40 (GS do MixUp 0,026/0,207/0,028/0,146;
  r 0,68/−0,44/0,68/−0,59) e, nos cantos ViT já existentes, não há anomalia no vit_s4_cnn e há no vit_s4_tf.
- Plano B, se der errado: R3 INCONCLUSIVO ou R4 FRÁGIL → o artigo afirma o efeito só para alvos ResNet-50 e passa a
  enfatizar a família do substituto e a robustez leve; a decisão de venue é revista com o professor.

## 19. Resultados do fortalecimento (notebook 20 rodado de 28 a 30/11/2026)
Relatório: `results/d6_relatorio.txt`; dados: `asr_cifar10_test_passo2_d6.csv`, `gs_cifar10_test_d6.csv`; figura:
`report/figures/draft5/d6_fig1_fatorial_duas_familias` (`factorial_checks.figure()`, CPU).

**Vereditos (regras da seção 18): R3 = MIXUP CAUSA; R4 = ROBUSTO (MIXUP CAUSA nas seeds 40, 41 e 42).** O plano B não é
necessário.

| Fatorial | Canto | GS do MixUp | GS do ST | r(GS, ASR), ε 8 | ASR cond. ε 4 |
|---|---|---|---|---|---|
| ViT-S/4 (seed 40) | nada | 0,011 | 0,021 | 0,950 | 10,6% |
| | só MixUp | 0,062 | 0,013 | 0,062 | 14,8% |
| | só RandAugment | 0,016 | 0,029 | 0,907 | 10,9% |
| | os dois | 0,064 | 0,014 | 0,127 | 13,3% |
| ResNet-50 (média ± desvio, 3 seeds) | nada | 0,026 ± 0,001 | 0,088 ± 0,003 | 0,681 ± 0,005 | 64,2 ± 0,6% |
| | só MixUp | 0,204 ± 0,002 | 0,029 ± 0,001 | −0,409 ± 0,028 | 51,3 ± 0,9% |
| | só RandAugment | 0,028 ± 0,001 | 0,071 ± 0,001 | 0,693 ± 0,012 | 50,3 ± 0,6% |
| | os dois | 0,145 ± 0,001 | 0,025 ± 0,001 | −0,586 ± 0,004 | 38,2 ± 0,4% |

Leitura e ressalvas (registradas antes de escrever o relatório):
- No ViT o padrão da anomalia é o mesmo do ResNet-50: sem MixUp no alvo a GS explica a ASR (r 0,95 e 0,91); com MixUp, o
  substituto MixUp passa a ter a maior GS e a correlação some (0,06 e 0,13). O efeito é da receita do alvo, não da família.
- **Diferença**: no ViT, o MixUp no alvo *aumenta* a ASR condicional em ε 4 (+4,2 p.p. sem RandAugment), em vez de
  reduzi-la como no ResNet-50. O texto não pode generalizar "MixUp no alvo reduz a transferência"; o que generaliza é a
  GS deixar de explicá-la. O fatorial no ViT tem uma seed (R3 não previa réplicas).
- Aditividade no ResNet-50 (ε 4): MixUp −12,8 p.p., RandAugment −13,9 p.p., soma −26,7 contra −26,0 observados.
- Acurácia limpa das réplicas a ≤ 0,3 p.p. da seed 40 em cada canto; ViT só MixUp 90,00%, só RandAugment 90,73% (entre o
  ViT sem augmentation, 85,86%, e com as duas, 92,20%).
- Custo: 25,4 GPU-h somadas, em GPUs diferentes: os dois ViTs e o AdamW/MixUp da seed 41 numa L4; o RandAugment da seed
  41 em L4, T4 (épocas 115–124) e A100; os outros cinco numa A100 (~1,3 GPU-h cada). O campo `gpu` do DONE.json guarda
  só a última GPU. Os números de GPU-h de modelos em L4 não são comparáveis aos da A100.
- Verificação independente: os números de 4 alvos foram recalculados a partir dos CSVs, fora do notebook, e batem.

## 20. Revisão das referências do Draft 5 (30/11/2026)
Um agente conferiu, só lendo, as 29 referências e as 40 citações do Draft 5 em fontes primárias (Crossref, arXiv,
OpenReview, anais). O ponto sobre Springer et al. foi conferido de novo no resumo do arXiv. Correções aplicadas:
- **Zhang et al.:** as tabelas do caso MixUp são as Tabs. 7 (GS) e 8 (ASR) da versão estendida (arXiv v8). A "Tab. VIII"
  citada antes não existe em nenhuma versão. Os autores **não** trataram o caso como exceção; eles não comentam a
  discrepância (isso corrige a seção 17). A introdução dizia que o modelo "foi testado só com substitutos e alvos da
  mesma família", mas o artigo testa ViTs como substitutos (Q5, Tab. 9); o que ficou restrito a CNNs foi a regressão de
  dois fatores.
- **Springer et al.:** já mostraram o U invertido com a mesma escada de Salman et al., incluindo alvos transformer. O
  texto passou de "estendemos" para "reproduzimos com PGD sem alvo e medindo a suavidade"; a contribuição 4 foi suavizada.
- **Citações que não sustentavam a frase:**
  - Fan et al. tratam da planura dos exemplos adversariais, não do substituto.
  - TESSER ataca a partir de ViTs, não para ViTs.
  - Yin et al. não tratam de transferência nem de transformers; saiu da frase sobre transformers.
  - Sharma et al. valem sobretudo contra modelos defendidos.
  - Santos e Zanchettin: a frase foi reescrita sem atribuir a eles uma afirmação sobre robustez.
- **Bibitems corrigidos:**
  - Gu et al. agora como TMLR 2024.
  - Lista completa de autores em Fan et al.
  - "M. A. Brubaker" em Sharma et al.
  - Número do artigo em Chen et al.
  - Páginas IEEE em Santos e Zanchettin.
  - "Proc. ICLR Workshop Track" em Simonyan et al.
  - Regra IEEE de "et al." para mais de 6 autores.
- **12 referências acrescentadas** para conceitos usados sem citação: MixUp, CutMix, RandAugment, ViT, PGD, SAM, AdamW,
  CIFAR-10, ImageNet, ResNet, AugReg (os ViTs `augreg` de ImageNet) e a receita tv2 do torchvision. Total: 41 referências.
- **Sem cópia legal aberta:** o texto de Chen et al. (Information Sciences 2023) não tem cópia aberta (o Unpaywall não
  encontrou nenhuma). A leitura vem do resumo e da introdução enviados pelo usuário e do código dos autores. O acesso
  legal é pelo Periódicos CAPES (CAFe/UFPE).

## 21. Figuras no padrão IEEE/IJCNN (30/11/2026)
Um agente levantou, só lendo, as regras de figura da IJCNN e do IEEE e as figuras de 11 artigos aceitos (5 da IJCNN, o
artigo base, Hwang, Springer, Naseer, Mahmood e Demontis). Conferimos dois problemas no nosso material:
- **Fontes Type 3** em todas as figuras do matplotlib (confirmado com `pdffonts`). O IEEE PDF eXpress as rejeita.
- **Texto que encolhia na impressão:** as figuras eram desenhadas num tamanho e reescaladas no LaTeX. A matriz saía com
  números de 3,8 pt e a legenda do espectro com 3,3 pt.

Decisões (`colab/src/figuras_final.py`, notebook 21; os `figuras_draft*.py` continuam gerando as figuras dos Drafts 1–4):
- **Tamanho e fontes:**
  - Desenhar na largura final (3,5 ou 7,16 pol.) e incluir sem reescala (`width=\columnwidth` ou `\textwidth`).
  - Texto com 8 pt nos rótulos, 7 pt em ticks e legendas e no mínimo 6,5 pt.
  - `pdf.fonttype 42`. Verificado: 20 PDFs sem Type 3, larguras de 252 e 515,52 pt.
- **Cor e incerteza:**
  - Okabe-Ito sem o amarelo claro e sempre com forma de marcador.
  - Incerteza como ponto + intervalo, no lugar de barra + intervalo.
  - Legenda acima dos eixos e rótulos de painel (a), (b).
  - Correlações (r ou ρ) escritas no painel, como em Demontis et al.
- **Idioma:** `FIG_LANG=pt` usa vírgula decimal (relatório) e `FIG_LANG=en` usa ponto (IJCNN). Antes as figuras do
  relatório misturavam "0.97" e "0,3".
- **Relatório final, de 13 para 11 figuras:**
  - O painel dos três ataques virou o painel (c) da figura do $R^2$ de um fator.
  - A figura do controle saiu; os números ficam no texto, e a anomalia de GS que ela mostrava já está no fatorial.
  - O fatorial virou um gráfico de linhas com o substituto MixUp em destaque.
  - A GS em ImageNet virou um gráfico de pares de pontos.
  - A escada e o espectro passaram para uma coluna.
  - A saliência mostra 3 das 6 imagens; as perturbações mostram as 6 em dois blocos.
- **Versão IJCNN (6 páginas com referências, revisão duplo-cega):**
  - Plano proposto de 4–5 figuras: matriz, $R^2$ de um fator, fatorial com MixUp em ImageNet, dois fatores em ImageNet e
    escada.
  - Replicação e vereditos em tabelas.
  - Tirar autores e links do GitHub/HF na submissão.

## 22. Título (30/11/2026)
Um agente comparou 124 títulos: as 41 referências, 25 artigos da IJCNN de 2021 a 2026 e 57 de venues fortes. Na IJCNN,
só 3 de 25 títulos dizem o resultado e nenhum é uma pergunta. A busca no Crossref e no arXiv não encontrou título igual
nem parecido. Escolhido pelo usuário:
- EN (IJCNN): **When Gradient Similarity Fails: Transfer Attacks Against MixUp-Trained CNNs and Vision Transformers**.
- PT (relatório): **Quando a similaridade de gradientes falha: ataques por transferência contra CNNs e *Vision
  Transformers* treinados com MixUp**.

O título diz que a GS falha. Ele não afirma que o MixUp protege o alvo, o que o resultado no ViT contradiria (lá a ASR
sobe um pouco). Também evita "causal", porque a evidência causal vem só do CIFAR-10. Ressalva: nos alvos A1h de ImageNet
a falha é parcial (r de 0,56 a 0,64).

## 23. Revisão final antes da entrega (30/11/2026)
Quatro agentes revisaram tudo em paralelo, só lendo e recalculando na CPU a partir dos CSVs: código e notebooks, dados,
números do relatório, documentação e entregáveis. Os relatórios ficaram fora do repositório.
- **Sem erro nos dados, no código ou nos resultados:**
  - os 24 CSVs estão completos e sem duplicatas;
  - os 205 hashes do manifesto conferem;
  - R3/R4, o relatório de ImageNet, o post hoc e os vereditos do Draft 2 se reproduzem iguais;
  - as 20 figuras finais saem idênticas;
  - as regras do código seguem os limiares documentados;
  - os patches são correções de bug;
  - não há segredos.
- **Pré-registro do nb20 conferido** nos `LOCK.json` do Drive: as regras foram commitadas em 28/11 às 01:33 e o primeiro
  treino (ViT só MixUp) começou às 01:39. O "27/11" da seção 19 era erro de digitação, porque o Drive mostra as datas no
  fuso dos EUA.
- **Correções no relatório:**
  - Métrica: os níveis de ASR do CIFAR-10 são condicionais; as regressões, as correlações e ImageNet usam a ASR do código
    oficial.
  - A frase "treino adversarial leve é a melhor escolha nas duas escalas" era falsa no CIFAR-10 (SAM&IR 61,8% contra
    AT 31,9% no ViT+tf).
  - 69 modelos = 46 + 22 + 1 ablação.
  - A escada usa o melhor dos dois modelos de AT leve.
  - Faixas de ε=4 sem citar a Fig. 3 (que é ε=8).
  - 0,84 no Swin, Q² CNN→transformer de −0,03 e "1,7 a 1,9 vez" no lugar de "quase o dobro".
  - "Pesa mais em escala" passou a "decisiva no Swin-T".
  - 79,3 GPU-h "quase todos numa A100".
- **Versão limpa:** o vermelho fixo da Fig. 1 e da Tab. I passou a obedecer `\ifmarcarnovo`. A versão limpa é
  `report/relatorio_final.tex`, que define `\versaolimpa` e inclui o `draft5.tex`.
- **Código:**
  - eixo da Fig. 11b como "ASR cond.";
  - a figura antiga `d6_fig1` (com fontes Type 3) foi removida, e o fatorial agora é desenhado só pelo notebook 21;
  - o notebook 17 gera também `runs_file_listing.json` e deve rodar por último.
- **Pendências do usuário:** rodar o nb17 (manifesto e listagem com os 69 modelos, envio ao HF) e dar acesso ao
  professor no GitHub e no HF.
- **Notebook avulso removido (30/11):** o `REPRODUCAO_TUDO_EM_UM.ipynb` saiu do repositório, porque duplicava os notebooks
  00–05 e o notebook 12. As células dele continuam no gerador e entram na Parte A do notebook 12.

## 24. Auditoria final para a IJCNN (30/11/2026)
Quatro agentes auditaram, só lendo: código e padrões, metodologia e vazamento de dados, consistência e preparo para a
IJCNN, privacidade e licenças. Não acharam bug funcional, segredo, dado pessoal fora do e-mail institucional nem imagem
de ImageNet publicada. Conferimos nos dados os pontos que mudam o texto e aplicamos:
- **Mecanismo da falha da GS (M1):**
  - Sem os 3 substitutos MixUp, r(GS, ASR) no ViT com MixUp volta a 0,93; no ResNet-50, fica entre 0,2 e 0,5 em todos
    os cantos.
  - Com os 36 substitutos (os 12 extras incluem MixUp com p=0,1), as duas variantes de MixUp têm as duas maiores GS nos
    alvos ResNet-50 com MixUp, e r é 0,80/0,82 sem MixUp no alvo contra 0,03/−0,18 com MixUp.
  - O relatório agora diz o mecanismo: substitutos também treinados com MixUp ganham a maior GS sem ganhar ASR.
- **Sensibilidade da suavidade (M2):** com a mediana do MS por imagem, no lugar da média do artigo base, o $R^2$ da
  suavidade nos transformers "tf" cai de 0,95/0,84 para 0,22/0,25. Entrou no texto e nas limitações.
- **Replicação (M3):** a tabela diz "sim nas ordens e no $R^2$; no nível, o ResNet-50 desvia", porque C2 falhou no
  ResNet-50.
- **Regras (M4, M5):**
  - O texto passou de "pré-registro" para "regras fixadas antes de rodar".
  - O git comprova a anterioridade só de I1–I4, R3 e R4, porque o repositório foi criado em 19/11.
  - O critério de anomalia foi escrito com parte do fatorial já conhecida, e isso agora está declarado.
- **Rótulos post hoc (M6):** o p = 0,032 e o "12 de 12 alvos" passaram a ser marcados como *post hoc*.
- **ImageNet (M7):** a baixa variância nos alvos com MixUp está declarada.
- **Consistência:**
  - Métrica: a replicação também usa a ASR do código oficial.
  - Siglas definidas (ST, AT, IR, JR, +tf, +CNN), fatorial com AdamW, "sementes" em todo o texto e $\epsilon_{\mathrm{AT}}$
    para o raio do treino adversarial.
  - A Tab. I usa os nomes das regras (C1–3, H1, H1b, H2, Ctrl, R1–R4, I1–I4) no lugar dos números dos drafts, e o texto
    não cita mais "Draft".
  - Tom mais neutro.
- **Código:**
  - Imports não usados removidos.
  - `DONE.json` gravado de forma atômica.
  - `registrar_ambiente()` grava as versões de cada sessão GPU em `results/ambiente.jsonl`.
  - Os notebooks de CPU deixaram de pedir GPU.
  - O notebook 19 roda o post hoc.
  - A auditoria casa números por fronteira de dígito.
  - `requirements-cpu.txt` com versões fixadas.
- **Licenças e privacidade:**
  - `LICENSE` só com o MIT do projeto; o aviso do código base foi para `THIRD_PARTY_NOTICES.md`, que também lista o que
    é baixado em tempo de execução (timm, Madry, Jacobian) e os termos de CIFAR-10 e ImageNet.
  - `.gitignore` ampliado.
  - O cartão do HF descreve `d6-*`/`abl-*`, os agregados de ImageNet, as 6 imagens do CIFAR-10 e o cuidado com pickles.
- **Revisão duplo-cega:** `tools/export_anonymous.py` gera uma cópia sem histórico e sem identificadores e falha se
  sobrar algum. Testado: 283 arquivos, e os 238 arquivos de dados conferem com o manifesto.
- **Para a versão IJCNN (ainda não feita):**
  - 6 páginas com referências: cortar as figuras de pipeline, replicação, saliência, perturbação e espectro e juntar o
    fatorial com o MixUp em ImageNet.
  - Autor anônimo e sem links.
  - Declaração de uso de IA nos agradecimentos.
  - Referências no padrão IEEE em inglês.

## 25. Bibliografia enxuta (30/11/2026)
De 41 para 36 referências. Saíram as cinco que só sustentavam frases laterais:
- Yin et al. 2019: robustez a corrupções, não transferência.
- TESSER: preprint rejeitado na ICLR 2026.
- LGV.
- Mao et al. 2022: repetia o ponto de Fan et al.
- O post de blog da receita tv2 do torchvision: o texto agora só nomeia a receita.

O trabalho relacionado sobre frequência passou a citar Chen et al. (2023), que de fato usa a diferença de viés de
frequência entre CNNs e ViTs para gerar ataques. Para a versão IJCNN (6 páginas com referências), o alvo é cerca de 28
referências.

