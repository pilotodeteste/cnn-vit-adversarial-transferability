# Roteiro do vídeo (máximo de 7 minutos)

Pedido do professor: explicar **o que nós fizemos**, sem gastar tempo com o estado da arte ou com o artigo base. Por isso
o artigo base ocupa só 40 segundos e o resto mostra o nosso trabalho. Tempo total previsto: 6 min 40 s, com 20 s de folga.
Cada bloco indica o que aparece na tela (figuras do relatório final, `relatorio_final.pdf`) e o que falar.

| # | Tempo | Na tela | Fala (resumo) |
|---|---|---|---|
| 1 | 0:00–0:30 | Título do relatório | Ataques por transferência: o atacante gera o exemplo adversarial num modelo dele e engana outro, em caixa-preta. Pergunta do trabalho: o modelo que explica essa transferência entre CNNs vale entre CNNs e Vision Transformers? |
| 2 | 0:30–1:10 | Fig. 1 (pipeline) | O artigo base (Zhang et al., S&P 2024) explica a transferência com dois fatores: suavidade do substituto e similaridade de gradientes (GS) com o alvo. Nós medimos as mesmas grandezas em duas escalas: 69 modelos treinados do zero no CIFAR-10 e 29 pré-treinados em ImageNet. |
| 3 | 1:10–1:50 | Tab. I (13 regras) | Como trabalhamos: antes de cada experimento, fixamos no código uma regra de decisão com limiares numéricos, e relatamos o veredito mesmo quando contraria a hipótese. A tabela tem as 13 regras e o que deu em cada uma. |
| 4 | 1:50–2:30 | Fig. 2 (ASR reproduzida) | Primeiro, replicamos o artigo com o código oficial. Ele não rodava como publicado: corrigimos nove bugs, todos documentados. A taxa de sucesso ficou a 4,4 p.p. da publicada, e os R² do modelo de dois fatores bateram (0,75 a 0,93 contra 0,77 a 0,92). |
| 5 | 2:30–3:10 | Fig. 3 (matriz) e Fig. 4 (R² de um fator) | Entre famílias, a transferência cai e fica assimétrica. Um controle (só números, sem figura) separa arquitetura de receita: o mesmo ResNet-50 treinado com a receita de transformer perde boa parte da transferência; a receita responde por 54% da lacuna. Na Fig. 4, a suavidade explica a ASR nos transformers e a GS não. E nesse alvo apareceu uma anomalia: os substitutos MixUp têm a maior GS sem transferir mais. |
| 6 | 3:10–4:30 | Fig. 5 (fatorial em duas famílias) | **Achado central.** Um fatorial MixUp × RandAugment no alvo mostra que é o MixUp que quebra a GS: com MixUp no alvo, a correlação entre GS e sucesso do ataque some ou inverte; sem MixUp, ela volta. Repetimos em três sementes (3 de 3) e num alvo ViT (correlação de 0,95 para 0,06). O artigo base tinha esse caso num único par, sem comentá-lo; mostramos que é sistemático e causal. Ressalva honesta: no ViT, o MixUp não reduz o ataque; o que generaliza é a GS deixar de explicá-lo. |
| 7 | 4:30–5:10 | Fig. 6 (MixUp em ImageNet) e Fig. 7 | Em ImageNet, com modelos que não treinamos, o efeito se repete nos 4 pares com e sem MixUp (p = 0,032 num teste de permutação). E o modelo de dois fatores fica no limiar: falha no Swin-T, onde a família do substituto vira um terceiro fator. |
| 8 | 5:10–5:40 | Fig. 8 (escada de robustez) | A tese do artigo base sobre robustez leve se mantém, como Springer et al. já tinham visto em ImageNet: um ResNet-50 com treino adversarial leve transfere de 24 a 33 p.p. mais que o padrão; o mais robusto, embora mais suave, transfere menos. |
| 9 | 5:40–6:10 | Fig. 9–11 (saliência, perturbações, espectro) | Análise qualitativa: substitutos suaves geram perturbações de baixa frequência, que enganam os transformers. Testamos essa fração como preditor e ela não se sustentou fora da amostra: descreve o mecanismo, não escolhe o substituto. |
| 10 | 6:10–6:40 | Conclusão + links do GitHub e do HF | Conclusão: a GS só é informativa quando a receita do alvo é conhecida; para auditar um modelo desconhecido, use um substituto com treino adversarial leve. Código, notebooks, dados, pesos e auditoria estão no repositório. |

Dicas de gravação: falar sobre a figura aberta (zoom no painel citado), sem ler o texto do relatório; números só os da
fala acima; gravar cada bloco separado e juntar no fim, para refazer só o bloco que sair ruim.
