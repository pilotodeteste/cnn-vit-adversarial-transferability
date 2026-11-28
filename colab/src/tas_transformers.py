"""Arquiteturas da extensao (H1/H2) para imagens 32x32, treinadas do zero. Copiado pelo patch_oficial.py para
TransferAttack/CIFAR_Train/models/, para que o train.py e o load_model oficiais as encontrem por nome (get_arch faz
getattr(models, arch)(num_classes)).

Os nomes carregam a receita do ALVO (sufixo _tf = receita de transformer, _cnn = receita da CNN do artigo) so para que
cada alvo tenha um diretorio proprio (target-<arch>-s40); a arquitetura e a mesma para o mesmo prefixo. Sem
drop-path/dropout: a regularizacao fica toda na receita, para nao misturar arquitetura com receita (H2).
timm e importado dentro das funcoes: 'import models' nao passa a depender do timm.

Atencao "fundida" (F.scaled_dot_product_attention) DESLIGADA: ela nao tem derivada segunda, e a suavidade (autovalor da
Hessiana na entrada) e a IR/JR precisam de duplo backward. A conta e a mesma (softmax(QK^T)V explicito); com 64 tokens
o custo extra e pequeno. Desligada sempre, no treino e na analise, para o modelo ser identico nas duas fases.
"""

__all__ = ["vit_s4", "vit_s4_tf", "vit_s4_cnn", "swin_t2_tf", "convnext_n2_tf", "resnet50_tf",
           "resnet50_adamw", "resnet50_mu", "resnet50_ra", "vit_s4_mu", "vit_s4_ra"]


def _no_fused_attn():
    from timm.layers import set_fused_attn
    set_fused_attn(False)


def vit_s4(num_classes=10):
    """ViT-S (dim 384, 12 blocos, 6 cabecas) com patch 4: 64 tokens + CLS em 32x32 (~21M parametros)."""
    import timm
    _no_fused_attn()
    return timm.create_model("vit_small_patch16_224", pretrained=False, img_size=32, patch_size=4,
                             num_classes=num_classes, drop_rate=0.0, drop_path_rate=0.0)


def vit_s4_tf(num_classes=10):
    return vit_s4(num_classes)


def vit_s4_cnn(num_classes=10):
    return vit_s4(num_classes)


def swin_t2_tf(num_classes=10):
    """Swin-T (dims 96..768, profundidades 2-2-6-2) com patch 2 e janela 4: grades 16, 8, 4, 2 em 32x32."""
    from timm.models.swin_transformer import SwinTransformer
    _no_fused_attn()
    return SwinTransformer(img_size=32, patch_size=2, window_size=4, embed_dim=96, depths=(2, 2, 6, 2),
                           num_heads=(3, 6, 12, 24), num_classes=num_classes, drop_rate=0.0, drop_path_rate=0.0)


def convnext_n2_tf(num_classes=10):
    """ConvNeXt-Nano (dims 80..640, profundidades 2-2-8-2) com stem de passo 2: grades 16, 8, 4, 2 em 32x32.
    E uma CNN; com a receita de transformer serve de controle que separa arquitetura de receita."""
    from timm.models.convnext import ConvNeXt
    return ConvNeXt(in_chans=3, num_classes=num_classes, depths=(2, 2, 8, 2), dims=(80, 160, 320, 640),
                    patch_size=2, drop_rate=0.0, drop_path_rate=0.0)


def resnet50_tf(num_classes=10):
    """ResNet-50 CIFAR do repositorio (a MESMA arquitetura do alvo resnet50), so com nome proprio para ter diretorio
    proprio (target-resnet50_tf-s40). Treinado com a receita de transformer, e o controle do Draft 2 que separa
    arquitetura de receita: ResNet-50 (ST) x ResNet-50+tf x ViT+tf."""
    from .resnet import resnet50
    return resnet50(num_classes)


# Draft 3: fatorial MixUp x RandAugment no alvo ResNet-50 (todos com AdamW, como o resnet50_tf). Mesma arquitetura; o
# nome so da a cada alvo um diretorio proprio. resnet50_adamw: sem MixUp e sem RandAugment (controle do otimizador).
def resnet50_adamw(num_classes=10):
    from .resnet import resnet50
    return resnet50(num_classes)


def resnet50_mu(num_classes=10):
    from .resnet import resnet50
    return resnet50(num_classes)


def resnet50_ra(num_classes=10):
    from .resnet import resnet50
    return resnet50(num_classes)



# Pos-Draft 5 (artigo): os dois cantos que faltavam do fatorial MixUp x RandAugment num alvo ViT (os outros dois sao o
# vit_s4_cnn, sem nada, e o vit_s4_tf, com os dois). Mesma arquitetura vit_s4; o nome so da diretorio proprio.
def vit_s4_mu(num_classes=10):
    return vit_s4(num_classes)


def vit_s4_ra(num_classes=10):
    return vit_s4(num_classes)
