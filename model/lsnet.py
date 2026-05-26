import torch
import itertools
import torch.nn as nn

from timm.models.vision_transformer import trunc_normal_
from timm.models.layers import SqueezeExcite
from timm.models.registry import register_model
from .ska import SKA

from timm.models.helpers import build_model_with_cfg
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', torch.nn.BatchNorm2d(b))
        torch.nn.init.constant_(self.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps)**0.5
        m = torch.nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation, groups=self.c.groups,
            device=c.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


class BN_Linear(torch.nn.Sequential):
    def __init__(self, a, b, bias=True, std=0.02):
        super().__init__()
        self.add_module('bn', torch.nn.BatchNorm1d(a))
        self.add_module('l', torch.nn.Linear(a, b, bias=bias))
        trunc_normal_(self.l.weight, std=std)
        if bias:
            torch.nn.init.constant_(self.l.bias, 0)

    @torch.no_grad()
    def fuse(self):
        bn, l = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        b = bn.bias - self.bn.running_mean * \
            self.bn.weight / (bn.running_var + bn.eps)**0.5
        w = l.weight * w[None, :]
        if l.bias is None:
            b = b @ self.l.weight.T
        else:
            b = (l.weight @ b[:, None]).view(-1) + self.l.bias
        m = torch.nn.Linear(w.size(1), w.size(0), device=l.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

class Residual(torch.nn.Module):
    def __init__(self, m, drop=0.):
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x):
        if self.training and self.drop > 0:
            return x + self.m(x) * torch.rand(x.size(0), 1, 1, 1,
                                              device=x.device).ge_(self.drop).div(1 - self.drop).detach()
        else:
            return x + self.m(x)

class LayerScale2d(torch.nn.Module):
    def __init__(self, dim, init_values=1e-3):
        super().__init__()
        self.gamma = torch.nn.Parameter(
            init_values * torch.ones(1, dim, 1, 1)
        )

    def forward(self, x):
        return x * self.gamma

class GRN(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = torch.nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x

class FFN(torch.nn.Module):
    def __init__(self, ed, h, use_grn=False):
        super().__init__()
        self.pw1 = Conv2d_BN(ed, h)
        self.act = torch.nn.ReLU()
        self.grn = GRN(h) if use_grn else torch.nn.Identity()
        self.pw2 = Conv2d_BN(h, ed, bn_weight_init=0)

    def forward(self, x):
        x = self.pw2(self.grn(self.act(self.pw1(x))))
        return x

class ConvGLUFFN(torch.nn.Module):
    def __init__(self, ed, h):
        super().__init__()
        self.pw1 = Conv2d_BN(ed, h * 2)
        self.act = torch.nn.ReLU()
        self.pw2 = Conv2d_BN(h, ed, bn_weight_init=0)

    def forward(self, x):
        x, gate = self.pw1(x).chunk(2, dim=1)
        return self.pw2(self.act(x) * gate)

class Attention(torch.nn.Module):
    def __init__(self, dim, key_dim, num_heads=8,
                 attn_ratio=4,
                 resolution=14):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        h = self.dh + nh_kd * 2
        self.qkv = Conv2d_BN(dim, h, ks=1)
        self.proj = torch.nn.Sequential(torch.nn.ReLU(), Conv2d_BN(
            self.dh, dim, bn_weight_init=0))
        self.dw = Conv2d_BN(nh_kd, nh_kd, 3, 1, 1, groups=nh_kd)
        points = list(itertools.product(range(resolution), range(resolution)))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = torch.nn.Parameter(
            torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer('attention_bias_idxs',
                             torch.LongTensor(idxs).view(N, N))

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):
        B, _, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, -1, H, W).split([self.nh_kd, self.nh_kd, self.dh], dim=1)
        q = self.dw(q)
        q, k, v = q.view(B, self.num_heads, -1, N), k.view(B, self.num_heads, -1, N), v.view(B, self.num_heads, -1, N)
        attn = (
            (q.transpose(-2, -1) @ k) * self.scale
            +
            (self.attention_biases[:, self.attention_bias_idxs]
             if self.training else self.ab)
        )
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).reshape(B, -1, H, W)
        x = self.proj(x)
        return x

class CoordinateAttention(torch.nn.Module):
    def __init__(self, inp, reduction=4, gate_bias=None,
                 residual_scale_init=None):
        super().__init__()
        mip = max(8, inp // reduction)
        self.conv1 = torch.nn.Conv2d(inp, mip, kernel_size=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(mip)
        self.act = torch.nn.ReLU(inplace=True)
        self.conv_h = torch.nn.Conv2d(mip, inp, kernel_size=1)
        self.conv_w = torch.nn.Conv2d(mip, inp, kernel_size=1)
        self.residual_scale = None
        if gate_bias is not None:
            torch.nn.init.constant_(self.conv_h.bias, gate_bias)
            torch.nn.init.constant_(self.conv_w.bias, gate_bias)
        if residual_scale_init is not None:
            self.residual_scale = torch.nn.Parameter(
                torch.tensor(float(residual_scale_init))
            )

    def forward(self, x):
        identity = x
        _, _, h, w = x.size()

        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        if self.residual_scale is not None:
            return identity * (1 + self.residual_scale * (a_h * a_w - 1))
        return identity * a_h * a_w

class ECALayer(torch.nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + b) / gamma))
        k_size = t if t % 2 else t + 1
        self.avg_pool = torch.nn.AdaptiveAvgPool2d(1)
        self.conv = torch.nn.Conv1d(
            1, 1, kernel_size=k_size,
            padding=(k_size - 1) // 2, bias=False
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1).sigmoid()
        return x * y

class RepVGGDW(torch.nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed
    
    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x
    
    @torch.no_grad()
    def fuse(self):
        conv = self.conv.fuse()
        conv1 = self.conv1.fuse()
        
        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias
        
        conv1_w = torch.nn.functional.pad(conv1_w, [1,1,1,1])

        identity = torch.nn.functional.pad(torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1, device=conv1_w.device), [1,1,1,1])

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)
        return conv

class RepVGGDWMixer(torch.nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)

    def forward(self, x):
        return self.conv(x) + self.conv1(x)

class RepVGGDW_Enhanced(torch.nn.Module):
    def __init__(self, ed, conv5_bn_weight_init=1) -> None:
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.conv5 = Conv2d_BN(
            ed, ed, 5, 1, 2, groups=ed,
            bn_weight_init=conv5_bn_weight_init
        )
        self.dim = ed

    def forward(self, x):
        return self.conv(x) + self.conv1(x) + self.conv5(x) + x

    @torch.no_grad()
    def fuse(self):
        conv = self.conv.fuse()
        conv1 = self.conv1.fuse()
        conv5 = self.conv5.fuse()

        conv_w = torch.nn.functional.pad(conv.weight, [1, 1, 1, 1])
        conv1_w = torch.nn.functional.pad(conv1.weight, [2, 2, 2, 2])
        identity = torch.zeros_like(conv5.weight)
        identity[:, :, 2, 2] = 1.0

        final_conv_w = conv5.weight + conv_w + conv1_w + identity
        final_conv_b = conv5.bias + conv.bias + conv1.bias

        fused = torch.nn.Conv2d(
            self.dim, self.dim, 5, 1, 2, groups=self.dim,
            device=conv5.weight.device
        )
        fused.weight.data.copy_(final_conv_w)
        fused.bias.data.copy_(final_conv_b)
        return fused

class LKP(nn.Module):
    def __init__(self, dim, lks, sks, groups):
        super().__init__()
        self.cv1 = Conv2d_BN(dim, dim // 2)
        self.act = nn.ReLU()
        self.cv2 = Conv2d_BN(dim // 2, dim // 2, ks=lks, pad=(lks - 1) // 2, groups=dim // 2)
        self.cv3 = Conv2d_BN(dim // 2, dim // 2)
        self.cv4 = nn.Conv2d(dim // 2, sks ** 2 * dim // groups, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=dim // groups, num_channels=sks ** 2 * dim // groups)
        
        self.sks = sks
        self.groups = groups
        self.dim = dim
        
    def forward(self, x):
        x = self.act(self.cv3(self.cv2(self.act(self.cv1(x)))))
        w = self.norm(self.cv4(x))
        b, _, h, width = w.size()
        w = w.view(b, self.dim // self.groups, self.sks ** 2, h, width)
        return w

class LSConv(nn.Module):
    def __init__(self, dim):
        super(LSConv, self).__init__()
        self.lkp = LKP(dim, lks=7, sks=3, groups=8)
        self.ska = SKA()
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.bn(self.ska(x, self.lkp(x))) + x

class LSConvMixer(nn.Module):
    def __init__(self, dim):
        super(LSConvMixer, self).__init__()
        self.lkp = LKP(dim, lks=7, sks=3, groups=8)
        self.ska = SKA()
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.bn(self.ska(x, self.lkp(x)))

class Block(torch.nn.Module):    
    def __init__(self,
                 ed, kd, nh=8,
                 ar=4,
                 resolution=14,
                 stage=-1, depth=-1,
                 attention_type='se',
                 rep_type='base',
                 ffn_type='base'):
        super().__init__()
            
        if depth % 2 == 0:
            if rep_type == 'base':
                self.mixer = RepVGGDW(ed)
            elif rep_type == 'enhanced':
                self.mixer = RepVGGDW_Enhanced(ed)
            elif rep_type == 'enhanced_zero':
                self.mixer = RepVGGDW_Enhanced(ed, conv5_bn_weight_init=0)
            else:
                raise ValueError(f'Unsupported rep_type: {rep_type}')

            if attention_type == 'se':
                self.se = SqueezeExcite(ed, 0.25)
            elif attention_type == 'se_r0125':
                self.se = SqueezeExcite(ed, 0.125)
            elif attention_type == 'eca':
                self.se = ECALayer(ed)
            elif attention_type == 'ca':
                self.se = CoordinateAttention(ed, reduction=4)
            elif attention_type == 'ca_lite':
                self.se = CoordinateAttention(
                    ed, reduction=16, gate_bias=2.0,
                    residual_scale_init=0.1
                )
            else:
                raise ValueError(f'Unsupported attention_type: {attention_type}')
        else:
            self.se = torch.nn.Identity()
            if stage == 3:
                self.mixer = Residual(Attention(ed, kd, nh, ar, resolution=resolution))
            else:
                self.mixer = LSConv(ed)

        if ffn_type == 'base':
            self.ffn = Residual(FFN(ed, int(ed * 2)))
        elif ffn_type == 'grn':
            self.ffn = Residual(FFN(ed, int(ed * 2), use_grn=True))
        elif ffn_type == 'glu':
            self.ffn = Residual(ConvGLUFFN(ed, int(ed * 4 / 3)))
        else:
            raise ValueError(f'Unsupported ffn_type: {ffn_type}')

    def forward(self, x):
        return self.ffn(self.se(self.mixer(x)))

class MetaFormerBlock(torch.nn.Module):
    def __init__(self,
                 ed, kd, nh=8,
                 ar=4,
                 resolution=14,
                 stage=-1, depth=-1,
                 attention_type='se',
                 rep_type='base',
                 ffn_type='base',
                 layer_scale_init=1e-3):
        super().__init__()

        self.norm1 = nn.BatchNorm2d(ed)
        self.norm2 = nn.BatchNorm2d(ed)

        if depth % 2 == 0:
            if rep_type == 'base':
                self.mixer = RepVGGDWMixer(ed)
            else:
                raise ValueError(
                    f'MetaFormerBlock only supports rep_type=base, got {rep_type}'
                )

            if attention_type == 'se':
                self.se = SqueezeExcite(ed, 0.25)
            elif attention_type == 'se_r0125':
                self.se = SqueezeExcite(ed, 0.125)
            elif attention_type == 'eca':
                self.se = ECALayer(ed)
            else:
                raise ValueError(
                    f'MetaFormerBlock only supports se/se_r0125/eca, got {attention_type}'
                )
        else:
            self.se = torch.nn.Identity()
            if stage == 3:
                self.mixer = Attention(ed, kd, nh, ar, resolution=resolution)
            else:
                self.mixer = LSConvMixer(ed)

        if ffn_type == 'base':
            self.ffn = FFN(ed, int(ed * 2))
        elif ffn_type == 'grn':
            self.ffn = FFN(ed, int(ed * 2), use_grn=True)
        elif ffn_type == 'glu':
            self.ffn = ConvGLUFFN(ed, int(ed * 4 / 3))
        else:
            raise ValueError(f'Unsupported ffn_type: {ffn_type}')

        self.ls1 = LayerScale2d(ed, init_values=layer_scale_init)
        self.ls2 = LayerScale2d(ed, init_values=layer_scale_init)

    def forward(self, x):
        x = x + self.ls1(self.se(self.mixer(self.norm1(x))))
        x = x + self.ls2(self.ffn(self.norm2(x)))
        return x

class LSNet(torch.nn.Module):
    def __init__(self, img_size=224,
                 patch_size=16,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=[64, 128, 192, 256],
                 key_dim=[16, 16, 16, 16],
                 depth=[1, 2, 3, 4],
                 num_heads=[4, 4, 4, 4],
                 distillation=False,
                 attention_type='se',
                 rep_type='base',
                 ffn_type='base',
                 meta_stages=(),
                 layer_scale_init=1e-3,
                 **kwargs):
        super().__init__()

        resolution = img_size
        self.patch_embed = torch.nn.Sequential(Conv2d_BN(in_chans, embed_dim[0] // 4, 3, 2, 1), torch.nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1), torch.nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1)
                           )

        resolution = img_size // patch_size
        attn_ratio = [embed_dim[i] / (key_dim[i] * num_heads[i]) for i in range(len(embed_dim))]
        self.blocks1 = nn.Sequential()
        self.blocks2 = nn.Sequential()
        self.blocks3 = nn.Sequential()
        self.blocks4 = nn.Sequential()
        blocks = [self.blocks1, self.blocks2, self.blocks3, self.blocks4]
        meta_stages = set(meta_stages)
        
        for i, (ed, kd, dpth, nh, ar) in enumerate(
                zip(embed_dim, key_dim, depth, num_heads, attn_ratio)):
            for d in range(dpth):
                block_cls = MetaFormerBlock if i in meta_stages else Block
                blocks[i].append(block_cls(
                    ed, kd, nh, ar, resolution, stage=i, depth=d,
                    attention_type=attention_type, rep_type=rep_type,
                    ffn_type=ffn_type, layer_scale_init=layer_scale_init
                ) if block_cls is MetaFormerBlock else block_cls(
                    ed, kd, nh, ar, resolution, stage=i, depth=d,
                    attention_type=attention_type, rep_type=rep_type,
                    ffn_type=ffn_type
                ))
            
            if i != len(depth) - 1:
                blk = blocks[i+1]
                resolution_ = (resolution - 1) // 2 + 1
                blk.append(Conv2d_BN(embed_dim[i], embed_dim[i], ks=3, stride=2, pad=1, groups=embed_dim[i]))
                blk.append(Conv2d_BN(embed_dim[i], embed_dim[i+1], ks=1, stride=1, pad=0))
                resolution = resolution_

        self.head = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else torch.nn.Identity()
        self.distillation = distillation
        if distillation:
            self.head_dist = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else torch.nn.Identity()
            
        self.num_classes = num_classes
        self.num_features = embed_dim[-1]

    @torch.jit.ignore # type: ignore
    def no_weight_decay(self):
        return {x for x in self.state_dict().keys() if 'attention_biases' in x}

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.blocks1(x)
        x = self.blocks2(x)
        x = self.blocks3(x)
        x = self.blocks4(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        if self.distillation:
            x = self.head(x), self.head_dist(x)
            if not self.training:
                x = (x[0] + x[1]) / 2
        else:
            x = self.head(x)
        return x

def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': (4, 4),
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.0.c', 'classifier': ('head.linear', 'head_dist.linear'),
        **kwargs
    }

default_cfgs = dict(
    lsnet_t = _cfg(hf_hub='jameslahm/lsnet_t'),
    lsnet_t_distill = _cfg(hf_hub='jameslahm/lsnet_t_distill'),
    lsnet_s = _cfg(hf_hub='jameslahm/lsnet_s'),
    lsnet_s_distill = _cfg(hf_hub='jameslahm/lsnet_s_distill'),
    lsnet_b = _cfg(hf_hub='jameslahm/lsnet_b'),
    lsnet_b_distill = _cfg(hf_hub='jameslahm/lsnet_b_distill'),
)

def _create_lsnet(variant, pretrained=False, **kwargs):
    model = build_model_with_cfg(
        LSNet,
        variant,
        pretrained,
        default_cfg=default_cfgs[variant],
        **kwargs,
    )
    return model

def _check_modified_pretrained(pretrained, variant):
    if pretrained:
        raise ValueError(
            f'Pretrained weights are not registered for {variant}. '
            'Use pretrained=False and pass a checkpoint through --finetune if needed.'
        )

@register_model
def lsnet_t(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation, 
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  )
    return model

@register_model
def lsnet_t_ca(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_ca')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='ca',
                  rep_type='base',
                  )
    return model

@register_model
def lsnet_t_ca_lite(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_ca_lite')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='ca_lite',
                  rep_type='base',
                  )
    return model

@register_model
def lsnet_t_eca(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_eca')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='eca',
                  rep_type='base',
                  )
    return model

@register_model
def lsnet_t_se_r0125(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_se_r0125')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se_r0125',
                  rep_type='base',
                  )
    return model

@register_model
def lsnet_t_grn_ffn(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_grn_ffn')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se',
                  rep_type='base',
                  ffn_type='grn',
                  )
    return model

@register_model
def lsnet_t_meta_stage34(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_meta_stage34')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se',
                  rep_type='base',
                  ffn_type='base',
                  meta_stages=(2, 3),
                  layer_scale_init=1e-3,
                  )
    return model

@register_model
def lsnet_t_meta_stage34_glu(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_meta_stage34_glu')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se',
                  rep_type='base',
                  ffn_type='glu',
                  meta_stages=(2, 3),
                  layer_scale_init=1e-3,
                  )
    return model

@register_model
def lsnet_t_rep(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_rep')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se',
                  rep_type='enhanced',
                  )
    return model

@register_model
def lsnet_t_rep_zero(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_rep_zero')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='se',
                  rep_type='enhanced_zero',
                  )
    return model

@register_model
def lsnet_t_ca_rep(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    _check_modified_pretrained(pretrained, 'lsnet_t_ca_rep')
    model = _create_lsnet("lsnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes,
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[64, 128, 256, 384],
                  depth=[0, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  attention_type='ca',
                  rep_type='enhanced',
                  )
    return model

@register_model
def lsnet_s(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_lsnet("lsnet_s" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[96, 192, 320, 448],
                  depth=[1, 2, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  )
    return model

@register_model
def lsnet_b(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_lsnet("lsnet_b" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation,
                  img_size=224,
                  patch_size=8,
                  embed_dim=[128, 256, 384, 512],
                  depth=[4, 6, 8, 10],
                  num_heads=[3, 3, 3, 4],
                  )
    return model

@register_model
def lsnet_t_distill(**kwargs):
    kwargs["distillation"] = True
    return lsnet_t(**kwargs)

@register_model
def lsnet_s_distill(**kwargs):
    kwargs["distillation"] = True
    return lsnet_s(**kwargs)

@register_model
def lsnet_b_distill(**kwargs):
    kwargs["distillation"] = True
    return lsnet_b(**kwargs)
