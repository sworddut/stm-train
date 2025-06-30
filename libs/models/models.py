import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from torchvision import models
# 假设这些是项目中的其他模块或第三方库，如果不存在或路径不对，请自行调整
from .backbone import Encoder, Decoder, Bottleneck 
from .gru import ConvGRUCell 

# 假设这些是项目中的其他工具函数，如果不存在或路径不对，请自行调整
from ..utils.utility import mask_iou, split_mask_by_k 

CHANNEL_EXPAND = {
    'resnet18': 1,
    'resnet34': 1,
    'resnet50': 4,
    'resnet101': 4
}

def Soft_aggregation(ps, max_obj):
    """
    实现 Soft Aggregation 机制，将每个对象的概率图聚合为最终的 K+1 通道 Logit 图。
    K+1 通道包括背景 (通道0) 和 K 个前景对象 (通道1到K)。
    """
    num_objects, H, W = ps.shape
    # 创建一个 (1, max_obj+1, H, W) 的张量来存储聚合后的概率
    em = torch.zeros(1, max_obj+1, H, W).to(ps.device)
    
    # 背景概率：所有前景对象概率 (1-ps) 的乘积
    em[0, 0, :, :] =  torch.prod(1-ps, dim=0) 
    
    # 前景对象概率：直接使用每个对象的概率图
    em[0,1:num_objects+1, :, :] = ps 
    
    # 限制概率值在 [1e-7, 1-1e-7] 之间，防止 logit 计算时出现 inf/-inf
    em = torch.clamp(em, 1e-7, 1-1e-7)
    
    # 将概率转换为 logit
    logit = torch.log((em /(1-em)))

    return logit

class ResBlock(nn.Module):
    """
    标准的残差块，包含两个卷积层和一个跳跃连接。
    可选的下采样层用于处理输入和输出维度不一致的情况。
    """
    def __init__(self, indim, outdim=None, stride=1):
        super(ResBlock, self).__init__()
        if outdim is None:
            outdim = indim
        
        # 如果输入输出维度或步长不同，需要进行下采样来匹配
        if indim == outdim and stride == 1:
            self.downsample = None
        else:
            self.downsample = nn.Conv2d(indim, outdim, kernel_size=3, padding=1, stride=stride)
 
        self.conv1 = nn.Conv2d(indim, outdim, kernel_size=3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(outdim, outdim, kernel_size=3, padding=1)
 
    def forward(self, x):
        # 第一个卷积层和 ReLU 激活
        r = self.conv1(F.relu(x))
        # 第二个卷积层和 ReLU 激活
        r = self.conv2(F.relu(r))
 
        # 应用跳跃连接
        if self.downsample is not None:
            x = self.downsample(x)
         
        return x + r 

class MultiBranchEncoder(nn.Module):
    """
    多分支编码器，用于处理四通道输入 (R, G, B, A) 或 (NC, MVD, MBS, DEP)。
    它将输入分成两个分支：稀疏通道和密集通道，分别进行卷积处理，然后拼接并融合。
    这个结构似乎是为特定的4通道输入设计的，例如可能代表不同的特征类型。
    """
    def __init__(self):
        super().__init__()
        # 稀疏通道 (例如 NC, DEP -> 对应原图中的 R, A)
        # padding=2, dilation=2 是为了保持特征图大小不变，同时增大感受野
        self.sparse_conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )
        # 密集通道 (例如 MVD, MBS -> 对应原图中的 G, B)
        # padding=1 是标准操作
        self.dense_conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # 融合通道: 7x7 卷积, stride=2, 输出通道 64
        # 这是为了匹配 ResNet conv1 层的输出尺寸和通道数
        self.fusion = nn.Conv2d(64, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        # 假设 x 的通道顺序是 [NC, MVD, MBS, DEP]
        # sparse_feat 处理通道0 (NC) 和通道3 (DEP)
        sparse_feat = self.sparse_conv(x[:, [0,3], :, :])
        # dense_feat 处理通道1 (MVD) 和通道2 (MBS)
        dense_feat = self.dense_conv(x[:, [1,2], :, :])
        
        # 将两个分支的特征拼接起来
        fused = torch.cat([sparse_feat, dense_feat], dim=1)  # (B, 32+32=64, H, W)
        
        # 最终通过融合层
        return self.fusion(fused)  # (B, 64, H/2, W/2)


class Encoder_M(nn.Module):
    """
    记忆编码器 (Memory Encoder)，用于编码参考帧及其掩码特征。
    输入包括主输入 (in_f，可能是RGB或多通道特征)、对象掩码 (in_m) 和背景掩码 (in_bg)。
    它将这些输入融合，并通过 ResNet 骨干网络提取多尺度特征。
    """
    def __init__(self, arch):
        super(Encoder_M, self).__init__()

        resnet = models.__getattribute__(arch)(pretrained=True)

        # 1. 使用 MultiBranchEncoder 处理主输入 in_f
        self.multi_branch_f = MultiBranchEncoder()

        # 2. 保留对辅助输入 in_m (前景掩码) 和 in_bg (背景掩码) 的独立卷积处理
        # 这些卷积的输出通道数应与 multi_branch_f 的输出通道数一致 (通常是64)
        # 并且它们的 stride 和 padding 也应匹配，以确保空间维度在融合前一致。
        out_channels_from_multibranch = 64 
        self.conv1_m = nn.Conv2d(1, out_channels_from_multibranch,
                                 kernel_size=7, stride=2, padding=3, bias=False)
        self.conv1_bg = nn.Conv2d(1, out_channels_from_multibranch,
                                  kernel_size=7, stride=2, padding=3, bias=False)

        # 3. 后续的 ResNet 层 (bn1, relu, maxpool, res2, res3, res4)
        # 这些层直接取自预训练的 ResNet 模型
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.res2 = resnet.layer1
        self.res3 = resnet.layer2
        self.res4 = resnet.layer3

        # 归一化参数，通常用于图像输入，这里用于四通道输入
        self.register_buffer('mean_f', torch.FloatTensor([0.0177, 0.1057, 0.0970, 0.0444]).view(1,4,1,1))
        self.register_buffer('std_f', torch.FloatTensor( [0.0636, 0.1370, 0.1179, 0.1164]).view(1,4,1,1))
        # 假设 in_m 和 in_bg 不需要特别的 ImageNet 风格归一化，或者是单通道的0-1掩码等

    def forward(self, in_f, in_m, in_bg):
        # 1. 处理主输入 in_f
        # f = (in_f - self.mean_f) / self.std_f # 可选的归一化，根据数据类型决定是否需要
        f = in_f 
        x_f = self.multi_branch_f(f) # 输出形状 (B, 64, H/2, W/2)

        # 2. 处理辅助输入 in_m 和 in_bg
        m = torch.unsqueeze(in_m, dim=1).float() # (B, 1, H, W)
        bg = torch.unsqueeze(in_bg, dim=1).float() # (B, 1, H, W)

        x_m = self.conv1_m(m)   # 输出形状 (B, 64, H/2, W/2)
        x_bg = self.conv1_bg(bg) # 输出形状 (B, 64, H/2, W/2)

        # 3. 融合特征，这里使用简单的加性融合
        x = x_f + x_m + x_bg

        # 4. 通过后续的 ResNet 层提取特征
        x = self.bn1(x)
        c1 = self.relu(x)   # C1 特征图，分辨率 H/2, 通道 64
        x = self.maxpool(c1)
        r2 = self.res2(x)   # R2 特征图，分辨率 H/4, 通道 256*expand
        r3 = self.res3(r2)  # R3 特征图，分辨率 H/8, 通道 512*expand
        r4 = self.res4(r3)  # R4 特征图，分辨率 H/16, 通道 1024*expand

        return r4, r3, r2, c1
 
class Encoder_Q(nn.Module):
    """
    查询编码器 (Query Encoder)，用于编码当前查询帧的特征。
    其结构与 Encoder_M 类似，但只处理主输入 (in_f)，不涉及掩码输入。
    """
    def __init__(self, arch):
        super(Encoder_Q, self).__init__()

        resnet = models.__getattribute__(arch)(pretrained=True)
        self.multi_branch = MultiBranchEncoder()
        self.bn1 = resnet.bn1
        self.relu = resnet.relu  
        self.maxpool = resnet.maxpool

        self.res2 = resnet.layer1 
        self.res3 = resnet.layer2 
        self.res4 = resnet.layer3 

        self.register_buffer('mean', torch.FloatTensor([0.0177, 0.1057, 0.0970, 0.0444]).view(1,4,1,1))
        self.register_buffer('std', torch.FloatTensor( [0.0636, 0.1370, 0.1179, 0.1164]).view(1,4,1,1))

    def forward(self, in_f):
        # f = (in_f - self.mean) / self.std # 可选的归一化
        f = in_f
        x = self.multi_branch(f) 
        x = self.bn1(x)
        c1 = self.relu(x)   # 1/2, 64 channels
        x = self.maxpool(c1)  # 1/4, 64 channels (after maxpool, channel dim remains)
        r2 = self.res2(x)   # 1/4, 256*expand channels
        r3 = self.res3(r2)  # 1/8, 512*expand channels
        r4 = self.res4(r3)  # 1/16, 1024*expand channels

        return r4, r3, r2, c1


class Refine(nn.Module):
    """
    特征提炼模块，用于从粗糙特征中恢复细粒度信息。
    它接收一个高分辨率特征 (f) 和一个低分辨率的预测掩码 (pm)，
    将低分辨率掩码上采样后与高分辨率特征融合，并通过残差块提炼。
    """
    def __init__(self, inplanes, planes):
        super(Refine, self).__init__()
        self.convFS = nn.Conv2d(inplanes, planes, kernel_size=(3,3), padding=(1,1), stride=1)
        self.ResFS = ResBlock(planes, planes)
        self.ResMM = ResBlock(planes, planes)

    def forward(self, f, pm):
        # 对高分辨率特征 f 进行卷积和残差块处理
        s = self.ResFS(self.convFS(f))
        # 将低分辨率预测掩码 pm 上采样到与 s 相同的尺寸，并与 s 相加
        m = s + F.interpolate(pm, size=s.shape[2:], mode='bilinear', align_corners=False)
        # 对融合后的特征 m 进行残差块处理
        m = self.ResMM(m)
        return m

class Decoder(nn.Module):
    """
    解码器，用于从编码器提取的特征中生成最终的分割掩码。
    它采用自上而下的方式，逐步融合高分辨率特征和上采样的低分辨率特征。
    """
    def __init__(self, inplane, mdim, expand):
        super(Decoder, self).__init__()
        # 初始融合层，将最深层特征 r4 转换为 mdim 维度
        self.convFM = nn.Conv2d(inplane, mdim, kernel_size=(3,3), padding=(1,1), stride=1)
        self.ResMM = ResBlock(mdim, mdim) # 对 mdim 维度特征进行残差处理
        # 提炼模块，用于从 r3 和 r2 融合特征
        self.RF3 = Refine(128 * expand, mdim) # r3 是 1/8 尺寸，将其融合到 mdim 维度
        self.RF2 = Refine(64 * expand, mdim)  # r2 是 1/4 尺寸，将其融合到 mdim 维度

        # 最终预测层，输出 2 通道 (前景/背景) 的 logits
        self.pred2 = nn.Conv2d(mdim, 2, kernel_size=(3,3), padding=(1,1), stride=1)

    def forward(self, r4, r3, r2, f):
        # 1. 处理最深层特征 r4
        m4 = self.ResMM(self.convFM(r4)) # m4 尺寸：1/16, mdim

        # 2. 逐步提炼特征
        # m3 尺寸：1/8, mdim (融合 r3 和上采样 m4)
        m3 = self.RF3(r3, m4) 
        # m2 尺寸：1/4, mdim (融合 r2 和上采样 m3)
        m2 = self.RF2(r2, m3) 

        # 3. 最终预测 (在 1/4 尺寸下)
        p2 = self.pred2(F.relu(m2))
        
        # 4. 将预测结果上采样到原始输入帧 f 的尺寸
        p = F.interpolate(p2, size=f.shape[2:], mode='bilinear', align_corners=False)
        return p

# --- Start of Modified Memory Class ---
class Memory(nn.Module):
    """
    基于 Transformer 的记忆模块，用于处理记忆帧的键值特征和当前查询帧的键值特征。
    它使用多层 Multi-Head Attention 来实现记忆的存取和推理。
    """
    def __init__(self, embed_dim=128, num_heads=4, num_layers=3):
        super(Memory, self).__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim # 这是 MultiheadAttention 输入/输出的特征维度

        # 多层 Multi-Head Attention
        # 注意: nn.MultiheadAttention 期望其 query, key, value 输入的特征维度都等于 embed_dim。
        # 如果你的 keydim 和 valdim 不同，你需要在这里或之前添加线性投影层来匹配 embed_dim。
        # 假设 keydim == valdim == embed_dim
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, batch_first=False)
            for _ in range(num_layers)
        ])
        
        # 每层后的 LayerNorm
        self.norms = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])
    
    def forward(self, m_in, m_out, q_in, q_out):
        # 输入维度解释 (来自 STAN.memorize 和 STAN.segment):
        # m_in: (num_objects, centers, keydim) -> 记忆的键 (Memory Keys)
        # m_out: (num_objects, centers, valdim) -> 记忆的值 (Memory Values)
        # q_in: (num_objects, keydim, H_q, W_q) -> 查询的键 (Query Keys, 从当前帧提取，并扩展到 num_objects)
        # q_out: (num_objects, valdim, H_q, W_q) -> 查询的值 (Query Values, 从当前帧提取，并扩展到 num_objects)

        # 获取维度信息
        num_objects_batch, C_q, H_q, W_q = q_in.size() # C_q 对应 STAN 中的 keydim
        _, centers, C_m_in = m_in.size()               # C_m_in 对应 STAN 中的 keydim
        _, _, C_m_out = m_out.shape                   # C_m_out 对应 STAN 中的 valdim

        # 核心断言：确保所有输入特征维度与 MultiheadAttention 的 embed_dim 匹配。
        # 否则，MultiheadAttention 内部会报错，或者需要额外的线性投影。
        # 这个断言是之前报错的根源，它强制要求 keydim == valdim == embed_dim
        assert C_q == self.embed_dim, \
            f"Query input channels ({C_q}) must match embed_dim ({self.embed_dim}). Ensure opt.keydim == opt.valdim."
        assert C_m_in == self.embed_dim, \
            f"Memory key channels ({C_m_in}) must match embed_dim ({self.embed_dim}). Ensure opt.keydim == opt.valdim."
        assert C_m_out == self.embed_dim, \
            f"Memory value channels ({C_m_out}) must match embed_dim ({self.embed_dim}). Ensure opt.keydim == opt.valdim."
            
        # 准备 MultiheadAttention 的输入： (Sequence_Length, Batch_Size, Embedding_Dimension)
        # Sequence_Length: 对于查询是 H_q * W_q (空间位置数), 对于键/值是 'centers' (记忆槽数)
        # Batch_Size: num_objects_batch (每个对象的独立处理)
        # Embedding_Dimension: self.embed_dim (特征通道数)

        # Query (来自当前帧): q_in (num_objects_batch, embed_dim, H_q, W_q) 
        # 重塑并转置为 (H_q * W_q, num_objects_batch, embed_dim)
        query = q_in.view(num_objects_batch, self.embed_dim, H_q * W_q).permute(2, 0, 1)
        
        # Key (来自记忆): m_in (num_objects_batch, centers, embed_dim) 
        # 转置为 (centers, num_objects_batch, embed_dim)
        key = m_in.permute(1, 0, 2)
        
        # Value (来自记忆): m_out (num_objects_batch, centers, embed_dim) 
        # 转置为 (centers, num_objects_batch, embed_dim)
        value = m_out.permute(1, 0, 2)

        # Transformer 堆栈的初始查询输入
        x = query 

        # 应用多层 Transformer 块
        for i in range(self.num_layers):
            # attn_out 将具有形状 (H_q * W_q, num_objects_batch, self.embed_dim)
            attn_out, _ = self.attn_layers[i](query=x, key=key, value=value)
            
            # 残差连接
            x = x + attn_out                
            # 层归一化
            x = self.norms[i](x)            

        # 将 Transformer 输出 'x' 重塑回 (num_objects_batch, embed_dim, H_q, W_q)
        # 这个 'mem' 是注意力机制的结果，代表从记忆中提取的信息
        mem = x.permute(1, 2, 0).contiguous().view(num_objects_batch, self.embed_dim, H_q, W_q)  

        # 将注意力结果 'mem' 与原始查询值 'q_out' 拼接
        # q_out 形状为 (num_objects_batch, valdim, H_q, W_q)，其中 valdim == embed_dim
        # 所以 mem_out 形状为 (num_objects_batch, 2 * valdim, H_q, W_q)
        mem_out = torch.cat([mem, q_out], dim=1) 

        # 根据用户要求，返回 None 作为第二个输出 (原始 Memory 返回注意力权重 'p')
        return mem_out, None
# --- End of Modified Memory Class ---


class KeyValue(nn.Module):
    """
    将输入特征图转换为键 (Key) 和值 (Value) 特征图的模块。
    用于记忆网络和查询网络的特征提取。
    """
    def __init__(self, indim, keydim, valdim):
        super(KeyValue, self).__init__()
        # 使用 2D 卷积而不是线性层，因为处理的是特征图
        self.Key = nn.Conv2d(indim, keydim, kernel_size=3, padding=1, stride=1)
        self.Value = nn.Conv2d(indim, valdim, kernel_size=3, padding=1, stride=1)
 
    def forward(self, x):  
        return self.Key(x), self.Value(x)

class MetaClassifier(nn.Module):
    """
    一个用于分类或匹配任务的元分类器。
    它将参考特征和查询特征拼接，通过卷积和池化层进行处理，最后输出一个 sigmoid 激活的预测。
    """
    def __init__(self, channels_in, channels_mem):
        super(MetaClassifier, self).__init__()
        self.cin = channels_in
        self.cm = channels_mem

        self.convP = nn.Conv2d(channels_in, channels_mem, kernel_size=1, padding=0, stride=1)
        self.convM = nn.Sequential(
            nn.Conv2d(channels_mem, channels_mem, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
            ResBlock(indim=channels_mem),
            nn.Conv2d(channels_mem, channels_mem, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
            ResBlock(indim=channels_mem),
            )
        self.pool = nn.AdaptiveAvgPool2d(1) # 全局平均池化到 1x1
        self.fc = nn.Linear(channels_mem, 1) # 最终全连接层输出一个标量

    def forward(self, feat_ref, feat):
        # 将参考特征和当前特征拼接
        feat_in = torch.cat([feat_ref, feat], dim=1)
        featP = F.relu(self.convP(feat_in)) # 1x1 卷积改变通道数
        featM = self.convM(featP) # 进一步处理特征
        output = torch.sigmoid(self.fc(self.pool(featM).squeeze())) # 池化、全连接、sigmoid 激活

        return output

class STAN(nn.Module):
    """
    Spatio-Temporal Attention Network (STAN) 的主模型。
    集成了记忆编码器、查询编码器、基于 Transformer 的记忆模块和解码器。
    用于视频目标分割任务。
    """
    def __init__(self, opt):
        super(STAN, self).__init__()

        keydim = opt.keydim
        valdim = opt.valdim
        arch = opt.arch # 例如 'resnet50'

        expand = CHANNEL_EXPAND[arch] # 根据 ResNet 架构确定通道扩展倍数

        self.Encoder_M = Encoder_M(arch) # 记忆编码器
        self.Encoder_Q = Encoder_Q(arch) # 查询编码器

        self.keydim = keydim
        self.valdim = valdim

        # 关键: 对于 Memory 模块中的 MultiheadAttention 来说，
        # keydim 和 valdim 必须相等。如果你的 opt.keydim 和 opt.valdim 不同，
        # 请确保在配置中将它们设置为相同的值 (例如，都设置为 512)。
        self.KV_M_r4 = KeyValue(256 * expand, keydim=keydim, valdim=valdim) # 记忆帧的键值提取
        self.KV_Q_r4 = KeyValue(256 * expand, keydim=keydim, valdim=valdim) # 查询帧的键值提取

        # 初始化新的 Memory 模块 (基于 Transformer)
        # embed_dim 设置为 valdim。这意味着 Memory 模块的 attention
        # 期望其所有输入 (查询、键、值) 的特征维度都为 valdim。
        print(opt)
        num_heads = getattr(opt, 'num_heads', 2)    # 可以从 opt 中获取，默认为 4
        num_layers = getattr(opt, 'num_layers', 2)  # 可以从 opt 中获取，默认为 3
        self.Memory = Memory(embed_dim=valdim, num_heads=num_heads, num_layers=num_layers)

        # 解码器的输入通道数必须匹配 Memory 模块的输出通道数加上 q_out 的通道数
        # Memory 模块的输出 (mem) 具有 'embed_dim' (即 valdim) 通道
        # q_out (v4e) 也具有 'valdim' 通道
        # 因此，总通道数 = valdim (来自注意力) + valdim (来自 q_out) = 2 * valdim
        self.Decoder = Decoder(2*valdim, 256, expand) 

    def load_param(self, weight):
        """
        加载预训练权重，处理键不匹配或形状不匹配的情况。
        """
        s = self.state_dict()
        for key, val in weight.items():
            if key in s and s[key].shape == val.shape:
                s[key][...] = val
            elif key not in s:
                print('ignore weight from not found key {}'.format(key))
            else:
                print('ignore weight of mistached shape in key {}'.format(key))

        self.load_state_dict(s)

    def memorize(self, frame, masks, num_objects): 
        """
        记忆阶段：将参考帧及其掩码编码为键值对，用于后续查询。
        Args:
            frame (Tensor): 参考帧，形状 (B, C, H, W)。B=1。
            masks (Tensor): 参考帧的分割掩码，形状 (B, max_obj+1, H, W)。
            num_objects (int): 实际存在的对象数量。
        Returns:
            k4 (Tensor): 记忆键，形状 (num_objects, num_centers, keydim)。
            v4 (Tensor): 记忆值，形状 (num_objects, num_centers, valdim)。
            r4 (Tensor): 原始记忆帧的深度特征，形状 (num_objects, C, H_r4, W_r4)。
        """
        frame_batch = []
        mask_batch = []
        bg_batch = []
        
        # 为每个对象准备批次输入
        for o in range(1, num_objects+1): # 遍历 1 到 num_objects
            frame_batch.append(frame)
            mask_batch.append(masks[:,o]) # 提取对应对象的掩码

        for o in range(1, num_objects+1):
            bg_batch.append(torch.clamp(1.0 - masks[:, o], min=0.0, max=1.0)) # 提取背景掩码

        # 拼接成批次张量
        frame_batch = torch.cat(frame_batch, dim=0)
        mask_batch = torch.cat(mask_batch, dim=0)
        bg_batch = torch.cat(bg_batch, dim=0)

        # 通过记忆编码器提取特征 (r4是最高层特征)
        r4, _, _, _ = self.Encoder_M(frame_batch, mask_batch, bg_batch) # 输出形状 (num_objects, C, H_r4, W_r4)
        
        memfeat = r4 # 记忆特征使用 r4
        
        # 通过 KeyValue 模块将记忆特征转换为键值对
        k4, v4 = self.KV_M_r4(memfeat) # k4: (num_objects, keydim, H_r4, W_r4), v4: (num_objects, valdim, H_r4, W_r4)
        
        # 将键值对重塑为 Memory 模块期望的序列形式
        # k4: (num_objects, HW_r4, keydim)
        # v4: (num_objects, HW_r4, valdim)
        k4 = k4.permute(0, 2, 3, 1).contiguous().view(num_objects, -1, self.keydim)
        v4 = v4.permute(0, 2, 3, 1).contiguous().view(num_objects, -1, self.valdim)
        
        return k4, v4, r4

    def segment(self, frame, keys, values, num_objects, max_obj): 
        """
        分割阶段：根据记忆键值对和当前查询帧进行分割。
        Args:
            frame (Tensor): 当前查询帧，形状 (1, C, H, W)。
            keys (Tensor): 从记忆阶段获得的记忆键，形状 (num_objects, num_centers, keydim)。
            values (Tensor): 从记忆阶段获得的记忆值，形状 (num_objects, num_centers, valdim)。
            num_objects (int): 实际存在的对象数量。
            max_obj (int): 数据集中最大的对象数量。
        Returns:
            logit (Tensor): 聚合后的分割 logits，形状 (1, max_obj+1, H, W)。
            ps (Tensor): 每个对象的原始概率图，形状 (num_objects, H, W)。
        """
        # 通过查询编码器提取当前帧的多尺度特征
        r4, r3, r2, _ = self.Encoder_Q(frame) # r4: (1, C_r4, H_r4, W_r4)

        # 通过 KeyValue 模块将查询特征转换为键值对
        k4, v4 = self.KV_Q_r4(r4)   # k4: (1, keydim, H_r4, W_r4), v4: (1, valdim, H_r4, W_r4)

        # 扩展 k4, v4, r3, r2 到 num_objects 批次大小，以便每个对象独立与记忆交互
        # 这是为了使 q_in 和 q_out 的批次维度与 Memory 模块的 batch_size (num_objects) 匹配。
        k4e, v4e = k4.expand(num_objects,-1,-1,-1), v4.expand(num_objects,-1,-1,-1) 
        r3e, r2e = r3.expand(num_objects,-1,-1,-1), r2.expand(num_objects,-1,-1,-1)

        # 调用 Memory 模块进行记忆查询
        # m4 的输出形状为 (num_objects, 2*valdim, H_r4, W_r4)
        m4, _ = self.Memory(keys, values, k4e, v4e) 
        
        # 调用解码器生成每个对象的分割 logits
        logit = self.Decoder(m4, r3e, r2e, frame) # logit 形状: (num_objects, 2, H, W)
        
        # 对每个对象的 logits 进行 softmax 得到概率图 (前景通道)
        ps = F.softmax(logit, dim=1)[:, 1] # ps 形状: (num_objects, H, W)
        
        # 使用 Soft Aggregation 聚合所有对象的概率图为最终的 K+1 通道 logits
        logit = Soft_aggregation(ps, max_obj) # logit 形状: (1, max_obj+1, H, W)

        return logit, ps

    def forward(self, frame, mask=None, keys=None, values=None, num_objects=None, max_obj=None):
        """
        模型的通用 forward 方法，根据是否提供 mask 来判断是记忆阶段还是分割阶段。
        """
        if mask is not None: # 如果提供了 mask，执行记忆操作
            return self.memorize(frame, mask, num_objects)
        else: # 如果没有提供 mask，执行分割操作
            return self.segment(frame, keys, values, num_objects, max_obj)