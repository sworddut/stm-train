import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from torchvision import models
from .backbone import Encoder, Decoder, Bottleneck
from .gru import ConvGRUCell

from ..utils.utility import mask_iou, split_mask_by_k

CHANNEL_EXPAND = {
    'resnet18': 1,
    'resnet34': 1,
    'resnet50': 4,
    'resnet101': 4
}

def Soft_aggregation(ps, max_obj):
    
    num_objects, H, W = ps.shape
    em = torch.zeros(1, max_obj+1, H, W).to(ps.device)
    em[0, 0, :, :] =  torch.prod(1-ps, dim=0) # bg prob
    em[0,1:num_objects+1, :, :] = ps # obj prob
    em = torch.clamp(em, 1e-7, 1-1e-7)
    logit = torch.log((em /(1-em)))

    return logit

class ResBlock(nn.Module):
    def __init__(self, indim, outdim=None, stride=1):
        super(ResBlock, self).__init__()
        if outdim == None:
            outdim = indim
        if indim == outdim and stride==1:
            self.downsample = None
        else:
            self.downsample = nn.Conv2d(indim, outdim, kernel_size=3, padding=1, stride=stride)
 
        self.conv1 = nn.Conv2d(indim, outdim, kernel_size=3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(outdim, outdim, kernel_size=3, padding=1)
 
 
    def forward(self, x):
        r = self.conv1(F.relu(x))
        r = self.conv2(F.relu(r))
 
        if self.downsample is not None:
            x = self.downsample(x)
         
        return x + r 

# 修改后的 Encoder_M，也使用 MultiBranchEncoder 处理 in_f
class Encoder_M(nn.Module):
    def __init__(self, arch):
        super(Encoder_M, self).__init__()

        resnet = models.__getattribute__(arch)(pretrained=True)

        # 1. 使用 MultiBranchEncoder 处理主输入 in_f
        self.multi_branch_f = MultiBranchEncoder() # 专门为 in_f 创建一个实例

        # 2. 保留对辅助输入 in_m 和 in_bg 的独立卷积处理
        #    这些卷积的输出通道数应与 multi_branch_f 的输出通道数一致 (通常是64)
        #    并且它们的 stride 和 padding 也应匹配，以确保空间维度在融合前一致。
        #    MultiBranchEncoder 内部的 self.fusion 是 7x7, stride=2, padding=3
        out_channels_from_multibranch = 64 # MultiBranchEncoder.fusion 的输出通道
        self.conv1_m = nn.Conv2d(1, out_channels_from_multibranch,
                                 kernel_size=7, stride=2, padding=3, bias=False)
        self.conv1_bg = nn.Conv2d(1, out_channels_from_multibranch,
                                  kernel_size=7, stride=2, padding=3, bias=False)

        # 3. 后续的 ResNet 层
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.res2 = resnet.layer1
        self.res3 = resnet.layer2
        self.res4 = resnet.layer3

        # 归一化参数（如果需要对 in_f 进行归一化）
        # 注意：MultiBranchEncoder 设计时可能没有考虑输入归一化，这需要确认
        self.register_buffer('mean_f', torch.FloatTensor([0.0177, 0.1057, 0.0970, 0.0444]).view(1,4,1,1))
        self.register_buffer('std_f', torch.FloatTensor( [0.0636, 0.1370, 0.1179, 0.1164]).view(1,4,1,1))
        # 假设 in_m 和 in_bg 不需要特别的 ImageNet 风格归一化，或者是单通道的0-1掩码等

    def forward(self, in_f, in_m, in_bg):
        # 1. 处理主输入 in_f
        # f = (in_f - self.mean_f) / self.std_f # 可选的归一化
        f = in_f # 如果不归一化
        x_f = self.multi_branch_f(f) # 输出形状 (B, 64, H/2, W/2)

        # 2. 处理辅助输入 in_m 和 in_bg
        m = torch.unsqueeze(in_m, dim=1).float() # (B, 1, H, W)
        bg = torch.unsqueeze(in_bg, dim=1).float() # (B, 1, H, W)

        x_m = self.conv1_m(m)   # 输出形状 (B, 64, H/2, W/2)
        x_bg = self.conv1_bg(bg) # 输出形状 (B, 64, H/2, W/2)

        # 3. 融合特征
        #    这里我们仍然使用加性融合，与原始 Encoder_M 保持一致
        #    也可以考虑其他融合方式，例如拼接后再通过一个1x1卷积降维
        x = x_f + x_m + x_bg

        # 4. 通过后续的 ResNet 层
        x = self.bn1(x)
        c1 = self.relu(x)
        x = self.maxpool(c1)
        r2 = self.res2(x)
        r3 = self.res3(r2)
        r4 = self.res4(r3)

        return r4, r3, r2, c1
 
class MultiBranchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 稀疏通道 (NC, DEP → R, A)
        self.sparse_conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=2, dilation=2),  # **修改 padding=2**
            nn.ReLU(inplace=True)
        )
        # 密集通道 (MVD, MBS → G, B)
        self.dense_conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),  # **原本 padding=1 正常**
            nn.ReLU(inplace=True)
        )
        # **融合通道: 7×7, stride=2, 输出通道 64**
        self.fusion = nn.Conv2d(64, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        sparse_feat = self.sparse_conv(x[:, [0,3], :, :])  # 处理 R (NC) 和 A (DEP)
        dense_feat = self.dense_conv(x[:, [1,2], :, :])    # 处理 G (MVD) 和 B (MBS)

        # print(f"sparse_feat.shape={sparse_feat.shape}, dense_feat.shape={dense_feat.shape}")  # 🛠 调试输出
        
        fused = torch.cat([sparse_feat, dense_feat], dim=1)  # 确保 (B, 32, H, W)
        return self.fusion(fused)  # **匹配 ResNet conv1**


class Encoder_Q(nn.Module):
    def __init__(self, arch):
        super(Encoder_Q, self).__init__()

        resnet = models.__getattribute__(arch)(pretrained=True)
        self.multi_branch = MultiBranchEncoder()
        self.bn1 = resnet.bn1
        self.relu = resnet.relu  # 1/2, 64
        self.maxpool = resnet.maxpool

        self.res2 = resnet.layer1 # 1/4, 256
        self.res3 = resnet.layer2 # 1/8, 512
        self.res4 = resnet.layer3 # 1/16, 1024

        self.register_buffer('mean', torch.FloatTensor([0.0177, 0.1057, 0.0970, 0.0444]).view(1,4,1,1))
        self.register_buffer('std', torch.FloatTensor( [0.0636, 0.1370, 0.1179, 0.1164]).view(1,4,1,1))

    def forward(self, in_f):
        # f = (in_f - self.mean) / self.std
        f = in_f
        x = self.multi_branch(f) 
        x = self.bn1(x)
        c1 = self.relu(x)   # 1/2, 64
        x = self.maxpool(c1)  # 1/4, 64
        r2 = self.res2(x)   # 1/4, 256
        r3 = self.res3(r2) # 1/8, 512
        r4 = self.res4(r3) # 1/16, 1024

        return r4, r3, r2, c1


class Refine(nn.Module):
    def __init__(self, inplanes, planes):
        super(Refine, self).__init__()
        self.convFS = nn.Conv2d(inplanes, planes, kernel_size=(3,3), padding=(1,1), stride=1)
        self.ResFS = ResBlock(planes, planes)
        self.ResMM = ResBlock(planes, planes)

    def forward(self, f, pm):
        s = self.ResFS(self.convFS(f))
        m = s + F.interpolate(pm, size=s.shape[2:], mode='bilinear', align_corners=False)
        m = self.ResMM(m)
        return m

class Decoder(nn.Module):
    def __init__(self, inplane, mdim, expand):
        super(Decoder, self).__init__()
        self.convFM = nn.Conv2d(inplane, mdim, kernel_size=(3,3), padding=(1,1), stride=1)
        self.ResMM = ResBlock(mdim, mdim)
        self.RF3 = Refine(128 * expand, mdim) # 1/8 -> 1/4
        self.RF2 = Refine(64 * expand, mdim) # 1/4 -> 1

        self.pred2 = nn.Conv2d(mdim, 2, kernel_size=(3,3), padding=(1,1), stride=1)

    def forward(self, r4, r3, r2, f):
        m4 = self.ResMM(self.convFM(r4))
        m3 = self.RF3(r3, m4) # out: 1/8, 256
        m2 = self.RF2(r2, m3) # out: 1/4, 256

        p2 = self.pred2(F.relu(m2))
        
        p = F.interpolate(p2, size=f.shape[2:], mode='bilinear', align_corners=False)
        return p

class Memory(nn.Module):
    def __init__(self):
        super(Memory, self).__init__()
 
    def forward(self, m_in, m_out, q_in, q_out):  # m_in: o,c,t,h,w
        _, _, H, W = q_in.size()
        no, centers, C = m_in.size()
        _, _, vd = m_out.shape
 
        qi = q_in.view(-1, C, H*W) 
        p = torch.bmm(m_in, qi) # no x centers x hw
        p = p / math.sqrt(C)
        p = torch.softmax(p, dim=1) # no x centers x hw

        mo = m_out.permute(0, 2, 1) # no x c x centers 
        mem = torch.bmm(mo, p) # no x c x hw
        mem = mem.view(no, vd, H, W)

        mem_out = torch.cat([mem, q_out], dim=1)

        return mem_out, p

class KeyValue(nn.Module):
    # Not using location
    def __init__(self, indim, keydim, valdim):
        super(KeyValue, self).__init__()
        # self.Key = nn.Linear(indim, keydim)
        # self.Value = nn.Linear(indim, valdim)
        self.Key = nn.Conv2d(indim, keydim, kernel_size=3, padding=1, stride=1)
        self.Value = nn.Conv2d(indim, valdim, kernel_size=3, padding=1, stride=1)
 
    def forward(self, x):  
        return self.Key(x), self.Value(x)

class MetaClassifier(nn.Module):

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
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels_mem, 1)

    def forward(self, feat_ref, feat):

        feat_in = torch.cat([feat_ref, feat], dim=1)
        featP = F.relu(self.convP(feat_in))
        featM = self.convM(featP)
        output = torch.sigmoid(self.fc(self.pool(featM).squeeze()))

        return output

class STAN(nn.Module):
    def __init__(self, opt):
        super(STAN, self).__init__()

        keydim = opt.keydim
        valdim = opt.valdim
        arch = opt.arch

        expand = CHANNEL_EXPAND[arch]

        self.Encoder_M = Encoder_M(arch) 
        self.Encoder_Q = Encoder_Q(arch)

        self.keydim = keydim
        self.valdim = valdim

        self.KV_M_r4 = KeyValue(256 * expand, keydim=keydim, valdim=valdim)
        self.KV_Q_r4 = KeyValue(256 * expand, keydim=keydim, valdim=valdim)

        self.Memory = Memory()
        self.Decoder = Decoder(2*valdim, 256, expand)

    def load_param(self, weight):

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
        # memorize a frame 
        # maskb = prob[:, :num_objects, :, :]
        # make batch arg list
        frame_batch = []
        mask_batch = []
        bg_batch = []
        # print('\n')
        # print(num_objects)
        for o in range(1, num_objects+1): # 1 - no
            frame_batch.append(frame)
            mask_batch.append(masks[:,o])

        for o in range(1, num_objects+1):
            bg_batch.append(torch.clamp(1.0 - masks[:, o], min=0.0, max=1.0))

        # make Batch
        frame_batch = torch.cat(frame_batch, dim=0)
        mask_batch = torch.cat(mask_batch, dim=0)
        bg_batch = torch.cat(bg_batch, dim=0)

        r4, _, _, _ = self.Encoder_M(frame_batch, mask_batch, bg_batch) # no, c, h, w
        _, c, h, w = r4.size()
        memfeat = r4
        # memfeat = self.Routine(memfeat, maskb)
        # memfeat = memfeat.view(-1, c)
        k4, v4 = self.KV_M_r4(memfeat)
        k4 = k4.permute(0, 2, 3, 1).contiguous().view(num_objects, -1, self.keydim)
        v4 = v4.permute(0, 2, 3, 1).contiguous().view(num_objects, -1, self.valdim)
        
        return k4, v4, r4

    def segment(self, frame, keys, values, num_objects, max_obj): 
        # segment one input frame

        r4, r3, r2, _ = self.Encoder_Q(frame)
        n, c, h, w = r4.size()
        # r4 = r4.permute(0, 2, 3, 1).contiguous().view(-1, c)
        k4, v4 = self.KV_Q_r4(r4)   # 1, dim, H/16, W/16
        # k4 = k4.view(n, self.keydim, -1).permute(0, 2, 1)
        # v4 = v4.view(n, self.valdim, -1).permute(0, 2, 1)

        # expand to ---  no, c, h, w
        k4e, v4e = k4.expand(num_objects,-1,-1,-1), v4.expand(num_objects,-1,-1,-1) 
        r3e, r2e = r3.expand(num_objects,-1,-1,-1), r2.expand(num_objects,-1,-1,-1)

        m4, _ = self.Memory(keys, values, k4e, v4e)
        logit = self.Decoder(m4, r3e, r2e, frame)
        ps = F.softmax(logit, dim=1)[:, 1] # no, h, w  
        # ps = torch.sigmoid(logit)[:, 1]

        logit = Soft_aggregation(ps, max_obj) # 1, K, H, W

        return logit, ps

    def forward(self, frame, mask=None, keys=None, values=None, num_objects=None, max_obj=None):

        if mask is not None: # keys
            return self.memorize(frame, mask, num_objects)
        else:
            return self.segment(frame, keys, values, num_objects, max_obj)