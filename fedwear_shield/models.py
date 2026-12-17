"""DAST-Net (proposed backbone) and the four standard HAR backbones used for comparison."""
from .config import *


class DSTC(nn.Module):
    """Depthwise-separable temporal convolution with residual path."""
    def __init__(self, cin, cout, ks=7, dil=1, drop=0.2):
        super().__init__()
        pad = (ks - 1) * dil // 2
        self.dw = nn.Conv1d(cin, cin, ks, padding=pad, dilation=dil, groups=cin, bias=False)
        self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm1d(cin), nn.BatchNorm1d(cout)
        self.dp = nn.Dropout(drop)
        self.res = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        r = self.res(x)
        x = self.dp(F.gelu(self.bn1(self.dw(x))))
        return F.gelu(self.bn2(self.pw(x))) + r

class CCA(nn.Module):
    """Cross-channel (squeeze-excitation) attention over fused feature maps."""
    def __init__(self, ch, r=4):
        super().__init__()
        b = max(ch // r, 4)
        self.fc1, self.fc2 = nn.Linear(ch, b), nn.Linear(b, ch)
    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(-1)))))
        return x * w.unsqueeze(-1), w

class DASTNet(nn.Module):
    """Multi-scale DSTC -> CCA -> DSTC refinement -> BiGRU (cuDNN) -> attentive pooling."""
    def __init__(self, cin, nc, base=64, drop=0.2, hid=128, pool_len=64):
        super().__init__()
        self.d1 = DSTC(cin, base, 7, 1, drop); self.d2 = DSTC(cin, base, 7, 2, drop); self.d3 = DSTC(cin, base, 7, 4, drop)
        self.fp = nn.Conv1d(base * 3, base * 2, 1, bias=False); self.fb = nn.BatchNorm1d(base * 2)
        self.cca = CCA(base * 2)
        self.d4 = DSTC(base * 2, base * 4, 5, 1, drop); self.d5 = DSTC(base * 4, base * 4, 5, 2, drop)
        self.pool = nn.AdaptiveAvgPool1d(pool_len)
        self.gru = nn.GRU(base * 4, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1); self.ln = nn.LayerNorm(2 * hid)
        self.head = nn.Sequential(nn.Linear(2 * hid, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, nc))
    def forward(self, x, ret_attn=False):
        x = x.transpose(1, 2)
        f = F.gelu(self.fb(self.fp(torch.cat([self.d1(x), self.d2(x), self.d3(x)], 1))))
        f, w = self.cca(f)
        f = self.pool(self.d5(self.d4(f))).transpose(1, 2)
        h, _ = self.gru(f)
        a = torch.softmax(self.att(h), 1)
        feat = self.ln((a * h).sum(1))
        out = (self.head(feat), feat)
        return out + (w,) if ret_attn else out

class CNN1D(nn.Module):
    def __init__(self, cin, nc):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(blk(cin, 64), blk(64, 128), blk(128, 128))
        self.fc = nn.Linear(128, nc)
    def forward(self, x):
        feat = self.body(x.transpose(1, 2)).mean(-1)
        return self.fc(feat), feat

class DeepConvLSTM(nn.Module):
    """Ordonez & Roggen (2016): 4 temporal conv layers + 2-layer LSTM."""
    def __init__(self, cin, nc, filters=64, hid=128):
        super().__init__()
        layers, c = [], cin
        for _ in range(4):
            layers += [nn.Conv1d(c, filters, 5, padding=2), nn.ReLU()]; c = filters
        self.conv = nn.Sequential(*layers); self.dp = nn.Dropout(0.5)
        self.lstm = nn.LSTM(filters, hid, num_layers=2, batch_first=True, dropout=0.5)
        self.fc = nn.Linear(hid, nc)
    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.lstm(self.dp(h))
        feat = o[:, -1]
        return self.fc(feat), feat

class TinyHAR(nn.Module):
    """Re-implementation following Zhou et al. (ISWC 2022): per-channel conv, cross-channel
    self-attention, channel fusion, temporal LSTM, temporal attention."""
    def __init__(self, cin, nc, f=20):
        super().__init__()
        convs, c = [], 1
        for _ in range(4):
            convs += [nn.Conv2d(c, f, (5, 1), stride=(2, 1), padding=(2, 0)), nn.ReLU(), nn.BatchNorm2d(f)]; c = f
        self.conv = nn.Sequential(*convs)
        self.ch_att = nn.TransformerEncoderLayer(d_model=f, nhead=2, dim_feedforward=2 * f, batch_first=True, dropout=0.1)
        self.fuse = nn.Linear(cin * f, 2 * f)
        self.lstm = nn.LSTM(2 * f, 2 * f, batch_first=True)
        self.t_att = nn.Linear(2 * f, 1)
        self.fc = nn.Linear(2 * f, nc)
    def forward(self, x):
        B, T, C = x.shape
        h = self.conv(x.unsqueeze(1))                       # [B,F,T',C]
        Fd, T2 = h.shape[1], h.shape[2]
        h = h.permute(0, 2, 3, 1).reshape(B * T2, C, Fd)    # channels as tokens
        h = self.ch_att(h).reshape(B, T2, C * Fd)
        h = F.relu(self.fuse(h))
        o, _ = self.lstm(h)
        a = torch.softmax(self.t_att(o), 1)
        feat = (a * o).sum(1)
        return self.fc(feat), feat

class TransformerHAR(nn.Module):
    def __init__(self, cin, nc, W, d=64):
        super().__init__()
        self.embed = nn.Conv1d(cin, d, 4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, W // 4 + 1, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=2 * d, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.fc = nn.Linear(d, nc)
    def forward(self, x):
        h = self.embed(x.transpose(1, 2)).transpose(1, 2)
        h = self.enc(h + self.pos[:, :h.shape[1]])
        feat = h.mean(1)
        return self.fc(feat), feat

BACKBONE_LABEL = {'cnn1d': '1D-CNN', 'deepconvlstm': 'DeepConvLSTM', 'tinyhar': 'TinyHAR',
                  'transformer': 'Transformer', 'dastnet': 'DAST-Net'}

def build_model(name, c_in, n_classes, window, dast_base=64, device=DEVICE):
    """Build a backbone. name in {'dastnet', 'cnn1d', 'deepconvlstm', 'tinyhar', 'transformer'}."""
    if name == 'dastnet':        m = DASTNet(c_in, n_classes, base=dast_base)
    elif name == 'cnn1d':        m = CNN1D(c_in, n_classes)
    elif name == 'deepconvlstm': m = DeepConvLSTM(c_in, n_classes)
    elif name == 'tinyhar':      m = TinyHAR(c_in, n_classes)
    elif name == 'transformer':  m = TransformerHAR(c_in, n_classes, window)
    else: raise ValueError(name)
    return m.to(device)

def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
