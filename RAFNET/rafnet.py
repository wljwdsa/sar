import time
import torch as th
import torch.nn as nn
import torchbox as tb
import torchsar as ts
from torch.nn.parameter import Parameter
from collections import OrderedDict
from dataset import saveimage
import matplotlib.pyplot as plt
import torch.nn.functional as F

class HorizontalChannelAttention(nn.Module):

    def __init__(self, channels, reduction=32, eca_k_size=5):
        super(HorizontalChannelAttention, self).__init__()
        
        reduction_channels = max(8, channels // reduction)
        self.h_conv1 = nn.Conv2d(channels, reduction_channels, kernel_size=1)
        self.h_bn = nn.BatchNorm2d(reduction_channels)
        self.h_act = nn.Hardswish()
        self.h_conv_out = nn.Conv2d(reduction_channels, channels, kernel_size=1)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=eca_k_size, 
                                  padding=(eca_k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        x_h = F.adaptive_avg_pool2d(x, (1, w)) 
        h_att = self.h_conv1(x_h)
        h_att = self.h_bn(h_att)
        h_att = self.h_act(h_att)
        h_att = self.h_conv_out(h_att)
        h_weight = th.sigmoid(h_att)
        
   
        out = x * h_weight
        

        y = self.avg_pool(out) 
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        c_weight = self.sigmoid(y)
        
        out = out * c_weight
        
        return out + identity





class Focuser(th.nn.Module):
    def __init__(self, Na, Nr, mas, convp=[[16, 17, 1]], xa=None, ftshift=True, use_attention=False):
        super(Focuser, self).__init__()


        self.Na = Na
        self.Nr = Nr
        self.mas = mas
        self.ftshift = ftshift
        self.Ma = len(mas)

        FD = OrderedDict()
        
        in_channels = 2 

        self.num_layers = len(convp)  

        
        for i, p in enumerate(convp):
            layer_idx = i + 1
            out_channels = p[0]
            
            FD['conv' + str(layer_idx)] = th.nn.Conv2d(
                in_channels, out_channels, kernel_size=tuple(p[1:3]), 
                stride=tuple(p[3:5]), padding=tuple(p[5:7]), 
                dilation=tuple(p[7:9]), groups=p[9]
            )
            FD['in' + str(layer_idx)] = th.nn.InstanceNorm2d(out_channels)
            FD['relu' + str(layer_idx)] = th.nn.LeakyReLU()
            FD['attention' + str(layer_idx)] = HorizontalChannelAttention(out_channels)
            
            in_channels = out_channels

        FD['gapool'] = th.nn.AdaptiveAvgPool2d((1, 1))
        self.features = th.nn.Sequential(FD)
        
        self.coefs = th.nn.Sequential(OrderedDict([
            ('fc1', th.nn.Linear(in_channels, 128)),
            ('relu1', th.nn.LeakyReLU()),
            ('drop1', th.nn.Dropout(p=0.5, inplace=True)),
            ('fc2', th.nn.Linear(128, self.Ma)),
        ]))

        if xa is None:
            xa = ts.ppeaxis(Na, norm=True, shift=ftshift, mode='fftfreq')
        xa = xa.reshape(1, Na)

        xas = th.tensor([])
        for ma in mas:
            xas = th.cat((xas, xa ** ma), axis=0)
        self.xa = Parameter(xa, requires_grad=False)
        self.xas = Parameter(xas, requires_grad=False)

    def forward(self, X):
        d = X.dim()

        Y = th.stack((X[..., 0], X[..., 1]), dim=1)
        Y = self.features(Y)

        Y = Y.view(Y.size(0), -1)  # N-Na
        ca = self.coefs(Y)  # N-Ma
        pa = th.matmul(ca, self.xas)  # N-Ma x Ma-Na

        sizea = [1] * d
        sizea[0], sizea[-3], sizea[-2], sizea[-1] = pa.size(0), pa.size(1), 1, 2
        epa = th.stack((th.cos(pa), -th.sin(pa)), dim=-1)
        epa = epa.reshape(sizea)

        X = tb.fft(X, n=None, cdim=-1, dim=-3, keepcdim=True, norm=None, shift=self.ftshift)
        X = tb.ematmul(X, epa, cdim=-1)
        X = tb.ifft(X, n=None, cdim=-1, dim=-3, keepcdim=True, norm=None, shift=self.ftshift)

        return X, ca

def weights_init(m):
    if isinstance(m, th.nn.Conv2d):
        th.nn.init.orthogonal_(m.weight.data, th.nn.init.calculate_gain('leaky_relu'))
        if m.bias is not None: m.bias.data.zero_()
    if isinstance(m, th.nn.Linear):
        th.nn.init.orthogonal_(m.weight.data, th.nn.init.calculate_gain('leaky_relu'))
        if m.bias is not None: m.bias.data.zero_()

class RAFnet(th.nn.Module):
    def __init__(self, Na, Nr, Mas=[[2, 3]], Mrs=None, lpaf=[[[32, 11, 1]]], lprf=None, xa=None, ftshift=True, seed=None,use_attention=[True,False,False]):
        super(RAFnet, self).__init__()
        self.Na, self.Nr, self.Mas, self.ftshift, self.seed = Na, Nr, Mas, ftshift, seed
        
        
        self.focusers = []
        if self.seed is not None: th.manual_seed(seed)
        self.Ma = 0
        for mas, convp,att_flag in zip(Mas, lpaf,use_attention):
            focusern = Focuser(Na, Nr, mas, convp, xa, ftshift,att_flag)
            focusern.apply(weights_init)
            self.Ma += len(mas)
            self.focusers.append(focusern)
       

        self.focusers = th.nn.ModuleList(self.focusers)
        self.Nf = len(self.focusers)

    def forward(self, X):
        cas = th.tensor([], device=X.device)
        inter_images = []  
        
        for n in range(self.Nf):
            X, ca = self.focusers[n](X)  
            cas = th.cat((cas, ca), axis=1)
            inter_images.append(X)  
        
        return X, cas, inter_images
        
    
    
    def multi_scale_image_loss(self, inter_images, loss_ent_func):
        weights = [0.2, 0.2, 1.0]
   
        total_loss = 0.0
        for img, w in zip(inter_images, weights):
            total_loss += w * loss_ent_func(img)
        return total_loss

    def train_epoch(self, X, sizeBatch, loss_ent_func, loss_cts_func, loss_fro_func, loss_type, epoch, optimizer, scheduler, device):
        self.train()
        tstart = time.time()
        numSamples = X.shape[0]
        numBatch = int(numSamples / sizeBatch)
        idx = tb.randperm(0, numSamples, numSamples)
        lossENTv, lossCTSv, lossFROv, lossvtrain = 0., 0., 0., 0.
        for b in range(numBatch):
            i = idx[b * sizeBatch:(b + 1) * sizeBatch]
            xi = X[i].to(device)
            optimizer.zero_grad()
            fi, casi, inter_images = self.forward(xi)
            lossCTS = loss_cts_func(fi)
      
            loss = self.multi_scale_image_loss(inter_images, loss_ent_func)
            lossENT = loss_ent_func(fi)

          
            loss.backward()
            lossvtrain += loss.item()
            lossCTSv += lossCTS.item()
            lossENTv += lossENT.item()
            optimizer.step()
            
        tend = time.time()
        lossvtrain /= numBatch
        lossENTv /=numBatch
        
        print("--->Train epoch: %d, loss: %.4f, entropy: %.4f, contrast: %.4f , time: %.2fs" %
              (epoch, lossvtrain, lossENTv , lossCTSv / numBatch,  tend - tstart))
        return lossvtrain,lossENTv 

    def valid_epoch(self, X, sizeBatch, loss_ent_func, loss_cts_func, loss_fro_func, loss_type, epoch, device):
        self.eval()
        tstart = time.time()
        numSamples = X.shape[0]
        numBatch = int(numSamples / sizeBatch)
        idx = list(range(numSamples))
        lossENTv, lossCTSv, lossFROv, lossvvalid = 0., 0., 0., 0.
        

        with th.no_grad():
            for b in range(numBatch):
                i = idx[b * sizeBatch:(b + 1) * sizeBatch]
                xi = X[i].to(device)
                fi, casi, inter_images = self.forward(xi)

                lossCTS = loss_cts_func(fi)
                loss = self.multi_scale_image_loss(inter_images, loss_ent_func)
                lossENT = loss_ent_func(fi)


                lossvvalid += loss.item()
                lossCTSv += lossCTS.item()
                lossENTv += lossENT.item()

        tend = time.time()
        lossvvalid /= numBatch
        lossENTv /=numBatch

        print("--->Valid epoch: %d, loss: %.4f, entropy: %.4f, contrast: %.4f, time: %ss" %
              (epoch, lossvvalid, lossENTv, lossCTSv / numBatch, tend - tstart))
        return lossvvalid,lossENTv

    def test_epoch(self, X, sizeBatch, loss_ent_func, loss_cts_func, loss_fro_func, loss_type, epoch, device):
        self.eval()

        tstart = time.time()
        numSamples = X.shape[0]
        numBatch = int(numSamples / sizeBatch)
        idx = list(range(numSamples))
        
        lossENTv, lossCTSv, lossvtest = 0., 0., 0.
        
    

        with th.no_grad():
            for b in range(numBatch):
                i = idx[b * sizeBatch:(b + 1) * sizeBatch]
                xi = X[i].to(device)

                fi, casi, inter_images = self.forward(xi)

                lossCTS = loss_cts_func(fi)

                loss = self.multi_scale_image_loss(inter_images, loss_ent_func)
                lossENT = loss_ent_func(fi)



                lossvtest += loss.item()
                lossCTSv += lossCTS.item()
                lossENTv += lossENT.item()

        tend = time.time()
        lossvtest /= numBatch
        lossENTv /=numBatch

        print("--->Test epoch: %d, loss: %.4f, entropy: %.4f, contrast: %.4f, time: %ss" %
              (epoch, lossvtest, lossENTv, lossCTSv / numBatch, tend - tstart))

        return lossvtest,lossENTv

    def visual_epoch(self, X, sizeBatch, loss_ent_func, loss_cts_func, device):
        self.eval()

        numSamples = X.shape[0]

        numBatch = int(numSamples / sizeBatch)
        idx = list(range(numSamples))
        Y = th.zeros_like(X)
        with th.no_grad():
            for n in range(self.Nf):
                tstart = time.time()
                for b in range(numBatch):
                    i = idx[b * sizeBatch:(b + 1) * sizeBatch]
                    xi = X[i]
                    xi = xi.to(device)

                    pyi, _ = self.focusers[n](xi)
                    Y[i] = pyi.detach().cpu()

                tend = time.time()
                lossentv = loss_ent_func(Y).item()
                lossctsv = loss_cts_func(Y).item()
                X = Y

                print('Focuser: %d, Entropy: %.4f, Contrast: %.4f, Time: %.2fs' % (n, lossentv, lossctsv, tend - tstart))
                saveimage(X, X, [0, 1, 2], prefixname='visual%d' % n, outfolder='snapshot/')





if __name__ == '__main__':

    seed = 2020
    device = 'cuda:0'
    N, Na, Nr = 4, 25, 26

    th.random.manual_seed(seed)
    X = th.randn(N, Na, Nr, 2)

    net = Focuser(Na, Nr, mas=[2, 3], convp=[[16, 11, 1, 1, 1, 0, 0, 1, 1, 1]])
    net = net.to(device)
    X = X.to(device)
    Y, ca = net.forward(X)

    print(Y.shape)
    # print(ca)

    net = RAFnet(Na, Nr, Mas=[[2, 3], [4, 5], [6, 7]], lpaf=[[[8, 11, 1, 1, 1, 0, 0, 1, 1, 1]], [[16, 7, 1, 1, 1, 0, 0, 1, 1, 1]], [[32, 5, 1, 1, 1, 0, 0, 1, 1, 1]]], seed=2020)
    net = net.to(device)

    # print(net)

    Y, cas = net.forward(X)
    print(Y.shape, cas.shape)
    print(Y[0, 0, 0])
    # print(net.cas)