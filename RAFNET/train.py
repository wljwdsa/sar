import os
import argparse
import torch as th
import torchbox as tb
import torchsar as ts
from rafnet import RAFnet
from dataset import readsamples

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"


parser = argparse.ArgumentParser()
parser.add_argument('--datacfg', type=str, default=r'/root/RAFNET/data.yaml')
parser.add_argument('--modelcfg', type=str, default=r'/root/RAFNET/rafnet.yaml')
parser.add_argument('--solvercfg', type=str, default=r'/root/RAFNET/solver.yaml')

# params in Adam
parser.add_argument('--loss_type', type=str, default='Entropy', help='Entropy, Contrast, LogFro')
parser.add_argument('--lr', type=float, default=None)
parser.add_argument('--seed', type=int, default=2020)
parser.add_argument('--size_batch', type=int, default=8)
parser.add_argument('--num_epochs', type=int, default=500)
# parser.add_argument('--optimizer', type=str, default='Adadelta')
parser.add_argument('--optimizer', type=str, default='AdamW')
# parser.add_argument('--optimizer', type=str, default='AdamW')
parser.add_argument('--scheduler', type=str, default='GaussianLR')
# parser.add_argument('--scheduler', type=str, default='LambdaLR')
# parser.add_argument('--scheduler', type=str, default='StepLR')
# parser.add_argument('--optimizer', type=str, default='SGD')
# parser.add_argument('--scheduler', type=str, default='OneCycleLR')
# parser.add_argument('--scheduler', type=str, default=None)
parser.add_argument('--snapshot_name', type=str, default='2020')

# misc
parser.add_argument('--device', type=str, default='cuda:0', help='device')
parser.add_argument('--mkpetype', type=str, default='RealPE', help='make phase error(SimPoly, SimSin...)')

cfg = parser.parse_args()

seed = cfg.seed
ftshift = True

cudaTF32, cudnnTF32 = False, False
# benchmark: if False, training is slow, if True, training is fast but conv results may be slight different for different cards.
benchmark, deterministic = True, True

datacfg = tb.loadyaml(cfg.datacfg)
modelcfg = tb.loadyaml(cfg.modelcfg)
solvercfg = tb.loadyaml(cfg.solvercfg)
solvercfg['nepoch'] = cfg.num_epochs if cfg.num_epochs is not None else solvercfg['sbatch']
solvercfg['sbatch'] = cfg.size_batch if cfg.size_batch is not None else solvercfg['sbatch']
num_epochs = solvercfg['nepoch']
size_batch = solvercfg['sbatch']

if 'SAR_AF_DATA_PATH' in os.environ.keys():
    datafolder = os.environ['SAR_AF_DATA_PATH']
else:
    datafolder = datacfg['SAR_AF_DATA_PATH']

print(cfg)
# print(datacfg)
print(modelcfg)

fileTrain = [datafolder + datacfg['filenames'][i] for i in datacfg['trainid']]
fileValid = [datafolder + datacfg['filenames'][i] for i in datacfg['validid']]
fileTest = [datafolder + datacfg['filenames'][i] for i in datacfg['testid']]



modeTrain, modeValid, modeTest = 'sequentially', 'sequentially', 'sequentially'
print("--->Train files sampling mode:", modeTrain)
print(fileTrain)
print("--->Valid files sampling mode:", modeValid)
print(fileValid)
print("--->Test files sampling mode:", modeTest)
print(fileTest)

keys = [['SI', 'mea_steplr_poly_ca', 'mea_steplr_poly_cr']]
Xtrain, catrain, crtrain = readsamples(fileTrain, keys=keys, nsamples=[1200], groups=[25], mode=modeTrain, seed=seed)
Xvalid, cavalid, crvalid = readsamples(fileValid, keys=keys, nsamples=[4000], groups=[25], mode=modeValid, seed=seed)
Xtest, catest, crtest = readsamples(fileTest, keys=keys, nsamples=[4000], groups=[25], mode=modeTest, seed=seed)

N, Na, Nr, _ = Xtrain.size()

Ntrain, Nvalid, Ntest = Xtrain.shape[0], Xvalid.shape[0], Xtest.shape[0]

xa = ts.ppeaxis(Na, norm=True, shift=ftshift, mode='2fftfreq')
xr = ts.ppeaxis(Nr, norm=True, shift=ftshift, mode='2fftfreq')

if cfg.mkpetype in ['simpoly', 'SimPoly']:
    print("---Making polynominal phase error...")
    pa, pr = ts.polype(catrain, xa), ts.polype(crtrain, xr)
    Xtrain = ts.focus(Xtrain, pa, None, isfft=True, ftshift=ftshift)
    pa, pr = ts.polype(cavalid, xa), ts.polype(crvalid, xr)
    Xvalid = ts.focus(Xvalid, pa, None, isfft=True, ftshift=ftshift)
    pa, pr = ts.polype(catest, xa), ts.polype(crtest, xr)
    Xtest = ts.focus(Xtest, pa, None, isfft=True, ftshift=ftshift)

    carange = [[-10, -10, -10, -10, -10, -10], [10, 10, 10, 10, 10, 10]]
    crrange = [[-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]
    print('~~~carange', carange)
    print('~~~crrange', crrange)
    ppeg = ts.PolyPhaseErrorGenerator(carange, crrange, seed)
    catrain, crtrain = ppeg.mkpec(n=Ntrain, seed=None)
    pa, pr = ts.polype(catrain, xa), ts.polype(crtrain, xr)
    Xtrain = ts.defocus(Xtrain, pa, None, isfft=True, ftshift=ftshift)
    cavalid, crvalid = ppeg.mkpec(n=Nvalid, seed=None)
    pa, pr = ts.polype(cavalid, xa), ts.polype(crvalid, xr)
    Xvalid = ts.defocus(Xvalid, pa, None, isfft=True, ftshift=ftshift)
    catest, crtest = ppeg.mkpec(n=Ntest, seed=None)
    pa, pr = ts.polype(catest, xa), ts.polype(crtest, xr)
    Xtest = ts.defocus(Xtest, pa, None, isfft=True, ftshift=ftshift)
    print("---Making polynominal phase error done.")

print("--->Train:", Xtrain.shape, catrain.shape, crtrain.shape)
print("--->Valid:", Xvalid.shape, cavalid.shape, crvalid.shape)
print("--->Test:", Xtest.shape, catest.shape, crtest.shape)
numSamples = N

outfolder = './snapshot/' +'best_22' + '/' + modelcfg['model'] + '/' + cfg.mkpetype + '/' + cfg.loss_type + '/' + cfg.optimizer + '/' + cfg.scheduler + '/' + cfg.snapshot_name
losslog = tb.LossLog(outfolder)

os.makedirs(outfolder + '/weights', exist_ok=True)

device = cfg.device
devicename = 'E5 2696v3' if device == 'cpu' else th.cuda.get_device_name(tb.str2num(device, int))

net = RAFnet(Na, 1, Mas=modelcfg['Mas'], lpaf=modelcfg['lpaf'], xa=xa, ftshift=ftshift, seed=seed)
print("\n=== Initializing Learnable Loss Weights ===")
for name, param in net.named_parameters():
    if 'log_var' in name:
        print(f"Detected: {name}, Initial Value: {param.item():.4f}")
print("==========================================\n")

checkpoint_path = outfolder + '/weights/'

loss_ent_func = tb.EntropyLoss('natural', cdim=-1, dim=(1, 2), reduction='mean')  # OK
loss_cts_func = tb.ContrastLoss('way1', cdim=-1, dim=(1, 2), reduction='mean')  # OK
loss_fro_func = tb.Pnorm(p=1, cdim=-1, dim=(1, 2), reduction='mean')



logdict = {}
sepoch = 1

last_epoch = sepoch - 2

opt = solvercfg['Optimizer'][cfg.optimizer]
opt['lr'] = cfg.lr if cfg.lr is not None else opt['lr']

if cfg.optimizer == 'Adam':
    optimizer = th.optim.Adam([{'params': filter(lambda p: p.requires_grad, net.parameters()), 'initial_lr': opt['lr']}], lr=opt['lr'], betas=opt['betas'], eps=opt['eps'], weight_decay=opt['weight_decay'], amsgrad=opt['amsgrad'])
if cfg.optimizer in ['adamw', 'AdamW']:
    optimizer = th.optim.AdamW([{'params': filter(lambda p: p.requires_grad, net.parameters()), 'initial_lr': opt['lr']}], lr=opt['lr'], betas=opt['betas'], eps=opt['eps'], weight_decay=opt['weight_decay'], amsgrad=opt['amsgrad'])
if cfg.optimizer in ['sgd', 'SGD']:
    opt = solvercfg['Optimizer']['AdamW']
    optimizer = th.optim.SGD(filter(lambda p: p.requires_grad, net.parameters()), lr=opt['lr'], momentum=opt['momentum'], dampening=opt['dampening'], weight_decay=opt['weight_decay'], nesterov=opt['nesterov'])

scheduler = cfg.scheduler
sch = solvercfg['LRScheduler'][cfg.scheduler]
if cfg.scheduler == 'GaussianLR':
    scheduler = tb.optim.lr_scheduler.GaussianLR(optimizer, t_eta_max=sch['t_eta_max'], sigma1=sch['sigma1'], sigma2=sch['sigma2'], eta_start=sch['eta_start'], eta_stop=sch['eta_stop'], last_epoch=last_epoch)
if cfg.scheduler == 'StepLR':
    scheduler = th.optim.lr_scheduler.StepLR(optimizer, step_size=sch['step_size'], gamma=sch['gamma'], last_epoch=last_epoch)
if cfg.scheduler == 'ExponentialLR':
    scheduler = th.optim.lr_scheduler.ExponentialLR(optimizer, gamma=sch['gamma'], last_epoch=last_epoch)
if cfg.scheduler == 'CosineAnnealingLR':
    scheduler = th.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sch['T_max'].num_epochs, eta_min=sch['eta_min'], last_epoch=last_epoch)
if cfg.scheduler == 'OneCycleLR':
    scheduler = th.optim.lr_scheduler.OneCycleLR(optimizer, opt['lr'], total_steps=None, epochs=cfg.num_epochs, steps_per_epoch=int(
        N / size_batch), pct_start=0.3, anneal_strategy='cos', cycle_momentum=True, base_momentum=0.85, max_momentum=0.95, div_factor=25.0, final_div_factor=1000.0, last_epoch=last_epoch)

if sepoch > 1:
    net.load_state_dict(logdict['network'])
    optimizer.load_state_dict(logdict['optimizer'])
    scheduler.load_state_dict(logdict['scheduler'])
    losslog.assign('train', logdict['lossestrain'])
    losslog.assign('valid', logdict['lossesvalid'])
    losslog.assign('test', logdict['lossestest'])

print("---", cfg.optimizer, opt)
print("---", cfg.scheduler, sch)
print(optimizer)
print(scheduler)

print("---", device)
print("---", devicename)
print("---Torch Version: ", th.__version__)
print("---Torch CUDA Version: ", th.version.cuda)
print("---CUDNN Version: ", th.backends.cudnn.version())
print("---CUDA TF32: ", cudaTF32)
print("---CUDNN TF32: ", cudnnTF32)
print("---CUDNN Benchmark: ", benchmark)
print("---CUDNN Deterministic: ", deterministic)

th.backends.cuda.matmul.allow_tf32 = cudaTF32
th.backends.cudnn.allow_tf32 = cudnnTF32
th.backends.cudnn.benchmark = benchmark
th.backends.cudnn.deterministic = deterministic

print(net)
net.to(device=device)

tb.device_transfer(optimizer, 'optimizer', device=device)
if sepoch == 1:
    train_total, train_ent = net.train_epoch(Xtrain, size_batch,
                                 loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, 0, optimizer, None, device)
    valid_total, valid_ent = net.valid_epoch(Xvalid, size_batch,
                                 loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, 0, device)
    test_total, test_ent = net.test_epoch(Xtest, size_batch,
                               loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, 0, device)
    
    lossmintrain = train_total
    lossminvalid = valid_total
    lossmintest = test_total
    
    print(f"Initial multi-scale losses - Train: {lossmintrain:.4f}, Valid: {lossminvalid:.4f}, Test: {lossmintest:.4f}")




    losslog.add('train', lossmintrain)
    losslog.add('valid', lossminvalid)
    losslog.add('test', lossmintest)
else:
    lossmintrain = min(losslog.get('train'))
    lossminvalid = min(losslog.get('valid'))
    lossmintest = min(losslog.get('test'))

tb.setseed(seed)
idxtrain = list(range(0, Xtrain.shape[0], int(Xtrain.shape[0] / 16)))
idxvalid = list(range(0, Xvalid.shape[0], int(Xvalid.shape[0] / 16)))
idxtest = list(range(0, Xtest.shape[0], int(Xtest.shape[0] / 16)))

best_loss_train = float('inf')
best_loss_valid = float('inf')
best_loss_test = float('inf')
best_summary = {}

for k in range(sepoch, cfg.num_epochs):

    lossvtrain_,lossvtrain = net.train_epoch(Xtrain, size_batch,
                                 loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, k, optimizer, None, device)
    if lossvtrain < best_loss_train:
        best_loss_train = lossvtrain


    if cfg.scheduler in ['GaussianLR', 'LambdaLR', 'StepLR', 'ExponentialLR', 'CosineAnnealingLR']:
        scheduler.step()

    lossvvalid_,lossvvalid = net.valid_epoch(Xvalid, size_batch,
                                 loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, k, device)
    if lossvvalid < best_loss_valid:
        best_loss_valid = lossvvalid


    lossvtest_,lossvtest = net.test_epoch(Xtest, size_batch,
                               loss_ent_func, loss_cts_func, loss_fro_func, cfg.loss_type, k, device)
    if lossvtest < best_loss_test:
        best_loss_test = lossvtest


    losslog.add('train', lossvtrain_)
    losslog.add('valid', lossvvalid_)
    losslog.add('test', lossvtest_)
    losslog.plot()

    logdict['epoch'] = k
    logdict['lossestrain'] = losslog.get('train')
    logdict['lossesvalid'] = losslog.get('valid')
    logdict['lossestest'] = losslog.get('test')
    logdict['network'] = net.state_dict()
    logdict['optimizer'] = optimizer.state_dict()

    print(f"--- Epoch [{k}/{cfg.num_epochs}] Summary ---")
    print(f"    [TRAIN] Cur: {lossvtrain:.4f} | Best: {best_loss_train:.4f}")
    print(f"    [VALID] Cur: {lossvvalid:.4f} | Best: {best_loss_valid:.4f}")
    print(f"    [TEST ] Cur: {lossvtest:.4f} | Best: {best_loss_test:.4f}")
    print("-" * 40)



    if cfg.scheduler is not None:
        logdict['scheduler'] = scheduler.state_dict()

    if lossvtrain <= lossmintrain:
        th.save(logdict, checkpoint_path + 'best_train' + '.pth.tar')
        lossmintrain = lossvtrain
        

    if lossvvalid <= lossminvalid:
        th.save(logdict, checkpoint_path + 'best_valid_' + str(k) + '.pth.tar')
        lossminvalid = lossvvalid

    if lossvtest <= lossmintest:
        th.save(logdict, checkpoint_path + 'best_test_' + str(k) + '.pth.tar')
        lossmintest = lossvtest

    th.save(logdict, checkpoint_path + 'current' + '.pth.tar')


    best_summary = {
        'best_train_loss': best_loss_train,
        'best_valid_loss': best_loss_valid,
        'best_test_loss': best_loss_test,
        'total_epochs': cfg.num_epochs,
        'loss_type': cfg.loss_type
    }

    summary_path = os.path.join(outfolder, 'training_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=== Training Final Best Results ===\n")
        for key, value in best_summary.items():
            f.write(f"{key}: {value}\n")

    print(f"Training complete. Best metrics saved to: {summary_path}")

   