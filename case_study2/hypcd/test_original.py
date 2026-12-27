"""Run each published train() and train_original.train_epoch on the same small problem; the trained weights must agree.
The published functions are read from the git history of the local clones, so local edits there do not matter."""
import ast, math, os, subprocess, tempfile, types, warnings
os.environ.setdefault('EXP_ROOT', tempfile.mkdtemp()); warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn
from torch.nn import functional as F
from torch.optim import SGD, lr_scheduler
import train.train_original as T
from models import vision_transformer as vits
from original import gcd, selex, simgcd
D = T.device; K, N, EPOCHS = 8, 64, 3

def published(repo, path, scope):
    s = subprocess.check_output(['git', '-C', os.path.join(os.environ.get('PUBLISHED_REPOS', '..'), repo), 'show', f'HEAD:{path}'], text=True)
    fn = next(n for n in ast.parse(s).body if getattr(n, 'name', '') == 'train'); exec(ast.get_source_segment(s, fn), scope); return scope['train']

class Loader(list): pass
torch.manual_seed(0); Y = torch.randint(0, K, (N,)); X = [torch.randn(N, 32) + F.one_hot(Y, K).float().repeat(1, 4) for _ in range(2)]; LAB = (Y < 4) & (torch.rand(N) < .6)
loader = Loader([([x[i] for x in X], Y[i], i, LAB[i, None].long()) for e in range(2) for i in torch.randperm(N, generator=torch.Generator().manual_seed(e)).split(32)])
levels = [(8, Y.clone()), (4, Y // 2), (2, Y // 4)]; P = [.1 * torch.randn(k, 32, generator=torch.Generator().manual_seed(k)) for k, _ in levels]; order = torch.randperm(N, generator=torch.Generator().manual_seed(9))
protos = lambda *a, **k: (order.numpy().astype(float), None, [p.clone() for p in P], [v[order].clone() for _, v in levels], dict(all_acc=0, old_acc=0, new_acc=0))
common = dict(torch=torch, nn=nn, np=np, math=math, F=F, SGD=SGD, lr_scheduler=lr_scheduler, AverageMeter=T.AverageMeter, tqdm=lambda x: x, device=D, print=lambda *a, **k: None,
              get_mean_lr=lambda o: 0, test_kmeans=lambda *a, **k: (1, 1, 1), test=lambda *a, **k: (0, 0, 0), extract_labeled_protos=protos, plot_a_loss=lambda *a: None, plot_acc=lambda *a: None)
sink = types.SimpleNamespace(add_scalar=lambda *a: None, info=lambda *a: None)
base = dict(lr=.1, momentum=.9, weight_decay=5e-5, epochs=EPOCHS, sup_con_weight=.35, sup_weight=.35, contrast_unlabel_only=False, temperature=1., n_views=2, writer=sink, logger=sink, fp16=False, memax_weight=1.,
            warmup_teacher_temp_epochs=2, warmup_teacher_temp=.07, teacher_temp=.04, print_freq=100, exp_name='x', strategy='zero_one', cluster_momentum=1, unsupervised_smoothing=1., train_report_interval=200,
            prototype_extraction_interval=1, distance='euclidean', num_labeled_classes=4, num_unlabeled_classes=4, model_path=os.path.join(tempfile.mkdtemp(), 'model.pt'), dataset_name='toy')
for M, repo, path, mod in (('GCD', 'generalized-category-discovery', 'methods/contrastive_training/contrastive_training.py', gcd), ('SimGCD', 'SimGCD', 'train.py', simgcd),
                           ('SelEx', 'SelEx', 'methods/contrastive_training/contrastive_training.py', selex)):
    args = types.SimpleNamespace(**base); torch.manual_seed(1)
    make = lambda: nn.Sequential(nn.Linear(32, 32), simgcd.DINOHead(32, K, nlayers=3) if M == 'SimGCD' else vits.DINOHead(in_dim=32, out_dim=4096, nlayers=3)).to(D)
    a, b = make(), make(); b.load_state_dict(a.state_dict()); start = {k: v.clone() for k, v in a.state_dict().items()}
    fn = published(repo, path, {**common, **{k: v for k, v in vars(mod).items() if not k.startswith('__')}, 'device': D})
    fn(a, loader, None, None, args) if M == 'SimGCD' else fn(a[1], a[0], loader, None, None, *([None] if M == 'SelEx' else []), args)
    opt = SGD(simgcd.get_params_groups(b) if M == 'SimGCD' else list(b[1].parameters()) + list(b[0].parameters()), lr=.1, momentum=.9, weight_decay=5e-5); sch = lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-4)
    T.train_HypSelEx.extract_labeled_protos = protos; dist = simgcd.DistillLoss(2, EPOCHS, 2, .07, .04)
    for e in range(EPOCHS):
        T.train_epoch(M, b[0], b[1], loader, opt, args, e, T.AverageMeter(), dist, T.SelExClusters(b[0], None, args) if M == 'SelEx' else None); sch.step()
    A, B = a.state_dict(), b.state_dict(); move = max((A[k] - start[k]).abs().max().item() for k in A); err = max((A[k] - B[k]).abs().max().item() for k in A)
    print(f'{M}: weights moved by up to {move:.2e}; difference between published loop and ours {err:.1e}'); assert move > 1e-3 and err < 1e-3 * move
print('all three match')
