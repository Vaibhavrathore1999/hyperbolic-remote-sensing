"""The original GCD, SimGCD and SelEx on the partitions, images, schedule and scoring of the HypCD runs.

Heads and losses are the published ones, unchanged (original/*.py); the backbone, loaders, k-means scoring and
final-epoch reporting are those of train_Hyp*.py. Settings follow run.sh, so only the method's geometry differs.
"""
import argparse, math, sys, time
import numpy as np, torch, torch.nn as nn
from torch.nn import functional as F
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader
import revision
revision.GEOMETRY = 'original'
from revision import Progress, evaluate_now
from config import exp_root, dino_pretrain_path
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from models import vision_transformer as vits
from original import gcd, selex, simgcd
from project_utils.cluster_and_log_utils import log_accs_from_preds
from project_utils.general_utils import AverageMeter, init_experiment
from train import train_HypGCD, train_HypSelEx

device = torch.device('cuda:0')


def gcd_loss(feats, labels, lab, args):
    feats = F.normalize(feats, dim=-1)
    logits, target = gcd.info_nce_logits(features=feats, args=args)
    sup = torch.stack([f[lab] for f in feats.chunk(2)], dim=1)
    return (1 - args.sup_con_weight) * F.cross_entropy(logits, target) + args.sup_con_weight * gcd.SupConLoss()(sup, labels=labels[lab])


def simgcd_loss(proj, out, labels, lab, args, epoch, distill):
    sup_logits = torch.cat([f[lab] for f in (out / 0.1).chunk(2)], dim=0)
    cls = F.cross_entropy(sup_logits, torch.cat([labels[lab]] * 2, dim=0))
    cluster = distill(out, out.detach(), epoch)
    p = (out / 0.1).softmax(dim=1).mean(dim=0)
    cluster = cluster + args.memax_weight * (-torch.sum(torch.log(p ** (-p))) + math.log(float(len(p))))
    logits, target = simgcd.info_nce_logits(features=proj)
    sup = F.normalize(torch.stack([f[lab] for f in proj.chunk(2)], dim=1), dim=-1)
    w = args.sup_con_weight
    return (1 - w) * cluster + w * cls + (1 - w) * F.cross_entropy(logits, target) + w * simgcd.SupConLoss()(sup, labels=labels[lab])


class SelExClusters:
    """Per-epoch hierarchy of semi-supervised clusters, as in SelEx's train(); euclidean, zero_one, momentum 1."""
    def __init__(self, model, loader, args):
        ids, _, protos, preds, _ = train_HypSelEx.extract_labeled_protos(model, loader, args=args)
        ids = torch.from_numpy(ids).long(); self.position = torch.zeros(int(ids.max()) + 1, dtype=torch.long); self.position[ids] = torch.arange(len(ids))
        self.position = self.position.to(device); self.preds = [p.to(device).long() for p in preds]; self.radius = []
        for p in protos:
            d = torch.cdist(p.to(device), p.to(device)); self.radius.append((d + torch.eye(len(d), device=device) * d.max()).min(dim=1)[0] / 2)

    def labels(self, uq):
        return [p[self.position[uq.to(device)]] for p in self.preds]


def selex_loss(feats, backbone, labels, lab, uq, clusters, args):
    feats = F.normalize(feats, dim=-1); levels = clusters.labels(uq)
    with torch.no_grad():
        pair = torch.cdist(backbone.detach(), backbone.detach()); conf = 0
        for i, k in enumerate(levels):
            conf = conf + (pair > 2 * clusters.radius[i][torch.cat([k, k])]).float() / 2 ** i
        conf = (conf - conf.min()) / (conf.max() - conf.min() + 0.0000001); conf = conf / conf.sum(dim=1)
    logits, target, similarity = selex.info_nce_logits(features=feats, confusion_factor=conf, args=args)
    con = selex.LabelSmoothingLoss()(logits, target, similarity, args.unsupervised_smoothing)
    both = torch.stack(feats.chunk(2), dim=1); crit = selex.SupConLoss(); sup = crit(both[lab], labels=labels[lab])
    for i, k in enumerate(levels):
        sup = sup + crit(both[:, :, :int(both.shape[-1] / 2 ** (i + 1))], labels=k) / 2 ** (i + 1)
    return (1 - args.sup_con_weight) * con + args.sup_con_weight * sup / 2


def train_epoch(M, model, head, loader, optimizer, args, epoch, record, distill, clusters):
    for step, (images, labels, uq, lab) in enumerate(loader):
        t = time.time(); labels, lab = labels.to(device), lab[:, 0].to(device).bool(); feats = model(torch.cat(images).to(device)); out = head(feats)
        if M == 'GCD': loss = gcd_loss(out, labels, lab, args)
        elif M == 'SimGCD': loss = simgcd_loss(*out, labels, lab, args, epoch, distill)
        else: loss = selex_loss(out, feats, labels, lab, uq, clusters, args)
        if not torch.isfinite(loss): raise FloatingPointError(f'loss {loss.item()} at epoch {epoch} step {step}')
        record.update(loss.item(), len(labels)); optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step % 20 == 0: print(f'Epoch: [{epoch}][{step}/{len(loader)}] loss {loss.item():.4f} step {time.time() - t:.2f}s', flush=True)


@torch.no_grad()
def test_classifier(net, loader, epoch, name, args):
    net.eval(); preds, targets = [], []
    for images, label, _ in loader:
        preds.append(net(images.to(device))[1].argmax(1).cpu().numpy()); targets.append(label.numpy())
    targets = np.concatenate(targets)
    return log_accs_from_preds(y_true=targets, y_pred=np.concatenate(preds), mask=targets < args.num_labeled_classes, T=epoch,
                               eval_funcs=args.eval_funcs, save_name=name, writer=args.writer)


def main():
    a = argparse.ArgumentParser(); add = a.add_argument
    add('--method', choices=['GCD', 'SimGCD', 'SelEx'], required=True); add('--dataset_name'); add('--batch_size', type=int); add('--num_workers', type=int); add('--epochs', type=int)
    add('--lr', type=float); add('--weight_decay', type=float); add('--momentum', type=float, default=.9); add('--transform', default='imagenet'); add('--prop_train_labels', type=float)
    add('--eval_funcs', nargs='+', default=['v2']); add('--seed', type=int, default=0); add('--grad_from_block', type=int); add('--sup_con_weight', type=float, default=.35)
    add('--memax_weight', type=float, default=1.); add('--warmup_teacher_temp_epochs', type=int, default=30); add('--unsupervised_smoothing', type=float, default=1.); add('--temperature', type=float, default=1.); add('--n_views', type=int, default=2)
    add('--use_ssb_splits', action='store_true'); add('--unbalanced', action='store_true'); add('--exp_root', default=exp_root); args = a.parse_args(); M = args.method
    train_HypGCD.set_random_seed(args.seed); train_HypSelEx.device = device; args.logger = train_HypGCD.logger
    args = get_class_splits(args); args.num_labeled_classes, args.num_unlabeled_classes = len(args.train_classes), len(args.unlabeled_classes)
    init_experiment(args, runner_name=[f'{M}_{args.dataset_name}'])
    args.c = args.cr = args.hyper_max_weight = 0.  # read by the shared reporting only
    args.interpolation, args.crop_pct, args.image_size, args.feat_dim = 3, .875, 224, 768

    model = vits.__dict__['vit_base'](); model.load_state_dict(torch.load(dino_pretrain_path, map_location='cpu'))
    for name, p in model.named_parameters():
        p.requires_grad = 'block' in name and int(name.split('.')[1]) >= args.grad_from_block
    train_tf, test_tf = get_transform(args.transform, image_size=args.image_size, args=args)
    train_set, test_set, unlabelled_set, _ = get_datasets(args.dataset_name, train_HypGCD.ContrastiveLearningViewGenerator(train_tf, args.n_views), test_tf, args)
    n_lab, n_un = len(train_set.labelled_dataset), len(train_set.unlabelled_dataset)
    w = n_lab / (n_un + n_lab) if M == 'SelEx' else n_lab / n_un  # each repository's own sampler weight
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor([1.] * n_lab + [w] * n_un), num_samples=len(train_set))
    load = lambda d, **k: DataLoader(d, num_workers=args.num_workers, batch_size=args.batch_size, **k)
    train_loader = load(train_set, sampler=sampler, drop_last=True); merged, unlabelled_loader, test_loader = load(train_set), load(unlabelled_set), load(test_set)

    distill = None
    if M == 'SimGCD':
        head = simgcd.DINOHead(in_dim=768, out_dim=args.num_labeled_classes + args.num_unlabeled_classes, nlayers=3)
        net = nn.Sequential(model, head).to(device); groups = simgcd.get_params_groups(net); distill = simgcd.DistillLoss(args.warmup_teacher_temp_epochs, args.epochs, 2, .07, .04)
    else:
        head = vits.__dict__['DINOHead'](in_dim=768, out_dim=65536, nlayers=3)
        net = nn.Sequential(model, head).to(device); groups = list(head.parameters()) + list(model.parameters())
    optimizer = SGD(groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    head.norm_stats = [0., 0, 0.]; progress = Progress(args, head)
    for epoch in range(progress.resume(model, head=head, optimizer=optimizer, scheduler=scheduler), args.epochs):
        record, clusters = AverageMeter(), None
        if M == 'SelEx':
            with torch.no_grad(): clusters = SelExClusters(model, merged, args)
        net.train(); train_epoch(M, model, head, train_loader, optimizer, args, epoch, record, distill, clusters)
        scheduler.step(); scores = [None, None]
        if evaluate_now(epoch, args.epochs):
            with torch.no_grad():
                f = (lambda l, n: test_classifier(net, l, epoch, n, args)) if M == 'SimGCD' else (lambda l, n: train_HypGCD.test_kmeans(model, l, epoch=epoch, save_name=n, args=args))
                scores = [f(unlabelled_loader, 'Train ACC Unlabelled'), f(test_loader, 'Test ACC')]
        progress.epoch(epoch, record.avg, *scores)
    progress.finish(M, model)


if __name__ == '__main__':
    main()
