"""Shared pieces for the GRSM revision runs: image store, class partition, final-epoch reporting."""
import json, os, random, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from hyptorch.geometry_switch import GEOMETRY

STORE = Path(os.environ.get('IMAGE_STORE', 'image_store'))
N_OLD = {'aid': 15, 'nwpu': 25, 'rssdivcs': 35}  # as stated in the manuscript
TEST_INTERVAL = int(os.environ.get('TEST_INTERVAL', 25))
CHECKPOINT_INTERVAL = int(os.environ.get('CHECKPOINT_INTERVAL', 5))
_stores = {}


def class_partition(name, total):
    """Random old/new partition. CLASS_SPLIT_SEED changes only which classes are old."""
    order = np.random.RandomState(int(os.environ.get('CLASS_SPLIT_SEED', 1))).permutation(total).tolist()
    return sorted(order[:N_OLD[name]]), sorted(order[N_OLD[name]:])


def stored_loader(name):
    """Images saved losslessly after the pipeline's own Resize(256, bicubic), which is then a no-op."""
    index = {p: i for i, p in enumerate(json.loads((STORE / f'{name}.json').read_text()))}

    def load(path):
        if name not in _stores:
            _stores[name] = np.load(STORE / f'{name}.npy', mmap_mode='r')
        return Image.fromarray(np.array(_stores[name][index[path]]))
    return load


def evaluate_now(epoch, epochs):
    return epoch + 1 == epochs or (epoch + 1) % TEST_INTERVAL == 0


def load_part(part, state):
    """geoopt keeps the Adam step in the parameter group; torch's Adam loader insists on one per parameter."""
    if type(part).__name__ != 'RiemannianAdam':
        part.load_state_dict(state); return
    assert all('step' in g for g in state['param_groups'])
    state = dict(state, state={k: dict(v, step=torch.tensor(0.)) for k, v in state['state'].items()})
    part.load_state_dict(state)
    for v in part.state.values():
        v.pop('step')


class Progress:
    def __init__(self, args, projector):
        self.args, self.projector, self.t, self.rows, self.parts = args, projector, time.time(), [], {}

    def epoch(self, epoch, loss, unlabelled=None, test=None):
        now = time.time(); s = self.projector.norm_stats; n = max(s[1], 1)
        row = dict(epoch=epoch, loss=float(loss), seconds=now - self.t, unlabelled=unlabelled, test=test,
                   tangent_norm_mean=s[0] / n, clip_fraction=s[2] / n,
                   dimensionless_radius=0.0 if GEOMETRY == 'flat' else self.args.c ** .5 * s[0] / n)
        self.projector.norm_stats = [0.0, 0, 0.0]; self.t = now; self.row = row; self.rows.append(row)
        with open(Path(self.args.log_dir) / 'history.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0 or epoch + 1 == self.args.epochs:
            self.save(epoch)
        if epoch + 1 == int(os.environ.get('STOP_AFTER_EPOCH', -1)):
            os._exit(75)  # test hook: die without any clean-up, as in a reboot

    def finish(self, method, model):
        """Final epoch only: the released code picked a best epoch using test labels."""
        keep = {k for k, v in model.named_parameters() if v.requires_grad}
        torch.save({k: v.cpu() for k, v in model.state_dict().items() if k in keep}, Path(self.args.log_dir) / 'trainable_blocks.pt')
        a = self.args
        info = dict(method=method, geometry=GEOMETRY, dataset=a.dataset_name, seed=a.seed, epochs=a.epochs, c=a.c, cr=a.cr,
                    hyper_max_weight=a.hyper_max_weight, prop_train_labels=a.prop_train_labels,
                    class_split_seed=int(os.environ.get('CLASS_SPLIT_SEED', 1)), old_classes=list(a.train_classes), final=self.row)
        (Path(a.log_dir) / 'final.json').write_text(json.dumps(info, indent=2))
        self.path.unlink(missing_ok=True)

    # ---- checkpoints: written to a temporary file, flushed, then renamed, so a crash never leaves half a file ----
    @property
    def path(self):
        return Path(os.environ['EXP_ROOT']) / 'checkpoint.pt'

    def identity(self):
        skip = {'log_dir', 'model_dir', 'model_path', 'num_workers', 'exp_root', 'logger', 'writer', 'print_freq'}
        keep = {k: str(v) for k, v in sorted(vars(self.args).items()) if k not in skip}
        return dict(keep, geometry=GEOMETRY, class_split_seed=os.environ.get('CLASS_SPLIT_SEED', '1'))

    def resume(self, model, **parts):
        """Register everything that carries state between epochs; return the first epoch to run."""
        self.model, self.parts = model, parts
        if not self.path.exists():
            return 0
        s = torch.load(self.path, map_location='cpu', weights_only=False)
        mine = self.identity()
        if s['identity'] != mine:
            raise SystemExit(f"Checkpoint belongs to other settings: {[k for k in mine if s['identity'].get(k) != mine[k]]}")
        missing = model.load_state_dict(s['model'], strict=False)
        assert not missing.unexpected_keys
        for k, v in parts.items():
            load_part(v, s['parts'][k])
        self.rows = s['rows']; self.row = self.rows[-1]
        (Path(self.args.log_dir) / 'history.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        random.setstate(s['rng']['python']); np.random.set_state(s['rng']['numpy'])
        torch.set_rng_state(s['rng']['torch']); torch.cuda.set_rng_state(s['rng']['cuda'])
        self.t = time.time()
        print(f"RESUMED after epoch {s['epoch']}", flush=True)
        return s['epoch'] + 1

    def save(self, epoch):
        keep = {k for k, v in self.model.named_parameters() if v.requires_grad}
        state = dict(epoch=epoch, identity=self.identity(), rows=self.rows,
                     model={k: v for k, v in self.model.state_dict().items() if k in keep},
                     parts={k: v.state_dict() for k, v in self.parts.items()},
                     rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        tmp = self.path.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            torch.save(state, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.path)

if os.environ.get('GPU_CAP_GIB') and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_CAP_GIB']) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory, 0)
