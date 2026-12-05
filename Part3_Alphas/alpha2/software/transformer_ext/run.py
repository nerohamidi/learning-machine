"""Train / evaluate the attention-needing tasks.

  python run.py scratch --task pathfinder --mixer softmax|linear|none --rank 8 --seed 0 --epochs 60
      one model trained from scratch -> result/vit_ext/<task>/<mixer>_r<rank>_s<seed>.{json,pth}
  python run.py hw --task pathfinder --seed 0
      the ../transformer recipe on this task, starting from the rank-8 softmax checkpoint of `scratch`:
      attention transfer (W_q, W_k only) -> finetune linear (CE + KD) -> 4-bit QAT -> eval incl. the
      bit-exact hardware attention core (hw_attn.attn_core) -> result/vit_ext/<task>/hw_s<seed>.json

The training loop is the one in ../transformer/train_vit.py (AdamW, OneCycle, label smoothing 0.1, KD T = 2,
grad clip 1), made task-generic (token tasks score only the query positions).
"""

import argparse
import copy
import json
import os
import time

import torch
import torch.nn.functional as F

import tasks
from models import TaskModel

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'result', 'vit_ext')
dev = 'cuda'
BS = 256


@torch.no_grad()
def evaluate(model, task, amp=True):
    model.eval()
    c = n = 0
    for xb, yb in task.test_batches(500):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            p = model(xb).argmax(-1)
        m = yb != -100
        c += (p[m] == yb[m]).sum().item(); n += m.sum().item()
    return 100.0 * c / n


def loss_fn(out, yb, teacher_out=None):
    out = out.float().flatten(0, -2); yb = yb.flatten()
    m = yb != -100
    out, yb = out[m], yb[m]
    loss = F.cross_entropy(out, yb, label_smoothing=0.1)
    if teacher_out is not None:
        tl = teacher_out.float().flatten(0, -2)[m]
        T = 2.0
        loss = 0.5 * loss + 0.5 * T * T * F.kl_div(F.log_softmax(out / T, 1), F.softmax(tl / T, 1),
                                                   reduction='batchmean')
    return loss


def train(model, task, epochs, lr, teacher=None, amp=True, params=None, wd=0.05, log=None):
    params = list(params if params is not None else model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps_ep = task_len(task)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_ep,
                                                pct_start=0.1 if epochs > 10 else 0.2)
    best, best_sd, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        t0, tot, k = time.time(), 0.0, 0
        for xb, yb in task.train_batches(BS):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                out = model(xb)
                tout = None
                if teacher is not None:
                    with torch.no_grad():
                        tout = teacher(xb)
                loss = loss_fn(out, yb, tout)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item(); k += 1
        acc = evaluate(model, task, amp=amp)
        hist.append(acc)
        if acc > best:
            best, best_sd = acc, copy.deepcopy(model.state_dict())
        msg = f'ep {ep:3d} loss {tot / k:.4f} test {acc:.2f} best {best:.2f} ({time.time() - t0:.1f}s)'
        print(msg, flush=True)
        if log:
            log.write(msg + '\n'); log.flush()
    model.load_state_dict(best_sd)
    return best, hist


def task_len(task):
    n = task.n_train if hasattr(task, 'n_train') else len(task.x)
    return n // BS


def attention_transfer(student, teacher, task, epochs, lr=2e-3, log=None):
    """../transformer/train_vit.attention_transfer, task-generic: only W_q / W_k (+bias) are trained so that every
    layer's linear-attention output matches the teacher's softmax output on the teacher's own layer input."""
    params = [p for a in student.attns() for m in (a.q, a.k) for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * task_len(task), pct_start=0.1)
    feats = {}
    hooks = [b.attn.register_forward_pre_hook(lambda m, inp, i=i: feats.__setitem__(i, inp[0].detach()))
             for i, b in enumerate(teacher.blocks)]
    teacher.eval(); student.train()
    for ep in range(epochs):
        tot, k = 0.0, 0
        for xb, _ in task.train_batches(BS):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                teacher(xb)
                tgt = {l: teacher.blocks[l].attn.core(feats[l]).float() for l in feats}
            loss = sum(F.mse_loss(a.core(feats[l].float()), tgt[l]) for l, a in enumerate(student.attns()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item(); k += 1
        msg = f'transfer ep {ep} mse(sum over layers) {tot / k:.5f}'
        print(msg, flush=True)
        if log:
            log.write(msg + '\n'); log.flush()
    for h in hooks:
        h.remove()


@torch.no_grad()
def attn_fidelity(student, teacher, task, n=1000):
    feats = {}
    hooks = [b.attn.register_forward_pre_hook(lambda m, inp, i=i: feats.__setitem__(i, inp[0].detach()))
             for i, b in enumerate(teacher.blocks)]
    teacher.eval(); student.eval()
    xb = torch.cat([x for x, _ in task.test_batches(n)][:1])
    teacher(xb)
    for h in hooks:
        h.remove()
    return [F.cosine_similarity(a.core(feats[l]).flatten(1), teacher.blocks[l].attn.core(feats[l]).flatten(1),
                                dim=1).mean().item() for l, a in enumerate(student.attns())]


def run_scratch(a):
    torch.manual_seed(a.seed)
    task = tasks.make(a.task)
    block = 'vit' if a.rank == 8 and a.mixer != 'linear_flex' and not a.flex else 'flex'
    mixer = 'linear' if a.mixer == 'linear_flex' else a.mixer
    if a.flex and a.mixer == 'linear':
        a.mixer = 'linear_flex'   # same math as vit.Attention 'linear' (fp32 state), filed with the rank sweep
    model = TaskModel(task, mixer, a.rank, block).to(dev)
    out = os.path.join(OUT, a.task); os.makedirs(out, exist_ok=True)
    tag = f'{a.mixer}_r{a.rank}_s{a.seed}' + (f'_e{a.epochs}' if a.tag_epochs else '')
    if os.path.exists(os.path.join(out, f'{tag}.json')) and not a.force:   # resume: finished runs are kept
        print(f'skip {a.task}/{tag}: already done (--force to retrain)')
        return
    n_param = sum(p.numel() for p in model.parameters())
    with open(os.path.join(out, f'log_{tag}.txt'), 'w') as log:
        log.write(f'{vars(a)} params {n_param}\n')
        t0 = time.time()
        best, hist = train(model, task, a.epochs, a.lr, log=log)
    res = dict(task=a.task, mixer=a.mixer, rank=a.rank, seed=a.seed, epochs=a.epochs, lr=a.lr, params=n_param,
               best_test=best, final_test=hist[-1], minutes=(time.time() - t0) / 60, hist=hist)
    print({k: v for k, v in res.items() if k != 'hist'})
    json.dump(res, open(os.path.join(out, f'{tag}.json'), 'w'), indent=1)
    torch.save(model.state_dict(), os.path.join(out, f'{tag}.pth'))


def run_hw(a):
    torch.manual_seed(a.seed)
    task = tasks.make(a.task)
    out = os.path.join(OUT, a.task)
    if os.path.exists(os.path.join(out, f'hw_s{a.seed}.json')) and not a.force:
        print(f'skip {a.task}/hw_s{a.seed}: already done (--force to rerun)')
        return
    log = open(os.path.join(out, f'log_hw_s{a.seed}.txt'), 'w')
    teacher = TaskModel(task, 'softmax').to(dev)
    # a teacher trained with --flex (FlexBlock, SDPA softmax: same function) loads too; it lacks only the LSQ scales
    # of vit.Block's QuantLinear / attention quantisers, which are initialised later from data (QAT stage)
    sd = torch.load(os.path.join(out, f'softmax_r8_s{a.seed}.pth'), map_location=dev)
    miss, unexp = teacher.load_state_dict(sd, strict=False)
    assert not unexp and all(k.endswith(('.s', '.initialised')) for k in miss), (miss, unexp)
    teacher.eval()
    res = {'teacher_softmax': evaluate(teacher, task, amp=False)}
    m = TaskModel(task, 'linear').to(dev)
    m.load_state_dict(teacher.state_dict())
    res['swap_to_linear_no_training'] = evaluate(m, task, amp=False)
    res['swap_cos'] = attn_fidelity(m, teacher, task)
    attention_transfer(m, teacher, task, a.transfer_epochs, log=log)
    res['after_attention_transfer'] = evaluate(m, task, amp=False)
    res['transfer_cos'] = attn_fidelity(m, teacher, task)
    res['linear_float_finetuned'], _ = train(m, task, a.ft_epochs, 5e-4, teacher=teacher, log=log)
    res['finetune_cos'] = attn_fidelity(m, teacher, task)
    torch.save(m.state_dict(), os.path.join(out, f'hw_linear_s{a.seed}.pth'))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m.set_mode('linear_q'); m.train()
    with torch.no_grad():   # LSQ scale initialisation on one batch
        m(next(iter(task.train_batches(500)))[0])
    res['fakequant_before_qat'] = evaluate(m, task, amp=False)
    res['linear_4bit_fakequant'], _ = train(m, task, a.qat_epochs, 2e-4, teacher=teacher, amp=False, wd=0.0, log=log)
    m.set_mode('linear_q', hw_exact=True)
    res['linear_4bit_hw_exact'] = evaluate(m, task, amp=False)
    torch.save(m.state_dict(), os.path.join(out, f'hw_linear_q_s{a.seed}.pth'))
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(out, f'hw_s{a.seed}.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['scratch', 'hw'])
    ap.add_argument('--task', required=True)
    ap.add_argument('--mixer', default='softmax', choices=['softmax', 'linear', 'linear_flex', 'none'])
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--tag_epochs', action='store_true')
    ap.add_argument('--flex', action='store_true', help='use FlexBlock also at rank 8 (SDPA softmax, for long N)')
    ap.add_argument('--transfer_epochs', type=int, default=5)
    ap.add_argument('--ft_epochs', type=int, default=30)
    ap.add_argument('--qat_epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--force', action='store_true', help='retrain even if the result json exists')
    a = ap.parse_args()
    global BS
    BS = a.bs
    (run_scratch if a.cmd == 'scratch' else run_hw)(a)


if __name__ == '__main__':
    main()
