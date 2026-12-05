"""Run heads of a new-task 4-bit model through the UNCHANGED RTL attention testbench (alpha3/hardware/verilog/core_tb.v).

Same flow as ../transformer/attn_regression.py, but the operands come from a transformer_ext model
(result/vit_ext/<task>/hw_linear_q_s<seed>.pth, made by `run.py hw`): capture phiQ / phiK / V of every head of a
layer on one test example, check the model's own proj pre-hook against the hardware-format output, write the
stimulus with gen_attn_stimulus.export and run core_tb_attn (S, S8 words, outputs + normaliser checked per head).
Only tasks with N <= 64 fit the testbench (one head's tokens resident in the 64-deep L0/IFIFO): cifarpair64.

Compile first, in ../../hardware/sim:  iverilog -g2005 -o compiled -c filelist
Usage (env ml; vvp from env hdl):  python rtl_check.py --task cifarpair64 --layers 0 1 2 3 4 5 --examples 0 1 2
Log: result/vit_ext/<task>/rtl_check.log
"""

import argparse
import os
import re
import subprocess
import sys

import torch

import tasks
from models import TaskModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'transformer'))
from gen_attn_stimulus import export  # noqa: E402
from hw_attn import D_V  # noqa: E402

SIM = os.path.abspath(os.path.join(HERE, '..', '..', 'hardware', 'sim'))
VVP = os.path.expanduser('~/miniconda3/envs/hdl/bin/vvp')
OUT = os.path.join(HERE, '..', 'result', 'vit_ext')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='cifarpair64')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--layers', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--examples', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--zg', type=int, default=1)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    task = tasks.make(a.task)
    assert task.n_tok <= 64, 'core_tb_attn keeps one head resident in the 64-deep L0/IFIFO'
    model = TaskModel(task, 'linear').cuda()
    model.set_mode('linear_q')
    model.load_state_dict(torch.load(os.path.join(OUT, a.task, f'hw_linear_q_s{a.seed}.pth'), map_location='cuda'))
    model.set_mode('linear_q', hw_exact=True)
    model.eval()
    xt, yt = next(iter(task.test_batches(max(a.examples) + 1)))
    log = open(os.path.join(OUT, a.task, 'rtl_check.log'), 'w')
    n_pass = n_run = 0
    for L in a.layers:
        for ex in a.examples:
            attn = model.blocks[L].attn
            attn.capture, pre = {}, {}
            hk = attn.proj.register_forward_pre_hook(lambda m, i: pre.__setitem__('x', i[0].detach()))
            with torch.no_grad():
                logits = model(xt[ex:ex + 1])
            hk.remove()
            cap, attn.capture = attn.capture, None
            d = os.path.join(OUT, a.task, 'rtl_stim', f'l{L}_e{ex}')
            tag = f'{a.task} layer {L} example {ex} label {yt[ex].item()} pred {logits.argmax(-1).item()}'
            out = export(d, cap['phiq'][0].cpu(), cap['phik'][0].cpu(), cap['v'][0].cpu(), tag)
            sv = attn.vq.scale().detach().cpu()
            H, N, _ = out.shape
            rec = (out.double() * sv.double().view(H, 1, 1)).transpose(0, 1).reshape(N, H * D_V)
            err = (rec - pre['x'][0].double().cpu()).abs().max().item()
            res = subprocess.run([VVP, 'compiled', f'+dir={d}', f'+zg={a.zg}'], cwd=SIM,
                                 capture_output=True, text=True).stdout
            ok = 'RESULT: PASS' in res and err < 1e-5
            n_pass += ok; n_run += 1
            mm = re.search(r'mismatches: (\d+)', res)
            cyc = re.findall(r'cycles per head \(on-chip, excl. DRAM\): (\d+)', res)
            line = (f'{tag}: {"PASS" if ok else "FAIL"}  mismatches {mm.group(1) if mm else "?"}  '
                    f'prehook err {err:.1e}  cycles/head {cyc[0] if cyc else "?"}')
            print(line, flush=True)
            log.write(line + '\n')
            if not ok:
                log.write(res[-3000:] + '\n')
    s = f'{n_pass}/{n_run} (layer, example) cases pass, {H} heads each'
    print(s); log.write(s + '\n')


if __name__ == '__main__':
    main()
