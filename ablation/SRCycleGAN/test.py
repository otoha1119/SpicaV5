# -*- coding: utf8 -*-
"""[SpicaV5] 推論: 学習済みの G1（netG_A）で、実 EID512 を PCD-like 1024 にする。上流の medicaltest.py の代わり。

上流 medicaltest.py は NIfTI の肺 CT を 32×32 に重なりなしで切り、1 枚ずつ G1 に通して 256×256 を並べ直し、µCT との SSIM / PSNR を出す
（著者の環境の絶対パスが入っていて、そのままは動かない）。ここでは同じ「G1 だけを使う」推論を、このリポジトリの PNG で行う:
    入力  --input_dir の <case>/<slice>.png（1ch uint16、stored = HU + 1400、512×512）
    出力  --results_dir/<name>_<epoch>/<case>/<slice>.png（同じ規約、1024×1024）
    --tile_size n で上流と同じ「n×n に切って 1 枚ずつ」、0 で 1 枚を丸ごと通す。--eval は上流の同名のオプション（BN を eval モードにする）。
D と G2 は読まない。BaseModel を通さず、networks.define_G で G1 だけを作って <epoch>_net_G_A.pth を読む（重みの形は学習と同じ）。

Example（コンテナの中、このディレクトリで。通常は bash start_ablation.sh <マシン> SRCycleGAN infer --name <run> --epoch <epoch|latest>）:
        python test.py --config configs/test.yaml --name 2026_1218_0300 --epoch 200 --input_dir /workspace/DataSet/EID_v5 --cases EID-049 --gpu_ids 0
"""
import os
import time

import torch

from options.test_options import TestOptions
from models import networks
from util.ct_io import denormalize, list_cases, normalize, read_stored, super_resolve, write_png

if __name__ == '__main__':
    opt = TestOptions().parse()
    device = torch.device('cuda:%d' % opt.gpu_ids[0]) if opt.gpu_ids else torch.device('cpu')
    netG = networks.define_G(opt.medical_input_nc, opt.medical_output_nc, opt.ngf, opt.clinical2micronetG, opt.norm,
                             not opt.no_dropout, opt.init_type, opt.init_gain, opt.gpu_ids, opt.sampling_times)
    load_path = os.path.join(opt.checkpoints_dir, opt.name, '%s_net_G_A.pth' % opt.epoch)
    print('loading the model from %s' % load_path)
    module = netG.module if isinstance(netG, torch.nn.DataParallel) else netG
    module.load_state_dict(torch.load(load_path, map_location=str(device)))
    if opt.eval:
        netG.eval()

    cases = list_cases(opt.input_dir)
    if opt.cases:
        missing = [c for c in opt.cases if c not in cases]
        if missing:
            raise RuntimeError('--cases の症例が %s にありません: %s' % (opt.input_dir, missing))
        cases = {c: cases[c] for c in opt.cases}
    out_root = os.path.join(opt.results_dir, '%s_%s' % (opt.name, opt.epoch))
    scale = 2 ** opt.sampling_times
    n = 0
    t0 = time.time()
    for case, paths in cases.items():
        for path in paths:
            if n >= opt.num_test:
                break
            x = torch.from_numpy(normalize(read_stored(path), opt))[None, None].to(device)
            y = super_resolve(netG, x, scale, opt.tile_size)
            write_png(os.path.join(out_root, case, os.path.basename(path)), denormalize(y[0, 0].cpu().numpy(), opt))
            n += 1
    print('%d 枚を %s に保存（%.1f s。eval=%s、tile_size=%d）' % (n, out_root, time.time() - t0, opt.eval, opt.tile_size))
