# -*- coding: utf8 -*-
"""[SpicaV5] 上流の data/medical_2D_dataset.py（NIfTI の肺 CT / µCT）の代わり。データローダだけ、このリポジトリのデータに合わせた。

上流のやり方（medical_2D_dataset.py）:
  - 起動時に、clinical CT 5 症例と µCT 5 症例から 1 症例あたり batch_num（2000）個の patch を「症例の中で一様な位置・スライス」で切り出して
    メモリに持つ（clinical は肺マスクの中だけ）。1 epoch = 5 × 2000 = 10,000 patch。clinical と µCT は対応させない（別々に引く）。
  - 4 回に 1 回（index % 4 == 0）は、clinical の代わりに「µCT の patch を 1/8 に縮めたもの」を入力にする（論文には書かれていない）。
ここでのやり方:
  - clinical = 実 EID512（opt.eid_dir、split_file の train 症例）、micro = PCD1024（opt.pcd1024_dir、opt.pcd_cases）。評価専用症例は必ず外す。
  - 1 epoch = opt.patches_per_epoch（10,000）個。その場で「症例を一様 → スライスを一様 → 位置を一様」に引く（上流の「症例ごとに同じ数」と同じ配分）。
    症例が多い（EID は数百）ので、最初に切り出して固定はしない（epoch ごとに引き直す）。
  - clinical と micro は別々に引く（非ペア）。肺マスクは無い（心臓の撮像で、マスクに当たるものを持っていない）。
  - 「µCT を縮めたものを入力に混ぜる」は入れていない（論文に無いため）。
  - 正規化は util/ct_io.normalize（HU の窓 → [-1, 1]）。上流はモダリティごとの min-max。
返す dict のキー（clinical / micro / clinical_paths / micro_paths）は上流と同じ。
"""
import os
import random
import time

import torch
import yaml

from data.base_dataset import BaseDataset
from util.ct_io import list_cases, normalize, read_stored

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def load_case_list(path, key):
    with open(path, encoding='utf-8') as f:
        y = yaml.safe_load(f)
    cases = y.get(key) if isinstance(y, dict) else None
    if not isinstance(cases, list) or not all(isinstance(c, str) for c in cases):
        raise RuntimeError('%s: %s は症例名のリストであること' % (path, key))
    return cases


class Spica2DDataset(BaseDataset):
    """Unpaired patches: clinical = real EID512, micro = PCD1024."""

    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        self.scale = 2 ** opt.sampling_times
        eval_only = set(load_case_list(os.path.join(REPO_ROOT, opt.eval_only_file), 'cases'))
        train_cases = load_case_list(os.path.join(REPO_ROOT, opt.split_file), 'train')

        t0 = time.time()
        self.clinical = self._select(list_cases(opt.eid_dir), train_cases, eval_only, opt.eid_dir, 'split_file の train')
        self.micro = self._select(list_cases(opt.pcd1024_dir), opt.pcd_cases, eval_only, opt.pcd1024_dir, 'pcd_cases')
        self.clinical_cases = sorted(self.clinical)
        self.micro_cases = sorted(self.micro)
        print('[spica_2D] clinical（EID）%d 症例 / %d 枚、micro（PCD1024）%d 症例 / %d 枚（列挙 %.1f s）' % (
            len(self.clinical_cases), sum(len(v) for v in self.clinical.values()),
            len(self.micro_cases), sum(len(v) for v in self.micro.values()), time.time() - t0))

        # 寸法の検査: micro の一辺 = clinical の一辺 × 倍率、patch が収まること
        a = read_stored(self.clinical[self.clinical_cases[0]][0])
        b = read_stored(self.micro[self.micro_cases[0]][0])
        if b.shape[0] != a.shape[0] * self.scale or b.shape[1] != a.shape[1] * self.scale:
            raise RuntimeError('micro（%s）の寸法が clinical（%s）× %d になっていません' % (b.shape, a.shape, self.scale))
        if opt.clinical_patch_size > min(a.shape) or opt.micro_patch_size > min(b.shape):
            raise RuntimeError('patch が画像より大きい: clinical %d / %s、micro %d / %s' % (opt.clinical_patch_size, a.shape, opt.micro_patch_size, b.shape))

    @staticmethod
    def _select(on_disk, wanted, eval_only, root, what):
        banned = sorted(c for c in wanted if c in eval_only)
        if banned:
            raise RuntimeError('%s に評価専用の症例が入っています（学習に使えません）: %s' % (what, banned))
        missing = sorted(c for c in wanted if c not in on_disk)
        if missing:
            raise RuntimeError('%s の症例が %s にありません: %s' % (what, root, missing))
        return {c: on_disk[c] for c in wanted}

    def _random_patch(self, cases, slices, size):
        path = random.choice(slices[random.choice(cases)])
        img = read_stored(path)
        x = random.randint(0, img.shape[0] - size)
        y = random.randint(0, img.shape[1] - size)
        patch = normalize(img[x:x + size, y:y + size], self.opt)
        return torch.from_numpy(patch[None]), path

    def __getitem__(self, index):
        # index は使わない（毎回その場で引く）。乱数は DataLoader が worker ごと・epoch ごとに種を変える
        clinical_slice, clinical_path = self._random_patch(self.clinical_cases, self.clinical, self.opt.clinical_patch_size)
        micro_slice, micro_path = self._random_patch(self.micro_cases, self.micro, self.opt.micro_patch_size)
        return {'clinical': clinical_slice, 'micro': micro_slice, 'clinical_paths': clinical_path, 'micro_paths': micro_path}

    def __len__(self):
        return self.opt.patches_per_epoch
