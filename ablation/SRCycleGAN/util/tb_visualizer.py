"""[SpicaV5] 上流の util/visualizer.py（visdom + HTML、8bit の RGB 画像用）の代わり。train.py から呼ばれるメソッド名は上流と同じにしてある。

出すもの（<checkpoints_dir>/<name>/ の下）:
  tb/            TensorBoard
                   loss/*              損失 12 個（print_freq ごと）
                   lr、perf/img_per_sec、perf/epoch、perf/epoch_sec
                   patch/*             学習中の patch（real_A, fake_B, rec_A, real_B, fake_A, rec_B。display_freq ごと）
                   preview/panel       epoch 末: 入力 EID（最近傍で 2 倍）| G1 の出力 | 見比べ用の PCD1024 を横に並べ、1/2 に縮めた絵
                   preview/crop        同じ 3 枚の中央 256×256（等倍。鋭さとノイズの粒を見る）
                   preview/fake_B      G1 の出力だけ（等倍）
  loss_log.txt   上流と同じ書式の損失の行
  preview/       epoch 末に opt.preview_eid を 1 枚丸ごと G1 に通した 16bit PNG（epoch_NNN.png）と、入力 00_eid.png・見比べ用 01_pcd.png
"""
import os
import subprocess
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from util.ct_io import denormalize, normalize, read_stored, super_resolve, to_display, write_png


class Visualizer():
    def __init__(self, opt):
        self.opt = opt
        self.run_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.writer = SummaryWriter(log_dir=os.path.join(self.run_dir, 'tb'))
        self.log_name = os.path.join(self.run_dir, 'loss_log.txt')
        with open(self.log_name, 'a') as log_file:
            log_file.write('================ Training Loss (%s) ================\n' % time.strftime('%c'))
        self.preview_dir = os.path.join(self.run_dir, 'preview')
        self.preview_in = None
        self.echo = print   # 進捗バーを使うときは train.py が bar.write に差し替える
        if opt.tb_port > 0:  # この run だけを映す TensorBoard。学習が終わっても残る（止めるのは start_ablation.sh）
            log = open(os.path.join(self.run_dir, 'tensorboard.log'), 'w')
            subprocess.Popen(['tensorboard', '--logdir', os.path.join(self.run_dir, 'tb'), '--port', str(opt.tb_port), '--bind_all'],
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print('[visualizer] TensorBoard: http://localhost:%d（logdir %s）' % (opt.tb_port, os.path.join(self.run_dir, 'tb')))

    def reset(self):
        pass

    def _show(self, x):
        return to_display(x, self.opt, self.opt.display_hu_min, self.opt.display_hu_max)

    def display_current_results(self, visuals, epoch, total_iters):
        """patch の絵（real_A, fake_B, rec_A, real_B, fake_A, rec_B）を TensorBoard に出す。batch を横に並べる。"""
        for label, image in visuals.items():
            grid = make_grid(self._show(image.detach()).cpu(), nrow=image.shape[0], padding=2)
            self.writer.add_image('patch/' + label, grid, total_iters)

    def plot_current_losses(self, total_iters, losses, lr, img_per_sec, epoch):
        for k, v in losses.items():
            self.writer.add_scalar('loss/' + k, v, total_iters)
        self.writer.add_scalar('lr', lr, total_iters)
        self.writer.add_scalar('perf/img_per_sec', img_per_sec, total_iters)
        self.writer.add_scalar('perf/epoch', epoch, total_iters)

    def end_of_epoch(self, epoch, total_iters, seconds):
        self.writer.add_scalar('perf/epoch_sec', seconds, total_iters)
        self.writer.flush()

    # losses: same format as |losses| of plot_current_losses
    def print_current_losses(self, epoch, iters, losses, t_comp, t_data):
        """print current losses on console; also save the losses to the disk

        Parameters:
            epoch (int) -- current epoch
            iters (int) -- current training iteration during this epoch (reset to 0 at the end of every epoch)
            losses (OrderedDict) -- training losses stored in the format of (name, float) pairs
            t_comp (float) -- computational time per data point (normalized by batch_size)
            t_data (float) -- data loading time per data point (normalized by batch_size)
        """
        message = '(epoch: %d, iters: %d, time: %.3f, data: %.3f) ' % (epoch, iters, t_comp, t_data)
        for k, v in losses.items():
            message += '%s: %.3f ' % (k, v)

        self.echo(message)  # print the message
        with open(self.log_name, 'a') as log_file:
            log_file.write('%s\n' % message)  # save the message

    def preview(self, model, epoch, total_iters):
        """epoch 末: opt.preview_eid の 1 枚を丸ごと G1（netG_A）に通して保存する。学習の状態（BN の統計、train / eval）は元に戻す。"""
        opt = self.opt
        net = model.netG_A
        if self.preview_in is None:
            stored = read_stored(os.path.join(opt.eid_dir, opt.preview_eid))
            self.preview_in = torch.from_numpy(normalize(stored, opt))[None, None].to(model.device)
            write_png(os.path.join(self.preview_dir, '00_eid.png'), stored)
            pcd = read_stored(os.path.join(opt.pcd1024_dir, opt.preview_pcd))
            write_png(os.path.join(self.preview_dir, '01_pcd.png'), pcd)
            self.preview_pcd = torch.from_numpy(normalize(pcd, opt))[None, None].to(model.device)
        was_training = net.training
        saved = {k: v.clone() for k, v in net.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
        if opt.preview_eval:
            net.eval()
        out = super_resolve(net, self.preview_in, 2 ** opt.sampling_times, 0)
        net.train(was_training)
        net.load_state_dict(saved, strict=False)  # preview_eval: false のとき、BN の移動平均がプレビューの 1 枚で動くのを戻す
        write_png(os.path.join(self.preview_dir, 'epoch_%03d.png' % epoch), denormalize(out[0, 0].cpu().numpy(), opt))
        self.writer.add_image('preview/fake_B', self._show(out[0]).cpu(), epoch)
        up = F.interpolate(self.preview_in, scale_factor=2 ** opt.sampling_times, mode='nearest')   # 入力を f↑ と同じ最近傍で拡大
        cols = [up, out] + ([self.preview_pcd] if self.preview_pcd.shape == out.shape else [])
        panel = torch.cat([self._show(c) for c in cols], dim=3)
        self.writer.add_image('preview/panel', F.avg_pool2d(panel, 2)[0].cpu(), epoch)
        h, w = out.shape[2:]
        crop = torch.cat([self._show(c[:, :, h // 2 - 128:h // 2 + 128, w // 2 - 128:w // 2 + 128]) for c in cols], dim=3)
        self.writer.add_image('preview/crop', crop[0].cpu(), epoch)
