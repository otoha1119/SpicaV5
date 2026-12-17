# -*- coding: utf8 -*-
"""General-purpose training script for SR-CycleGAN

This script works for various settings of SR-CycleGAN, including:
    - SR-CycleGAN for 8x SR: set --model medical_cycle_gan
    - SR-CycleGAN for 4x SR: set --model medical_cycle_ganx4

[SpicaV5] 上流 zhuofeng/SR-cycleGAN（08a6692）の train.py。ループの形は上流のまま。変えた所:
    - 設定は --config の yaml と --flag（options/base_options.py）。残したモデルは medical_cycle_gan だけ（倍率は sampling_times で決まる）
    - 表示は visdom / HTML の代わりに TensorBoard（util/tb_visualizer.py）。epoch 末に 1 枚丸ごとのプレビューを保存
    - 乱数の種を決める。再開用に <label>_state.pth（optimizer の状態と実効設定）を重みと一緒に保存する

Example（コンテナの中、このディレクトリで。通常はリポジトリ直下の bash start_ablation.sh <マシン> SRCycleGAN から）:
        python train.py --config configs/train.yaml --name 2026_1218_0300 --eid_dir ... --pcd1024_dir ... --num_threads 8 --gpu_ids 0 --tb_port 6008

See options/base_options.py and options/train_options.py for more training options.
"""
import random
import time

import numpy as np
import torch

from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.tb_visualizer import Visualizer

if __name__ == '__main__':
    opt = TrainOptions().parse()   # get training options
    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)   # [SpicaV5] 上流は種を決めない
    dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
    dataset_size = len(dataset)    # get the number of images in the dataset.

    model = create_model(opt)      # create a model given opt.model and other options
    model.setup(opt)               # regular setup: load and print networks; create schedulers

    visualizer = Visualizer(opt)   # create a visualizer that display/save images and plots
    total_iters = 0                # the total number of training iterations
    if opt.resume_state is not None:   # [SpicaV5] 再開: TensorBoard の横軸を続きにする
        total_iters = opt.resume_state['total_iters']

    for epoch in range(opt.epoch_count, opt.niter + opt.niter_decay + 1):    # outer loop for different epochs; we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>
        epoch_start_time = time.time()  # timer for entire epoch
        iter_data_time = time.time()    # timer for data loading per iteration
        epoch_iter = 0                  # the number of training iterations in current epoch, reset to 0 every epoch

        for i, data in enumerate(dataset):  # inner loop within one epoch
            iter_start_time = time.time()  # timer for computation per iteration
            if total_iters % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time
            visualizer.reset()
            total_iters += opt.batch_size
            epoch_iter += opt.batch_size
            model.set_input(data)         # unpack data from dataset and apply preprocessing
            model.optimize_parameters(epoch)   # calculate loss functions, get gradients, update network weights

            if total_iters % opt.display_freq == 0:   # display images on TensorBoard
                model.compute_visuals()
                visualizer.display_current_results(model.get_current_visuals(), epoch, total_iters)

            if total_iters % opt.print_freq == 0:    #print training losses and save logging information to the disk
                losses = model.get_current_losses()
                t_comp = (time.time() - iter_start_time) / opt.batch_size
                visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                visualizer.plot_current_losses(total_iters, losses, model.optimizers[0].param_groups[0]['lr'])

            if total_iters % opt.save_latest_freq == 0:   # cache our latest model every <save_latest_freq> iterations
                print('saving the latest model (epoch %d, total_iters %d)' % (epoch, total_iters))
                save_suffix = 'iter_%d' % total_iters if opt.save_by_iter else 'latest'
                model.save_networks(save_suffix)
                if epoch_iter >= dataset_size:   # [SpicaV5] ちょうど epoch の終わり: この epoch は済み
                    model.save_state(save_suffix, epoch, total_iters)
                else:                            # [SpicaV5] epoch の途中: 再開するとこの epoch を最初からやり直す（重みは途中のもの）
                    model.save_state(save_suffix, epoch - 1, total_iters - epoch_iter)

            iter_data_time = time.time()
        if epoch % opt.save_epoch_freq == 0:              # cache our model every <save_epoch_freq> epochs
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('latest')
            model.save_networks(epoch)
            model.save_state('latest', epoch, total_iters)
            model.save_state(epoch, epoch, total_iters)
        visualizer.preview(model, epoch, total_iters)     # [SpicaV5] 1 枚丸ごとのプレビュー

        print('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time))
        model.update_learning_rate()                     # update learning rates at the end of every epoch.
