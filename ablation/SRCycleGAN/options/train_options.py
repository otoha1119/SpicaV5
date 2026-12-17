import glob
import os

from .base_options import BaseOptions, OptionError, str2bool


class TrainOptions(BaseOptions):
    """This class includes training options.

    It also includes shared options defined in BaseOptions.

    [SpicaV5] 上流（zhuofeng/SR-cycleGAN 08a6692）から、visdom / HTML の表示、著者の環境の絶対パス、使われていない項目を削った。
    default は上流の値の記録として残してあるが、実効値にはならない（base_options.py。実効値は configs/train.yaml と --flag）。
    """

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        # logging parameters（上流の visdom / HTML は TensorBoard に置き換えた。util/tb_visualizer.py）
        parser.add_argument('--display_freq', type=int, default=400, help='frequency of showing training results on screen')
        parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
        # network saving and loading parameters
        parser.add_argument('--save_latest_freq', type=int, default=5000, help='frequency of saving the latest results')
        parser.add_argument('--save_epoch_freq', type=int, default=1, help='frequency of saving checkpoints at the end of epochs')
        parser.add_argument('--save_by_iter', type=str2bool, default=False, help='whether saves model by iteration')
        parser.add_argument('--continue_train', type=str2bool, default=False, help='continue training: load the latest model')
        parser.add_argument('--epoch_count', type=int, default=1, help='the starting epoch count, we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>, ...')
        parser.add_argument('--phase', type=str, default='train', help='train, val, test, etc')
        # training parameters
        parser.add_argument('--niter', type=int, default=100, help='# of iter at starting learning rate')
        parser.add_argument('--niter_decay', type=int, default=100, help='# of iter to linearly decay learning rate to zero')
        parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        parser.add_argument('--lr', type=float, default=0.00001, help='initial learning rate for adam')
        parser.add_argument('--lr_D', type=float, default=0.00001, help='[SpicaV5] 判別器（D_A・D_B）の学習率。上流と論文は G と同じ値（lr）。G と D の釣り合いが崩れたときだけ変える')
        parser.add_argument('--gan_mode', type=str, default='lsgan', help='the type of GAN objective. [vanilla| lsgan | wgangp]. vanilla GAN loss is the cross-entropy objective used in the original GAN paper.')
        parser.add_argument('--pool_size', type=int, default=50, help='the size of image buffer that stores previously generated images')
        parser.add_argument('--lr_policy', type=str, default='linear', help='learning rate policy. [linear | step | plateau | cosine]')
        parser.add_argument('--lr_decay_iters', type=int, default=50, help='multiply by a gamma every lr_decay_iters iterations') #现在的lr是 0.1
        # [SpicaV5] 上流の --batch_num（1 症例あたり 2000 patch を最初に切り出して固定）の代わり。data/spica_2D_dataset.py
        parser.add_argument('--patches_per_epoch', type=int, default=10000, help='[SpicaV5] 1 epoch の patch 数（上流: 5 症例 × batch_num 2000 = 10000）')
        parser.add_argument('--split_file', type=str, default='', help='[SpicaV5] EID の症例分割（リポジトリ直下からの相対パス）。train の症例だけを学習に使う')
        parser.add_argument('--eval_only_file', type=str, default='', help='[SpicaV5] 評価専用症例の一覧（リポジトリ直下からの相対パス）。学習から必ず外す')
        parser.add_argument('--pcd_cases', type=str, nargs='+', default=[], help='[SpicaV5] 学習に使う PCD1024 の症例')
        parser.add_argument('--seed', type=int, default=0, help='[SpicaV5] 乱数の種（重みの初期値、patch の位置）')
        parser.add_argument('--preview_eid', type=str, default='', help='[SpicaV5] epoch 末に 1 枚丸ごと超解像して保存する EID（eid_dir からの相対パス）')
        parser.add_argument('--preview_pcd', type=str, default='', help='[SpicaV5] 見比べ用に 1 回だけ保存する PCD1024（pcd1024_dir からの相対パス）')
        parser.add_argument('--preview_eval', type=str2bool, default=True, help='[SpicaV5] プレビューのとき G を eval モードにする（test の --eval と同じ意味）')
        parser.add_argument('--display_hu_min', type=float, default=-1400., help='[SpicaV5] TensorBoard の 8bit 表示の下端（HU）')
        parser.add_argument('--display_hu_max', type=float, default=3000., help='[SpicaV5] TensorBoard の 8bit 表示の上端（HU）')
        parser.add_argument('--tqdm', type=str2bool, default=True, help='[SpicaV5] ターミナルに進捗バー（全 epoch の枚数、残り時間、枚/秒、直近の損失）を出す')
        parser.add_argument('--tb_port', type=int, default=0, help='[SpicaV5] この run の TensorBoard を立てるポート。0 = 立てない。train.sh が machines.yaml の ablation_tb_port を渡す')

        self.isTrain = True
        return parser

    def check(self, opt):
        BaseOptions.check(self, opt)
        if opt.lr_policy not in ('linear', 'step', 'plateau', 'cosine'):
            raise OptionError('lr_policy は linear | step | plateau | cosine')
        if opt.patches_per_epoch % opt.batch_size != 0:
            raise OptionError('patches_per_epoch（%d）は batch_size（%d）の倍数であること（半端な batch を作らない）' % (opt.patches_per_epoch, opt.batch_size))
        if opt.max_dataset_size < opt.patches_per_epoch:
            raise OptionError('max_dataset_size（%d）が patches_per_epoch（%d）より小さいと epoch が途中で切れます' % (opt.max_dataset_size, opt.patches_per_epoch))
        if not opt.pcd_cases:
            raise OptionError('pcd_cases が空です')
        run_dir = os.path.join(opt.checkpoints_dir, opt.name)
        if not opt.continue_train and glob.glob(os.path.join(run_dir, '*_net_*.pth')):
            raise OptionError('%s には既に重みがあります。続きなら resume（--continue_train true）、新しく始めるなら別の run 名にしてください' % run_dir)
