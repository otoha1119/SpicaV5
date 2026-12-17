# -*- coding: utf8 -*-
import argparse
import os
import yaml
from util import util
import torch
import models
import data


def str2bool(v):
    """[SpicaV5] 真偽値は true / false を明示して渡す（上流の store_true は「付けなければ False」という既定値になるため置き換えた）。"""
    if isinstance(v, bool):
        return v
    if str(v).lower() in ('true', '1'):
        return True
    if str(v).lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError('true / false で指定してください: %r' % (v,))


class OptionError(Exception):
    """[SpicaV5] 設定の欠落・未知キー・型違い。"""


class BaseOptions():
    """This class defines options used during both training and test time.

    It also implements several helper functions such as parsing, printing, and saving the options.
    It also gathers additional options defined in <modify_commandline_options> functions in both dataset class and model class.
    """

    def __init__(self):
        """Reset the class; indicates the class hasn't been initailized"""
        self.initialized = False

    def initialize(self, parser):
        """Define the common options that are used in both training and test."""
        # basic parameters
        parser.add_argument('--config', type=str, required=True, help='[SpicaV5] 設定 yaml（configs/train.yaml / configs/test.yaml）。宣言した全オプションがここに書かれていること')
        parser.add_argument('--name', type=str, default='experiment_name', help='name of the experiment. It decides where to store samples and models')
        #使用的GPU编号
        parser.add_argument('--gpu_ids', type=str, default='1', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
        parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', help='models are saved here')
        # model parameters
        parser.add_argument('--model', type=str, default='medical_cycle_gan', help='chooses which model to use. [cycle_gan | pix2pix | test | colorization]')
        parser.add_argument('--input_nc', type=int, default=1, help='# of input image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--output_nc', type=int, default=1, help='# of output image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--ngf', type=int, default=64, help='# of gen filters in the last conv layer')
        parser.add_argument('--ndf', type=int, default=64, help='# of discrim filters in the first conv layer')
        parser.add_argument('--netD', type=str, default='basic', help='specify discriminator architecture [basic | n_layers | pixel]. The basic model is a 70x70 PatchGAN. n_layers allows you to specify the layers in the discriminator')
        parser.add_argument('--n_layers_D', type=int, default=3, help='only used if netD==n_layers')
        parser.add_argument('--norm', type=str, default='instance', help='instance normalization or batch normalization [instance | batch | none]')
        parser.add_argument('--init_type', type=str, default='normal', help='network initialization [normal | xavier | kaiming | orthogonal]')
        parser.add_argument('--init_gain', type=float, default=0.02, help='scaling factor for normal, xavier and orthogonal.')
        parser.add_argument('--no_dropout', type=str2bool, default=False, help='no dropout for the generator')
        # dataset parameters
        parser.add_argument('--dataset_mode', type=str, default='spica_2D', help='chooses how datasets are loaded. [unaligned | aligned | single | colcolorizationtion]')
        parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
        parser.add_argument('--serial_batches', type=str2bool, default=False, help='if true, takes images in order to make batches, otherwise takes them randomly')
        parser.add_argument('--num_threads', default=4, type=int, help='# threads for loading data')
        parser.add_argument('--batch_size', type=int, default=4, help='input batch size')
        parser.add_argument('--max_dataset_size', type=int, default=40000, help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
        # additional parameters
        parser.add_argument('--epoch', type=str, default='200', help='which epoch to load? set to latest to use latest cached model')
        parser.add_argument('--load_iter', type=int, default=0, help='which iteration to load? if load_iter > 0, the code will load models by iter_[load_iter]; otherwise, the code will load models by [epoch]')
        parser.add_argument('--verbose', type=str2bool, default=False, help='if specified, print more debugging information')
        #medical parameters
        parser.add_argument('--clinical2micronetG', type=str, default='clinical_to_micro_resnet_9blocks', help='network transform clinicalCT to microCT')
        parser.add_argument('--micro2clinicalnetG', type=str, default='micro_to_clinical_resnet_9blocks', help='network transform microCT to clinicalCT')
        parser.add_argument('--medical_input_nc', type=int, default=1, help='# of input image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--medical_output_nc', type=int, default=1, help='# of output image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--clinical_patch_size', type=int, default=32, help='patch size of clinicalCT')
        parser.add_argument('--micro_patch_size', type=int, default=256, help='patch size of microCT')
        parser.add_argument('--sampling_times', type=int, default=3, help='2^n times of upsampling from clinicalCT to microCT') # 决定了是几倍的SR 比如说3就是2^3=8倍
        # [SpicaV5] データ（data/spica_2D_dataset.py）と実行環境。上流には無い
        parser.add_argument('--eid_dir', type=str, default='', help='[SpicaV5] clinical 側 = 実 EID512（<case>/<slice>.png、1ch uint16、stored = HU + hu_offset）。train.sh / infer.sh が machines.yaml の eid_dir を渡す')
        parser.add_argument('--pcd1024_dir', type=str, default='', help='[SpicaV5] micro 側 = PCD1024（同じ規約）。train.sh が machines.yaml の pcd1024_dir を渡す')
        parser.add_argument('--hu_offset', type=float, default=1400., help='[SpicaV5] stored = HU + hu_offset')
        parser.add_argument('--hu_min', type=float, default=-1400., help='[SpicaV5] 正規化の窓の下端（HU）。[hu_min, hu_max] に切ってから [-1, 1] へ（G の Tanh の値域）')
        parser.add_argument('--hu_max', type=float, default=4096., help='[SpicaV5] 正規化の窓の上端（HU）')
        parser.add_argument('--precision', type=str, default='fp32', help='[SpicaV5] G の forward の精度 [fp32 | bf16]。損失・D・推論は常に FP32')
        parser.add_argument('--compile', type=str2bool, default=False, help='[SpicaV5] torch.compile を G / D の forward に使う')
        
        self.initialized = True
        return parser

    # ------------------------------------------------------------------
    # [SpicaV5] ここから下は上流の gather_options / print_options / parse を置き換えた。
    #   上流: argparse の default がそのまま実効値になる。
    #   ここ: default は使わない（上流の値の記録として add_argument に残してあるだけ）。全オプションを
    #         「コマンドの --flag」>「設定 yaml（--config）」の順で決め、どちらにも無ければエラー。yaml の未知キー・型違いもエラー。
    #         再開（--continue_train true）では yaml の代わりに checkpoint の <epoch>_state.pth に入っている実効設定を基準にする。
    #         推論（test.py）では、学習と共通のオプション（ネットワークの形、正規化の窓など）を run の launch.yaml から引き継ぐ。
    #         configs/test.yaml に書けるのは、推論だけのオプションと RUN_OVERRIDABLE だけ（学習と違う値を黙って使わないため）。
    # ------------------------------------------------------------------
    NOT_IN_YAML = ('config',)   # yaml に書かないもの（コマンドでだけ渡す）
    RUN_OVERRIDABLE = ('phase', 'epoch', 'checkpoints_dir', 'gpu_ids', 'num_threads')   # 推論の yaml で、学習時の値と違ってよいもの

    @staticmethod
    def _parse_cli_only(parser, known):
        """コマンドで実際に渡されたオプションだけを返す（default を一時的に無効にして parse する）。"""
        saved = [(a, a.default) for a in parser._actions]
        for a in parser._actions:
            if a.dest != 'help':
                a.default = argparse.SUPPRESS
        try:
            ns = parser.parse_known_args()[0] if known else parser.parse_args()
        finally:
            for a, d in saved:
                a.default = d
        return vars(ns)

    @staticmethod
    def _check_type(action, value, where):
        """yaml / state の値が、そのオプションの型に合っているか。合わなければ OptionError。"""
        def one(v):
            t = action.type
            if t is str2bool:
                ok = isinstance(v, bool)
            elif t is int:
                ok = isinstance(v, int) and not isinstance(v, bool)
            elif t is float:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool)
                v = float(v) if ok else v
            else:
                ok = isinstance(v, str)
            if not ok:
                raise OptionError('%s: %s の型が違います（%r。%s が必要。文字列のオプションに数字を書くときは引用符で囲む）' % (where, action.dest, v, getattr(t, '__name__', 'str')))
            return v
        if action.nargs in ('+', '*'):
            if not isinstance(value, list):
                raise OptionError('%s: %s はリストで書いてください（%r）' % (where, action.dest, value))
            return [one(v) for v in value]
        return one(value)

    def gather_options(self):
        """Initialize our parser with basic options(only once).
        Add additional model-specific and dataset-specific options.
        These options are defined in the <modify_commandline_options> function
        in model and dataset classes.
        """
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, allow_abbrev=False)
        parser = self.initialize(parser)

        # コマンドで渡されたものだけを先に見る（--config と、モデル・データセットの種類）
        cli = self._parse_cli_only(parser, known=True)
        with open(cli['config'], encoding='utf-8') as f:
            base = yaml.safe_load(f)
        if not isinstance(base, dict):
            raise OptionError('%s: キーと値の並びになっていません' % cli['config'])
        where = cli['config']

        def first(key):
            if key in cli:
                return cli[key]
            if key not in base:
                raise OptionError('%s に %s がありません（--%s でも渡されていません）' % (where, key, key))
            return base[key]

        # 再開: checkpoint の state に入っている実効設定を基準にする（yaml は保存先を探すためだけに使う）
        self.resume_state = None
        if self.isTrain and first('continue_train') is True:
            state_path = os.path.join(first('checkpoints_dir'), first('name'), '%s_state.pth' % first('epoch'))
            if not os.path.isfile(state_path):
                raise OptionError('再開に使う state がありません: %s' % state_path)
            self.resume_state = torch.load(state_path, map_location='cpu', weights_only=False)
            base = dict(self.resume_state['opt'])
            for k in ('continue_train', 'epoch', 'epoch_count', 'name', 'checkpoints_dir'):
                base.pop(k, None)
            base.update(continue_train=True, epoch=str(first('epoch')), name=first('name'), checkpoints_dir=first('checkpoints_dir'),
                        epoch_count=int(self.resume_state['epoch']) + 1)
            where = state_path
            print('[options] 再開: 実効設定を %s から読みました（次の epoch = %d）' % (state_path, base['epoch_count']))

        # 推論: 学習したときの実効設定（run の launch.yaml）を読む
        run = {}
        if not self.isTrain:
            run_path = os.path.join(first('checkpoints_dir'), first('name'), 'launch.yaml')
            if not os.path.isfile(run_path):
                raise OptionError('学習時の設定がありません: %s' % run_path)
            with open(run_path, encoding='utf-8') as f:
                run = yaml.safe_load(f)
            clash = sorted(k for k in base if k in run and k not in self.RUN_OVERRIDABLE)
            if clash:
                raise OptionError('%s に、学習時の設定から引き継ぐキーが書かれています（消すか、--flag で渡す）: %s' % (where, clash))

        # modify model-related parser options
        model_name = cli.get('model', base.get('model', run.get('model')))
        model_option_setter = models.get_option_setter(model_name)
        parser = model_option_setter(parser, self.isTrain)

        # modify dataset-related parser options
        dataset_name = cli.get('dataset_mode', base.get('dataset_mode', run.get('dataset_mode')))
        dataset_option_setter = data.get_option_setter(dataset_name)
        parser = dataset_option_setter(parser, self.isTrain)

        # save and return the parser
        self.parser = parser
        cli = self._parse_cli_only(parser, known=False)   # 未知の --flag はここで argparse がエラーにする
        actions = {a.dest: a for a in parser._actions if a.dest != 'help'}
        base = dict({k: v for k, v in run.items() if k in actions}, **base)   # 推論: 学習時の値を引き継ぐ（学習だけのキーは捨てる）
        unknown = sorted(k for k in base if k not in actions or k in self.NOT_IN_YAML)
        if unknown:
            raise OptionError('%s に未知のキーがあります: %s' % (where, unknown))
        opt = argparse.Namespace()
        missing = []
        for dest, action in actions.items():
            if dest in cli:
                setattr(opt, dest, cli[dest])
            elif dest in base:
                setattr(opt, dest, self._check_type(action, base[dest], where))
            else:
                missing.append(dest)
        if missing:
            raise OptionError('値が決まらないオプションがあります（%s にも --flag にも無い。既定値は使いません）: %s' % (where, sorted(missing)))
        self.from_cli = sorted(k for k in cli if k not in self.NOT_IN_YAML)
        return opt

    def print_options(self, opt):
        """Print and save options

        It will print the effective values and mark the ones given on the command line.
        It will save options into a text file / [checkpoints_dir] / [name] / [phase]_opt.txt
        and the same values as yaml / launch.yaml (train) or launch_test.yaml (test).
        """
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = '\t[--flag]' if k in self.from_cli else ''
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)

        # save to the disk
        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        util.mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, '%s_opt.txt' % opt.phase)
        with open(file_name, 'wt') as opt_file:
            opt_file.write(message)
            opt_file.write('\n')
        launch = {k: v for k, v in sorted(vars(opt).items()) if k not in self.NOT_IN_YAML}
        with open(os.path.join(expr_dir, 'launch.yaml' if self.isTrain else 'launch_test.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(launch, f, allow_unicode=True, sort_keys=True)

    def parse(self):
        """Parse our options, create checkpoints directory suffix, and set up gpu device."""
        opt = self.gather_options()
        opt.isTrain = self.isTrain   # train or test
        self.check(opt)

        self.print_options(opt)
        opt.effective = {k: v for k, v in vars(opt).items() if k not in self.NOT_IN_YAML + ('isTrain',)}   # state に保存する実効設定
        opt.resume_state = self.resume_state

        # set gpu ids
        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])

        self.opt = opt
        return self.opt

    def check(self, opt):
        """[SpicaV5] 値どうしの関係の検査（合わなければ起動前に止める）。"""
        scale = 2 ** opt.sampling_times
        if opt.micro_patch_size != opt.clinical_patch_size * scale:
            raise OptionError('micro_patch_size（%d）は clinical_patch_size（%d）× 2^sampling_times（%d）であること' % (opt.micro_patch_size, opt.clinical_patch_size, scale))
        if opt.micro_patch_size % 4 != 0:
            raise OptionError('micro_patch_size（%d）は 4 の倍数であること（G2 が 1/4 に縮めてから戻すため）' % opt.micro_patch_size)
        if not opt.hu_min < opt.hu_max:
            raise OptionError('hu_min < hu_max であること')
        if opt.precision not in ('fp32', 'bf16'):
            raise OptionError('precision は fp32 | bf16')
        if opt.direction != 'AtoB':
            raise OptionError('direction は AtoB だけ（A = clinical = EID、B = micro = PCD。f↓ / f↑ の向きが固定のため）')
        if opt.compile and len(opt.gpu_ids.split(',')) > 1:
            raise OptionError('compile: true は GPU 1 枚（または CPU）のときだけ')
