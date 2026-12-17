from .base_options import BaseOptions, OptionError, str2bool


class TestOptions(BaseOptions):
    """This class includes test options.

    It also includes shared options defined in BaseOptions.

    [SpicaV5] 上流の test_options から、著者の環境の絶対パスと使われていない項目を削った。実効値は configs/test.yaml と --flag。
    """

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)  # define shared options
        parser.add_argument('--results_dir', type=str, default='./results/', help='saves results here.')
        parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        # Dropout and Batchnorm has different behavioir during training and test.
        parser.add_argument('--eval', type=str2bool, default=False, help='use eval mode during test time.')
        parser.add_argument('--num_test', type=int, default=50, help='how many test images to run')
        # [SpicaV5]
        parser.add_argument('--input_dir', type=str, default='', help='[SpicaV5] 入力（実 EID512）。<case>/<slice>.png か、直下に <slice>.png')
        parser.add_argument('--tile_size', type=int, default=32, help='[SpicaV5] 0 = 1 枚を丸ごと G1 に通す。n > 0 = n×n に重なりなしで切って 1 枚ずつ通し、並べ直す（上流 medicaltest.py のやり方）')
        parser.add_argument('--cases', type=str, nargs='*', default=[], help='[SpicaV5] 入力のうち通す症例。空 = 全部')

        self.isTrain = False
        return parser

    def check(self, opt):
        BaseOptions.check(self, opt)
        if opt.tile_size < 0:
            raise OptionError('tile_size は 0 以上')
