import os
import torch
from collections import OrderedDict
from abc import ABC, abstractmethod
from . import networks

class BaseModel(ABC):
    """This class is an abstract base class (ABC) for models.
    To create a subclass, you need to implement the following five functions:
        -- <__init__>:                      initialize the class; first call BaseModel.__init__(self, opt).
        -- <set_input>:                     unpack data from dataset and apply preprocessing.
        -- <forward>:                       produce intermediate results.
        -- <optimize_parameters>:           calculate losses, gradients, and update network weights.
        -- <modify_commandline_options>:    (optionally) add model-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the BaseModel class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions

        When creating your custom class, you need to implement your own initialization.
        In this fucntion, you should first call <BaseModel.__init__(self, opt)>
        Then, you need to define four lists:
            -- self.loss_names (str list):          specify the training losses that you want to plot and save.
            -- self.model_names (str list):         specify the images that you want to display and save.
            -- self.visual_names (str list):        define networks used in our training.
            -- self.optimizers (optimizer list):    define and initialize optimizers. You can define one optimizer for each network. If two networks are updated at the same time, you can use itertools.chain to group them. See cycle_gan_model.py for an example.
        """
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.device = torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')  # get device name: CPU or GPU
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)  # save all the checkpoints to save_dir
        torch.backends.cudnn.benchmark = True  # [SpicaV5] 上流は opt.preprocess != 'scale_width' のときだけ（preprocess は削った。patch の寸法は一定）
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0  # used for learning rate policy 'plateau'

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new model-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): includes the data itself and its metadata information.
        """
        pass

    @abstractmethod
    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        pass

    @abstractmethod
    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        pass

    def setup(self, opt):
        """Load and print networks; create schedulers

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        if self.isTrain:
            load_suffix = 'iter_%d' % opt.load_iter if opt.load_iter > 0 else opt.epoch  #opt.epoch: default=latest
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]
        if not self.isTrain or opt.continue_train:
            load_suffix = 'iter_%d' % opt.load_iter if opt.load_iter > 0 else opt.epoch
            self.load_networks(load_suffix)
        if self.isTrain and opt.continue_train:
            # [SpicaV5] 上流の再開はネットワークの重みだけを読む（Adam の状態は初期化される）。ここでは optimizer も state から戻す
            for i, optimizer in enumerate(self.optimizers):
                optimizer.load_state_dict(opt.resume_state['optimizers'][i])
            # [SpicaV5] 読み戻した optimizer の学習率は保存時の値。実効設定（--lr / --lr_D を再開時に変えられる）と今の epoch に合わせ直す
            if opt.lr_policy != 'linear':
                raise NotImplementedError('再開時の学習率の合わせ直しは lr_policy linear だけ実装しています: %s' % opt.lr_policy)
            for optimizer, scheduler, base in zip(self.optimizers, self.schedulers, self.base_lrs):
                factor = scheduler.lr_lambdas[0](0)   # 今の epoch（epoch_count）の倍率
                scheduler.base_lrs = [base] * len(optimizer.param_groups)
                for g in optimizer.param_groups:
                    g['initial_lr'] = base
                    g['lr'] = base * factor
                print('[resume] 学習率 = %.3e（基準 %.3e × %.4f）' % (base * factor, base, factor))
            
        self.print_networks(opt.verbose)

    def eval(self):
        """Make models eval mode during test time"""
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                net.eval()

    def test(self):
        """Forward function used in test time.

        This function wraps <forward> function in no_grad() so we don't save intermediate steps for backprop
        It also calls <compute_visuals> to produce additional visualization results
        """
        with torch.no_grad():
            self.forward()
            self.compute_visuals()

    def compute_visuals(self):
        """Calculate additional output images for visdom and HTML visualization"""
        pass

    def get_image_paths(self):
        """ Return image paths that are used to load current data"""
        return self.image_paths

    def update_learning_rate(self):
        """Update learning rates for all the networks; called at the end of every epoch"""
        # [SpicaV5] 上流は全方針で scheduler.step(self.metric) を呼ぶ。self.metric は 0 のままなので、LambdaLR（linear）では
        #           「epoch = 0 に設定」の意味になり、学習率が最後まで下がらない。論文（JMI Sec. 3.3.2: 100〜200 epoch で線形に 0 へ）に合わせて直した
        for scheduler in self.schedulers:
            if self.opt.lr_policy == 'plateau':
                scheduler.step(self.metric)
            else:
                scheduler.step()
        lr = self.optimizers[0].param_groups[0]['lr']
        return lr  # [SpicaV5] 上流はここで print していた（進捗バーを崩すので、表示は TensorBoard の lr と進捗バーに任せる）

    def get_current_visuals(self):
        """Return visualization images. train.py will display these images with visdom, and save the images to a HTML"""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            #print("this is the visual name")
            #print(name) #目前一共有6个name,分别是real_A fake_B rec_A real_B fake_A rec_B
            if isinstance(name, str):
                #print(type(getattr(self, name))) #<class 'torch.Tensor'>
                #print(getattr(self, name).shape) #A是([2, 1, 32, 32])， B是([2, 1, 256, 256])
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        """Return traning losses / errors. train.py will print out these errors on console, and save them to a file"""
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, 'loss_' + name))  # float(...) works for both scalar tensor and float number
        return errors_ret

    def save_networks(self, epoch):
        """Save all the networks to the disk.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)
                # [SpicaV5] 上流はネットワークごと CPU に移して保存し、GPU に戻す。保存される中身は同じまま、重みのコピーだけを CPU に移す
                #           （ネットワークを動かすと torch.compile 済みの関数が作り直しになるため）
                module = net.module if isinstance(net, torch.nn.DataParallel) else net
                torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, save_path)

    def save_state(self, label, epoch, total_iters):
        """[SpicaV5] 再開に要るもの（optimizer の状態、終わった epoch、実効設定）を <label>_state.pth に保存する。save_networks と組で呼ぶ。

        Parameters:
            label (int or str) -- save_networks に渡したものと同じ（epoch 番号か 'latest'）
            epoch (int)        -- 最後まで終わった epoch の番号（epoch の途中で保存するときは、その前の epoch）
            total_iters (int)  -- ここまでに学習した patch の数
        """
        state = {'epoch': int(epoch), 'total_iters': int(total_iters), 'opt': dict(self.opt.effective),
                 'optimizers': [optimizer.state_dict() for optimizer in self.optimizers]}
        torch.save(state, os.path.join(self.save_dir, '%s_state.pth' % label))

    def setup_fast(self):
        """[SpicaV5] forward に使う関数 fn_<name> を作る。compile: true なら torch.compile したもの、false なら net<name> そのもの。
        保存・読み込み・optimizer は net<name> を使い続ける（compile しても重みは同じものを指す）。"""
        names = ['G_A', 'G_B'] + (['D_A', 'D_B'] if self.isTrain else [])
        for name in names:
            net = getattr(self, 'net' + name)
            if self.opt.compile:
                inner = net.module if isinstance(net, torch.nn.DataParallel) else net   # GPU 1 枚のとき DataParallel は中身を呼ぶだけ
                setattr(self, 'fn_' + name, torch.compile(inner))
            else:
                setattr(self, 'fn_' + name, net)

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)"""
        key = keys[i]
        if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var'):
                if getattr(module, key) is None:
                    state_dict.pop('.'.join(keys))
            if module.__class__.__name__.startswith('InstanceNorm') and \
               (key == 'num_batches_tracked'):
                state_dict.pop('.'.join(keys))
        else:
            self.__patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)

    def load_networks(self, epoch):
        """Load all the networks from the disk.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.pth' % (epoch, name)
                load_path = os.path.join(self.save_dir, load_filename)
                net = getattr(self, 'net' + name)
                if isinstance(net, torch.nn.DataParallel):
                    net = net.module
                print('loading the model from %s' % load_path)
                # if you are using PyTorch newer than 0.4 (e.g., built from
                # GitHub source), you can remove str() on self.device
                state_dict = torch.load(load_path, map_location=str(self.device))
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata
                # patch InstanceNorm checkpoints prior to 0.4
                for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
                    self.__patch_instance_norm_state_dict(state_dict, net, key.split('.'))
                
                net.load_state_dict(state_dict)

    def print_networks(self, verbose):
        """Print the total number of parameters in the network and (if verbose) network architecture

        Parameters:
            verbose (bool) -- if verbose: print the network architecture
        """
        print('---------- Networks initialized -------------')
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))
        print('-----------------------------------------------')

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
