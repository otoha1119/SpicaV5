import torch
import itertools
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks
from torch.nn import AvgPool2d
from torch.nn import UpsamplingNearest2d, UpsamplingBilinear2d
import pytorch_ssim

class MedicalCycleGANModel(BaseModel):
    """
    This class implements the CycleGAN model, for learning image-to-image translation without paired data.

    [SpicaV5] 上流 zhuofeng/SR-cycleGAN（08a6692）models/medical_cycle_gan_model.py。変えた所は [SpicaV5] の印と UPSTREAM.md。
      A = clinical = 実 EID512 の patch、B = micro = PCD1024 の patch。G_A = 論文の G1（clinical → micro、×2^sampling_times）、G_B = 論文の G2。

    The model training requires '--dataset_mode unaligned' dataset.
    By default, it uses a '--netG resnet_9blocks' ResNet generator,
    a '--netD basic' discriminator (PatchGAN introduced by pix2pix),
    and a least-square GANs objective ('--gan_mode lsgan').

    CycleGAN paper: https://arxiv.org/pdf/1703.10593.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For CycleGAN, in addition to GAN losses, we introduce lambda_A, lambda_B, and lambda_identity for the following losses.
        A (source domain), B (target domain).
        Generators: G_A: A -> B; G_B: B -> A.
        Discriminators: D_A: G_A(A) vs. B; D_B: G_B(B) vs. A.
        Forward cycle loss:  lambda_A * ||G_B(G_A(A)) - A|| (Eqn. (2) in the paper)
        Backward cycle loss: lambda_B * ||G_A(G_B(B)) - B|| (Eqn. (2) in the paper)
        Identity loss (optional): lambda_identity * (||G_A(B) - B|| * lambda_B + ||G_B(A) - A|| * lambda_A) (Sec 5.2 "Photo generation from paintings" in the paper)
        Dropout is not used in the original CycleGAN paper
        """
        # [SpicaV5] 上流はここで no_dropout=True を既定にしていた。既定値は使わないので、configs の no_dropout で指定する
        if is_train:
            parser.add_argument('--lambda_A', type=float, default=1.0, help='weight for cycle loss (A -> B -> A)')
            parser.add_argument('--lambda_B', type=float, default=1.0, help='weight for cycle loss (B -> A -> B)')
            parser.add_argument('--lambda_identity', type=float, default=0.2, help='use identity mapping. Setting lambda_identity other than 0 has an effect of scaling the weight of the identity mapping loss. For example, if the weight of the identity loss should be 10 times smaller than the weight of the reconstruction loss, please set lambda_identity = 0.1')
            parser.add_argument('--lambda_downsample_loss', type=float, default=1.0, help='downsample_loss')
            parser.add_argument('--downsample_loss', type=float, default=1., help='downsample_loss')
            parser.add_argument('--lambda_upsample_loss', type=float, default=1.0, help='upsample_loss')
            parser.add_argument('--upsample_loss', type=float, default=1., help='upsample_loss')
            parser.add_argument('--lambda_clinical_ssim', type=float, default=1.0, help='weight for ssim between downsampled fake microCT and clinicalCT')
            parser.add_argument('--clinical_ssim_loss', type=float, default=1.0, help='clinical_ssim_loss')
            parser.add_argument('--lambda_micro_ssim', type=float, default=1.0, help='weight for ')
            parser.add_argument('--micro_ssim_loss', type=float, default=1.0, help='micro_ssim_loss')
            parser.add_argument('--lambda_G_A', type=float, default=1.0, help='weight of G_A')
            parser.add_argument('--lambda_G_B', type=float, default=1.0, help='weight of G_B')
            parser.add_argument('--cycle_loss', type=str, default='l1', help='[SpicaV5] criterionCycle の形 [l1 | l2]。cycle / downsample / upsample の 3 つに使われる。上流は L1 固定、論文は squared l2（JMI Eq. 1, 5, 6）')

        return parser

    def __init__(self, opt):
        """Initialize the CycleGAN class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        self.scale = 2 ** opt.sampling_times  # [SpicaV5] f↓ / f↑ の倍率。上流は 8 の決め打ち（sampling_times 3 のときだけ正しい）
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['D_A', 'G_A', 'cycle_A', 'idt_A', 'D_B', 'G_B', 'cycle_B', 'idt_B', 'downsample', 'upsample', 'clinical_ssim', 'micro_ssim']
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        visual_names_A = ['real_A', 'fake_B', 'rec_A']
        visual_names_B = ['real_B', 'fake_A', 'rec_B']
        
        if self.isTrain and self.opt.lambda_identity > 0.0:  # if identity loss is used, we also visualize G_B(A) ad G_A(B)
            visual_names_A.append('idt_A')
            visual_names_B.append('idt_B')

        self.visual_names = visual_names_A + visual_names_B  # combine visualizations for A and B
        
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>.
        if self.isTrain:
            self.model_names = ['G_A', 'G_B', 'D_A', 'D_B']
        else:  # during test time, only load Gs
            self.model_names = ['G_A', 'G_B']

        # define networks (both Generators and discriminators)
        self.netG_A = networks.define_G(opt.medical_input_nc, opt.medical_output_nc, opt.ngf, opt.clinical2micronetG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids, opt.sampling_times)
        
        self.netG_B = networks.define_G(opt.medical_output_nc, opt.medical_input_nc, opt.ngf, opt.micro2clinicalnetG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids, opt.sampling_times)
        
        if self.isTrain:  # define discriminators
            self.netD_A = networks.define_D(opt.medical_output_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            
            self.netD_B = networks.define_D(opt.medical_input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
        
        if self.isTrain:
            if opt.lambda_identity > 0.0:  # only works when input and output images have the same number of channels
                assert(opt.input_nc == opt.output_nc)
            self.fake_A_pool = ImagePool(opt.pool_size)  # create image buffer to store previously generated images
            self.fake_B_pool = ImagePool(opt.pool_size)  # create image buffer to store previously generated images
            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)  # define GAN loss.
            if opt.cycle_loss == 'l1':    # 上流
                self.criterionCycle = torch.nn.L1Loss()
            elif opt.cycle_loss == 'l2':  # 論文（JMI Eq. 1, 5, 6: squared l2）
                self.criterionCycle = torch.nn.MSELoss()
            else:
                raise NotImplementedError('cycle_loss [%s] is not implemented' % opt.cycle_loss)
            self.criterionIdt = torch.nn.L1Loss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()), lr=opt.lr_D, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
            self.base_lrs = [opt.lr, opt.lr_D]   # [SpicaV5] optimizers と同じ順。再開時に実効設定の学習率へ合わせ直すのに使う
        self.setup_fast()  # [SpicaV5] fn_G_A / fn_G_B / fn_D_A / fn_D_B を作る（compile）

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB' #true or false
        self.real_A = input['clinical' if AtoB else 'micro'].to(self.device)
        self.real_B = input['micro' if AtoB else 'clinical'].to(self.device)
        # self.small_clinical = input['small_clinical'].to(self.device)
        # self.big_clinical = input['big_clinical'].to(self.device)

        self.image_paths = input['clinical_paths' if AtoB else 'micro_paths']

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        # [SpicaV5] G の forward だけ bf16 autocast を掛けられる（precision: bf16）。出力は FP32 に戻すので、損失と D は常に FP32。
        #           fn_* は compile: true のとき torch.compile 済みの関数、false のとき net* そのもの（base_model.setup_fast）。
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.opt.precision == 'bf16'):
            fake_B = self.fn_G_A(self.real_A)  # G_A(A)
            rec_A = self.fn_G_B(fake_B)   # G_B(G_A(A))
            fake_A = self.fn_G_B(self.real_B)  # G_B(B)
            rec_B = self.fn_G_A(fake_A)   # G_A(G_B(B))
        self.fake_B, self.rec_A, self.fake_A, self.rec_B = fake_B.float(), rec_A.float(), fake_A.float(), rec_B.float()

    def backward_D_basic(self, netD, real, fake):
        """Calculate GAN loss for the discriminator

        Parameters:
            netD (network)      -- the discriminator D
            real (tensor array) -- real images
            fake (tensor array) -- images generated by a generator

        Return the discriminator loss.
        We also call loss_D.backward() to calculate the gradients.
        """
        # Real
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        # Fake
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        # Combined loss and calculate gradients
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        """Calculate GAN loss for discriminator D_A"""
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(self.fn_D_A, self.real_B, fake_B)

    def backward_D_B(self):
        """Calculate GAN loss for discriminator D_B"""
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(self.fn_D_B, self.real_A, fake_A)

    def backward_G(self, epoch):
        """Calculate the loss for generators G_A and G_B"""
        lambda_idt = self.opt.lambda_identity
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B

        # Identity loss
        if lambda_idt > 0:
            # G_A should be identity if real_B is fed: ||G_A(B) - B||
            self.idt_A = self.fn_G_A(self.real_B)
            m = AvgPool2d(self.scale, stride=self.scale)
            self.idt_A = m(self.idt_A)
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * lambda_B * lambda_idt
            # G_B should be identity if real_A is fed: ||G_B(A) - A||
            
            self.idt_B = self.fn_G_B(self.real_A)
            n = UpsamplingBilinear2d(scale_factor=self.scale)
            self.idt_B = n(self.idt_B)
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * lambda_A * lambda_idt * 0.1
        else:
            self.loss_idt_A = 0
            self.loss_idt_B = 0
        
        # GAN loss D_A(G_A(A))
        self.loss_G_A = self.criterionGAN(self.fn_D_A(self.fake_B), True) * self.opt.lambda_G_A#之所以设成True，是因为要减小这个loss，使generator生成真实的图像
        # GAN loss D_B(G_B(B))
        self.loss_G_B = self.criterionGAN(self.fn_D_B(self.fake_A), True) * self.opt.lambda_G_B
        # Forward cycle loss || G_B(G_A(A)) - A||
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * lambda_A
        # Backward cycle loss || G_A(G_B(B)) - B||
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * lambda_B
        #downsample fake micro to clinical scale and calculate loss
        
        # downsample loss in SR-CycleGAN
        if self.opt.downsample_loss > 0:            
            #print('use the downsampleloss')
            m = AvgPool2d(self.scale, stride=self.scale)
            self.downsample_fake_B = m(self.fake_B)
            self.loss_downsample = self.criterionCycle(self.downsample_fake_B, self.real_A) * self.opt.lambda_downsample_loss
        else:
            self.loss_downsample = 0

        # upsample loss in SR-CycleGAN
        if self.opt.upsample_loss > 0:
            n = UpsamplingNearest2d(scale_factor=self.scale)
            self.upsample_fake_A = n(self.fake_A)
            self.loss_upsample = self.criterionCycle(self.upsample_fake_A, self.real_B) * self.opt.lambda_upsample_loss
        else:
            self.loss_upsample = 0

        if self.opt.clinical_ssim_loss > 0:
            m = AvgPool2d(self.scale, stride=self.scale)
            self.downsample_fake_B = m(self.fake_B)
            ssim_loss = pytorch_ssim.SSIM()
            self.loss_clinical_ssim = (1 - ssim_loss(self.downsample_fake_B, self.real_A)) * self.opt.lambda_clinical_ssim
            
        else:
            self.loss_clinical_ssim  = 0

        if self.opt.micro_ssim_loss > 0:
            n = UpsamplingNearest2d(scale_factor=self.scale)
            self.upsample_fake_A = n(self.fake_A)
            ssim_loss = pytorch_ssim.SSIM()
            self.loss_micro_ssim = (1 - ssim_loss(self.upsample_fake_A, self.real_B)) * self.opt.lambda_micro_ssim
        else:
            self.loss_micro_ssim = 0

        # combined loss and calculate gradients
        self.loss_G = self.loss_G_A + self.loss_G_B + self.loss_cycle_A + self.loss_cycle_B + self.loss_idt_A + self.loss_idt_B + self.loss_downsample + self.loss_upsample + self.loss_clinical_ssim + self.loss_micro_ssim
        self.loss_G.backward()

    def optimize_parameters(self, epoch):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        # forward
        self.forward()      # compute fake images and reconstruction images.
        # G_A and G_B
        self.set_requires_grad([self.netD_A, self.netD_B], False)  # Ds require no gradients when optimizing Gs
        self.optimizer_G.zero_grad()  # set G_A and G_B's gradients to zero
        self.backward_G(epoch)             # calculate gradients for G_A and G_B
        self.optimizer_G.step()       # update G_A and G_B's weights
        # D_A and D_B
        self.set_requires_grad([self.netD_A, self.netD_B], True)
        self.optimizer_D.zero_grad()   # set D_A and D_B's gradients to zero
        self.backward_D_A()      # calculate gradients for D_A
        self.backward_D_B()      # calculate graidents for D_B
        self.optimizer_D.step()  # update D_A and D_B's weights
