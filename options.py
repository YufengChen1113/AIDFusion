import argparse
from pathlib import Path


class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # data loader related
        self.parser.add_argument('--dataroot', type=str, default='./datasets/MSRS', help='path of data')
        self.parser.add_argument('--batch_size', type=int, default=12, help='batch size')
        self.parser.add_argument('--nThreads', type=int, default=1, help='# of threads for data loader')

        # training related
        self.parser.add_argument('--lr', default=1e-3, type=float, help='Initial learning rate for training model')
        self.parser.add_argument('--n_ep', type=int, default=100, help='number of epochs')
        self.parser.add_argument('--gpu', type=int, default=0, help='GPU id')

        # output settings
        self.parser.add_argument('--name', type=str, default='AIDFusion_352_b12_100',
                                 help='folder name to save outputs')
        self.parser.add_argument('--class_nb', type=int, default=9, help='class count passed to the model constructor')
        self.parser.add_argument('--display_dir', type=str, default='./logs', help='training log directory')
        self.parser.add_argument('--result_dir', type=str, default='./results',
                                 help='directory for training checkpoints')
        self.parser.add_argument('--model_save_freq', type=int, default=5, help='checkpoint interval during the last 20 epochs')

    def parse(self):
        self.opt = self.parser.parse_args()
        args = vars(self.opt)
        print('\n--- load options ---')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt


class TestOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # data loader related
        self.parser.add_argument('--dataroot', type=str, default='./datasets', help='path of data')
        self.parser.add_argument('--dataname', type=str, default='MSRS', help='name of dataset')
        self.parser.add_argument('--batch_size', type=int, default=1, help='batch size')

        # model settings
        self.parser.add_argument('--class_nb', type=int, default=9, help='class count passed to the model constructor')
        self.parser.set_defaults(resume=str(Path(__file__).resolve().parent / 'checkpoints' / 'model.pth'))
        self.parser.add_argument('--gpu', type=int, default=0, help='GPU id')

        # results related
        self.parser.add_argument('--result_dir', type=str,
                                 default='./outputs', help='directory for fused images')

    def parse(self):
        self.opt = self.parser.parse_args()
        args = vars(self.opt)
        print('\n--- load options ---')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt
