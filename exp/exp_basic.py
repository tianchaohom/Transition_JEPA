import torch
from models.Transition_JEPA import Model

class Exp_Basic(object):

    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = None

    def _build_model(self):
        return Model(self.args).float()

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            device = torch.device('cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
        return device

    def train(self):
        raise NotImplementedError

    def test(self):
        raise NotImplementedError
