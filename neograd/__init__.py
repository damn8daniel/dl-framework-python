"""NeoGrad: A deep learning framework from scratch."""

from neograd.tensor import (
    Tensor, zeros, ones, randn, rand, arange, eye, from_numpy, cat, stack,
)
from neograd.nn.module import Module, Sequential, Parameter
from neograd.nn import functional as F
from neograd.nn.layers import (
    Linear, Conv2d, BatchNorm1d, BatchNorm2d, LayerNorm,
    Dropout, ReLU, GELU, Sigmoid, Softmax, Embedding, Flatten,
)
from neograd.nn.loss import MSELoss, CrossEntropyLoss, BCELoss, HuberLoss
from neograd.optim.optimizers import SGD, Adam, AdamW, RMSprop
from neograd.optim.schedulers import StepLR, CosineAnnealingLR, ReduceLROnPlateau
from neograd.data.dataloader import Dataset, DataLoader
from neograd.utils.serialization import save, load
from neograd.utils.init import xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal
from neograd.utils.regularization import l1_regularization, l2_regularization, clip_grad_norm, clip_grad_value

__version__ = "1.0.0"
