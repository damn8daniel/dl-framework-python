"""Weight initialization strategies."""

import numpy as np
from neograd.nn.module import Parameter


def _calculate_fan(param: Parameter):
    shape = param.shape
    if len(shape) < 2:
        fan_in = fan_out = shape[0]
    elif len(shape) == 2:
        fan_in, fan_out = shape
    else:
        # Conv: (out_channels, in_channels, *kernel_size)
        receptive_field = int(np.prod(shape[2:]))
        fan_in = shape[1] * receptive_field
        fan_out = shape[0] * receptive_field
    return fan_in, fan_out


def xavier_uniform(param: Parameter, gain: float = 1.0) -> Parameter:
    fan_in, fan_out = _calculate_fan(param)
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    bound = np.sqrt(3.0) * std
    param.data = np.random.uniform(-bound, bound, param.shape)
    return param


def xavier_normal(param: Parameter, gain: float = 1.0) -> Parameter:
    fan_in, fan_out = _calculate_fan(param)
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    param.data = np.random.normal(0, std, param.shape)
    return param


def kaiming_uniform(param: Parameter, mode: str = "fan_in", nonlinearity: str = "relu") -> Parameter:
    fan_in, fan_out = _calculate_fan(param)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = np.sqrt(2.0) if nonlinearity == "relu" else 1.0
    std = gain / np.sqrt(fan)
    bound = np.sqrt(3.0) * std
    param.data = np.random.uniform(-bound, bound, param.shape)
    return param


def kaiming_normal(param: Parameter, mode: str = "fan_in", nonlinearity: str = "relu") -> Parameter:
    fan_in, fan_out = _calculate_fan(param)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = np.sqrt(2.0) if nonlinearity == "relu" else 1.0
    std = gain / np.sqrt(fan)
    param.data = np.random.normal(0, std, param.shape)
    return param
