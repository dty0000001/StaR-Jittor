"""Build the same small convolutional classifier in Jittor or PyTorch."""
import os
from time import perf_counter

import numpy as np


def build(backend, mode, seed):
    if backend == "jittor":
        os.environ.setdefault("use_parallel_op_compiler", "0")
        import jittor as lib
        from jittor import nn
        lib.flags.use_cuda = 0
        tensor = lib.array
        array = lambda value: value.numpy()
        concat = lib.contrib.concat
        relu = nn.relu
    else:
        import torch as lib
        from torch import nn
        lib.set_num_threads(1)
        tensor = lib.from_numpy
        array = lambda value: value.detach().numpy()
        concat = lib.cat
        relu = lib.relu

    def forward(self, x, goal):
        z = relu(self.conv1(x))
        z = relu(self.conv2(z))
        z = z.reshape((-1, 12 * 6 * 12))
        if mode == "direct":
            z = concat([z, goal.reshape((-1, 1))], dim=1)
        return self.head(relu(self.hidden(z)))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 8, 3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(8, 12, 3, stride=2, padding=1)
            self.hidden = nn.Linear(12 * 6 * 12 + int(mode == "direct"), 24)
            self.head = nn.Linear(24, 2)

        execute = forward

    # PyTorch Module calls forward and Jittor Module calls execute.
    Network.forward = forward
    model = Network()
    rng = np.random.default_rng(seed)
    with lib.no_grad():
        for layer in (model.conv1, model.conv2, model.hidden, model.head):
            w = layer.weight
            fan_in = int(np.prod(w.shape[1:]))
            data = rng.normal(0, np.sqrt(2 / fan_in), size=w.shape).astype("float32")
            b = np.zeros(layer.bias.shape, dtype="float32")
            if backend == "jittor":
                w.assign(tensor(data))
                layer.bias.assign(tensor(b))
            else:
                w.copy_(tensor(data))
                layer.bias.copy_(tensor(b))
    if backend == "jittor":
        # The parameters assigned in no_grad are leaves for the next training pass.
        for parameter in model.parameters():
            parameter.start_grad()
    return lib, nn, model, tensor, array


def paired(pixels, states):
    x = np.repeat(pixels.transpose(0, 3, 1, 2), 2, axis=0).astype("float32")
    x = np.ascontiguousarray(x / 127.5 - 1.0)
    state = np.repeat(states, 2).astype(np.int64)
    goal = np.tile(np.array([0, 1], dtype="float32"), len(pixels))
    return x, state, goal, (state != goal).astype(np.int64)


def probabilities(logits):
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def infer(lib, model, tensor, array, x, goal, batch=64):
    model.eval()
    with lib.no_grad():
        return np.concatenate([array(model(tensor(x[i:i + batch]), tensor(goal[i:i + batch])))
                               for i in range(0, len(x), batch)])


def accuracy(logits, state, goal, action, mode):
    pred = logits.argmax(axis=1)
    y = (pred != goal).astype(int) if mode == "state" else pred
    click, keep = action == 1, action == 0
    return {"action_accuracy": float(np.mean(y == action)),
            "click_recall": float(np.mean(y[click] == 1)),
            "keep_recall": float(np.mean(y[keep] == 0)),
            "false_clicks": int(np.sum(y[keep] == 1)),
            "missed_clicks": int(np.sum(y[click] == 0)),
            "pair_accuracy": float(np.mean((y == action).reshape(-1, 2).all(axis=1))),
            "state_accuracy": float(np.mean(pred == state)) if mode == "state" else None}


def save_weights(model, array, path):
    np.savez(path, **{name: array(value) for name, value in model.state_dict().items()})


def load_weights(lib, model, tensor, path, backend):
    with np.load(path) as weights:
        state = {name: tensor(weights[name]) for name in weights.files}
    if backend == "jittor":
        model.load_parameters(state)
    else:
        model.load_state_dict(state)
