"""第三版：拼接症状集合与 BGE 向量，用带线性支路的多层感知机预测每味药。"""
from collections import Counter

import numpy as np

from common.data import signatures


def duplicate_weights(x, y):
    """相同症状和处方的重复记录合计权重为 1。"""
    keys = list(zip(signatures(x), signatures(y)))
    counts = Counter(keys)
    return np.array([counts[key] ** -1 for key in keys])


class DirectMLP:
    def __init__(self, vectors):
        self.vectors = vectors.astype(np.float32)

    def design(self, x):
        a = x.toarray().astype(np.float32)
        length = np.maximum(a.sum(1, keepdims=True), 1)
        pooled = a @ self.vectors / length
        return np.concatenate([a / np.sqrt(length), 2 * pooled, np.log1p(length)], axis=1)

    def fit(self, x, y):
        import torch
        from torch import nn

        torch.set_num_threads(2)
        torch.manual_seed(1127)
        torch.use_deterministic_algorithms(True)
        inputs = torch.from_numpy(self.design(x))
        target = torch.from_numpy(y.toarray().astype(np.float32))
        w = duplicate_weights(x, y)
        weights = torch.tensor(w / w.mean(), dtype=torch.float32)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.skip = nn.Linear(inputs.shape[1], target.shape[1])
                self.deep = nn.Sequential(
                    nn.Linear(inputs.shape[1], 256), nn.ReLU(), nn.Dropout(.25),
                    nn.Linear(256, target.shape[1]),
                )

            def forward(self, z):
                return self.skip(z) + self.deep(z)

        self.net = Network()
        # 初始化时，各味药的预测概率等于它在加权训练集中的出现频率。
        with torch.no_grad():
            prior = torch.clamp((target * weights[:, None]).sum(0) / weights.sum(), .0001, .9999)
            self.net.skip.bias.copy_(torch.logit(prior))
            self.net.skip.weight.zero_()
            self.net.deep[-1].weight.zero_()
            self.net.deep[-1].bias.zero_()

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=.002, weight_decay=.01)
        for _ in range(10):
            for idx in torch.randperm(len(inputs)).split(256):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    self.net(inputs[idx]), target[idx], reduction="none")
                optimizer.zero_grad()
                (loss.mean(1) * weights[idx]).mean().backward()
                optimizer.step()
        return self

    def predict(self, query):
        import torch

        self.net.eval()
        with torch.no_grad():
            inputs = torch.from_numpy(self.design(query))
            return torch.cat([torch.sigmoid(self.net(z)) for z in inputs.split(512)]).numpy()


def predict(x, y, query, sv):
    """按第三版入选参数训练 10 轮，返回全部药物的分数。"""
    return DirectMLP(sv).fit(x, y).predict(query)
