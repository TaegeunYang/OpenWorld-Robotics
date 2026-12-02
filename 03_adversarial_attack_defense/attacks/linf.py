"""The four Linf attacks used to evaluate the Stage 1 CIFAR-10 checkpoint."""

import torch
import torch.nn.functional as F


def cw_loss(logits, y, confidence=50.0):
    """Carlini-Wagner margin loss."""
    onehot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1.0)
    real = (onehot * logits).sum(1)
    other = ((1.0 - onehot) * logits - onehot * 10000.0).max(1)[0]
    loss = -torch.clamp(real - other + confidence, min=0.0)
    return loss.sum()


ATTACKS = (
    ('FGSM', 1, F.cross_entropy),
    ('PGD-20', 20, F.cross_entropy),
    ('PGD-100', 100, F.cross_entropy),
    ('C&W', 30, cw_loss),
)


def linf_delta(model, X, y, n_iter, loss_fn):
    eps = 8. / 255.
    alpha = eps if n_iter == 1 else 0.1 * 8 / 255
    delta = torch.zeros_like(X, requires_grad=True)
    for _ in range(n_iter):
        logits = model(X + delta)
        loss = loss_fn(logits, y)
        loss.backward()
        with torch.no_grad():
            step = (delta + alpha * delta.grad.sign()).clamp(-eps, eps)
            delta.copy_(torch.min(torch.max(step, -X), 1 - X))
            delta.grad.zero_()
    return delta.detach()
