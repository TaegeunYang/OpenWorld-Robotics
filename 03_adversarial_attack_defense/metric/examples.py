"""Plot clean images, PGD-100 examples and their amplified perturbations."""

import os
import torch

CLASSES = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


@torch.no_grad()
def _pred(model, x):
    return model(x).max(1)[1]


def save_example_images(X, adv, y, model, out_dir='./example_images', n=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    n = min(n, X.shape[0])

    pert_vis = ((adv - X) * 10 + 0.5).clamp(0, 1)
    cols = [('Clean', X), ('Linf PGD-100', adv), ('Linf pert x10', pert_vis)]
    preds = {'Clean': _pred(model, X).cpu(), 'Linf PGD-100': _pred(model, adv).cpu()}

    import numpy as np
    ncol = len(cols)
    fig, axes = plt.subplots(n, ncol, figsize=(2.0 * ncol, 2.4 * n))
    axes = np.array(axes).reshape(n, ncol)   # always 2-D, even when n==1 or ncol==1

    for r in range(n):
        for c, (name, img) in enumerate(cols):
            ax = axes[r][c]
            im = img[r].detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=20)
            if name == 'Linf pert x10':
                continue
            p = preds[name][r].item()
            gt = y[r].item()
            color = 'green' if p == gt else 'red'
            ax.set_ylabel(f"{CLASSES[p]}", color=color, fontsize=18) if c == 0 else None
            ax.text(0.5, -0.18, CLASSES[p], color=color, fontsize=16,
                    ha='center', va='top', transform=ax.transAxes)

    fig.suptitle("Stage 1: clean vs. Linf PGD-100 adversarial examples "
                 f"(prediction in green = correct, red = wrong)", fontsize=22)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3.0)
    path = os.path.join(out_dir, 'stage_1_examples.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path
