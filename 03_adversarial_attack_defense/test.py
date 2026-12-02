"""Evaluate Stage 1 on CIFAR-10 under FGSM, PGD-20, PGD-100 and C&W (Linf)."""

import argparse
import os
import random
import time

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from attacks.linf import ATTACKS, linf_delta
from metric.examples import save_example_images
from models.loader import DEFAULT_CHECKPOINT, build_stage1


def get_loader(batch_size):
    dataset = CIFAR10(root='./data', train=False, download=True, transform=ToTensor())
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)


def evaluate_stage1(args, device):
    print('  STAGE 1 : CIFAR-10 robustness (Linf)')
    print(f'  Loading checkpoint {args.ckpt or DEFAULT_CHECKPOINT} ...', flush=True)
    start = time.time()
    model = build_stage1(device, ckpt=args.ckpt)
    eval_start = time.time()
    names = ' / '.join(name for name, _, _ in ATTACKS)
    print(f'  Attacks: {names} under Linf (eps=8/255)', flush=True)

    clean_correct = 0
    correct = {name: 0 for name, _, _ in ATTACKS}
    ensemble_correct = 0
    total = 0
    print('    images |  clean | Linf-ens', flush=True)

    for images, labels in get_loader(args.bs):
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_correct += (model(images).argmax(1) == labels).sum().item()

        robust = torch.ones_like(labels, dtype=torch.bool)
        for name, steps, loss_fn in ATTACKS:
            delta = linf_delta(model, images, labels, steps, loss_fn)
            with torch.no_grad():
                adv = images + delta
                ok = model(adv).argmax(1) == labels
                correct[name] += ok.sum().item()
                robust &= ok
            if args.save_images and total == 0 and name == 'PGD-100':
                examples = adv
            torch.cuda.empty_cache()

        if args.save_images and total == 0:
            path = save_example_images(images, examples, labels, model,
                                       out_dir=args.image_dir, n=args.n_examples)
            del examples
            print(f'  [saved example images -> {path}]')

        ensemble_correct += robust.sum().item()
        total += labels.size(0)
        print(f'  {total:7} | {100 * clean_correct / total:5.1f}% | '
              f'{100 * ensemble_correct / total:7.1f}%', flush=True)
        if args.n and total >= args.n:
            break

    end = time.time()
    print(f'\n  RESULT  (stage 1, {total} images)')
    print(f'    runtime : {end-start:.0f}s total  ({end-eval_start:.0f}s eval, '
          f'{eval_start-start:.0f}s model load)')
    print(f'    Clean   : {100 * clean_correct / total:6.2f}%\n')
    print('    [Linf]  (eps=8/255)')
    for name, count in correct.items():
        print(f'        {name:<8}: {100 * count / total:6.2f}%')
    accuracy = 100 * ensemble_correct / total
    print(f'        ensemble: {accuracy:6.2f}%   (correct under all 4 Linf attacks)')
    print(f'\n    UNION   : {accuracy:6.2f}%   (correct under all 4 Linf attacks)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['1'], default='1')
    p.add_argument('--dataset', choices=['cifar10'], default='cifar10')
    p.add_argument('--bs', default=32, type=int, help='batch size')
    p.add_argument('--device', default=0, type=int)
    p.add_argument('--n', default=0, type=int, help='stop after this many images, rounded up to a batch (0 = full test set)')
    p.add_argument('--ckpt', default=None, help='override checkpoint path')
    p.add_argument('--save_images', action='store_true', help='save clean/adv example grids')
    p.add_argument('--image_dir', default='./example_images')
    p.add_argument('--n_examples', default=8, type=int, help='samples in the example grid')
    args = p.parse_args()

    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device} | dataset: {args.dataset} | batch size: {args.bs} | '
          f'images: {args.n or "all"}')
    evaluate_stage1(args, device)


if __name__ == '__main__':
    main()
