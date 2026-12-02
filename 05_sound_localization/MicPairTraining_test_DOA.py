"""StarLab source 5, stage 2: DoA estimation with an 8-ch planar circular microphone array."""
import os
import sys

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.MLP_DOA import MLP_DOA
from utils.dataloader_batch_audios import dataset_batch_audios, MIC_PAIRS
from utils.evaluation_DOA import evaluation_DOA

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'dataset', 'RIR_fixed_8ch')
CKPT = os.path.join(ROOT, 'checkpoints',
                    'ShiftNet_DoA_SSLR_model_TNT_lmf_depth5_finetuned_synt_8ch_circle_ep_2.pt.flex.pt')
BATCH = 16
BASELINE_MAE = 6.162468  # MAE (deg) of the baseline with the original 4-ch circular array
STAGE_GOAL = 30          # allowed degradation (%) in stage 2

TNT_PARAMS = dict(
    stft_size=(481, 50),  # 960-pt STFT: 481 freq bins x 50 frames per 1-s clip
    stft_ch=4,            # [Re, Re, Im, Im] of the mic pair
    patch_w_num=10,       # 10 patches = 10 label frames (0.1 s)
    pixel_h_num=16,
    patch_dim=512,
    pixel_dim=64,
    depth=5,
    heads=4,
    dim_head=128,
    delay_len=21,         # TDOA head: 2 * 10 + 1 delay bins
    num_labels=18,        # TDOA head: sound classes
    ff_dropout=0.1,
    attn_dropout=0.1,
    fs=24000,
)


def main():
    for path in (DATA_DIR, CKPT):
        if not os.path.exists(path):
            sys.exit(f'[Error] Not found: {path}\n        See README.md for the dataset / checkpoint layout.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cpu':
        cudnn.benchmark = True

    test_sets = {name: dataset_batch_audios(os.path.join(DATA_DIR, sub, 'audio_in_2102'),
                                            os.path.join(DATA_DIR, sub, 'gt_in_2102'))
                 for name, sub in (('[    Single Source   ]', 'single_source'),
                                   ('[Simultaneous Sources]', 'simultaneous_source'))}
    num_clips = sum(len(d) for d in test_sets.values())

    print(" - device:", device)
    print(" - Loaded TestData Dir:", DATA_DIR)
    print(f" - Audio Length: {num_clips} clips x 1 s = {num_clips / 60:.1f} minute")
    print(" - Loaded model: ", CKPT)

    model = MLP_DOA(num_pair=len(MIC_PAIRS), tnt_params=TNT_PARAMS)
    model.load_state_dict(torch.load(CKPT, map_location='cpu'))
    model = model.to(device).eval()

    evaluator = evaluation_DOA()
    print()
    with torch.no_grad():
        for name, dataset in test_sets.items():
            loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=8, pin_memory=True)
            for tf, gts in tqdm(loader, desc=f'Evaluating on Synthetic Audio Dataset with {name}'):
                pred = model(tf.to(device))
                pred = pred.reshape(-1, pred.shape[2]).cpu().numpy()
                gts = gts.reshape(-1, gts.shape[2]).numpy()
                evaluator.update_scores(gts.shape[0], gts[:, 0], gts[:, 1:], pred)

    MAE, ACC, Prec, Reca = evaluator.compute_scores()
    print(f"[        Total       ] MAE of True Positives: {MAE:.3f}, ACC {ACC:.3f}, Precision {Prec:.3f}, Recall {Reca:.3f}\n")

    error_rate = (MAE - BASELINE_MAE) / BASELINE_MAE * 100
    print("Result")
    print(f" - MAE of 4-Channel Microphone Array : {BASELINE_MAE:.3f} deg")
    print(f" - MAE of 8-Channel Microphone Array : {MAE:.3f} deg")
    print(f" - MAE Error Rate = (MAE_8ch - MAE_4ch) / MAE_4ch : {error_rate:.3f} % "
          f"({'PASS' if error_rate < STAGE_GOAL else 'FAIL'}, goal < {STAGE_GOAL}%)\n")


if __name__ == '__main__':
    main()
