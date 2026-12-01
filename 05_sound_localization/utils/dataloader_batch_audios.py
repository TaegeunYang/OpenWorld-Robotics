import csv
import os

import librosa
import numpy as np
import scipy.io.wavfile
from torch.utils.data import Dataset

HOP_LABEL_LEN = 2400                         # 0.1 s label frame @ 24 kHz
STFT_NFFT, STFT_HOP, STFT_WIN = 960, 480, 960
SPEECH_CLASSES = ('5', '9')                  # female / male speech class ids in the GT csv

# 8-ch planar circular microphone array (m)
_d = [0.029, 0.028, 0.062]
MIC_POS = [
    [_d[0], _d[1], 0],
    [_d[1], -_d[0], 0],
    [-_d[0], -_d[1], 0],
    [-_d[1], _d[0], 0],
    [_d[2], _d[0], 0],
    [_d[0], -_d[2], 0],
    [-_d[2], -_d[0], 0],
    [-_d[0], _d[2], 0]
]
MIC_CENTER = np.mean(np.asarray(MIC_POS), axis=0)
MIC_PAIRS = [[m1, m2] for m1 in range(8) for m2 in range(m1 + 1, 8)]  # 28 pairs


class dataset_batch_audios(Dataset):
    """1-s 8-ch clips -> (28 pairs, [Re1, Re2, Im1, Im2], 481 freq, 50 time) STFT, plus speech DoA labels.

    Labels per 0.1-s frame: [num_sources, xyz_1, xyz_2, xyz_3] (unit vectors from the array center).
    """

    def __init__(self, audio_dir, gt_dir):
        names = sorted(os.listdir(audio_dir))
        self._audio_name_list = [os.path.join(audio_dir, n) for n in names]
        self._gt_name_list = [os.path.join(gt_dir, n.replace('audio', 'gtf').replace('.wav', '.csv')) for n in names]

    def __len__(self):
        return len(self._audio_name_list)

    def __getitem__(self, index):
        _, audio = scipy.io.wavfile.read(self._audio_name_list[index])  # (T, 8) int16
        audio = audio.astype(float) / 32768
        nFrames = audio.shape[0] // HOP_LABEL_LEN

        stft = np.stack([librosa.stft(audio[:, mic], n_fft=STFT_NFFT, hop_length=STFT_HOP,
                                      win_length=STFT_WIN, center=True)[:, 1:]
                         for mic in range(audio.shape[1])], axis=0)
        pair = stft[np.array(MIC_PAIRS)]  # (28, 2, F, T)
        stft_pair = np.concatenate((pair.real, pair.imag), axis=1)

        gts = np.zeros((nFrames, 3 * 3 + 1))
        with open(self._gt_name_list[index], newline='') as f:
            for row in csv.reader(f):  # frame, class, src_id, x, y, z
                if row[1] not in SPEECH_CLASSES:
                    continue
                fix = int(row[0])
                doa_vec = np.array(list(map(float, row[3:]))) - MIC_CENTER
                doa_vec = doa_vec / np.linalg.norm(doa_vec)
                idx_doa = int(gts[fix, 0])
                gts[fix, idx_doa * 3 + 1:(idx_doa + 1) * 3 + 1] = doa_vec
                gts[fix, 0] += 1

        return stft_pair.astype(np.float32), gts.astype(np.float32)
