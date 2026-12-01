import torch
from torch import nn

import torchaudio


class learnable_mel_scale_filter(nn.Module):
    """One Conv1d per mel band, applied to the STFT bins that band covers."""

    def __init__(self, *, n_freq, n_ch, fs, n_mels, n_filter=16):
        super().__init__()

        mel_fb = torchaudio.functional.create_fb_matrix(n_freq, 0, fs // 2, n_mels, fs)

        self._indice_mel_fb = mel_fb > 0
        self._n_filter = n_filter
        self._n_mels = n_mels

        self._learnable_filter = nn.ModuleList()
        for mel_idx in range(n_mels):
            mel_filter_size = int(torch.sum(self._indice_mel_fb[:, mel_idx]))
            self._learnable_filter.append(nn.Sequential(
                nn.Conv1d(n_ch, n_filter, mel_filter_size, stride=mel_filter_size),
                nn.ReLU()
            ))

    def forward(self, x):
        b, c, n_freq, n_time = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(-1, c, n_freq)

        out_x = []
        for idx, tmp_mel_filter in enumerate(self._learnable_filter):
            out_x.append(tmp_mel_filter(x[:, :, self._indice_mel_fb[:, idx]]).squeeze(2))
        out_x = torch.stack(out_x, dim=-1)
        out_x = out_x.reshape(b, n_time, self._n_filter, self._n_mels)
        return out_x.permute(0, 2, 3, 1)
