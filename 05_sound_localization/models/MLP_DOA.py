import torch
import torch.nn as nn

from .ShiftPairNet_TNT import TNT_stft


class MLP_DOA(nn.Module):
    """Shared TNT encoder per microphone pair -> concat over pairs -> MLP -> 360-bin azimuth likelihood."""

    def __init__(self, num_pair, tnt_params, mlp_hidden_dim=128, out_size=360, activation=nn.LeakyReLU(0.35)):
        super(MLP_DOA, self).__init__()
        self._fr_len = 10

        self._TDOA_model = TNT_stft(mlp_head_dim=mlp_hidden_dim, **tnt_params)

        self.input_features = mlp_hidden_dim
        self.fc_input_size = self.input_features * num_pair
        self.fc_hidden_size = 1000
        self.fc1 = nn.Sequential(
            nn.Linear(self.fc_input_size, self.fc_hidden_size),
            nn.BatchNorm1d(self.fc_hidden_size),
            activation
        )
        self.fc2 = nn.Sequential(
            nn.Linear(self.fc_hidden_size, self.fc_hidden_size),
            nn.BatchNorm1d(self.fc_hidden_size),
            activation
        )
        self.fc3 = nn.Sequential(
            nn.Linear(self.fc_hidden_size, self.fc_hidden_size),
            nn.BatchNorm1d(self.fc_hidden_size),
            activation
        )
        self.fc_final = nn.Sequential(
            nn.Linear(self.fc_hidden_size, out_size),
            nn.Sigmoid()
        )

    def forward(self, tf):
        b, p_num, ch, h, w = tf.shape
        tdoa_feature, _ = self._TDOA_model(torch.reshape(tf, (-1, ch, h, w)))

        tdoa_feature = tdoa_feature.reshape(b, p_num, self._fr_len, self.input_features)
        tdoa_feature = tdoa_feature.permute(0, 2, 3, 1)
        tdoa_feature = tdoa_feature.reshape(b * self._fr_len, -1)

        fc_out = self.fc1(tdoa_feature)
        fc_out = self.fc2(fc_out)
        fc_out = self.fc3(fc_out)
        fc_out = self.fc_final(fc_out)
        return fc_out.reshape(b, self._fr_len, -1)
