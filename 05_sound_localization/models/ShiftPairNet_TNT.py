import torch
from torch import nn, einsum

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from .Learnable_mel_filter import learnable_mel_scale_filter


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, *, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        h = self.heads
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)


class TNT_stft(nn.Module):
    """Transformer-iN-Transformer on the learnable-mel-filtered STFT of one microphone pair.

    Patches = time frames, pixels = mel-band groups inside a frame.
    Returns per-frame features (fed to the DoA MLP) and the TDOA head output.
    """

    def __init__(self, *, stft_size, stft_ch, patch_w_num, pixel_h_num, patch_dim, pixel_dim,
                 depth, delay_len, heads, dim_head, mlp_head_dim, ff_dropout, attn_dropout, num_labels, fs):
        super().__init__()
        patch_h_num = 1
        num_pixels = pixel_h_num

        stft_h_size, stft_w_size = stft_size
        self._learnable_mel_filter = learnable_mel_scale_filter(n_freq=stft_h_size, n_ch=stft_ch, fs=fs,
                                                                n_mels=64, n_filter=16)
        stft_h_size = 64
        stft_ch = 16

        patch_h_size = stft_h_size
        patch_w_size = stft_w_size // patch_w_num
        pixel_h_size = stft_h_size // pixel_h_num
        pixel_w_size = patch_w_size

        num_patch_tokens = patch_h_num * patch_w_num
        self._patch_h_num = patch_h_num
        self._patch_w_num = patch_w_num

        self.patch_tokens = nn.Parameter(torch.randn(num_patch_tokens, patch_dim))

        self.to_pixel_tokens = nn.Sequential(
            nn.Unfold(kernel_size=(patch_h_size, patch_w_size), stride=(patch_h_size, patch_w_size), padding=(0, 0)),
            Rearrange('b (c ph pw) (ph_n pw_n) -> (b ph_n pw_n) c ph pw', c=stft_ch, ph=patch_h_size, pw=patch_w_size,
                      ph_n=patch_h_num, pw_n=patch_w_num),
            nn.Unfold(kernel_size=(pixel_h_size, pixel_w_size), stride=(pixel_h_size, pixel_w_size), padding=(0, 0)),
            Rearrange('... c n -> ... n c'),
            nn.Linear(stft_ch * pixel_h_size * pixel_w_size, pixel_dim)
        )

        self.patch_pos_emb = nn.Parameter(torch.randn(num_patch_tokens, patch_dim))
        self.pixel_pos_emb = nn.Parameter(torch.randn(num_pixels, pixel_dim))

        layers = nn.ModuleList([])
        for _ in range(depth):
            pixel_to_patch = nn.Sequential(
                nn.LayerNorm(pixel_dim),
                Rearrange('... n d -> ... (n d)'),
                nn.Linear(pixel_dim * num_pixels, patch_dim),
            )
            layers.append(nn.ModuleList([
                PreNorm(pixel_dim, Attention(dim=pixel_dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)),
                PreNorm(pixel_dim, FeedForward(dim=pixel_dim, dropout=ff_dropout)),
                pixel_to_patch,
                PreNorm(patch_dim, Attention(dim=patch_dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)),
                PreNorm(patch_dim, FeedForward(dim=patch_dim, dropout=ff_dropout)),
            ]))
        self.layers = layers

        self._mlp_head = nn.Sequential(
            nn.LayerNorm(patch_dim),
            Rearrange('b p d -> (b p) d', p=patch_h_num * patch_w_num, d=patch_dim),
            nn.Linear(patch_dim, mlp_head_dim),
        )

        # TDOA head: not used for DoA, kept so the trained checkpoint loads as-is
        self.mlp_out = nn.Sequential(
            nn.Linear(mlp_head_dim, delay_len * num_labels),
            Rearrange('(b p) (d c) -> b c p d', p=patch_h_num * patch_w_num, d=delay_len, c=num_labels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b = x.shape[0]
        num_patches_h = self._patch_h_num
        num_patches_w = self._patch_w_num
        n = num_patches_w * num_patches_h

        x = self._learnable_mel_filter(x)

        pixels = self.to_pixel_tokens(x)
        patches = repeat(self.patch_tokens[:n], 'n d -> b n d', b=b) + rearrange(self.patch_pos_emb[:n],
                                                                                 'n d -> () n d')
        pixels += rearrange(self.pixel_pos_emb, 'n d -> () n d')

        for pixel_attn, pixel_ff, pixel_to_patch_residual, patch_attn, patch_ff in self.layers:
            pixels = pixel_attn(pixels) + pixels
            pixels = pixel_ff(pixels) + pixels

            patches_residual = pixel_to_patch_residual(pixels)
            patches_residual = rearrange(patches_residual, '(b h w) d -> b (h w) d', h=num_patches_h, w=num_patches_w)
            patches = patches + patches_residual

            patches = patch_attn(patches) + patches
            patches = patch_ff(patches) + patches

        y_feat = self._mlp_head(patches)
        y_out = self.mlp_out(y_feat)
        return y_feat, y_out
