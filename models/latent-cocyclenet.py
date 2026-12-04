"""Encoder-operator-decoder CocycleNet for latent-state experiments."""

import torch
from torch import nn

from models.cocycle_operator import Cocycle_block
from models.modules.loss import HsLoss, HsLoss1D
from models.modules.normalizer import StaticNormalizer
from models.modules.operators import MLP


class model(nn.Module):
    def __init__(self, args, meta):
        super().__init__()
        normalizer_mean, normalizer_std = (meta.mu, meta.std) if args.norm else (0.0, 1.0)
        self.normalizer = StaticNormalizer(normalizer_mean, normalizer_std)

        encoder_hidden_dim = getattr(args, "encoder_hidden_dim", None) or args.hidden_dim
        encoder_hidden_layers = getattr(args, "encoder_hidden_layers", None) or args.hidden_layers
        if encoder_hidden_dim <= 0 or encoder_hidden_layers <= 0:
            raise ValueError("Encoder hidden dimensions and layers must be positive")

        self.codec = getattr(args, "codec", "mlp")
        self.latent_operator = getattr(args, "latent_operator", "global")
        if self.latent_operator not in ("global", "frequency_channel", "spatial_channel"):
            raise ValueError(f"Unsupported latent_operator: {self.latent_operator}")
        self.latent_domain = getattr(args, "latent_domain", "spatial")
        self.latent_fourier_layout = getattr(args, "latent_fourier_layout", "interleaved")
        if self.latent_domain not in ("spatial", "fourier_real"):
            raise ValueError(f"Unsupported latent_domain: {self.latent_domain}")
        if self.latent_domain == "fourier_real" and self.codec != "fno":
            raise ValueError("fourier_real latent coordinates require the FNO codec")

        self.spatial_points = args.enc_in
        if self.codec == "fno":
            from functools import partial
            from models.fno_codec import (
                PeriodicFNO1d,
                inverse_real_fourier_coordinates,
                real_fourier_coordinates,
            )

            self._real_fourier_coordinates = partial(
                real_fourier_coordinates, layout=self.latent_fourier_layout
            )
            self._inverse_real_fourier_coordinates = partial(
                inverse_real_fourier_coordinates, layout=self.latent_fourier_layout
            )
            self.codec_channels = int(getattr(args, "codec_channels", 0))
            expected_dim = self.spatial_points * self.codec_channels
            if self.spatial_points != 128 or self.codec_channels <= 0 or args.dynamic_dim != expected_dim:
                raise ValueError("KS FNO codec requires enc_in=128 and dynamic_dim=128*codec_channels")
            codec_options = {
                "points": self.spatial_points,
                "widths": getattr(args, "codec_widths", (32, 48, 64, 64, 80)),
                "modes": getattr(args, "codec_modes", (20, 15, 10, 10)),
                "linear_head": getattr(args, "codec_linear_head", False),
            }
            self.encoder = PeriodicFNO1d(1, self.codec_channels, **codec_options)
        elif self.codec == "mlp":
            self.codec_channels = None
            self.encoder = MLP(
                args.enc_in, args.dynamic_dim, encoder_hidden_dim,
                encoder_hidden_layers, args.act, stable=args.stable
            )
        else:
            raise ValueError(f"Unsupported codec: {self.codec}")

        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        if self.latent_operator in ("frequency_channel", "spatial_channel"):
            expected_domain = "spatial" if self.latent_operator == "spatial_channel" else "fourier_real"
            if self.codec != "fno" or self.latent_domain != expected_domain:
                raise ValueError(f"{self.latent_operator} requires FNO and {expected_domain} coordinates")
            from models.modules.frequency_cocycle import FrequencyCocycle, SpatialChannelCocycle

            with torch.random.fork_rng(devices=[]):
                operator_class = (
                    SpatialChannelCocycle if self.latent_operator == "spatial_channel"
                    else FrequencyCocycle
                )
                self.Cocycle = operator_class(args)
        else:
            self.Cocycle = Cocycle_block(args)

        decoder_hidden_dim = getattr(args, "decoder_hidden_dim", None) or args.hidden_dim
        decoder_hidden_layers = getattr(args, "decoder_hidden_layers", None) or args.hidden_layers
        if decoder_hidden_dim <= 0 or decoder_hidden_layers <= 0:
            raise ValueError("Decoder hidden dimensions and layers must be positive")
        if self.codec == "fno":
            self.decoder = PeriodicFNO1d(self.codec_channels, 1, **codec_options)
        else:
            self.decoder = MLP(
                args.dynamic_dim, args.enc_in, decoder_hidden_dim,
                decoder_hidden_layers, args.act, stable=args.stable
            )

        if getattr(args, "ablation_shared_init", False):
            import copy

            base_args = copy.copy(args)
            base_args.dynamics = "generator_mix"
            base_args.ablation_shared_init = False
            with torch.random.fork_rng():
                torch.manual_seed(args.seed)
                base = model(base_args, meta)
            self.encoder.load_state_dict(base.encoder.state_dict())
            self.decoder.load_state_dict(base.decoder.state_dict())
            if self.Cocycle.dynamics != "direct_k":
                self.Cocycle.opt.load_state_dict(base.Cocycle.opt.state_dict())

        self.lin_fn = self._get_loss_fn(args)
        if self.latent_operator in ("frequency_channel", "spatial_channel"):
            from models.modules.loss import FieldHsLoss

            if args.loss not in ("hs", "hsloss"):
                raise ValueError("frequency_channel currently requires loss=hs or hsloss")
            self.lin_fn = FieldHsLoss(rel=args.rel, k=args.k)
        self.pred_step = 2
        self.lin_loss = None

    @staticmethod
    def _get_loss_fn(args):
        if args.loss == "mse":
            return nn.MSELoss()
        if args.loss == "hs1d":
            return HsLoss1D(rel=args.rel, k=args.k)
        return HsLoss(rel=args.rel, k=args.k)

    def forward(self, x):
        _, time_steps, _ = x.shape
        normalized = self.normalizer.encode(x)
        if self.codec == "fno":
            batch, times, points = normalized.shape
            encoded = self.encoder(normalized.reshape(batch * times, points, 1))
            encoded = encoded.reshape(batch, times, points, self.codec_channels)
            if self.latent_domain == "fourier_real":
                latent_state = self._real_fourier_coordinates(encoded)
            else:
                latent_state = encoded.reshape(batch, times, points * self.codec_channels)
        else:
            encoded = None
            latent_state = self.encoder(normalized)

        evolved = self.Cocycle(latent_state, self.pred_step)
        if self.codec == "fno":
            batch, times, _ = evolved.shape
            if self.latent_domain == "fourier_real":
                field_sequence = self._inverse_real_fourier_coordinates(
                    evolved, self.spatial_points, self.codec_channels
                )
            else:
                field_sequence = evolved.reshape(
                    batch, times, self.spatial_points, self.codec_channels
                )
            if self.training:
                latent_loss = field_sequence
                encoded_loss = encoded
                if self.latent_operator == "global":
                    latent_loss = latent_loss.reshape(batch, times, -1)
                    encoded_loss = encoded_loss.reshape(batch, times, -1)
                self.lin_loss = self.lin_fn(latent_loss[:, :time_steps], encoded_loss)
            decoder_input = field_sequence.reshape(
                batch * times, self.spatial_points, self.codec_channels
            )
            prediction = self.decoder(decoder_input).squeeze(-1).reshape(
                batch, times, self.spatial_points
            )
        else:
            if self.training:
                self.lin_loss = self.lin_fn(evolved[:, :time_steps], latent_state)
            prediction = self.decoder(evolved)
        return prediction, latent_state, evolved

    def update_steps(self, steps):
        self.pred_step = steps
