#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import hyperparams_transformer as hp
from tts_transformer_sampling import mix_decoder_inputs


def hp_get(name: str, default):
    return getattr(hp, name, default)


def get_n_mels() -> int:
    if hasattr(hp, "n_mels"):
        return int(hp.n_mels)
    if hasattr(hp, "num_mels"):
        return int(hp.num_mels)
    raise AttributeError("hyperparams must define hp.n_mels or hp.num_mels")


def get_n_symbols() -> int:
    for key in ["n_symbols", "num_symbols", "vocab_size"]:
        if hasattr(hp, key):
            return int(getattr(hp, key))

    try:
        from text.symbols import symbols
        return len(symbols)
    except Exception as exc:
        raise AttributeError(
            "hyperparams must define one of: n_symbols, num_symbols, vocab_size; "
            "or text.symbols must provide `symbols`"
        ) from exc


def get_outputs_per_step() -> int:
    if hasattr(hp, "outputs_per_step"):
        return int(hp.outputs_per_step)
    if hasattr(hp, "r"):
        return int(hp.r)
    return 1


def get_mask_from_lengths(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    if max_len is None:
        max_len = int(lengths.max().item())
    ids = torch.arange(max_len, device=lengths.device)
    return ids.unsqueeze(0) >= lengths.unsqueeze(1)


def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)


N_MELS = get_n_mels()
N_SYMBOLS = get_n_symbols()
R = get_outputs_per_step()

SYMBOL_EMBED_DIM = hp_get("symbols_embedding_dim", 512)

TRANSFORMER_D_MODEL = hp_get("transformer_d_model", 256)
TRANSFORMER_NHEAD = hp_get("transformer_nhead", 4)
TRANSFORMER_ENCODER_LAYERS = hp_get("transformer_encoder_layers", 4)
TRANSFORMER_DECODER_LAYERS = hp_get("transformer_decoder_layers", 4)
TRANSFORMER_FFN_DIM = hp_get("transformer_ffn_dim", 1024)
TRANSFORMER_FFN_TYPE = hp_get("transformer_ffn_type", "swiglu")
TRANSFORMER_POSITIONAL_ENCODING = hp_get("transformer_positional_encoding", "sinusoidal")
TRANSFORMER_DROPOUT = hp_get("transformer_dropout", 0.1)
TRANSFORMER_LAYERSCALE_INIT = hp_get("transformer_layerscale_init", 0.0)
GUIDED_ATTN_LAYER_WEIGHTS = hp_get("guided_attn_layer_weights", None)

# RoPE positional encoding experiment note:
# The run looked better with softer guided-attention pressure:
# guided_attn_weight_start = 1.0
# guided_attn_weight_end = 0.1
# guided_attn_warmup_epochs = 50
# guided_attn_decay_epochs = 300

PRENET_DIMS = hp_get("prenet_dims", [256, 256])

POSTNET_EMBED_DIM = hp_get("postnet_embedding_dim", 512)
POSTNET_KERNEL_SIZE = hp_get("postnet_kernel_size", 5)
POSTNET_N_CONVS = hp_get("postnet_n_convolutions", 5)

MAX_DECODER_STEPS = hp_get("max_decoder_steps", 1000)
GATE_THRESHOLD = hp_get("gate_threshold", 0.5)
MAX_TEXT_POSITIONS = hp_get("max_text_positions", 2048)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds positional encoding limit {self.pe.size(1)}"
            )
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class NoAdditivePositionalEncoding(nn.Module):
    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x)


def build_positional_encoding(d_model: int, max_len: int, dropout: float) -> nn.Module:
    if TRANSFORMER_POSITIONAL_ENCODING == "sinusoidal":
        return PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)
    if TRANSFORMER_POSITIONAL_ENCODING == "rope":
        return NoAdditivePositionalEncoding(dropout=dropout)
    raise ValueError(f"Unknown transformer_positional_encoding: {TRANSFORMER_POSITIONAL_ENCODING}")


class Prenet(nn.Module):
    def __init__(self, in_dim: int, sizes: list[int]) -> None:
        super().__init__()
        layers = []
        current_dim = in_dim
        for out_dim in sizes:
            layers.append(nn.Linear(current_dim, out_dim))
            current_dim = out_dim
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for linear in self.layers:
            x = F.dropout(
                F.relu(linear(x)), p=0.5,
                training=self.training and not getattr(self, "frozen", False),
            )
        return x


class Postnet(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        convs = []
        convs.append(
            nn.Sequential(
                nn.Conv1d(
                    N_MELS,
                    POSTNET_EMBED_DIM,
                    kernel_size=POSTNET_KERNEL_SIZE,
                    padding=(POSTNET_KERNEL_SIZE - 1) // 2,
                ),
                nn.BatchNorm1d(POSTNET_EMBED_DIM),
            )
        )

        for _ in range(1, POSTNET_N_CONVS - 1):
            convs.append(
                nn.Sequential(
                    nn.Conv1d(
                        POSTNET_EMBED_DIM,
                        POSTNET_EMBED_DIM,
                        kernel_size=POSTNET_KERNEL_SIZE,
                        padding=(POSTNET_KERNEL_SIZE - 1) // 2,
                    ),
                    nn.BatchNorm1d(POSTNET_EMBED_DIM),
                )
            )

        convs.append(
            nn.Sequential(
                nn.Conv1d(
                    POSTNET_EMBED_DIM,
                    N_MELS,
                    kernel_size=POSTNET_KERNEL_SIZE,
                    padding=(POSTNET_KERNEL_SIZE - 1) // 2,
                ),
                nn.BatchNorm1d(N_MELS),
            )
        )
        self.convolutions = nn.ModuleList(convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        for i, conv in enumerate(self.convolutions):
            if i < len(self.convolutions) - 1:
                x = F.dropout(torch.tanh(conv(x)), 0.5, self.training)
            else:
                x = F.dropout(conv(x), 0.5, self.training)
        return x.transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        if TRANSFORMER_FFN_TYPE == "relu":
            self.net = nn.Sequential(
                nn.Linear(TRANSFORMER_D_MODEL, TRANSFORMER_FFN_DIM),
                nn.ReLU(),
                nn.Dropout(TRANSFORMER_DROPOUT),
                nn.Linear(TRANSFORMER_FFN_DIM, TRANSFORMER_D_MODEL),
            )
        elif TRANSFORMER_FFN_TYPE == "swiglu":
            self.net = None
            self.input_proj = nn.Linear(TRANSFORMER_D_MODEL, TRANSFORMER_FFN_DIM * 2)
            self.dropout = nn.Dropout(TRANSFORMER_DROPOUT)
            self.output_proj = nn.Linear(TRANSFORMER_FFN_DIM, TRANSFORMER_D_MODEL)
        else:
            raise ValueError(f"Unknown transformer_ffn_type: {TRANSFORMER_FFN_TYPE}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is not None:
            return self.net(x)

        value, gate = self.input_proj(x).chunk(2, dim=-1)
        x = value * F.silu(gate)
        x = self.dropout(x)
        return self.output_proj(x)


class LayerScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((TRANSFORMER_D_MODEL,), float(TRANSFORMER_LAYERSCALE_INIT)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class StandardSelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=TRANSFORMER_D_MODEL,
            num_heads=TRANSFORMER_NHEAD,
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y, _ = self.attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return y


class RotarySelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.num_heads = TRANSFORMER_NHEAD
        self.head_dim = TRANSFORMER_D_MODEL // TRANSFORMER_NHEAD
        if self.head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even attention head dim, got {self.head_dim}")

        self.qkv_proj = nn.Linear(TRANSFORMER_D_MODEL, TRANSFORMER_D_MODEL * 3)
        self.out_proj = nn.Linear(TRANSFORMER_D_MODEL, TRANSFORMER_D_MODEL)
        self.dropout_p = TRANSFORMER_DROPOUT

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_rope_cache", None)
        if cache is None:
            cache = {}
            self._rope_cache = cache
        key = (seq_len, device, dtype)
        if key not in cache:
            positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            angles = torch.outer(positions, self.inv_freq).to(dtype=dtype)
            cache[key] = (
                torch.cos(angles).view(1, 1, seq_len, -1),
                torch.sin(angles).view(1, 1, seq_len, -1),
            )
        return cache[key]

    def apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(-2)
        cos, sin = self._get_cos_sin(seq_len, x.device, x.dtype)

        x_pair = x.view(*x.shape[:-1], self.head_dim // 2, 2)
        x_even = x_pair[..., 0]
        x_odd = x_pair[..., 1]
        x_rotated = torch.stack(
            (
                x_even * cos - x_odd * sin,
                x_even * sin + x_odd * cos,
            ),
            dim=-1,
        )
        return x_rotated.flatten(-2)

    def build_attention_mask(
        self,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        batch_size: int,
        target_len: int,
        source_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if attn_mask is None and key_padding_mask is None:
            return None

        mask = torch.zeros(batch_size, 1, target_len, source_len, device=device, dtype=dtype)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=device)
            if attn_mask.dtype == torch.bool:
                mask = mask.masked_fill(attn_mask.view(1, 1, target_len, source_len), float("-inf"))
            else:
                mask = mask + attn_mask.to(dtype=dtype).view(1, 1, target_len, source_len)
        if key_padding_mask is not None:
            mask = mask.masked_fill(key_padding_mask.view(batch_size, 1, 1, source_len), float("-inf"))
        return mask

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        q = self.apply_rope(q.transpose(1, 2))
        k = self.apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)

        attention_mask = self.build_attention_mask(
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            batch_size=batch_size,
            target_len=seq_len,
            source_len=seq_len,
            device=x.device,
            dtype=q.dtype,
        )
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, TRANSFORMER_D_MODEL)
        return self.out_proj(y)


def build_self_attention() -> nn.Module:
    if TRANSFORMER_POSITIONAL_ENCODING == "rope":
        return RotarySelfAttention()
    return StandardSelfAttention()


class TransformerEncoderLayerWithAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = build_self_attention()
        self.ffn = FeedForward()
        self.norm1 = nn.LayerNorm(TRANSFORMER_D_MODEL)
        self.norm2 = nn.LayerNorm(TRANSFORMER_D_MODEL)
        self.dropout = nn.Dropout(TRANSFORMER_DROPOUT)
        self.self_attn_scale = LayerScale()
        self.ffn_scale = LayerScale()

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        residual = x
        y = self.norm1(x)
        y = self.self_attn(
            y,
            key_padding_mask=key_padding_mask,
        )
        x = residual + self.self_attn_scale(self.dropout(y))

        residual = x
        y = self.norm2(x)
        y = self.ffn(y)
        return residual + self.ffn_scale(self.dropout(y))


class TransformerEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_proj = nn.Linear(SYMBOL_EMBED_DIM, TRANSFORMER_D_MODEL)
        self.positional_encoding = build_positional_encoding(
            d_model=TRANSFORMER_D_MODEL,
            max_len=MAX_TEXT_POSITIONS,
            dropout=TRANSFORMER_DROPOUT,
        )

        self.layers = nn.ModuleList([TransformerEncoderLayerWithAttention() for _ in range(TRANSFORMER_ENCODER_LAYERS)])

    def forward(self, x: torch.Tensor, input_lengths: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.positional_encoding(x)
        src_key_padding_mask = get_mask_from_lengths(input_lengths, max_len=x.size(1))
        for layer in self.layers:
            x = layer(x, key_padding_mask=src_key_padding_mask)
        return x

    def inference(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x, key_padding_mask=None)
        return x


class TransformerDecoderLayerWithAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.self_attn = build_self_attention()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=TRANSFORMER_D_MODEL,
            num_heads=TRANSFORMER_NHEAD,
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True,
        )

        self.ffn = FeedForward()

        self.norm1 = nn.LayerNorm(TRANSFORMER_D_MODEL)
        self.norm2 = nn.LayerNorm(TRANSFORMER_D_MODEL)
        self.norm3 = nn.LayerNorm(TRANSFORMER_D_MODEL)

        self.dropout = nn.Dropout(TRANSFORMER_DROPOUT)
        self.self_attn_scale = LayerScale()
        self.cross_attn_scale = LayerScale()
        self.ffn_scale = LayerScale()

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor],
        tgt_key_padding_mask: Optional[torch.Tensor],
        memory_key_padding_mask: Optional[torch.Tensor],
        need_attention: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = tgt
        x = self.norm1(tgt)
        x = self.self_attn(
            x,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
        )
        tgt = residual + self.self_attn_scale(self.dropout(x))

        residual = tgt
        x = self.norm2(tgt)
        x, cross_attn_weights = self.cross_attn(
            x, memory, memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_attention,
            average_attn_weights=False,
        )
        tgt = residual + self.cross_attn_scale(self.dropout(x))

        residual = tgt
        x = self.norm3(tgt)
        x = self.ffn(x)
        tgt = residual + self.ffn_scale(self.dropout(x))

        return tgt, cross_attn_weights


class TransformerDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        if R <= 0:
            raise ValueError("outputs_per_step must be positive.")

        self.prenet = Prenet(N_MELS, PRENET_DIMS)
        self.prenet_proj = nn.Linear(PRENET_DIMS[-1], TRANSFORMER_D_MODEL)
        self.positional_encoding = build_positional_encoding(
            d_model=TRANSFORMER_D_MODEL,
            max_len=MAX_DECODER_STEPS + 8,
            dropout=TRANSFORMER_DROPOUT,
        )

        self.layers = nn.ModuleList([TransformerDecoderLayerWithAttention() for _ in range(TRANSFORMER_DECODER_LAYERS)])

        # Decoder layers that receive the guided attention loss. None means
        # the legacy behavior (last layer only, reported as `alignments`).
        self.guided_attn_layer_idx = None
        if GUIDED_ATTN_LAYER_WEIGHTS is not None:
            if len(GUIDED_ATTN_LAYER_WEIGHTS) != len(self.layers):
                raise ValueError(
                    f"guided_attn_layer_weights has {len(GUIDED_ATTN_LAYER_WEIGHTS)} entries, "
                    f"but the decoder has {len(self.layers)} layers."
                )
            selected = [i for i, w in enumerate(GUIDED_ATTN_LAYER_WEIGHTS) if w != 0]
            if not selected:
                raise ValueError("guided_attn_layer_weights must have at least one nonzero weight.")
            if selected != [len(self.layers) - 1]:
                self.guided_attn_layer_idx = selected

        self.mel_projection = nn.Linear(TRANSFORMER_D_MODEL, N_MELS * R)
        self.gate_projection = nn.Linear(TRANSFORMER_D_MODEL, 1)

    def parse_decoder_inputs(self, decoder_inputs: torch.Tensor) -> torch.Tensor:
        if decoder_inputs.size(-1) != N_MELS:
            raise ValueError(f"Expected mel dim {N_MELS}, got {decoder_inputs.size(-1)}")
        return decoder_inputs

    def decode(self, decoder_inputs: torch.Tensor, memory: torch.Tensor, text_lengths: torch.Tensor,
               output_lengths: Optional[torch.Tensor] = None, mel_only: bool = False):
        x = self.parse_decoder_inputs(decoder_inputs)
        target_len = x.size(1)
        # With reduction factor R, decoder step k consumes the frame at position
        # k*R, i.e. the GO frame for k=0 and the last frame of chunk k-1 after it.
        if R > 1:
            x = x[:, ::R, :]
        x = self.prenet(x)
        x = self.prenet_proj(x)
        x = self.positional_encoding(x)

        tgt_mask = generate_square_subsequent_mask(x.size(1), device=x.device)

        tgt_key_padding_mask = None
        if output_lengths is not None:
            step_lengths = (output_lengths + (R - 1)).div(R, rounding_mode="floor")
            tgt_key_padding_mask = get_mask_from_lengths(step_lengths, max_len=x.size(1))

        memory_key_padding_mask = get_mask_from_lengths(text_lengths, max_len=memory.size(1))

        cross_attn_last = None
        last_layer_idx = len(self.layers) - 1
        # The last layer always reports alignments (losses/metrics/inference);
        # the guided loss layers are materialized on top of that.
        guided_idx = self.guided_attn_layer_idx
        attn_needed = set(guided_idx) if guided_idx is not None else set()
        attn_needed.add(last_layer_idx)
        cross_attn_layers = [] if guided_idx is not None else None
        for i, layer in enumerate(self.layers):
            x, cross_attn_last = layer(
                tgt=x,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                # Alignments are read only from the layers that need them;
                # skipping weight materialization elsewhere keeps
                # cross-attention on the fast path.
                need_attention=(not mel_only) and i in attn_needed,
            )
            if cross_attn_layers is not None and guided_idx is not None and i in guided_idx:
                cross_attn_layers.append(cross_attn_last)

        mel_outputs = self.mel_projection(x)
        if R > 1:
            mel_outputs = mel_outputs.view(x.size(0), x.size(1), R, N_MELS).flatten(1, 2)
        # Training batches are padded to a multiple of R by the collate, so this
        # slice is a no-op there; inference keeps full chunks instead.
        if output_lengths is not None and mel_outputs.size(1) > target_len:
            mel_outputs = mel_outputs[:, :target_len]
        if mel_only:
            return mel_outputs

        # One gate/alignment row per decoder step; expand back to frame resolution
        # so losses and metrics keep working on mel-frame lengths.
        gate_outputs = self.gate_projection(x).squeeze(-1)
        alignments = cross_attn_last.mean(dim=1)
        if cross_attn_layers is not None:
            alignments_layers = torch.stack(
                [layer_attn.mean(dim=1) for layer_attn in cross_attn_layers], dim=0)
        else:
            alignments_layers = None
        if R > 1:
            gate_outputs = gate_outputs.repeat_interleave(R, dim=1)
            alignments = alignments.repeat_interleave(R, dim=1)
            if alignments_layers is not None:
                alignments_layers = alignments_layers.repeat_interleave(R, dim=2)
        if output_lengths is not None and gate_outputs.size(1) > target_len:
            gate_outputs = gate_outputs[:, :target_len]
            alignments = alignments[:, :target_len]
            if alignments_layers is not None:
                alignments_layers = alignments_layers[:, :, :target_len]

        return (
            mel_outputs,
            gate_outputs,
            alignments,
            alignments_layers,
        )

    def forward(self, memory: torch.Tensor, mel_input: torch.Tensor, text_lengths: torch.Tensor,
                output_lengths: Optional[torch.Tensor] = None, mel_only: bool = False):
        return self.decode(mel_input, memory, text_lengths, output_lengths, mel_only)

    @torch.no_grad()
    def inference(self, memory: torch.Tensor, text_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = memory.size(0)
        device = memory.device
        decoder_inputs = memory.new_zeros(bsz, 1, N_MELS)

        generated, gates, alignment_history = [], [], []
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        # MAX_DECODER_STEPS is a frame budget; each iteration generates R frames.
        # Appending the whole chunk keeps the stride pattern in decode(): the next
        # step consumes the last frame of the previous chunk.
        max_chunks = max(1, MAX_DECODER_STEPS // R)
        for _ in range(max_chunks):
            mel_seq, gate_seq, align_seq, _ = self.decode(
                decoder_inputs=decoder_inputs,
                memory=memory,
                text_lengths=text_lengths,
                output_lengths=None,
            )

            mel_chunk = mel_seq[:, -R:, :]
            gate_last = gate_seq[:, -1]
            align_chunk = align_seq[:, -R:, :]

            generated.append(mel_chunk)
            gates.append(gate_last.unsqueeze(1).repeat(1, R))
            alignment_history.append(align_chunk)

            finished = finished | (torch.sigmoid(gate_last) > GATE_THRESHOLD)
            decoder_inputs = torch.cat([decoder_inputs, mel_chunk], dim=1)

            if bool(finished.all()):
                break

        mel_outputs = torch.cat(generated, dim=1)[:, :MAX_DECODER_STEPS]
        gate_outputs = torch.cat(gates, dim=1)[:, :MAX_DECODER_STEPS]
        alignments = torch.cat(alignment_history, dim=1)[:, :MAX_DECODER_STEPS]

        return mel_outputs, gate_outputs, alignments


class TransformerTacotron2(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        if TRANSFORMER_D_MODEL % TRANSFORMER_NHEAD != 0:
            raise ValueError(
                f"transformer_d_model ({TRANSFORMER_D_MODEL}) must be divisible by "
                f"transformer_nhead ({TRANSFORMER_NHEAD})."
            )

        self.embedding = nn.Embedding(N_SYMBOLS, SYMBOL_EMBED_DIM)
        std = (2.0 / (N_SYMBOLS + SYMBOL_EMBED_DIM)) ** 0.5
        val = (3.0 ** 0.5) * std
        self.embedding.weight.data.uniform_(-val, val)

        self.encoder = TransformerEncoder()
        self.decoder = TransformerDecoder()
        self.postnet = Postnet()

    def forward(self, text: torch.Tensor, text_lengths: torch.Tensor, mel_input: torch.Tensor,
                output_lengths: Optional[torch.Tensor] = None, teacher_forcing_ratio: float = 1.0,
                apply_scheduled_sampling: bool = False,
                return_sampling_stats: bool = False) -> Dict[str, torch.Tensor]:
        if not 0 <= teacher_forcing_ratio <= 1:
            raise ValueError("teacher_forcing_ratio must be in [0, 1]")
        embedded = self.embedding(text)
        # Outside no_grad: the second pass must train the encoder as well.
        memory = self.encoder(embedded, text_lengths)
        decoder_input = mel_input
        use_sampling = teacher_forcing_ratio < 1.0 and (self.training or apply_scheduled_sampling)
        if use_sampling:
            if output_lengths is None:
                raise ValueError("Scheduled sampling requires output_lengths")
            # Same decoder and masks; no PostNet and no loss in the preliminary pass.
            # The decoder contains LayerNorm/dropout, but no BatchNorm statistics.
            with torch.no_grad():
                first_mel = self.decoder(
                    memory=memory, mel_input=mel_input, text_lengths=text_lengths,
                    output_lengths=output_lengths, mel_only=True,
                )
                decoder_input, teacher_frames, valid_frames = mix_decoder_inputs(
                    mel_input, first_mel, output_lengths, teacher_forcing_ratio,
                )

        mel_before, gate, alignments, alignments_layers = self.decoder(
            memory=memory,
            mel_input=decoder_input,
            text_lengths=text_lengths,
            output_lengths=output_lengths,
        )
        mel_after = mel_before + self.postnet(mel_before)
        outputs = {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "gate": gate,
            "alignments": alignments,
        }
        if alignments_layers is not None:
            outputs["alignments_layers"] = alignments_layers
        if return_sampling_stats:
            if not use_sampling:
                lengths = output_lengths if output_lengths is not None else mel_input.new_full(
                    (mel_input.size(0),), mel_input.size(1), dtype=torch.long)
                valid_frames = (lengths - 1).clamp_min(0)
                teacher_frames = valid_frames
            outputs["sampling_teacher_frames"] = teacher_frames
            outputs["sampling_valid_frames"] = valid_frames
        return outputs

    @torch.no_grad()
    def inference(self, text: torch.Tensor, text_lengths: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        embedded = self.embedding(text)

        if text_lengths is None:
            text_lengths = torch.full(
                (text.size(0),),
                fill_value=text.size(1),
                dtype=torch.long,
                device=text.device,
            )
            memory = self.encoder.inference(embedded)
        else:
            memory = self.encoder(embedded, text_lengths)

        mel_before, gate, alignments = self.decoder.inference(memory, text_lengths)
        mel_after = mel_before + self.postnet(mel_before)

        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "gate": gate,
            "alignments": alignments,
        }
