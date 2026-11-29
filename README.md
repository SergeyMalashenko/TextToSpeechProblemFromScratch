# TTS Project Bundle

Research-oriented text-to-speech project for LJSpeech-style data. The repository
contains several acoustic model experiments, feature preparation, vocoder
training, and standalone synthesis scripts.

## Contents

### Acoustic models

The repository contains three Tacotron-style acoustic models. Each model maps
normalized text tokens to mel spectrograms, predicts a stop/gate signal, exposes
attention alignments, and can be used with the same synthesis backends.

| Model | Main idea | Entry points | Configuration |
| --- | --- | --- | --- |
| RNN Tacotron2 | Classic autoregressive Tacotron2 with recurrent decoder and location-sensitive attention. | `tts_rnn_train.py`, `tts_rnn_synthesis.py` | `hyperparams_rnn.py` |
| Transformer Tacotron | Tacotron-style encoder/decoder with separate Transformer decoder layers, SwiGLU FFN, and configurable self-attention positional encoding. | `tts_transformer_train.py`, `tts_transformer_finetune.py`, `tts_transformer_synthesis.py` | `hyperparams_transformer.py` |
| Mamba3 Tacotron-style model | Mamba3-based acoustic model for comparison with the RNN and Transformer paths. | `tts_mamba_train.py`, `tts_mamba_synthesis.py` | `hyperparams_mamba.py` |

### Vocoders and waveform reconstruction

The repository provides three waveform reconstruction paths. They all consume
mel spectrograms, but differ in target representation, quality, speed, and
training complexity.

| Vocoder path | Main idea | Entry points | Configuration |
| --- | --- | --- | --- |
| MelToMag + Griffin-Lim | Predicts magnitude spectrograms from mel spectrograms and reconstructs waveform with Griffin-Lim. | `tts_mel2mag_train.py`; acoustic synthesis scripts with `--backend griffinlim` | `hyperparams_mel2mag.py` |
| HiFi-GAN | Neural GAN vocoder that maps mel spectrograms directly to waveform samples. | `tts_hifigan_train.py`; acoustic synthesis scripts with `--backend hifigan` | `hyperparams_hifigan.py` |
| Diffusion vocoder | DiffWave-like neural vocoder that samples waveform from mel conditioning through a diffusion schedule. | `tts_diffusion_vocoder_train.py`, `tts_diffusion_vocoder_synthesis.py`; acoustic synthesis scripts with `--backend diffusion` | `hyperparams_diffusion_vocoder.py` |

### Shared infrastructure

- Dataset loading and length-aware batching
- Text normalization and symbol processing
- Shared Tacotron-style losses and validation metrics
- Reproducibility helpers from `tts_seed.py`

Current Transformer behavior:

- FFN blocks use `transformer_ffn_type = "swiglu"`.
- Self-attention positional encoding is controlled by
  `transformer_positional_encoding`.
- Supported Transformer positional modes are `sinusoidal` and `rope`.
- The default Transformer positional mode is currently `rope`.
- RoPE is applied only to encoder/decoder self-attention; decoder cross-attention
  stays standard so alignment weights remain available for guided attention,
  metrics, and visualization.

## Configuration Files

- `hyperparams_base.py` - shared audio, text, paths, vocoder settings
- `hyperparams_rnn.py` - RNN Tacotron2 settings
- `hyperparams_transformer.py` - Transformer Tacotron settings
- `hyperparams_mamba.py` - Mamba Tacotron-style settings
- `hyperparams_mel2mag.py` - MelToMag settings
- `hyperparams_hifigan.py` - HiFi-GAN vocoder settings
- `hyperparams_diffusion_vocoder.py` - diffusion vocoder settings
- `configs/transformer_finetune.json` - 60-epoch fine-tuning configuration
- `configs/transformer_finetune_155epochs.json` - 155-epoch stepped TF configuration

JSON configurations are applied by `tts_transformer_finetune.py` before importing
model/trainer modules. Direct `tts_transformer_train.py` uses Python hyperparameters.

## Data Preparation

Expected input layout:

```text
data/LJSpeech-1.1/metadata.csv
data/LJSpeech-1.1/wavs/*.wav
```

Prepare normalized mel and magnitude features:

```bash
python data_pipeline.py
```

Generated files:

```text
data/LJSpeech-1.1/features/*.mel.npy
data/LJSpeech-1.1/features/*.mag.npy
```

## Training

### RNN Tacotron2

```bash
python tts_rnn_train.py
tensorboard --logdir ./outputs/logs/rnn
```

### Transformer Tacotron

```bash
python tts_transformer_train.py
tensorboard --logdir ./outputs/logs/transformer
```

The default `hyperparams_transformer.py` disables scheduled sampling and does not
specify a resume checkpoint: this command starts ordinary full-TF training from
scratch. To fine-tune an existing model with the 155-epoch schedule:

```bash
python tts_transformer_finetune.py \
  --config configs/transformer_finetune_155epochs.json \
  --checkpoint /path/to/original_checkpoint.pth.tar --weights-only \
  --ar-validation all
```

Use `--ar-validation subset --ar-val-samples 32` for a shorter AR evaluation.
`--weights-only` starts a new stage; `--resume` restores the existing stage.
See the fine-tuning and validation sections below for details.

### Mamba3 Tacotron-Style Model

```bash
python tts_mamba_train.py
tensorboard --logdir ./outputs/logs/mamba
```

Training artifacts use the following roots:

```text
outputs/
  checkpoints/{rnn,transformer,mamba,mel2mag,hifigan,diffusion_vocoder}/
  logs/{rnn,transformer,mamba,mel2mag,hifigan,diffusion_vocoder}/
  samples/{rnn,transformer,mamba,mel2mag,hifigan,diffusion_vocoder}/
  synthesis/{model}_{backend}/
```

Transformer checkpoints and samples have an additional run-name subdirectory;
its TensorBoard directory has the same run name. Other trainers use their own
configured directories.

The acoustic trainers share these core epoch-summary fields (additional
Transformer fields include TF ratios, gradient/AMP diagnostics and AR sample count):

```text
[TRAIN epoch=N] loss=... mel=... gate=... attn=... sharp=... melE=... gaw=... lr=...
[VAL epoch=N]   loss=... mel=... gate=... attn=... sharp=... melE=... gaw=... acc=... ar_len=... ar_cov=... ar_back=...
```

### MelToMag

```bash
python tts_mel2mag_train.py
tensorboard --logdir ./outputs/logs/mel2mag
```

### HiFi-GAN

```bash
python tts_hifigan_train.py
```

### Diffusion Vocoder

Experimental DiffWave-like vocoder trained on the same normalized mel features
and trimmed + preemphasized waveform target used by the HiFi-GAN variant-A path.

```bash
python tts_diffusion_vocoder_train.py
tensorboard --logdir ./outputs/logs/diffusion_vocoder
```

Standalone synthesis from a saved mel artifact:

```bash
python tts_diffusion_vocoder_synthesis.py \
  --mel_path ./outputs/samples/hifigan/hifigan_mel_epoch_0245.npy \
  --checkpoint ./outputs/checkpoints/diffusion_vocoder/checkpoint_diffusion_vocoder_epoch_0100.pth.tar \
  --out_path ./outputs/synthesis/diffusion_vocoder/sample.wav
```

## Synthesis

The project currently has standalone synthesis scripts for RNN, Transformer,
and Mamba acoustic models. There is no `tts_unified_synthesis.py` entrypoint in
this repository.

All synthesis scripts support these waveform backends:

- `griffinlim` - requires a MelToMag checkpoint
- `hifigan` - requires a HiFi-GAN generator checkpoint
- `diffusion` - requires a diffusion vocoder checkpoint

By default, synthesis artifacts are saved under `outputs/synthesis/{model}_{backend}`,
for example `outputs/synthesis/rnn_hifigan`,
`outputs/synthesis/transformer_griffinlim`, or
`outputs/synthesis/mamba_diffusion`. Passing `--out_dir` overrides this default.

### RNN Tacotron2

```bash
python tts_rnn_synthesis.py \
  --backend griffinlim \
  --text "Hello world" \
  --tacotron_ckpt ./outputs/checkpoints/rnn/checkpoint_rnn_tacotron2_epoch_0100.pth.tar \
  --mel2mag_ckpt ./outputs/checkpoints/mel2mag/checkpoint_mel2mag_epoch_0100.pth.tar
```

### Transformer Tacotron

Replace `transformer_RUN` with the run directory printed during training.

```bash
python tts_transformer_synthesis.py \
  --backend hifigan \
  --text "Hello world" \
  --transformer_ckpt ./outputs/checkpoints/transformer/transformer_RUN/transformer_best.pth.tar \
  --hifigan_ckpt ./outputs/checkpoints/hifigan/checkpoint_hifigan_epoch_0120.pth.tar
```

### Mamba3 Tacotron-Style Model

```bash
python tts_mamba_synthesis.py \
  --backend griffinlim \
  --text "Hello world" \
  --mamba_ckpt ./outputs/checkpoints/mamba/checkpoint_mamba_tacotron2_epoch_0100.pth.tar \
  --mel2mag_ckpt ./outputs/checkpoints/mel2mag/checkpoint_mel2mag_epoch_0100.pth.tar
```

License-plate spelling example:

```bash
python tts_mamba_synthesis.py \
  --backend hifigan \
  --text "B374KH50" \
  --spell_plate \
  --mamba_ckpt ./outputs/checkpoints/mamba/checkpoint_mamba_tacotron2_epoch_0100.pth.tar \
  --hifigan_ckpt ./outputs/checkpoints/hifigan/checkpoint_hifigan_epoch_0120.pth.tar
```

Diffusion vocoder example:

```bash
python tts_mamba_synthesis.py \
  --backend diffusion \
  --text "Hello world" \
  --mamba_ckpt ./outputs/checkpoints/mamba/checkpoint_mamba_tacotron2_epoch_0100.pth.tar \
  --diffusion_ckpt ./outputs/checkpoints/diffusion_vocoder/checkpoint_diffusion_vocoder_epoch_0100.pth.tar \
  --diffusion_steps 50
```

## Notes

1. `tts_dataset.py` and `data_pipeline.py` import `hyperparams_base.py`.
2. RNN model/train/synthesis import `hyperparams_rnn.py`.
3. Transformer model/train/synthesis import `hyperparams_transformer.py`.
4. Mamba model/train/synthesis import `hyperparams_mamba.py`.
5. MelToMag model/train import `hyperparams_mel2mag.py`.
6. `tts_tacotron_losses.py` provides the shared Tacotron-style mel, gate, and guided-attention losses.
7. `tts_seed.py` provides shared reproducibility helpers used by all training scripts.

## Current Caveats

- No dependency lockfile is included yet. Install the Python stack used by the
  scripts: PyTorch, NumPy, pandas, librosa, SciPy, tqdm, matplotlib, soundfile,
  Unidecode, inflect, TensorBoard, and optionally `mamba-ssm`.
- Mamba synthesis requires a `mamba-ssm` build that provides Mamba3.
- HiFi-GAN training uses the repository's current experimental vocoder path.
- On the development machine, use the existing `work` environment (`conda activate
  work`). GPU tests require CUDA device access; a sandbox may hide an available GPU.
- Feature preparation skips existing feature pairs. If audio settings change,
  regenerate the features rather than mixing old and new settings.
- Synthesis comparisons should use the same vocoder checkpoint and input text.
  Save WAV/attention/gate from the same invocation. Prenet retains inference dropout,
  so repeat trials; equal peak normalization does not ensure equal perceived loudness.

## MelToMag residual model

New training uses 256 channels and eight residual temporal convolutions with
per-frame LayerNorm, dilation `[1, 2, 4, 8, 16, 1, 2, 4]`, and hidden dropout 0.1.
The output projection has no normalization or dropout. The default sigmoid bounds
normalized dB predictions to `[0, 1]`; `mel2mag_output_activation = "linear"`
enables a comparison. Length masks are applied between blocks.

The training loss combines valid-bin L1 with mel consistency and temporal/frequency
difference losses. Each auxiliary weight is configurable in `hyperparams_mel2mag.py`;
set it to zero to disable it. Linear-amplitude spectral convergence and input mel
noise are opt-in. Mel consistency uses the same librosa mel basis and amplitude/dB
conversion as feature preparation. Nonlinear conversions and reductions use FP32.

Validation ranks checkpoints by valid-bin L1, weighted by the number of valid bins,
and reports the fraction of predictions outside `[0, 1]`. It runs at every epoch end. Numbered checkpoints are saved every
`mel2mag_save_every_epoch` completed epochs (default 1), and always at the final
epoch, as `checkpoint_mel2mag_epoch_0001.pth.tar`. `mel2mag_best.pth.tar` and `mel2mag_last.pth.tar`
are retained independently of numbered checkpoint cleanup. Checkpoints include
model/training configuration and the batch position for resume. Resume preserves
data order but does not promise bitwise-identical dropout or augmentation RNG.
New checkpoints store the number of completed epochs; `global_step` is retained
only for optimizer/LR bookkeeping and per-step training logs. Validation logs use
epoch numbers. Set `restore_mel2mag_epoch` in `hyperparams_mel2mag.py` to select an
epoch for synthesis, or pass any checkpoint directly with `--mel2mag_ckpt`.
Older step-named files are still loadable by explicit path; old `restore_step2`
settings are accepted as a fallback. Checkpoint cleanup only removes epoch-named
files and leaves older step-named files untouched.
Every five epochs the first validation example is saved under
`outputs/samples/mel2mag`, with predicted/target magnitude arrays and Griffin-Lim
WAVs. Set `mel2mag_sample_every_epoch = 0` to disable listening samples.

The new architecture requires fresh training. All three acoustic synthesis scripts
automatically recognize old convolution/BatchNorm checkpoints for inference;
new checkpoints must include `model_config`. Legacy weights cannot resume training
with the residual architecture.

Griffin-Lim now uses `griffinlim_power = 1.0` so inversion does not sharpen the
predicted amplitude spectrum. Set it to `1.2` in `hyperparams_base.py` to compare
legacy reconstruction; existing feature files do not need regeneration.

Run regression checks with `python -m unittest discover -s tests -v` in an environment
with the project dependencies installed. Quality comparisons still require training
on the same split and listening to both true-mel and predicted-mel synthesis.

## Transformer teaching workflow

With scheduled sampling disabled, the Transformer architecture and teacher-forcing
forward path remain unchanged.
Correctness checks are kept in the existing scripts:

- Mel L1 and guided-attention reductions use FP32 to avoid FP16 overflow under AMP.
- Gate metrics exclude padding and use the synthesis `gate_threshold`.
- `ar_text_coverage` is the fraction of token positions visited by argmax attention.
  `ar_final_position_ratio` separately reports how far the path reached;
  `ar_forward_skip_rate` reports jumps over positions. These are attention-path
  diagnostics, not pronunciation or intelligibility scores.
- `autoregressive_val_samples` controls fixed AR validation examples: positive
  values cap the count, -1 evaluates all examples, and 0 disables AR diagnostics.
  Decoding uses a local seed. Prenet's existing inference dropout is preserved. Validation mel
  losses are weighted by valid frames; other logged metrics are batch averages.
- The bucket sampler receives the epoch number, so its order changes each epoch.

Each training invocation creates matching run subdirectories under Transformer
logs, checkpoints, and samples. `config.json` and `split.json` are written beside
TensorBoard logs. `transformer_last.pth.tar` is saved every epoch;
`transformer_best.pth.tar` selects the lowest teacher-forced validation
`mel_after_loss` (with the previous best score restored on full resume), independently of the changing guided-attention weight. The final epoch
is always validated and saved. A resumed invocation gets a separate run directory;
full resume restores RNG states, but bitwise equivalence across different
hardware, library versions or changed training settings is not guaranteed.

New checkpoints include model configuration, checked against
`hyperparams_transformer.py` during resume and synthesis, allowing changes to
`gate_threshold` and `max_decoder_steps`. Weight keys prefixed with `module.` are
accepted for compatibility with DataParallel checkpoints. Older checkpoints without
configuration remain loadable with matching current hyperparameters. Synthesis
requires matching parameter keys by default; `--allow_partial` explicitly permits
missing/unexpected keys and emits a warning. `--sr` now resamples the waveform.
For example, pass `--transformer_ckpt` followed by
`./outputs/checkpoints/transformer/transformer_RUN/transformer_best.pth.tar`, replacing
`transformer_RUN` with the actual directory printed by training. Alternatively, `restore_transformer_epoch`
selects the matching numbered checkpoint in the checkpoint root or a single run
subdirectory; if multiple runs match, pass `--transformer_ckpt` explicitly.

There is no KV cache, profiler, or additional training framework. Run the small
regression examples with `python -m unittest discover -s tests -v` after installing
the project dependencies.

## Two-pass scheduled sampling for Transformer

This implements a mel-frame adaptation of the shared-decoder, stopped-gradient
variant of [Mihaylova and Martins (2019)](https://arxiv.org/abs/1906.07651).
It is an experimental training option; improved speech quality is not guaranteed.
No sequential autoregressive training loop or new third-party dependency is used.

### Forward path

`TransformerTacotron2.forward` still accepts the existing shifted `mel_input` and
`output_lengths`. New optional arguments default to ordinary teacher forcing:

```python
outputs = model(text, text_lengths, mel_input, output_lengths,
                teacher_forcing_ratio=0.5, return_sampling_stats=True)
```

The encoder runs once with its graph intact. When training with ratio below 1,
the same decoder first predicts `mel_before` under `torch.no_grad()`, without gate
projection, attention-weight collection or PostNet. Shifted, detached predictions
replace entire input frames using a `(B, T, 1)` Bernoulli mask. Input position `t`
receives prediction `t-1`; GO and padding positions retain their original values.
The second pass uses the same encoder memory and causal/text/mel padding masks.
PostNet and all existing losses, including guided attention, use the second pass.
The decoder has no BatchNorm; PostNet BatchNorm updates only once per training
forward. `no_grad()` never changes train/eval mode or parameter trainability.

Disabled SS and ratio 1 use one decoder pass. Ratio 0 replaces all eligible
frames, but is still an approximation: first-pass predictions were teacher-forced.
The existing `inference()` algorithm and model state-dict keys are unchanged.

### Configuration and schedules

`hyperparams_transformer.py` contains the default baseline:

```python
scheduled_sampling = {"enabled": False}
freeze = {name: False for name in (
    "text_embedding", "encoder", "decoder_prenet", "decoder",
    "mel_projection", "gate_projection", "postnet",
)}
lr_multipliers = {name: 1.0 for name in freeze}
```

The complete shared fine-tuning configuration is
[`configs/transformer_finetune.json`](configs/transformer_finetune.json). It uses
AdamW, base LR `3.75e-5`, five warmup epochs, and this schedule:

```json
{
  "enabled": true,
  "method": "two_pass",
  "detach_predictions": true,
  "sampling_granularity": "frame",
  "prediction_source": "mel_before_postnet",
  "validation_enabled": true,
  "scheduler": {
    "type": "piecewise_linear",
    "unit": "epoch",
    "points": [[0, 1.0], [5, 1.0], [15, 0.9], [35, 0.5], [60, 0.2]]
  }
}
```

Coordinates are zero-based and relative to the start of the new stage. With 60
training epochs the last coordinate is 59; use 61 epochs to train at coordinate 60.
Schedules support `unit: "epoch"` or `"step"` (completed training-batch count):

| Type | Additional scheduler fields | Behavior |
| --- | --- | --- |
| `constant` | `value` | Fixed ratio |
| `linear` | `start`, `end`, `duration` | Linear interpolation, then hold `end` |
| `exponential` | `start`, `end`, `decay_rate` | `end + (start-end) * decay_rate**position` |
| `inverse_sigmoid` | `start`, `end`, `k` | `end + (start-end)*(k+1)/(k+exp(position/k))` |
| `piecewise_linear` | `points` | Interpolate points; hold final value afterwards |
| `piecewise_constant` | `points` | Hold each value until the next boundary |

The inverse sigmoid is normalized to begin at `start`. By default, nonconstant
schedules use `start=1`, `end=0.2`; see the helper for other defaults.

Components are independent: `decoder_prenet` includes its input projection;
`decoder` means the positional encoding and decoder layers, excluding the prenet
and mel/gate heads. Freezing the encoder alone still permits gradients to flow
through it to a trainable embedding. Frozen parameters are excluded from AdamW;
frozen blocks run in eval mode (including frozen prenet's normally active dropout).
Frozen PostNet BatchNorm buffers do not update. LR groups cover every trainable
parameter once; epoch LR scheduling preserves each group's multiplier.

### Commands and ablations

Prepare the same data/features as for normal Transformer training. A fresh baseline
still runs with the existing command:

```bash
python tts_transformer_train.py
```

For controlled fine-tuning comparisons, start every experiment from the same
checkpoint and shared JSON configuration. Replace this example checkpoint path:

```bash
BASE_CKPT=./outputs/checkpoints/transformer/transformer_RUN/transformer_best.pth.tar

python tts_transformer_finetune.py --config configs/transformer_finetune.json \
  --experiment baseline --checkpoint "$BASE_CKPT" --weights-only

python tts_transformer_finetune.py --config configs/transformer_finetune.json \
  --experiment ss2 --checkpoint "$BASE_CKPT" --weights-only
```

| Preset | SS | Encoder | Embedding/encoder LR multipliers |
| --- | --- | --- | --- |
| `baseline` | Off | Trainable | 1 / 1 |
| `ss1` | On | Trainable | 1 / 1 |
| `ss2` | On | Trainable | 0.1 / 0.1 |
| `ss3` | On | Frozen | 1 / excluded |

Use `--experiment ss1` or `ss3` with the same command for the other ablations.
Presets reset freezing/multipliers; omit `--experiment` to use custom JSON values
verbatim. JSON is applied before importing the model, whose existing constants
are read at import time. Run each experiment in its own Python process.

`--weights-only` starts a new stage at epoch/step zero with a fresh optimizer and
relative TF schedule; it is the default when passing `--checkpoint`. Old
single-group AdamW checkpoints require this mode when moving to component groups.
No optimizer state is silently discarded in full-resume mode. Architecture and
model weight keys remain compatible with older checkpoints.

To continue the same stage with its optimizer, TF schedule, split, best score and
RNG states, use the same configuration/preset and its last checkpoint:

```bash
python tts_transformer_finetune.py --config configs/transformer_finetune.json \
  --experiment ss2 --checkpoint ./outputs/checkpoints/transformer/transformer_SS2_RUN/transformer_last.pth.tar \
  --resume --epochs 90
```

`--epochs` is the total length of this stage, including completed epochs on resume.
Changes to freeze settings, LR multipliers or TF schedule require a new stage.
Saved split indices and a metadata fingerprint are checked on resume. Exact
cross-hardware or cross-version numerical reproducibility is not guaranteed.

### Validation, logs and tests

Teacher-forced validation remains the checkpoint selection metric and is also
logged as `val/teacher_forced_loss`. Optional `val/scheduled_sampling_loss` uses
an independently seeded mask in eval mode, without changing the teacher-forced
metric or consuming its training RNG stream. Ratio 1 reuses the TF result.
Autoregressive validation and synthesis never use target mel or two-pass sampling.
Use the existing synthesis script and the same text/vocoder for listening comparisons.

New epoch logs include requested/effective TF ratios, replacement ratio,
`postnet_loss` (an alias of existing `mel_after_loss`), `guided_attention_loss`,
`lr_<component>` and `grad_norm_<component>` (zero for frozen components). Gradient norms
are measured after AMP unscaling and before clipping. Effective ratios count only
eligible frames, excluding GO and padding; their epoch aggregate is frame-weighted.
Existing attention metrics remain; validation also provides `attention_coverage`,
`attention_backward`, and `attention_ar_len` aliases for the autoregressive checks.
Training attention visualizations use second-pass alignments.

```bash
python -m unittest discover -s tests -v
```

Tests cover ratios 0/1, frame-wise masking, shifts, GO/padding, detached first-pass
predictions, shared decoder/memory, encoder/decoder gradients, frozen parameters
and buffers, optimizer coverage, LR multipliers, all six TF schedules, CPU AMP,
causal attention in both positional modes, separated validation, legacy weights,
unchanged inference, complete/subset AR validation, and save/resume of the actual
trainer. CUDA tests check FP16, real optimizer updates and detection of AMP-skipped
steps when a GPU is available. Quality and robustness still require real training and
listening; two-pass validation is not a substitute for autoregressive evaluation.

## Verify that training updates model weights

A nearly constant rounded epoch loss does not prove that training has stopped.
`train/grad_norm_total`, `train/amp_scale`, and `train/optimizer_step_skipped` expose
AMP behavior. The epoch summary prints `skip` as the fraction of skipped optimizer
steps: 0 means none, 1 means every step was skipped. This matters because a finite
forward loss can still produce overflowing FP16 gradients. Existing running
processes need not be restarted merely to audit their saved checkpoints:

```bash
python scripts/compare_transformer_checkpoints.py /path/to/earlier.pth.tar /path/to/later.pth.tar
```

The script compares actual weight tensors by component, separately from BatchNorm
buffers, and reports saved Adam step counters and AMP scales. Increasing
`global_step` alone proves only that batches were processed. Parameter differences
prove weight changes, not improved speech quality. The new runtime metrics become
available on the next training-process start; they do not modify the optimizer,
loss, learning-rate schedule, or AMP skip behavior.

## Full autoregressive validation during experiments

Add `--ar-validation all` to `tts_transformer_finetune.py` to generate every
validation utterance from text alone. Use `--ar-validation subset --ar-val-samples 32`
for a bounded diagnostic run. Existing commands keep their configured subset size.
In JSON, `autoregressive_val_samples: -1` selects all; 0 disables AR diagnostics.
Teacher-forced and optional scheduled-sampling losses remain separate.

AR evaluation streams individual utterances and reports the evaluated count,
mean absolute length-ratio error, gate-stop rate, max-step termination rate,
and fractions shorter than 80% / longer than 120% of reference length. The latter
are duration diagnostics, not proven truncation/repetition or word-error rates.
Targets are never decoder inputs in AR evaluation. Attention-path statistics do
not certify pronunciation; WAV listening/ASR is still required for word omissions.
Full AR validation is much slower than teacher-forced validation and runs at the
configured `val_every_epoch` interval. Checkpoint selection remains TF mel-after L1.

## Guided attention during fine-tuning

Both fine-tuning JSON configurations explicitly set guided attention independently
of the defaults used by `tts_transformer_train.py`:

```json
"guided_attn_weight_start": 2.0,
"guided_attn_weight_end": 0.8,
"guided_attn_warmup_epochs": 50,
"guided_attn_decay_epochs": 300,
"guided_attn_sigma": 0.45
```

`gaw` is the guided-attention loss weight: it stays at the start value during
warmup, then follows a cosine decay to the end value. `sigma` controls the width
of the allowed diagonal attention band. These explicit values preserve the
previous fine-tuning behavior. Set both weights to 0.0 to disable the loss
contribution, or set equal weights to keep it constant. Configuration is read
at process startup; editing JSON does not affect a running experiment.

## Fine-tuning for 155 epochs with stepped teacher forcing

`configs/transformer_finetune_155epochs.json` uses `piecewise_constant` sampling:
TF is 1.0 on epochs 1–5, 0.9 on 6–20, 0.8 on 21–35, then decreases by 0.1
at each 15-epoch boundary, ending at 0.0 on epochs 141–155. Schedule coordinates
are zero-based; no interpolation occurs between points. Other settings are copied
from the shared fine-tuning configuration (base LR 3.75e-5, five LR warmup epochs,
all components trainable with LR multipliers 1.0).

| Completed-stage epoch range (one based) | TF ratio |
| --- | --- |
| 1–5 | 1.0 |
| 6–20 | 0.9 |
| 21–35 | 0.8 |
| 36–50 | 0.7 |
| 51–65 | 0.6 |
| 66–80 | 0.5 |
| 81–95 | 0.4 |
| 96–110 | 0.3 |
| 111–125 | 0.2 |
| 126–140 | 0.1 |
| 141–155 | 0.0 |

```bash
python tts_transformer_finetune.py --config configs/transformer_finetune_155epochs.json \
  --checkpoint /path/to/original_checkpoint.pth.tar --weights-only
```

Optionally add `--experiment ss2` for encoder/embedding LR multipliers 0.1, or
`--ar-validation all` for full autoregressive validation. Even at TF=0, training
uses two-pass sampling, not fully autoregressive rollout. Old configurations and
checkpoints keep their original schedules; start this schedule as a new stage.
