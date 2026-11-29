#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 MODEL_CHECKPOINT VOCODER_CHECKPOINT [OUTPUT_DIR] [griffinlim|hifigan|diffusion]" >&2
  exit 1
fi

model_checkpoint=$1
vocoder_checkpoint=$2
output_dir=${3:-outputs/synthesis/transformer_custom}
backend=${4:-griffinlim}

case "$backend" in
  griffinlim) vocoder_arg=--mel2mag_ckpt ;;
  hifigan) vocoder_arg=--hifigan_ckpt ;;
  diffusion) vocoder_arg=--diffusion_ckpt ;;
  *) echo "Unknown backend: $backend" >&2; exit 1 ;;
esac

for checkpoint in "$model_checkpoint" "$vocoder_checkpoint"; do
  if [[ ! -f "$checkpoint" ]]; then
    echo "Checkpoint not found: $checkpoint" >&2
    exit 1
  fi
done

# Resolve the entrypoint relative to this script; argument paths stay relative
# to the caller's current directory.
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

# One utterance per line, from short phrases to longer sentences.
# Pass all texts in one invocation so checkpoints are loaded only once.
text_file=$(mktemp)
trap 'rm -f -- "$text_file"' EXIT
cat > "$text_file" <<'TEXTS'
Hello.
Good morning, everyone.
The cat is sleeping on the sofa.
Please open the window and close the door.
We are taking a course on advanced deep learning.
She bought fresh bread, ripe apples, and a bottle of milk.
Although it was raining, we decided to walk through the park.
Could you explain why the model repeats some words but skips others?
Before the experiment began, the students checked the data, adjusted the settings, and saved a copy of the original model.
When the lecture finally ended, we stayed in the classroom to discuss how attention connects different parts of a sentence, why long sequences are difficult to generate, and which experiments we should run next.
TEXTS

python "$project_dir/tts_transformer_synthesis.py" \
  --transformer_ckpt "$model_checkpoint" \
  --backend "$backend" \
  "$vocoder_arg" "$vocoder_checkpoint" \
  --text_file "$text_file" \
  --out_dir "$output_dir" \
  --save_png \
  --save_alignment
