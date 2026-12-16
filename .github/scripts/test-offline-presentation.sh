#!/usr/bin/env bash
set -ex

PRESENT_EXE=${PRESENT_EXE:-sherpa-onnx-offline-present}
OFFLINE_EXE=${OFFLINE_EXE:-sherpa-onnx-offline}

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

cat <<'EOF' > "$tmpdir/present.json"
{
  "version": 1,
  "steps": [
    {
      "type": "rules",
      "rules": [
        {"op": "nfc"},
        {"op": "collapse_whitespace"},
        {"op": "capture_style"},
        {"op": "lowercase_if_all_caps"}
      ]
    },
    {"type": "style_gate"},
    {
      "type": "rules",
      "rules": [
        {"op": "capitalize_first"}
      ]
    }
  ]
}
EOF

# 1. Standalone CLI: plain text argument (ALL-CAPS -> sentence case; already formatted preserved)
got=$($PRESENT_EXE --presentation-config="$tmpdir/present.json" "  HELLO   WORLD  ")
test "$got" = "Hello world"

got_fmt=$($PRESENT_EXE --presentation-config="$tmpdir/present.json" "Hello, World!")
test "$got_fmt" = "Hello, World!"

# 2. Standalone CLI: --jsonl stream filter
jsonl_out=$(printf '{"text":"AFTER EARLY NIGHTFALL"}\n' | \
  $PRESENT_EXE --jsonl --presentation-config="$tmpdir/present.json")
python3 -c '
import json, sys
row = json.loads(sys.argv[1])
assert row["text"] == "AFTER EARLY NIGHTFALL", row
assert row["display_text"] == "After early nightfall", row
' "$jsonl_out"

# 3. Integrated sherpa-onnx-offline --presentation-config on an ALL-CAPS public model
MODEL_DIR=${1:-}
if [ -z "$MODEL_DIR" ]; then
  if [ ! -d sherpa-onnx-zipformer-ctc-en-2023-10-02 ]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
    tar xvf sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
    rm -f sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
  fi
  MODEL_DIR=sherpa-onnx-zipformer-ctc-en-2023-10-02
fi

asr_out=$($OFFLINE_EXE \
  --tokens="$MODEL_DIR/tokens.txt" \
  --zipformer-ctc-model="$MODEL_DIR/model.int8.onnx" \
  --presentation-config="$tmpdir/present.json" \
  "$MODEL_DIR/test_wavs/0.wav" 2>&1)

python3 -c '
import json, sys
lines = [l for l in sys.argv[1].splitlines() if l.strip().startswith("{")]
assert lines, sys.argv[1]
row = json.loads(lines[-1])
assert row["text"].startswith("AFTER EARLY NIGHTFALL"), row
assert row["display_text"].startswith("After early nightfall"), row
print("OK:", row["display_text"])
' "$asr_out"
