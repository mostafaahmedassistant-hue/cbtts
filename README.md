# cbtts - Chatterbox-Nano in Rust

A native port of Resemble AI's Chatterbox-Nano text-to-speech model (110M, English, CPU) to Rust
with [candle](https://github.com/huggingface/candle). No Python at runtime, no ONNX, no GPU, no
sidecar process. One binary: a line of text in, a 24 kHz wav out, optionally in a voice cloned from
a ten-second clip.

The port is standalone by design. The film engine calls it as an external command, and anything the
engine can synthesise can be run by hand from a shell.

## What is in it

| stage | what runs |
| --- | --- |
| text | GPT-2 byte-level BPE, weights from the checkpoint |
| T3 | 12 x 768 GPT-2 style transformer, KV cache, deterministic sampler |
| speech tokenizer | S3TokenizerV2: 2 strided convs, 6 FSMN + rotary blocks, FSQ head |
| S3Gen encoder | conformer encoder + projection to 80 mel bins |
| CFM | meanflow conditional flow matching, 2 Euler steps |
| vocoder | HiFT, 24 kHz |
| voice front end | loudness normalisation, voice-encoder embedding, campplus x-vector, prompt mel |

## Build

```sh
cargo build --release --offline      # candle 0.11 is vendored; ~4 MB binary
```

Requires a model directory. The files come from the Hugging Face repo
`ResembleAI/chatterbox-nano` at revision `71ccd1d0081b430592cea481f4307e764e07bc64`:

- `t3_nano_v1.safetensors`
- `s3gen_meanflow.safetensors` (carries the S3Gen encoder, the CFM, the HiFT vocoder and the
  speech tokenizer under `tokenizer.*`)
- `ve.safetensors` (voice encoder)
- `speaker_encoder.safetensors` (campplus, extracted from the checkpoint)
- `conds.pt`, plus the `conds_*.f32` / `conds_*.i64` dumps of it, needed only for the built-in voice

## Use

```sh
# one line, cloned voice
cbtts --text "Every metal we use was once a rock somebody had to learn to read." \
      --out take --ref voice/george.wav --model /path/to/models

# a whole script, one wav per line, in one process (models load once)
cbtts --script script.txt --out out/voice --ref voice/george.wav

# built-in voice, no reference clip
cbtts --text "Hello." --out take

# a long-lived process: models load once, then one request per line on stdin
# (the engine's provider uses this, so a twenty-line film pays for the models once)
cbtts --serve --model /path/to/models --ref voice/george.wav
# request  "<out prefix>\x1f<text>\n"   ->  "ok\t<wav>\t<samples>" or "err\t<message>"
# "bye" or EOF ends it. Nothing else needs the server; every other mode works without it.

# what it can do
cbtts --help
```

Script format: `id<TAB>text` per line, or plain lines that get `line_0001`, `line_0002`, ...
`#` starts a comment.

Output, in the shape the film engine reads:

```
out/voice/takes/<id>.wav     24 kHz mono PCM_16, one file per line
out/voice/narration.json     provider "files", voice.dir "takes", the lines
out/voice/cbtts_report.json  model, voice, seed, per-line duration and token count, failures
```

A line that fails is recorded under `failed` in `cbtts_report.json` and the run continues. The
process exits 1 if any line failed, 0 if all succeeded.

## Engine integration

`tools/narrate/providers/cbtts.mjs` in the film engine is a caller and nothing more: it runs the
binary with `execFileSync` and returns the wav it wrote. Voice config is
`{ "ref": "voice/george.wav", "seed": 1234, "model": "/path/to/models", "bin": "/path/to/cbtts" }`,
all optional. The binary is found through `voice.bin`, then `CBTTS_BIN`, then `PATH`, then
`vendor/cbtts/cbtts`.

## Determinism

Per run, not across versions. The same seed reproduces the same audio from the same build on the
same model files. Token sampling is not reproducible across builds or toolchain versions: a rebuild
may sample a different take from the same seed, and a different take is not a bug. Speech tokens,
mel and wav are not cross-version parity targets.

## Memory and speed

- Peak RSS 1493 MB for a three-line batch on a 2 GB CPU box. T3 (870 MB) and the S3Gen half are
  loaded one after the other and never coexist, which is what keeps it inside 2 GB.
- About 35 s for the first line including the model load, ~18 s per line after that in --serve or
  --script mode, where the models are loaded once per run.
- Single threaded. No GPU path.

## Parity, as measured

Against the Python reference (torch 2.14.1+cpu, transformers 5.2.0), same weights:

| stage | metric | value |
| --- | --- | --- |
| T3 step-0 speech logits | max abs | 1.53e-05, argmax and top-5 identical |
| text ids | vs HF tokenizer | identical |
| S3Gen encoder + proj | per-stage hooks | 4.1e-06 / 1.7e-06 |
| S3Gen encoder, 34-tensor oracle | max abs / relL2 | 4.29e-06 / 5.43e-07 |
| speech tokenizer log-mel | max abs / relL2 | 2.3e-05 / 1.1e-06 |
| speech tokenizer tokens | 213 ids | 213/213 identical |
| cloning front end: prompt mel | relL2 | 2.9e-07 |
| cloning front end: x-vector | relL2 / cos | 4.6e-02 / 0.99892 |
| full S3Gen mel, real-clip conds, identical noise | relL2 / max abs | 4e-07 / 1.53e-05 |

Every stage is at 1e-5 or better, end to end.

The 3.7% that used to sit in this table was my own measurement harness, not the port: it fed the
prompt speech tokens to the reference *and* let the reference prepend its own prompt tokens, so the
two runs were conditioned on different sequences. With the reference given only the generated tokens
(prompt prepended by the reference itself, as its own API does) the mel agrees to 4e-07. Worth
remembering as a trap: when a comparison disagrees, check the harness before the model.

Two solver details that cost a detour on the way there. Meanflow inference in the reference is
`basic_euler`: t_span = linspace(0, 1, 3) with no cosine schedule and no classifier-free guidance,
because the distilled model was trained on CFG outputs. Adding CFG (rate 0.7, zeroed mu/spks/cond)
and the cosine schedule - both correct for the non-meanflow path - made the mel 4x worse, which is
the measurement that pointed at the harness rather than the model.

## Bugs worth remembering

Two different bugs on the same stage, found separately, do not collapse into one story:

- This port's T3-attention bug was the rotary table applied across the whole 1280-d row instead of
  within each 64-d head, plus an attention scale applied once at head_dim^-0.25 instead of to q and
  k each (effective head_dim^-0.5). Symptom: plausible tokens, 30% agreement with the reference.
- The sibling decoder slice's bug was the leaky-ReLU slope: 0.01 where the reference uses 0.1.

Other traps that cost time:

- In this checkpoint GPT-2 `Conv1D` weights are stored `[in, out]` with no transpose, while
  `speech_head` and `spkr_enc` are `[out, in]` and must be transposed. The wrong choice is a shape
  error, not a silent wrong answer.
- GPT-2 byte-level BPE: `bytes_to_unicode` must be indexed by byte value, not list position.
  Symptom: ASCII ids that look plausible (`Hello` -> 72, 101, 108, 108, 111).
- The S3 speech tokenizer's weights come from `tokenizer.*` in the S3Gen checkpoint, not from the
  `s3tokenizer` package. Its mel filters and Hann window are in the checkpoint too.
- The prompt mel and the prompt tokens must satisfy `mel_len == 2 * token_len`; the reference
  truncates the tokens when they do not.
- T3 and S3Gen take different prompt lengths: T3 takes up to 375 tokens from the first 15 s, S3Gen
  takes 250 from the first 10 s. Feeding one list to both costs voice fidelity, not a crash.
- Always `touch src/*.rs` before a build if the source lives on a network mount: a stale binary
  looks exactly like a parity failure.

## Environment fault: zero-filled source files

The workspace volume that holds this crate intermittently returns zero-filled pages on read. A build
once failed with `unknown start of token: \u{0}` across all twenty source files, and the same files
read back intact seconds later. If that happens, do not go looking for a syntax error: re-read the
file, or `git checkout -- src`, and build again. The crate is under git for exactly this reason.

## Download

Prebuilt Linux x86-64 binary: see the [latest GitHub Release](https://github.com/mostafaahmedassistant-hue/cbtts/releases/latest) (`cbtts-linux-x86_64`, ~4 MB). Model weights (~1.97 GB) are not in this repo; download them from Hugging Face `ResembleAI/chatterbox-nano` as listed above.

SHA256 of the release binary is published in the release notes.

## License

MIT. This is a Rust port of Resemble AI's Chatterbox-Nano (MIT); model weights remain under their original license. Generated audio carries Chatterbox's PerTh watermark.
