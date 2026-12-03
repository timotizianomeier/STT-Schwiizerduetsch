# stt-schwiizerduetsch

Speech-to-text for spoken Swiss German with **written Swiss German (Dieth
orthography)** as the output, not Standard German. A LoRA fine-tune of Whisper
large-v3 on the ArchiMob corpus, plus a small local app to use it.

Most Swiss German ASR maps dialect audio to Standard German text, which is
really speech translation. This project keeps the dialect:

| | output for the same spoken sentence |
|---|---|
| Whisper large-v3, zero-shot | *Der Zug nach Zürich hat 10 Minuten Verspätung, darum komme ich etwas später.* |
| this model | *de zuug nach züri hät zää minuute verschpöötig drum chumi biz schpööter* |

(The example is from the author's own test recordings, not from the corpus.)

## Status

**v1 done** (2026-11-05); local app added 2026-12-03.

Test set: four held-out speakers (ZH, BE, BS, LU), 4,243 utterances, 3.8 h,
no speaker or recording overlap with training.

| | CER | WER | FlexWER |
|---|---|---|---|
| Whisper large-v3, zero-shot | 48.7 % | 89.3 % | 56.7 % |
| **fine-tuned (LoRA)** | **14.5 %** | 43.9 % | 24.0 % |

- **CER** is the main metric. WER punishes legitimate spelling variation (94 % of
  words have more than one attested Dieth spelling). FlexWER accepts any
  spelling attested in the corpus.
- **By region:** ZH 11.2 % CER, BE 13.6 %, BS 14.4 %, LU 18.1 %.
- **Human review:** in 50 random test examples, 47 read as written Swiss German
  and 3 as mostly. None read as Standard German.
- **Out of domain:** on ten Zürich-dialect phone recordings by the author, with
  the author's own transcripts, CER is 14.2 % (zero-shot 39.2 %). Most of the remaining
  difference is spelling convention, not mishearing: the model writes like the
  ArchiMob transcribers (*geschter*, *zää*), while people tend to type
  *gester* and *zäh*.
- **Weak points:** occasionally misheard or dropped words (including a dropped
  negation), and a mild pull toward Standard German word forms in BS and LU.

Details: `notes/RESULTS.md`. Ideas for next steps: `notes/V2_WISHLIST.md`.

## Use it

Requirements:
- **Hardware:** a Mac with Apple silicon, or any machine with a CUDA GPU (CPU works, but slowly).
- **Software:** [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` for m4a/AAC files such as phone voice memos.
- **The trained adapter** in `runs/v2_folded_final/`. It is **not in this repo**,
  because the weights are derived from licensed data, so you have to train your
  own (see below).

```bash
uv sync
uv run python src/app.py                    # web page with microphone, opens http://127.0.0.1:7860
uv run python src/transcribe.py clip.m4a    # command line, any audio format
uv run python src/transcribe.py clip.m4a --adapter none   # zero-shot Whisper, for comparison
```

The first run downloads `openai/whisper-large-v3` (about 3 GB) into the
Hugging Face cache.

The app transcribes when you stop recording, and can show zero-shot Whisper
alongside. It keeps a history for the session and listens on localhost only:
no audio leaves the machine.

On an M2 MacBook Air (MPS), a 5 s sentence takes about 2.5 s. Audio longer than
30 s is cut into 30 s pieces at pauses, which works but is crude.

## How it works

```
ArchiMob Release 2 (XML + audio)
  └─ parse_archimob.py ─ splits.py ─ prepare.py     utterances, document-disjoint splits, 16 kHz wavs
       └─ normalise.py                              Dieth policy: lowercase, no punctuation,
                                                    no fillers, accents folded except ä ö ü
            └─ train.py (cluster, train.slurm)      LoRA r=32 decoder / r=8 encoder, 4,000 steps, A40
                 └─ evaluate.py (eval.slurm)        CER / WER / FlexWER, per speaker and region
                      └─ transcribe.py ─ app.py     local inference and microphone app
```

The decoding in `transcribe.py` is identical to `evaluate.py` (language forced
to German, greedy, LoRA merged), so the app behaves like the scored model.

`WALKTHROUGH.md` explains every step and file for a reader new to ASR, and
`notes/DECISIONS.md` records every non-obvious choice, including the failures.

## Layout

- `src/`: data preparation, normalisation, training, evaluation, inference (`transcribe.py`) and the app (`app.py`)
- `scripts/`: SLURM job scripts for the Imperial DoC GPU cluster
- `tests/`: unit tests for metrics, normalisation and data preparation (`uv run pytest`)
- `notes/`: the original brief, data findings, decisions, results and the v2 wishlist
- `data/`, `runs/`: corpus, derived datasets, checkpoints and personal recordings (gitignored, never committed)
- `third_party/`: reference clones of prior work (gitignored)

## Reproducing

You need the ArchiMob Release 2 text and audio (see Data) and a 48 GB GPU
for training (an A40 fits batch 8 with gradient accumulation 4). A smaller
GPU needs a smaller batch.
`WALKTHROUGH.md` has the exact commands. In short:
1. Parse the XML and build the splits.
2. Run `prepare.py`.
3. Submit `scripts/train.slurm`.
4. Submit `scripts/eval.slurm`.

A full training run is about 6 h on one A40.

## Data

This project uses **ArchiMob Release 2 (2019)**, obtained from SWISSUbase /
LaRS under a research-and-teaching download contract. The data is not
redistributed here in any form, original or derived. That covers the model
weights and the transcription examples, which is why both stay out of this
repository. Please cite the datasets if you build on this work:

> Scherrer, Y., Samardzic, T., & Glaser, E. (2023). *ArchiMob Release 2 (2019)*
> (Version 1.0.0) [Data set]. LaRS – Language Repository of Switzerland.
> https://doi.org/10.48656/496p-3w34

> Scherrer, Y., Samardzic, T., & Glaser, E. (2023). *ArchiMob Release 2 (2019) –
> Full set of audio files* (Version 1.0.0) [Data set]. LaRS – Language
> Repository of Switzerland. https://doi.org/10.48656/brdm-ht43

Canonical (version-independent) DOIs: transcriptions
https://doi.org/10.48656/6g4e-8k73, audio https://doi.org/10.48656/990x-pb34.

Corpus paper:

> Samardžić, T., Scherrer, Y., & Glaser, E. (2016). ArchiMob – A Corpus of
> Spoken Swiss German. *Proceedings of LREC 2016*.

## Prior work reused

- Kew, T. et al., `tannonk/two-headed-master`: the Release 2 text layer as CSV
  (`archimob.csv`) and the VarDial 2020 FlexWER variant table.
- Nigmatulina, I., `yunigma/Kaldi-for-ASR-of-Swiss-German`: reference for
  segmentation and normalisation.
- Nigmatulina, I., Kew, T., & Samardžić, T. (2020). ASR for Non-Standardised
  Languages with Dialectal Variation: the Case of Swiss German. *Proceedings
  of VarDial 2020*. Reported roughly 60 % WER with a Kaldi system on a
  non-speaker-disjoint split; this project's 43.9 % is on a stricter split.
