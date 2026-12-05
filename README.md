# HABS Neuro-AI Hackathon

**Build advanced AI models on real EEG data and contribute to the next generation of neurotechnology.**

Université Paris-Saclay · 2–30 November 2026 · [hackathon.habs.ai](https://hackathon.habs.ai/)

You write `process.py`. Run it on your own machine against data you download, or
send it to one of our H100s when you want one. **The GPU is optional** — a lot of
good work in this hackathon will never need it.

---

## 0 · Three accounts

All free, all quick. Make them before anything else.

|   |   |
| - | - |
| [**GitHub**](https://github.com/signup) | Your team's code lives here, and it is what a GPU run is authorised against. |
| [**Hugging Face**](https://huggingface.co/join) | Where you download the dataset from. |
| **Slack** | Mentors, announcements, and where your team key comes back. We email you the invitation — there is no public join link. |

## 1 · Setup, once

|   |   |
| - | - |
| **Copy this repo** | **Use this template** → *Create a new repository*. Call it anything, public or private. |
| **Join Slack** | Accept the invitation we email you. Mentors, announcements and everyone else are there. Nothing to find: if it has not arrived, ask us. |
| **DM `@HABS Bot` your repo** | Send your repo link, or `your-name/your-repo`. One message per team. Your **team key** and **results link** come back in that DM. Tell us even if you never plan to use a GPU: it is also how we know where your results belong. |
| **Paste the key** | In [`.github/workflows/submit.yml`](.github/workflows/submit.yml), replace `PASTE-YOUR-TEAM-KEY-HERE`, keeping the quotes. Only needed for GPU runs. |

> **Do not rename or move the repository afterwards.** Your key is bound to its exact
> address, so renaming it silently breaks GPU runs. If you must, tell `@HABS Bot` and
> we will issue a new key.

## 2 · The data

📖 **[DATASET.md](DATASET.md)** — 355 participants, three tasks, EEG with ECG, skin
conductance, respiration, gaze and pupil size, plus trial labels.
**Read it before you write anything.**

|   |   |
| - | - |
| [`sample/`](sample) | P001, day 1 — already here. Enough to write code against. |
| [🤗 the full dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) | Pull what you want onto your own machine: one file, one folder, or all 351 GB. |
| `/data` | The whole dataset, mounted read-only on the GPU. Nothing to download. |

Access is per person. Open the dataset page with a Hugging Face account, accept
the terms, and HABS approves your request — so ask early, not the night before.

```bash
pip install huggingface_hub && hf auth login

hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data \
    --include "CURATED/P001/*"                 # one participant
#   --include "CURATED/*/*resting-state*"      # one task, everyone
#   --include "*.csv"                          # the tables only
#   (no --include)                             # everything, 351 GB
```

This download is for working on your own machine. A GPU run needs none of it —
`/data` is already mounted there.

## 3 · Your code

[`process.py`](process.py) is the HABS entry point.

```python
def process(data_dir: Path, out_dir: Path) -> None:
```

We call it once. `data_dir` is the dataset root, read-only and identical for every
team. Everything you write into `out_dir` is kept and is yours.

Put dependencies in [`requirements.txt`](requirements.txt) — CUDA and PyTorch are
already in the image. For examples and setup instructions, see the
[starting notebooks](starting_notebooks/README.md).

### Arousal CNN-GRU pipeline

The `AROUSA_PREDICTION/` package turns the real-time decoding notebook into a
reusable training and prediction pipeline:

- `load_signals.py` matches video marker pairs to `rating_arousal`, extracts
  ECG, respiration and GSR, causally filters the signals, normalizes each
  participant/day with its eyes-closed resting-state interval, and creates
  10-second context windows at 250 Hz with a 2-second stride.
- `train.py` trains the CNN-GRU and evaluates later videos using a chronological
  70/30 split within each participant/day recording.
- `model.py` defines the CNN-GRU and exposes `load_model` / `predict_video` for
  predictions from a saved checkpoint. `predict_window` supports incremental
  inference while carrying the GRU state from one window to the next.
- `streamlit_demo.py` provides a local dashboard: it calculates and saves
  eyes-closed baseline statistics, then replays an annotated recording and
  displays Low/Medium/High probabilities every 2 seconds using the rolling
  10-second causal context. The included P009 recordings are suitable for a
  demonstration.
- Root `process.py` connects the package to the HABS workflow.

The input data root must contain `labels_train.csv` and matching
`PREPROCESSED/P*/` or `CURATED/P*/` emotion-video and resting-state BDFs,
including their `.record_map` sidecars. Arousal is grouped into Low (1–3.5),
Medium (>3.5–<6.5), and High (6.5–9). Trials without ratings or without matching
recording markers are excluded with a log message.
The chronological split trains on the first 70% of videos in each participant/day
recording and evaluates on the remaining videos. Training retains the current
10-second context, 2-second stride, and 35-epoch default.

The HABS workflow writes the model checkpoint, `predictions.csv` (final-window
predictions), `prefix_predictions.csv` (a prediction after each cumulative
2-second window), `metrics.json` (including metrics at 2, 4, 6, ... seconds),
`training.log`, and training-loss, confusion-matrix, and class-distribution plots
to its output directory. Videos shorter than a checkpoint are excluded from that
checkpoint's metrics. To run locally from the repository root:

```bash
python -m AROUSA_PREDICTION.train --data-dir ./data --out-dir ./out
```

### Live arousal demo

Install the optional dashboard dependency, then launch the local app from the
repository root:

```bash
pip install -r AROUSA_PREDICTION/demo-requirements.txt
python -m AROUSA_PREDICTION.train --data-dir ./data --out-dir ./results/arousal-demo-model
python -m streamlit run AROUSA_PREDICTION/streamlit_demo.py
```

In the dashboard, choose a participant and day, calculate and save the
eyes-closed baseline, load the video recording, select a marker-bounded trial,
and start the replay. The default P009 dataset is selected automatically.
Train the current 10-second-context model first; older 2-second checkpoints are
not compatible with this preprocessing. Saved baseline JSON files go to
`results/demo_baselines/`. This demo replays BDF recordings at
two-second intervals; connecting a physical sensor requires a device-specific
acquisition adapter. The model is a research prototype and is not clinically
validated.

## 4 · Run it on your machine

This is the normal way to work, and for many projects it is the only way you need.

```bash
pip install -r requirements.txt
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"

habs run --data ./sample --out ./out
```

Same contract, no queue. Worth doing before every submission.

## 5 · Run it on a GPU — optional

Only if your work needs one: heavy training, or the whole 351 GB at once. Everything
else belongs on your own machine, where the loop is faster anyway.

**Actions** → **HABS** → **Run workflow**. That is the submission — pushing does not
spend GPU time, so commit as often as you like. Jobs share a pool of H100s with every
other team.

|   |   |   |
| - | - | - |
| **build your image** | red here means `requirements.txt` | seconds |
| **run on a GPU** | red here means your code; the log is your own output | minutes to an hour |


## 6 · Your results

Open them with your **results link**:

- **[Azure Storage Explorer](https://azure.microsoft.com/products/storage/storage-explorer)**
  → *Connect to a resource* → *Blob container* → *SAS URL* → paste.
  `out/` holds a folder per job, `logs/` the full output.
- or `export HABS_SAS='<your link>'`, then `habs status` · `habs watch` · `habs ls` ·
  `habs logs` · `habs get`.

---

**Stuck?** Contact your mentor on Slack.

Good luck!
