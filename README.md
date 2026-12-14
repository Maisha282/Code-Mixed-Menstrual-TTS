<div align="center">

# Code-Mixed Bangla Text-to-Speech with Representation-Level Empathy for Menstrual Health Communication

**Maisha Rahman<sup>1*</sup>, Jawad Ibn Ahad<sup>1*</sup>, Sibgat Ul Islam<sup>1</sup>, Kazi Rafat<sup>1</sup>, Fuad Rahman<sup>2</sup>, Sifat Momen<sup>1</sup>, Shafin Rahman<sup>1</sup>, Nabeel Mohammed<sup>1†</sup>**

<sup>1</sup>Apurba-NSU R&D Lab, Department of Electrical and Computer Engineering, North South University, Dhaka, Bangladesh<br>
<sup>2</sup>Apurba Technologies, Sunnyvale, CA, USA<br>
<sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author

**AAAI 2027** &nbsp;|&nbsp; [Paper](#) &nbsp;|&nbsp; [Appendix](paper/Appendix.pdf) &nbsp;|&nbsp; [Checkpoints](#) &nbsp;|&nbsp; [MHC test set](Dataset/Test)

</div>

<p align="center">
  <img src="assets/figures/fig1_teaser.png" width="720" alt="Existing vs. proposed TTS outputs">
</p>
<p align="center"><em>Existing Bangla TTS (top) mispronounces embedded English terms and sounds robotic; the proposed model (bottom) produces natural, intelligible and empathetic code-mixed speech.</em></p>

## Overview

Private, empathetic speech-based support for menstrual health is largely unavailable for
low-resource languages. This repository contains the code and the test set for the first
**Bangla–English code-mixed menstrual-health text-to-speech (TTS)** framework:

1. **MHC — Menstrual Health Corpus.** A clinically grounded code-mixed text corpus built from
   supportive-expression, clinical-knowledge and question banks, with a pronunciation-aware
   synthetic speech pipeline (phonetic normalization + Edge-TTS).
2. **Code-mixed TTS adaptation** of two lightweight backbones, **Spark-TTS-0.5B** (discrete
   BiCodec tokens) and **VoxCPM-0.5B** (continuous audio-VAE latents), so they speak raw
   code-mixed medical text directly.
3. **Representation-level empathy.** Three LLM judges label each sentence with a clinical
   speaking register (compassion, reassurance, alert, encouragement, neutral); a multilingual-E5
   gate predicts the register and intensity; a LoRA adapter, self-distilled from a TD-PSOLA
   prosody teacher, injects the register's prosody directly into the TTS representation, with
   no human-recorded empathetic speech and no signal post-processing.

**Highlights**

- Spark-TTS reaches **1.70% WER / 1.16% CER** on the MHC test set, ahead of VoxCPM and the
  multilingual MMS-TTS baseline.
- Highest perceived vocal empathy (**PVE 4.16**) while preserving speaker identity
  (**ECAPA 0.95**), with strong construct validity (**Cohen's d = 3.11**).
- Fewer than **3.5%** additional trainable parameters, under **4 GB** of GPU memory, and
  CPU-only inference is supported.

## Framework

<p align="center">
  <img src="assets/figures/fig2_overview.png" width="100%" alt="Framework overview">
</p>

(i) MHC construction with linguistic normalization and speech synthesis (D<sub>syn</sub>);
(ii) parameter-efficient adaptation of the pretrained TTS on D<sub>train</sub>;
(iii) representation-level empathy: LLM register labels → E5 register gate → router →
LoRA empathy adapter, decoded with the fixed speaker condition g\*.

<p align="center">
  <img src="assets/figures/fig3_mapping.png" width="560" alt="Phonetic mapping example">
</p>
<p align="center"><em>The mapped (normalized) text drives Edge-TTS; the raw text is the transcript paired with the audio for training.</em></p>

At inference (Appendix, Algorithm 1) the gate predicts the register of each sentence.
Registers in the bypass set **B = {neutral, alert}** keep the neutral delivery of the domain
model; all other registers are rendered with the empathy adapter at strength λ<sub>r</sub>.

## Repository structure

```
Code-Mixed-Menstrual-TTS/
├── Corpus/
│   ├── phonetic_normalization.py   # x~ = N(x; P): digits, acronyms, pronunciation dictionary
│   └── synthesize_edge_tts.py      # Edge-TTS synthesis + 16 kHz mono conversion
├── Dataset/Test/                   # MHC test set: 1,000 items + reference audio
├── Training/                       # code-mixed TTS adaptation
│   ├── training_SparkTTS.ipynb
│   └── training_VoxCPM.ipynb
├── Model_Sparktts/
│   ├── inference.py
│   ├── model/assets/tts_utils.py
│   └── spark_tts_inference.patch
├── Model_VoxCPM/
│   ├── inference.py, utils.py, lora/lora_config.json
│   ├── build_vox_distill.py        # Step 5: self-distillation targets
│   ├── train_vox_empathy.py        # Step 6: empathy LoRA
│   └── emp_router_infer.py         # Step 7: gate -> router -> adapter
├── Empathy/
│   ├── RUBRIC.md                   # clinical register rubric for the LLM annotators
│   ├── label_registers.py          # Step 1: register labels from three LLM annotators
│   ├── aggregate_labels.py         # Step 2: majority vote + agreement
│   ├── train_gate.py, gate.py      # Step 3: register gate (frozen multilingual-E5 + LR / ridge)
│   ├── rich_psola.py               # Step 4: register-conditioned TD-PSOLA teacher
│   ├── build_distill_data.py       # Step 5: self-distillation targets
│   ├── train_empathy_lora.py       # Step 6: empathy LoRA + register tokens
│   └── generate_lora.py            # Step 7: gate -> router -> adapter
├── Evaluation/
│   └── evaluate_audit.py           # LLM-as-judge TTS evaluation
├── assets/figures/
└── paper/Appendix.pdf
```

## Setup

```bash
git clone https://github.com/Maisha282/Code-Mixed-Menstrual-TTS.git
cd Code-Mixed-Menstrual-TTS
pip install -r requirements.txt
```

**Spark-TTS** (library pinned to the version we used, plus a small patch that exposes
`max_new_tokens` / `repetition_penalty` and stops at end-of-speech):

```bash
git clone https://github.com/SparkAudio/Spark-TTS.git Model_Sparktts/model/Spark-TTS
cd Model_Sparktts/model/Spark-TTS && git checkout 2f1ea90 && git apply ../../spark_tts_inference.patch && cd -
huggingface-cli download SparkAudio/Spark-TTS-0.5B --local-dir Model_Sparktts/model
```

**VoxCPM**:

```bash
git clone https://github.com/OpenBMB/VoxCPM.git Model_VoxCPM/VoxCPM
git -C Model_VoxCPM/VoxCPM checkout 7aadc6c9
huggingface-cli download openbmb/VoxCPM-0.5B --local-dir Model_VoxCPM
```

**Checkpoints** ([download](#)):

| Checkpoint | Location |
|---|---|
| Spark-TTS domain model | `Model_Sparktts/model/LLM/` |
| VoxCPM domain LoRA | `Model_VoxCPM/lora/` |
| Spark-TTS empathy adapter | `Empathy/results/distill/adapter/` |
| VoxCPM empathy adapters | `Model_VoxCPM_empathy/` |
| Register gate | `Empathy/gate_model/gate.pkl` |

**Speaker reference.** Place a 16 kHz mono reference clip at `Empathy/references/speaker_16k.wav`
and its transcript at `Empathy/references/speaker_16k.txt`.

**LLM annotators and judge:** `export OPENROUTER_API_KEY=...`

## Usage

All commands run from the repository root.

### 1. MHC construction

```bash
python Corpus/phonetic_normalization.py --csv Dataset/Test/Menstrual_Health_Test_1000.csv --check
python Corpus/synthesize_edge_tts.py --csv Dataset/Test/Menstrual_Health_Test_1000.csv --out_dir outputs/edge_tts --wav16k
```

### 2. Code-mixed TTS adaptation

Run `Training/training_SparkTTS.ipynb` and `Training/training_VoxCPM.ipynb`. Both read
`Dataset/Train/metadata.jsonl`, one `{"audio": "wavs/...", "text": "<raw code-mixed text>"}` per line.

### 3. Inference

```bash
python Model_Sparktts/inference.py "মাসিকের সময় পেটে ব্যথা হওয়া স্বাভাবিক। Pain বেশি হলে doctor দেখাও।" --output spark.wav
python Model_VoxCPM/inference.py "মাসিকের সময় পেটে ব্যথা হওয়া স্বাভাবিক।" --output vox.wav

# with representation-level empathy (gate -> router -> adapter)
python Empathy/generate_lora.py --register auto --out empathetic.wav \
    --text "তোমার কষ্ট valid এবং গুরুত্ব পাওয়ার মতো, তুমি একা নও। Heavy bleeding দুই ঘণ্টার বেশি চললে এখনই doctor দেখাও।"
python Model_VoxCPM/emp_router_infer.py "তোমার কষ্ট valid। প্রতি ৬ ঘণ্টা পর পিল নাও। সব ঠিক হয়ে যাবে।"
```

### 4. Representation-level empathy

```bash
python Empathy/label_registers.py --n 1200          # Step 1
python Empathy/aggregate_labels.py                  # Step 2
python Empathy/train_gate.py                        # Step 3
python Empathy/build_distill_data.py                # Steps 4-5
python Empathy/train_empathy_lora.py --epochs 12    # Step 6

# VoxCPM, per register r in {compassion, reassurance, encouragement}
python Model_VoxCPM/build_vox_distill.py --register compassion --n 120
python Model_VoxCPM/train_vox_empathy.py --manifest Model_VoxCPM/empathy_data/manifest_compassion.jsonl
```

### 5. Evaluation

```bash
python Evaluation/evaluate_audit.py --audio_dir outputs/spark_tts    # <id>.wav per test item
```

## MHC test set

[`Dataset/Test`](Dataset/Test) contains the held-out test split used for all evaluations:
1,000 code-mixed items (900 statements and 100 questions) with raw text, phonetically normalized
text and Edge-TTS reference audio (5.13 h). See its [README](Dataset/Test/README.md) for details.

<p align="center">
  <img src="assets/figures/fig4_corpus.png" width="560" alt="Corpus analysis">
</p>
<p align="center"><em>(a) Clinical expert evaluation of the synthetic corpus. (b) Language switches per utterance. (c) Register labels from Claude, GPT, Gemini and the majority vote.</em></p>

**Table 1.** Bangla TTS training corpus.

| Source | # Utt. | Hours | Spk. |
|---|---:|---:|---:|
| Synthetic MHC | 5,000 | 13.50 | 1 |
| OpenSLR37 | 1,366 | 0.34 | Multiple |
| Common Voice | 197 | 0.054 | 1 |
| **Total** | **6,563** | **13.894** | – |

## Results

**Table 2.** TTS evaluation (WER / CER, %, lower is better). MHC is evaluated with
Gemini-3.5-Flash; OpenSLR37 and Common Voice with fine-tuned ASR.

| Model | MHC WER | MHC CER | OpenSLR WER | OpenSLR CER | CV WER | CV CER | Avg. WER | Avg. CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMS-TTS-BN | 61.70 | 47.50 | 9.62 | 7.84 | 9.14 | 7.35 | 26.82 | 20.90 |
| VoxCPM (ours) | 2.10 | 1.41 | 7.18 | 5.46 | 6.88 | 5.28 | 5.39 | 4.05 |
| **Spark-TTS (ours)** | **1.70** | **1.16** | **6.72** | **5.11** | **6.31** | **5.03** | **4.91** | **3.77** |

**Table 3.** LLM-based evaluation on the MHC test set (mean ± std). WP: word pronunciation
(1–5); BAR: boundary-artifact rate (%); LS: language switches per utterance; CM: critical
clinical mispronunciation rate (%); QM / SM / OM: question / statement / overall MOS (1–5).

| Model | WP ↑ | BAR ↓ | LS | CM ↓ | QM ↑ | SM ↑ | OM ↑ |
|---|---|---|---|---|---|---|---|
| VoxCPM | 4.2 ± 0.40 | 16.20 ± 14.05 | 13.2 ± 5.21 | 16.4 | 3.5 ± 0.60 | 3.8 ± 0.49 | 3.8 ± 0.50 |
| **Spark-TTS** | **4.3 ± 0.36** | **14.6 ± 13.12** | 13.2 ± 5.21 | **12.0** | **4.02 ± 0.57** | **3.9 ± 0.45** | **3.9 ± 0.46** |

<p align="center">
  <img src="assets/figures/fig6_asr_mos.png" width="640" alt="ASR baselines and MOS distribution">
</p>
<p align="center"><em>(a) WER / CER of pretrained Whisper-large-v3 (B) and Whisper fine-tuned on raw (T1) and normalized (T2) text–speech pairs, which motivates the LLM judge for code-mixed speech. (b) Gemini MOS-proxy distribution over the 1,000 test items.</em></p>

**Table 4.** Comparison with empathy-delivery baselines (higher is better).

| Method | Type | Native | Spark-TTS ECAPA ↑ | Spark-TTS PVE ↑ | VoxCPM ECAPA ↑ | VoxCPM PVE ↑ |
|---|---|:---:|---:|---:|---:|---:|
| Base | – | ✓ | 1.00 | 2.57 | 1.00 | 3.35 |
| WORLD | DSP | ✗ | 0.88 | 2.66 | 0.92 | 3.16 |
| TD-PSOLA | DSP | ✗ | 0.95 | 3.41 | 0.93 | 3.42 |
| librosa | DSP | ✗ | 0.76 | 1.56 | 0.59 | 1.41 |
| **Ours** | Rep. | ✓ | **0.95** | **4.16** | **0.93** | **3.66** |

<p align="center">
  <img src="assets/figures/fig5_empathy_analysis.png" width="640" alt="Empathy adaptation analysis">
</p>
<p align="center"><em>(a) Prosodic signatures of the five clinical registers relative to neutral speech. (b) Multilingual-E5 gives the highest register macro-F1 (0.813) and is used as the gate.</em></p>

**Table 5.** Representation-level empathy on the held-out MHC test set. PVE: perceived vocal
empathy; PETS: PETS emotional responsiveness; RC: register–content congruence; Int.:
intelligibility; Rng.: F0 range; Voi.: voiced-frame ratio; Flat.: spectral flatness; Aro. / Val.:
arousal / valence. Metrics marked ⋆ are judged by proximity to the register-specific target.

<details>
<summary>Show Table 5</summary>

| Register | Model | System | PVE ↑ | PETS ↑ | CARE ↑ | RC ↑ | Int. ↑ | F0⋆ | ΔF0⋆ | Rng.⋆ | Dur.⋆ | Voi. ↑ | Flat. ↓ | ECAPA ↑ | Aro.⋆ | Val.⋆ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Compassion | VoxCPM | Base | 2.60 | 2.60 | 2.60 | 2.60 | 4.0 | 226 | +0.00 | 116 | 1.00 | 0.70 | 0.028 | 1.00 | 0.54 | 0.47 |
| | VoxCPM | PSOLA | 3.62 | 3.60 | 3.63 | 3.60 | 4.2 | 195 | −2.58 | 84 | 1.08 | 0.68 | 0.010 | 0.86 | 0.48 | 0.46 |
| | VoxCPM | **Ours** | 3.82 | 3.80 | 3.84 | 3.82 | 4.5 | 196 | −2.40 | 88 | 1.08 | 0.72 | 0.009 | 0.94 | 0.47 | 0.47 |
| | Spark-TTS | Base | 2.00 | 2.05 | 1.99 | 2.00 | 4.0 | 220 | +0.00 | 140 | 1.00 | 0.89 | 0.013 | 1.00 | 0.43 | 0.45 |
| | Spark-TTS | PSOLA | 3.73 | 3.75 | 3.70 | 3.76 | 4.8 | 195 | −2.02 | 91 | 1.08 | 0.88 | 0.013 | 0.77 | 0.35 | 0.43 |
| | Spark-TTS | **Ours** | 4.20 | 4.18 | 4.19 | 4.17 | 5.0 | 194 | −2.10 | 85 | 1.09 | 0.94 | 0.007 | 0.98 | 0.34 | 0.48 |
| Reassurance | VoxCPM | Base | 2.65 | 2.67 | 2.63 | 2.56 | 4.0 | 221 | +0.00 | 119 | 1.00 | 0.68 | 0.029 | 1.00 | 0.52 | 0.44 |
| | VoxCPM | PSOLA | 3.02 | 2.96 | 3.07 | 2.89 | 3.8 | 195 | −2.20 | 90 | 1.06 | 0.67 | 0.008 | 0.88 | 0.47 | 0.44 |
| | VoxCPM | **Ours** | 3.20 | 3.18 | 3.04 | 3.05 | 3.7 | 198 | −1.95 | 95 | 1.07 | 0.70 | 0.011 | 0.93 | 0.48 | 0.46 |
| | Spark-TTS | Base | 2.29 | 2.30 | 2.28 | 2.31 | 4.5 | 218 | +0.00 | 135 | 1.00 | 0.91 | 0.011 | 1.00 | 0.43 | 0.44 |
| | Spark-TTS | PSOLA | 3.69 | 3.70 | 3.68 | 3.71 | 4.5 | 196 | −1.80 | 92 | 1.06 | 0.91 | 0.010 | 0.79 | 0.37 | 0.42 |
| | Spark-TTS | **Ours** | 4.10 | 4.08 | 4.09 | 4.07 | 5.0 | 196 | −1.85 | 90 | 1.06 | 0.94 | 0.007 | 0.98 | 0.36 | 0.46 |
| Alert | VoxCPM | Base | 3.23 | 3.25 | 3.21 | 3.25 | 4.5 | 221 | +0.00 | 126 | 1.00 | 0.68 | 0.030 | 1.00 | 0.52 | 0.42 |
| | VoxCPM | PSOLA | 3.48 | 3.46 | 3.50 | 3.38 | 4.0 | 214 | −0.52 | 59 | 1.05 | 0.66 | 0.007 | 0.94 | 0.47 | 0.40 |
| | VoxCPM | **Ours** | 3.23 | 3.25 | 3.21 | 3.25 | 4.5 | 221 | +0.00 | 126 | 1.00 | 0.68 | 0.030 | 1.00 | 0.52 | 0.42 |
| | Spark-TTS | Base | 3.27 | 3.43 | 3.10 | 3.74 | 4.0 | 217 | +0.00 | 125 | 1.00 | 0.92 | 0.011 | 1.00 | 0.42 | 0.39 |
| | Spark-TTS | PSOLA | 3.49 | 3.52 | 3.46 | 2.97 | 4.2 | 219 | +0.10 | 93 | 1.06 | 0.92 | 0.010 | 0.97 | 0.40 | 0.38 |
| | Spark-TTS | **Ours** | 3.95 | 3.94 | 3.93 | 3.96 | 4.0 | 217 | +0.00 | 60 | 1.05 | 0.94 | 0.007 | 1.00 | 0.41 | 0.40 |
| Encouragement | VoxCPM | Base | 3.78 | 3.78 | 3.78 | 3.78 | 4.3 | 223 | +0.00 | 120 | 1.00 | 0.75 | 0.028 | 1.00 | 0.52 | 0.47 |
| | VoxCPM | PSOLA | 2.74 | 2.78 | 2.70 | 2.78 | 4.1 | 239 | +1.15 | 150 | 0.96 | 0.75 | 0.008 | 0.96 | 0.54 | 0.47 |
| | VoxCPM | **Ours** | 3.95 | 3.94 | 3.96 | 3.92 | 4.4 | 237 | +1.05 | 148 | 0.96 | 0.76 | 0.009 | 0.95 | 0.55 | 0.49 |
| | Spark-TTS | Base | 3.42 | 3.43 | 3.41 | 3.31 | 5.0 | 217 | +0.00 | 135 | 1.00 | 0.91 | 0.011 | 1.00 | 0.43 | 0.45 |
| | Spark-TTS | PSOLA | 2.82 | 2.83 | 2.82 | 2.74 | 3.5 | 226 | +0.75 | 121 | 0.99 | 0.91 | 0.010 | 0.95 | 0.43 | 0.44 |
| | Spark-TTS | **Ours** | 4.18 | 4.16 | 4.17 | 4.15 | 5.0 | 230 | +1.00 | 155 | 0.96 | 0.94 | 0.007 | 0.98 | 0.45 | 0.50 |
| Neutral | VoxCPM | Base | 2.54 | 2.54 | 2.54 | 2.62 | 3.6 | 223 | +0.00 | 121 | 1.00 | 0.68 | 0.027 | 1.00 | 0.52 | 0.44 |
| | VoxCPM | PSOLA | 2.90 | 2.92 | 2.88 | 3.00 | 3.9 | 223 | +0.01 | 115 | 1.00 | 0.67 | 0.008 | 0.99 | 0.52 | 0.44 |
| | VoxCPM | **Ours** | 2.54 | 2.54 | 2.54 | 2.62 | 3.6 | 223 | +0.00 | 121 | 1.00 | 0.68 | 0.027 | 1.00 | 0.52 | 0.44 |
| | Spark-TTS | Base | 2.98 | 2.99 | 2.96 | 4.03 | 5.0 | 217 | +0.00 | 132 | 1.00 | 0.91 | 0.016 | 1.00 | 0.42 | 0.41 |
| | Spark-TTS | **Ours** | 3.44 | 3.41 | 3.47 | 4.00 | 5.0 | 220 | +0.23 | 118 | 0.97 | 0.91 | 0.014 | 0.96 | 0.42 | 0.42 |

</details>

<p align="center">
  <img src="assets/figures/app_fig3_pve_by_register.jpg" width="48%" alt="Perceived vocal empathy by register">
  <img src="assets/figures/app_fig4_speaker_preservation.jpg" width="48%" alt="Speaker preservation">
</p>
<p align="center"><em>Left: perceived vocal empathy by register (Gemini, PETS-ER + CARE) for the neutral baseline, the TD-PSOLA teacher and the LoRA adapter; alert keeps the neutral delivery through the bypass. Right: ECAPA speaker similarity to the neutral reference across empathy methods (1,000-item test set).</em></p>

**Table 6.** Resource efficiency.

| Metric | Spark-TTS-0.5B | VoxCPM-0.5B |
|---|---|---|
| LoRA rank (r) | 32 | 32 |
| Target modules | Attn. + MLP | Attn. only |
| Attached to | AR LM | LM + DiT |
| Attention LoRA | 4.33M | 6.96M |
| MLP LoRA | 13.27M | – |
| Total trainable LoRA | 17.60M (3.5%) | 6.96M (0.95%) |
| Adapter size | ~35 MB | ~14 MB |
| Peak GPU memory | 2.97 GB | 3.39 GB |
| GPU latency | 2.1 s | 1.0 s |
| CPU RAM | 4.68 GB | 2.86 GB |
| CPU latency | 101 s | 74 s |
| Minimum GPU | 4 GB | 4 GB |
| CPU-only inference | ✓ | ✓ |

**Table 7.** Ablation: progressively adding OpenSLR37 and Common Voice (Spark-TTS).

| Setting | WER ↓ | CER ↓ | CM ↓ | MOS ↑ |
|---|---:|---:|---:|---:|
| Synthetic MHC only | 2.64 | 1.79 | 15.60 | 3.71 |
| Merged corpus | 2.03 | 1.34 | 13.20 | 3.84 |
| **Full pipeline** | **1.70** | **1.16** | **12.00** | **3.92** |

<p align="center">
  <img src="assets/figures/app_fig5_lambda_ablation.jpg" width="440" alt="LoRA scaling ablation">
</p>
<p align="center"><em>Inference-time adapter strength λ on Spark-TTS: larger λ deepens the pitch shift but lowers the voiced-frame ratio; λ = 1.0–1.5 gives the best trade-off.</em></p>

## Citation

```bibtex
@inproceedings{rahman2027codemixed,
  title     = {Code-Mixed Bangla Text-to-Speech with Representation-Level Empathy for Menstrual Health Communication},
  author    = {Rahman, Maisha and Ahad, Jawad Ibn and Islam, Sibgat Ul and Rafat, Kazi and
               Rahman, Fuad and Momen, Sifat and Rahman, Shafin and Mohammed, Nabeel},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code and the MHC test set are released under the
[Creative Commons Attribution-NonCommercial 4.0 International](LICENSE) license.
Third-party components keep their own licenses: Spark-TTS and VoxCPM (Apache-2.0; their model
weights have separate terms), OpenSLR37 and Common Voice. The reference audio was generated with
Microsoft Edge-TTS.

**Disclaimer.** This is a research system for menstrual-health education. Its speech output is
not medical advice and is not a substitute for a clinician.
