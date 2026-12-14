# MHC test set (1,000 items)

The held-out test split of the **Menstrual Health Corpus (MHC)** used for every TTS and
empathy evaluation in the paper.

| | |
|---|---|
| Items | 1,000 (900 statements, 100 questions) |
| Language | Bangla with embedded English clinical terms (code-mixed) |
| Length | 39.2 words per item on average (14–80); 20.2 English tokens per item on average |
| Reference audio | 1,000 clips, 5.13 h in total, 18.5 s per clip on average (6.8–39.9 s) |

Each item is a supportive expression followed by a clinical statement or a user question
(`x = e ⊕ u`, see the paper's *MHC: Menstrual Health Corpus*).

## Files

```
Dataset/Test/
├── Menstrual_Health_Test_1000.csv
└── audio/<id>.mp3
```

`Menstrual_Health_Test_1000.csv` (UTF-8):

| Column | Description |
|---|---|
| `id` | Item id (1–1000); the reference clip is `audio/<id>.mp3` |
| `raw_text` | Original code-mixed text. This is the TTS input and the ground truth for evaluation |
| `tts_text` | Phonetically normalized form used only to synthesize the reference audio (Fig. 3). Reproduced exactly by `Corpus/phonetic_normalization.py` |
| `category` | `statement` or `question` |

`audio/<id>.mp3` holds the synthetic reference speech generated from `tts_text` with Edge-TTS
(voice `bn-BD-NabanitaNeural`, 24 kHz mono MP3). For training and evaluation the clips were
converted to 16 kHz mono WAV (`Corpus/synthesize_edge_tts.py --wav16k`).

## Notes

- The text was generated from curated supportive, clinical-knowledge and question banks built
  from medical, reproductive-health and educational sources (WHO, UNFPA, UNICEF and textbooks;
  see the paper). It is educational material and **not medical advice**.
- As reported in the paper (Fig. 4a), two practicing gynecologists rated the synthetic corpus
  4.1 for Medical Accuracy, 3.9 for Risk of Misunderstanding and 4.8 for Ease of Understanding
  (5-point scale, higher is better).
- Released under CC BY-NC 4.0 (see `LICENSE`). The reference audio was produced with Microsoft
  Edge-TTS; check its terms before any use beyond non-commercial research.
