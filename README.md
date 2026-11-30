# Nepali Language Neurons in Qwen3

**Where does a multilingual LLM keep its Nepali, and can we improve Nepali by training only that part?**

This project finds the small set of MLP neurons in **Qwen3-1.7B** that handle Nepali, shows that the model causally depends on them, tests whether amplifying them fixes the model's drift into Hindi, and compares **fine-tuning only those neurons** against LoRA and against randomly chosen neurons.

[![Kaggle: Part 1](https://img.shields.io/badge/Kaggle-Part%201%3A%20Finding%20the%20neurons-20BEFF?logo=kaggle)](https://www.kaggle.com/code/rabiaryal/notebooke7f08ab68c)
[![Kaggle: Part 2](https://img.shields.io/badge/Kaggle-Part%202%3A%20Fine--tuning%20comparison-20BEFF?logo=kaggle)](https://www.kaggle.com/code/rabiaryal/REPLACE-WITH-PART-2-LINK)

---

## TL;DR

| Question | Answer |
|---|---|
| Does Qwen3 have Nepali-specific neurons? | **Yes.** 430 "core" neurons (0.25% of MLP neurons), mostly in the later layers, found again on an independent data sample (96% overlap). |
| Does the model depend on them? | **Yes.** Switching them off raises Nepali perplexity by +235% while English, Spanish and Arabic change by ≤3%. A random set of the same size has no effect. |
| Does amplifying them fix the drift into Hindi? | **No.** Mild amplification does nothing; strong amplification makes answers *worse* and *more* Hindi. The weakness is knowledge, not language choice. |
| Can training only them improve Nepali? | **Yes.** Neuron-only fine-tuning matched LoRA on Nepali (−41% vs −43% perplexity), trained ~25% faster, and left English unchanged (+0.5%). |
| Are *these* neurons better to train than random ones? | **Slightly.** −41% vs −38% on Nepali instructions, −19% vs −15% on Nepali Wikipedia. Single seed; more runs needed to confirm. |

---

## Motivation

Multilingual LLMs handle Nepali, a language with 30M+ speakers, much worse than English, and they often **drift into Hindi**, which shares the Devanagari script. Prior work has found *language-specific neurons* for high-resource languages (Tang et al., 2024), and recent papers disagree on whether those neurons are useful for improving a language (Gurgurov et al., 2025 vs. Mondal et al., 2025). Nepali has received little attention at the neuron level.

**Research questions**
1. Does Qwen3 have neurons that are specific to Nepali? Where are they, and are they stable?
2. Are they **causally** responsible for Nepali, or just correlated with it?
3. Can amplifying them **steer** the model toward answering in Nepali?
4. Is fine-tuning **only those neurons** an effective way to improve Nepali, compared with LoRA and with random neurons?

## Project structure

The project runs as two Kaggle notebooks, in order:

```
nepali-neurons-qwen3/
├── README.md
├── notebooks/
│   ├── 01_find_nepali_neurons_lape.ipynb   # Part 1: LAPE, ablation, stability, steering
│   └── 02_finetune_comparison.ipynb        # Part 2: Nepali neurons vs random vs LoRA
├── results/
│   ├── 01_lape/
│   │   ├── nepali_neurons_per_layer.png
│   │   ├── neurons_per_layer.csv
│   │   ├── nepali_core_neurons.csv          # the 430 core neurons (layer, neuron)
│   │   ├── nepali_only_neurons.csv          # 450 Nepali-only neurons, run 1
│   │   ├── ablation_perplexity.csv
│   │   ├── ablation_nepali_only_vs_shared.csv
│   │   ├── ablation_core.csv
│   │   ├── steering_results.csv
│   │   └── steering_language_share.png
│   └── 02_finetune/
│       ├── finetune_comparison.csv
│       ├── finetune_comparison.png
│       ├── all_generations.csv
│       └── human_eval_sheet.csv             # blind rating sheet (in progress)
└── LICENSE
```

Part 2 reads `nepali_core_neurons.csv`, which Part 1 produces.

---

# Part 1: Finding the Nepali neurons

## Method

**LAPE (Language Activation Probability Entropy)** from Tang et al. (ACL 2024):

1. Run Wikipedia text in 5 languages (Nepali, English, Chinese, Spanish, Arabic; ~300K tokens each) through the model.
2. For every MLP neuron (each output of `gate_proj`, 28 layers × 6,144 = 172,032 neurons), record the fraction of tokens on which it fires (`gate_proj(x) > 0`).
3. Normalise each neuron's firing rates across languages and compute their **entropy**. Low entropy means the neuron is language-specific.
4. Keep the 1% lowest-entropy neurons that fire often enough (top 5% activation probability) and assign each to the languages it fires for.
5. **Split** the Nepali neurons into *Nepali-only* and *shared with other languages*.
6. **Ablation:** switch neuron groups off and measure perplexity on held-out text in every language, against a **size-matched random-neuron control**.

## Results

### 1. Nepali neurons exist and sit mostly in the later layers

LAPE found **643 Nepali-associated neurons (0.37% of MLP neurons)**:

| Layers | Nepali neurons |
|---|---|
| First 25% (0–6) | 88 |
| Middle 50% (7–20) | 298 |
| Last 25% (21–27) | 257 |

Peaks occur around layers 18–20 and 24–26, plus a spike at layer 0, which matches prior findings that language-specific neurons concentrate at the edges of the network.

![Nepali neurons per layer](results/01_lape/nepali_neurons_per_layer.png)

### 2. Most of them are Nepali-only

| Shared with | Neurons | % of Nepali neurons |
|---|---|---|
| English | 14 | 2.2% |
| Chinese | 78 | 12.1% |
| Spanish | 77 | 12.0% |
| Arabic | 135 | 21.0% |

- **450 Nepali-only neurons** fire on 88% of Nepali tokens vs. 15–25% for other languages.
- **193 shared neurons** fire strongly for Nepali (93%) **and** Arabic (74%), Spanish (47%) and Chinese (49%).

### 3. Nepali-only neurons are causally responsible for Nepali

Perplexity change when neuron groups are switched off (held-out Wikipedia, 100 paragraphs per language):

| Setting | # neurons | Nepali | English | Chinese | Spanish | Arabic |
|---|---|---|---|---|---|---|
| **Nepali-only OFF** | 450 | **+382%** | +3.0% | +22.4% | +1.3% | +1.8% |
| Random (size-matched) OFF | 450 | +1.3% | +1.1% | +1.5% | +0.8% | +1.9% |
| Shared OFF | 193 | +138% | +3.2% | +8.7% | +3,707% | +18,271% |
| All 643 Nepali OFF | 643 | +11,813% | +6.9% | +52.2% | +4,048% | +19,908% |

**Findings**
- Switching off the **450 Nepali-only neurons** raises Nepali perplexity ~5× (5.03 → 24.25) while leaving English, Spanish and Arabic within 3%. A random control of the same size has almost no effect.
- The **193 shared neurons** are critical for Spanish and Arabic, not mainly for Nepali.
- The effects are **super-additive**: removing both groups (+11,813%) is far worse than either alone (+382%, +138%), which suggests Nepali relies on both dedicated and shared multilingual machinery.

### 4. Qualitative: the base model drifts into Hindi

Asked in Nepali to "write two sentences about the Himalayas," the unmodified model answered largely in **Hindi**. With all Nepali neurons switched off, it answered fully in English, and asked for the capital of Nepal, it answered "Kuwait."

### 5. The Nepali-only neurons are stable

LAPE was rerun on a **second, independent Wikipedia sample** (different shuffle seed, eval text excluded):

| Check | Result |
|---|---|
| Nepali-only neurons, run 1 / run 2 | 450 / 459 |
| Overlap between runs (Jaccard) | **0.90** |
| Run-1 neurons found again in run 2 | **96%** |
| LAPE ratio 0.5% / 2% | 242 / 1,039 neurons, each **fully nested** with the 1% set |

The **430 "core" neurons** found in both runs pass the ablation test on their own, and are the set used in Part 2:

| Setting | Nepali | English | Chinese | Spanish | Arabic |
|---|---|---|---|---|---|
| Core Nepali OFF (430) | **+235%** | +3.0% | +28.8% | +0.9% | +1.6% |
| Random (size-matched) OFF | +0.4% | +1.2% | +0.3% | +1.5% | +1.0% |

### 6. Amplifying the neurons does *not* fix Hindi drift (negative result)

The core neurons' output was multiplied by α while the model answered **60 real Nepali instructions**. Each answer was labelled Nepali / Hindi / English with a function-word heuristic:

| Setting | α | Nepali % | Hindi % | Mixed % | English % | Unclear % | Nepali ppl | English ppl |
|---|---|---|---|---|---|---|---|---|
| Normal model | 1.0 | 71.7 | 6.7 | 11.7 | 3.3 | 6.7 | 5.03 | 14.88 |
| Amplified | 1.5 | 73.3 | 8.3 | 8.3 | 1.7 | 8.3 | 5.48 | 14.94 |
| Amplified | 2.0 | 53.3 | 23.3 | 6.7 | 1.7 | 15.0 | 7.27 | 15.18 |
| Amplified | 3.0 | 33.3 | 18.3 | 1.7 | 6.7 | 40.0 | 20.97 | 16.18 |
| Random control | 1.5 | 60.0 | 10.0 | 18.3 | 3.3 | 8.3 | 5.06 | 14.89 |

**Findings**
- At α = 1.5 the Nepali share barely changes (+1.6 points, one answer out of 60, within noise).
- Stronger amplification **makes things worse**: at α = 2 the Hindi share rises from 6.7% to 23.3%, and at α = 3 most answers become unclear and Nepali perplexity quadruples.
- Reading the outputs shows the main weakness is **quality** (vague, repetitive or factually wrong Nepali), not which language is chosen. Amplifying existing neurons can't add knowledge the model lacks, which motivates Part 2.
- This matches Mondal et al. (2025), who found that intervening on language-specific neurons at test time gives small or negative gains.

---

# Part 2: Fine-tuning only the Nepali neurons

## Setup

Four versions of Qwen3-1.7B were compared on the **same data, in the same order, for the same number of steps**, so the only difference is *which* parameters are trained:

| Method | What is trained | Trainable params |
|---|---|---|
| **Base** | nothing (reference) | 0 |
| **Nepali neurons** | only the 430 core neurons: each neuron's row in `gate_proj`, row in `up_proj` and column in `down_proj` | 2.64M |
| **Random neurons** (control) | 430 random neurons with the same count per layer, no overlap with the core set | 2.64M |
| **LoRA** | rank-2 adapters on all 7 projections in every layer (parameter-matched) | 2.18M |

**Neuron-only training** is implemented as small trainable corrections (initialised to zero) added to each selected neuron's weights, while the base model stays frozen in fp16. At step 0 the model is exactly the base model.

**Training details**
- Data: `saillab/alpaca-nepali-cleaned` (machine-translated Alpaca), filtered for Devanagari text. 3,200 training examples, 200 held out for perplexity, 40 held out for generation.
- Loss on answer tokens only; Qwen3 chat template with thinking disabled.
- 200 optimiser steps, effective batch 16, max length 512, cosine schedule with 20 warm-up steps, AdamW, fp16 with gradient scaling, one Kaggle T4.
- Learning rates: 1e-4 for neuron methods, 2e-4 for LoRA (typical values for each).

**Evaluation (identical for every method)**
- **Nepali instruction perplexity** on held-out answers: did it learn the task?
- **Nepali Wikipedia perplexity**: general Nepali.
- **English Wikipedia perplexity**: did it forget English?
- **chrF** against reference answers, and the share of answers in Nepali / Hindi (heuristic), on 40 held-out prompts.

## Results (seed 42)

| Method | Params | Train time | Nepali instr. ppl ↓ | Nepali Wiki ppl ↓ | English Wiki ppl | chrF ↑ | Nepali % | Hindi % |
|---|---|---|---|---|---|---|---|---|
| Base | 0 | none | 4.549 | 4.942 | 15.897 | 9.00 | 77.5 | 12.5 |
| **Nepali neurons** | 2.64M | **21.1 min** | **2.673 (−41.2%)** | **4.019 (−18.7%)** | **15.983 (+0.5%)** | 8.57 | 67.5 | **0.0** |
| Random neurons | 2.64M | 21.1 min | 2.837 (−37.6%) | 4.182 (−15.4%) | 15.544 (−2.2%) | 8.39 | 75.0 | 2.5 |
| LoRA r=2 | 2.18M | 28.0 min | 2.586 (−43.2%) | 4.010 (−18.9%) | 13.551 (−14.8%) | 8.97 | 75.0 | 0.0 |

Final training loss: LoRA 0.93, Nepali neurons 0.96, random neurons 1.02.

![Fine-tuning comparison](results/02_fine_tune/finetune_comparison.png)

**Findings**
- **Neuron-only fine-tuning nearly matches LoRA on Nepali.** −41% vs −43% on Nepali instructions, and essentially tied on Nepali Wikipedia (4.02 vs 4.01), while training **~25% faster** (21 vs 28 minutes).
- **It leaves English untouched** (+0.5%). Changes stay inside Nepali.
- **LAPE neurons beat random neurons, but modestly.** −41% vs −38% on instructions, −19% vs −15% on Wikipedia. In a 30-step pilot the gap looked much larger (−32% vs −16%). With full training, random neurons catch up most of the way. Choosing the right neurons helps, but the training budget matters more. This sits between Gurgurov et al. (2025), who found a clear advantage for language neurons, and Mondal et al. (2025), who found none.
- **LoRA unexpectedly *improved* English perplexity** (−15%). The cause is not yet known. One possibility is that LoRA's attention updates also improve general text formatting. So these results **do not** show that neuron tuning forgets less than LoRA, only that it does not affect English.
- **Hindi drift disappeared** for Nepali neurons and LoRA (5 of 40 Hindi answers → 0), and fell to 1 of 40 for random neurons. Small sample.
- **chrF did not change** (8.4–9.0 for every method, including base). The models learned Nepali text much better (lower perplexity), but chrF on 40 open-ended answers cannot show whether answers became *more correct*. A blind human evaluation is in progress.

---

## Conclusions

1. **Qwen3-1.7B has a small, stable set of Nepali neurons** (430 core neurons, 0.25% of MLP neurons) that the model causally depends on for Nepali, and that barely affect other languages.
2. **Turning these neurons up does not improve Nepali.** The model's weakness is missing knowledge, not choosing the wrong language.
3. **Training only these neurons is an efficient way to improve Nepali.** It nearly matches LoRA, trains faster and leaves English unchanged.
4. **Which neurons you pick matters, but less than expected.** LAPE neurons beat random neurons by a modest margin, which needs more seeds to confirm.

## How to reproduce

**Kaggle (recommended)**
1. Open the [Part 1 notebook](https://www.kaggle.com/code/rabiaryal/notebooke7f08ab68c), set **Accelerator → GPU T4 x1** and **Internet → On**, then **Save Version → Save & Run All** (~1–1.5 h). It produces `nepali_core_neurons.csv`.
2. Open the Part 2 notebook, attach Part 1's output (**Add Input → Your Work**), and **Save & Run All** (~1.5–2 h).

**Locally:** a GPU with ≥ 16 GB VRAM.
```bash
pip install torch transformers datasets accelerate peft sacrebleu pandas matplotlib tabulate
jupyter notebook notebooks/01_find_nepali_neurons_lape.ipynb
jupyter notebook notebooks/02_finetune_comparison.ipynb
```

Key settings:
- Part 1 Config: `MODEL_NAME`, `LANGS`, `TOKENS_PER_LANG`, `LAPE_RATIO = 0.01`, `ACT_QUANTILE = 0.95`
- Part 2 Config: `STEPS = 200`, `SEED`, `NEURON_LR = 1e-4`, `LORA_LR = 2e-4`, `LORA_R = 2`

**Known Kaggle issues**
- If `peft` reports an incompatible `torchao` version, run `pip uninstall -y torchao` before importing `peft`.
- If evaluation runs out of GPU memory, lower the batch size in `instr_ppl` / `text_ppl` to 4.

## Limitations

- **One model, one size** (Qwen3-1.7B); results may differ for larger models.
- **One training seed** in Part 2. The Nepali-vs-random gap (−41% vs −38%) is small enough that it may change across seeds.
- **"Nepali-specific" is relative to the contrast languages.** Hindi was not included, so some "Nepali-only" neurons may be shared with Hindi.
- **Training data is machine-translated** (Alpaca), so it contains translation errors.
- **Perplexity is not compared across languages**, since tokenisation differs (Nepali is split into many more tokens). Only within-language changes are meaningful.
- **Zeroing neurons** is a strong intervention; Mondal et al. (2025) show it affects perplexity more than downstream task accuracy.
- **Generation metrics are weak:** 40–60 prompts, chrF on open-ended answers, and a heuristic language label.
- **Unexplained effects:** the +22–29% effect on Chinese when Nepali neurons are switched off, and LoRA's improvement on English perplexity.

## Next steps

- [x] Find Nepali neurons with LAPE and verify them with ablation
- [x] Stability across data samples and LAPE thresholds
- [x] Steering by neuron amplification (negative result)
- [x] Fine-tune only the Nepali neurons and compare with LoRA and random neurons
- [ ] Repeat Part 2 with 2 more seeds and report mean ± std
- [ ] Complete the blind human evaluation (`human_eval_sheet.csv`)
- [ ] Add Hindi: measure Nepali–Hindi neuron overlap
- [ ] Repeat on Qwen3-4B
- [ ] Steering vectors (Nepali − Hindi direction) as an alternative to neuron scaling

## References

- Tang et al. (2024). *Language-Specific Neurons: The Key to Multilingual Capabilities in Large Language Models.* ACL 2024. [arXiv:2402.16438](https://arxiv.org/abs/2402.16438)
- Zhao et al. (2024). *How do Large Language Models Handle Multilingualism?* NeurIPS 2024. [arXiv:2402.18815](https://arxiv.org/abs/2402.18815)
- Wendler et al. (2024). *Do Llamas Work in English? On the Latent Language of Multilingual Transformers.* ACL 2024. [arXiv:2402.10588](https://arxiv.org/abs/2402.10588)
- Mondal et al. (2025). *Language-specific Neurons Do Not Facilitate Cross-Lingual Transfer.* [arXiv:2503.17456](https://arxiv.org/abs/2503.17456)
- Gurgurov et al. (2025). *Sparse Subnetwork Enhancement for Underrepresented Languages in Large Language Models.* [arXiv:2510.13580](https://arxiv.org/abs/2510.13580)
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Qwen Team (2025). *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## Author

**Rabi Chandra Aryal**, Kathmandu, Nepal · [rabiaryal.com.np](https://rabiaryal.com.np) · [GitHub](https://github.com/rabiaryal)

## License

MIT
