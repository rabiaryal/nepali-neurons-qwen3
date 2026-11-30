# Nepali Language Neurons in Qwen3

**Where does a multilingual LLM keep its Nepali?**
This project finds the MLP neurons in **Qwen3-1.7B** that are specific to Nepali, tests whether they are causally responsible for Nepali, and uses them to try to steer the model's output language.

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/rabiaryal/notebooke7f08ab68c)

---

## Motivation

Multilingual LLMs handle Nepali, a language with 30M+ speakers, much worse than English, and they often **drift into Hindi**, which shares the Devanagari script. Prior work has found *language-specific neurons* for high-resource languages (Tang et al., 2024), but Nepali has received little attention at the neuron level. This project asks:

1. Does Qwen3 have neurons that are specific to Nepali? Where are they?
2. Are they **causally** responsible for Nepali, or just correlated with it?
3. Can they be used to **steer** the model toward answering in Nepali?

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

![Nepali neurons per layer](results/nepali_neurons_per_layer.png)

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

Asked in Nepali to "write two sentences about the Himalayas," the unmodified model answered largely in **Hindi**. With all Nepali neurons switched off, it answered fully in English. This drift motivated the steering experiment in section 6.

### 5. The Nepali-only neurons are stable

LAPE was rerun on a **second, independent Wikipedia sample** (different shuffle seed, eval text excluded):

| Check | Result |
|---|---|
| Nepali-only neurons, run 1 / run 2 | 450 / 459 |
| Overlap between runs (Jaccard) | **0.90** |
| Run-1 neurons found again in run 2 | **96%** |
| LAPE ratio 0.5% / 2% | 242 / 1,039 neurons, each **fully nested** with the 1% set |

The **430 "core" neurons** found in both runs pass the ablation test on their own:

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
- Reading the outputs shows the main weakness is **quality** (vague, repetitive or factually wrong Nepali), not which language is chosen. Amplifying existing neurons can't add knowledge the model lacks.
- This matches Mondal et al. (2025), who found that intervening on language-specific neurons at test time gives small or negative gains.

*Caveats: 60 prompts is a small sample (each answer = 1.7 points), and the language labels come from a simple heuristic, not a trained language-ID model.*

## Repository structure

```
├── notebooks/
│   └── nepali_neurons_lape.ipynb     # full pipeline (also on Kaggle)
├── results/
│   ├── nepali_neurons_per_layer.png
│   ├── neurons_per_layer.csv
│   ├── ablation_perplexity.csv
│   ├── ablation_nepali_only_vs_shared.csv
│   ├── nepali_neurons.csv            # all 643 (layer, neuron)
│   └── nepali_only_neurons.csv       # 450 Nepali-only (layer, neuron)
└── README.md
```

## How to reproduce

**Kaggle (recommended):** open the [notebook](https://www.kaggle.com/code/rabiaryal/notebooke7f08ab68c), set **Accelerator → GPU T4 x1** and **Internet → On**, then **Run All** (~30–40 min).

**Locally:** a GPU with ≥ 8 GB VRAM.
```bash
pip install torch transformers datasets accelerate pandas matplotlib tabulate
jupyter notebook notebooks/nepali_neurons_lape.ipynb
```

Key settings (in the Config cell): `MODEL_NAME`, `LANGS`, `TOKENS_PER_LANG`, `LAPE_RATIO = 0.01`, `ACT_QUANTILE = 0.95`.

## Limitations

- **One model, one size** (Qwen3-1.7B); results may differ for larger models.
- **"Nepali-specific" is relative to the contrast languages.** Hindi was not included, so some "Nepali-only" neurons may be shared with Hindi.
- **Perplexity is not compared across languages**, since tokenisation differs (Nepali is split into many more tokens). Only within-language changes are meaningful.
- **Zeroing neurons** is a strong intervention; Mondal et al. (2025) show it affects perplexity more than downstream task accuracy.
- Wikipedia text only; ~300K tokens per language.
- Steering was evaluated on 60 prompts with a heuristic language label, so small differences are within noise.
- The +22% effect on Chinese is not yet explained. It may reflect tokenisation features shared by non-Latin scripts.

## Next steps

- [x] Stability across data samples and LAPE thresholds
- [x] Steering by neuron amplification (negative result)
- [ ] Repeat on Qwen3-4B
- [ ] Steering vectors (Nepali − Hindi direction) as an alternative to neuron scaling
- [ ] Add Hindi: measure Nepali–Hindi neuron overlap
- [ ] Fine-tune only the Nepali neurons and compare with LoRA and with random neurons

## References

- Tang et al. (2024). *Language-Specific Neurons: The Key to Multilingual Capabilities in Large Language Models.* ACL 2024. [arXiv:2402.16438](https://arxiv.org/abs/2402.16438)
- Zhao et al. (2024). *How do Large Language Models Handle Multilingualism?* NeurIPS 2024. [arXiv:2402.18815](https://arxiv.org/abs/2402.18815)
- Wendler et al. (2024). *Do Llamas Work in English? On the Latent Language of Multilingual Transformers.* ACL 2024. [arXiv:2402.10588](https://arxiv.org/abs/2402.10588)
- Mondal et al. (2025). *Language-specific Neurons Do Not Facilitate Cross-Lingual Transfer.* [arXiv:2503.17456](https://arxiv.org/abs/2503.17456)
- Gurgurov et al. (2025). *Sparse Subnetwork Enhancement for Underrepresented Languages in Large Language Models.* [arXiv:2510.13580](https://arxiv.org/abs/2510.13580)
- Qwen Team (2025). *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## Author

**Rabi Chandra Aryal**, Kathmandu, Nepal · [rabiaryal.com.np](https://rabiaryal.com.np) · [GitHub](https://github.com/rabiaryal)

## License

MIT
