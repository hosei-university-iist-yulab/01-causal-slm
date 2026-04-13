# Causal Sensor Language Models: Bridging Causal Discovery and LLMs for Temporal Sensor Analysis

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Conference](https://img.shields.io/badge/VTC2026--Spring-Accepted-brightgreen.svg)](https://events.vtsociety.org/vtc2026-spring/)

> **Accepted** at [IEEE 103rd Vehicular Technology Conference (VTC2026-Spring)](https://events.vtsociety.org/vtc2026-spring/), Nice, France, June 2026.

## Overview

![CSLM Architecture](architecture.png)

**Causal Sensor Language Models (CSLM)** is a framework for generating causally-grounded explanations of temporal sensor data. When deploying interpretable IoT systems, CSLM answers the critical question: how can we explain sensor behavior in terms of cause and effect rather than mere correlations?

Existing sensor analysis systems face a fundamental limitation: correlation-based methods identify patterns but not mechanisms, standard LLMs generate fluent text but lack causal grounding, and black-box predictions cannot answer "what if" questions or explain interventions. CSLM integrates structural causal models with language model attention mechanisms to provide three levels of understanding: causal discovery (learning dependency graphs from sensor time series), intervention reasoning (estimating effects of actions using do-calculus), and counterfactual explanations (answering "what if" questions with formal consistency guarantees).

## Key Innovations

### 1. Causal Score Matching (CSM)

Score-based causal discovery with interventional diffusion. Learns interventional distributions p(x|do(z)) rather than just observational p(x), with improved sample complexity over traditional methods, support for nonlinear dynamics, and handling of temporal lags in time series.

### 2. Backdoor-Adjusted Attention (BAT)

Attention masking that explicitly encodes Pearl's backdoor criterion to prevent spurious correlations. Generates multi-level explanations: observational ("Temperature = 28 degrees"), causal ("HVAC failure caused the increase"), and counterfactual ("If HVAC worked, temperature would be 22 degrees").

### 3. Counterfactual Consistency Loss (CCLT)

Training objective enforcing Pearl's 3-step algorithm (abduction, action, prediction) to ensure that generated explanations are consistent with the underlying structural causal model.

## Quick Start

```bash
git clone https://github.com/hosei-university-iist-yulab/01-causal-slm.git
cd 01-causal-slm
pip install -r requirements.txt
pip install tigramite dowhy causalnex
```

## Pipeline Architecture

```
Input Time Series (multivariate sensor data)
    |
[Causal Discovery Module] CSM algorithm --> Causal graph G
    |
[Causal Graph Encoder] Convert G to attention masks
    |
[Backdoor-Adjusted Attention] LLM + BAT masking
    |
[Intervention Reasoner] Backdoor/front-door adjustment
    |
[Language Generator] Causal narrative conditioned on G
    |
Natural Language Explanation
```

## Datasets

CSLM is evaluated on diverse real-world domains with known causal structure:

| Dataset | Domain | Features | Causal Chain |
|---------|--------|----------|--------------|
| Smart Home | HVAC + Temperature | 7 | Outdoor temp --> HVAC --> Indoor temp |
| Industrial IoT | Machinery Monitoring | 26 | Load --> Vibration --> Temp --> Failure |
| Environmental | Air Quality | 8 | Traffic --> Emissions, Weather --> Dispersion |
| Synthetic | Controlled | Variable | Known SCM with ground truth DAG |

## Technical Stack

- Python 3.9+, PyTorch 2.0+
- HuggingFace Transformers (GPT-2, TinyLlama, Phi-2)
- Causal Inference: Tigramite (PCMCI), DoWhy, CausalNex
- Time Series: PyPOTS (preprocessing)

## Project Structure

```
01-causal-slm/
├── src/
│   ├── baselines/          # Baseline causal discovery methods
│   ├── innovations/        # CSM, BAT, CCLT implementations
│   ├── llm_integration/    # LLM backbone wrappers
│   └── utils/              # Data loading, evaluation, visualization
├── experiments/
│   ├── ablations/          # Component ablation studies
│   └── full_system/        # End-to-end evaluation
├── tests/                  # Unit and integration tests
├── data/                   # Datasets (synthetic + real)
└── 01_BEGINNER_GUIDE.md    # Pedagogical introduction to the framework
```

## Citation

```bibtex
@inproceedings{messou2026cslm,
  title={Causal Sensor Language Models: Bridging Causal Discovery and
         LLMs for Temporal Sensor Analysis},
  author={Messou, Franck Junior Aboya and Zhang, Shilong and Chen, Jinhua
          and Wang, Weiyu and Liu, Tong and Yu, Tao and Yu, Keping},
  booktitle={2026 IEEE 103rd Vehicular Technology Conference (VTC2026-Spring)},
  year={2026},
  month={Jun},
  address={Nice, France},
  note={Accepted}
}
```

## Related Publications

This work is part of the LLM-for-Time-Series research programme at YuLab, Hosei University. See also:

- [NumLoRA](https://github.com/hosei-university-iist-yulab/NumLoRA) -- Calibrating Low-Rank Adaptation for Continuous-Valued Inputs (Under review)
- [smartgrid-coopt](https://github.com/mesabo/smartgrid-coopt) -- Smart Grid Communication Co-Optimisation Framework

Full publication list: [Google Scholar](https://scholar.google.com/scholar?q=Franck+Junior+Aboya+Messou)

## Authors

<a href="https://github.com/mesabo">
  <img src="https://github.com/mesabo.png" width="60" style="border-radius:50%">
</a>

**Franck Junior Aboya Messou** ([@mesabo](https://github.com/mesabo)) -- Lead Author
Graduate School of Science and Engineering, Hosei University, Tokyo 184-8584, Japan
franckjunioraboya.messou@ieee.org

**Shilong Zhang, Jinhua Chen, Weiyu Wang, Tong Liu, Tao Yu** -- Hosei University

**Keping Yu** -- Principal Investigator, Hosei University / Waseda University
keping.yu@ieee.org

## Acknowledgments

This research is conducted at the Network Intelligence and Security Laboratory (YuLab), Graduate School of Science and Engineering, Hosei University, Tokyo, Japan, under the supervision of Professor Keping Yu.

## License

[MIT License](LICENSE)
