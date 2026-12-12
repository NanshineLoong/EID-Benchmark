# EID-Benchmark

<p align="center">
  <a href="http://arxiv.org/abs/2601.19773">
    <img src="https://img.shields.io/badge/Paper-arXiv%3A2601.19773-b31b1b.svg" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" />
  </a>
</p>

The evaluation framework simulates realistic clinical workflows where a doctor must interact with **patient** and **reporter** simulators to gather evidence before making a diagnosis.

<div align="center">
  <img src="assets/benchmark.png" alt="EID Benchmark Framework" width="800"/>
</div>


## Table of Contents

- [Quickstart](#quickstart)
- [Running Evaluations](#running-evaluations)
- [Datasets](#datasets)
  - [Add your own dataset](#add-your-own-dataset)
- [Citation](#citation)
- [Contact](#contact)

## Quickstart

### 1) Install

```bash
git clone https://github.com/NanshineLoong/EID-Benchmark.git
cd eid-benchmark

uv sync --python 3.12   # installs the locked dependency versions
source .venv/bin/activate
```

### 2) Configure API

```bash
cp .env.example .env
# edit .env with your endpoint:
# OPENAI_API_BASE_URL=...
# OPENAI_API_KEY=...
```

### 3) Run

```bash
eid-eval --datasets medqa --modes roleplay \
  --doctor-model gpt-5-mini \
  --max-turns 8 \
  --max-items 1
```
After running, you should see a result summary and per-case logs saved under `results/`.

## Running Evaluations

```bash
# Full evaluation across datasets and strategies
eid-eval --datasets medqa diagnosisarena rarearena derm \
  --modes cot roleplay react sc refine \
  --doctor-model gpt-5-mini \
  --skip-existing \
  --max-turns 16 \
  --max-items 200 \
  --max-workers 50
```

### Paper setting
To reproduce the numbers in the paper, keep the following defaults:
- **Simulators and judge:** the patient simulator, reporter simulator and judge all use `gpt-5-mini` (`gpt-5-mini-2025-08-07` in the paper), whichever doctor model you evaluate.
  `--patient-model`, `--reporter-model` and `--annotator-model` default to `$DEFAULT_MODEL`, or `gpt-5-mini` if it is unset.
  Using a weak model such as a 7B model as the patient will lower both ICR and SR. For example, the patient may cite only `[REFERENCE] 2` instead of the full fact.
- **Decoding:** temperature 0 for all roles. The patient and reporter see only the current turn (context window 1).
- **Judge:** a fresh judge is created for every case, using the dataset-specific prompts from the original experiments.
  - MedQA and Derm: the judge answers Yes/No.
  - DiagnosisArena, RareArena and ClinicalBench: the judge scores each of the 5 differential diagnoses 0/1/2.
  - SR is top-1: the first diagnosis must score 2.
- **ICR:** `avg_information_coverage_rate` is the mean of patient-evidence coverage and exam-evidence coverage. This is how the ICR values in the paper's tables were computed.
  `avg_pooled_coverage_rate` instead pools both evidence sources into a single |collected| / |all evidences|.


## Datasets
All available datasets are placed under `data/`.

- **[AgentClinic-MedQA](https://github.com/SamuelSchmidgall/AgentClinic)**: `data/agentclinic_medqa_segmented.jsonl`.
- **[DiagnosisArena](https://huggingface.co/datasets/shzyk/DiagnosisArena)**: `data/DiagnosisArena_segmented.jsonl`.
- **[RareArena](https://github.com/zhao-zy15/RareArena)**: `data/RDC_segmented.jsonl`.
- **[Derm (CRAFT-MD)](https://github.com/rajpurkarlab/craft-md)**: `data/derm_segmented.jsonl`.
- **[ClinicalBench](https://github.com/WeixiangYAN/ClinicalLab)**: the ClinicalBench license does not allow us to redistribute the data, so it is not included here. See [ClinicalBench subset](#clinicalbench-subset) below to rebuild it.

### ClinicalBench subset
1. **Get the data.** Download ClinicalBench from the [ClinicalLab repo](https://github.com/WeixiangYAN/ClinicalLab) under its license, and place `data_en.json` at `data/ClinicalBench/data_en.json`.
2. **Sample the cases.** Run `python scripts/sample_clinicalbench.py`. It uses frequency-stratified sampling by `principal_diagnosis` with seed 2025.
   `data/clinicalbench_case_ids.csv` lists the expected 200 entries by `clinical_case_uid`. ClinicalBench copies are watermarked per recipient, so if your output differs, select the cases by `clinical_case_uid` from that file.
   Note that 8 cases appear twice: the subset has 200 entries but 192 unique cases. The paper results are computed over all 200 entries.
3. **Build the atomic evidence.** Segment only `clinical_case_summary`:
   ```bash
   eid-segment --dataset data/clinicalbench_sampled.jsonl \
     --fields clinical_case_summary --model gpt-5-mini --max-items 200 \
     --out data/clinicalbench_segmented.jsonl
   ```
   The paper version has on average 21.76 patient evidences and 21.14 exam evidences per case. LLM segmentation is not fully deterministic, so a regenerated file will differ slightly.
4. **Run the evaluation.** Use `--datasets clinicalbench`. The reference diagnosis is `principal_diagnosis`.

If you have obtained ClinicalBench and need the exact segmented file used in the paper, please contact us.

### Add your own dataset

You can generate evidence-based dataset from a `.jsonl` dataset by running the following command:

```bash
eid-segment --dataset path-to-your-jsonl \
  --fields case_vignette \
  --model gpt-5-mini \
  --max-items 200 \
  --workers 10 \
  --out your-output-dataset-file
```


## Citation

```bibtex
@article{long2026strong,
  title={Strong Reasoning Isn't Enough: Evaluating Evidence Elicitation in Interactive Diagnosis},
  author={Long, Zhuohan and Bao, Zhijie and Wei, Zhongyu},
  journal={arXiv preprint arxiv: 2601.19773},
  year={2026}
}
```

## Contact

You can propose issues if any problems on this code hub.
For questions, feel free to reach out via email at [zhlong24@m.fudan.edu.cn](mailto:zhlong24@m.fudan.edu.cn)