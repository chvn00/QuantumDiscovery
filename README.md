# QuantumDiscovery

Code of the article *QuantumDiscovery: Noise-Aware Evolutionary Search of Quantum Circuits with Attribution of Large Language Model Contributions*, by Cesar Hernando Valencia Niño (submitted to *Technologies*, MDPI).

An evolutionary search finds circuits for three four-spin Hamiltonians on devices with one poor coupler. Three open language models propose a quarter of the offspring and compete with random mutation inside the same search. The origin of every circuit is recorded, so improvements can be attributed. Selected circuits were measured on an IBM Heron processor.

![QuantumDiscovery](figures/fig1_loop.png)

## Contents

| Folder | Content |
|---|---|
| `code/` | programs of the experiments, the analysis, the figures and the tables |
| `docs/` | analysis plans |
| `figures/` | figures of the article |

## Data

The data are on Zenodo: [10.5281/zenodo.25698553](https://doi.org/10.5281/zenodo.25698553). Unpack `quantumdiscovery-data.zip` in this folder: it creates `results/`, which the programs read and write.

## Installation

```
pip install -r requirements.txt
```

The language models need [Ollama](https://ollama.com) with `qwen3:8b`, `deepseek-r1:8b` and `gpt-oss:20b`.

## Analysis, figures and tables from the published data

Run everything from `code/`, in this order. No language model or quantum processor is needed. Figures and tables go to `manuscript/`.

```
cd code
python analyze_llm.py          # analysis plan: attribution, final error, exchange test, Shapley values
python analyze_placebo.py      # placebo and variance-adaptive intervals (some minutes)
python analyze_ibm.py          # first IBM run
python analyze_known.py        # search from known ansatze (reads known.json; without it, runs the searches)
python analyze_ibm2.py         # second IBM run
python theory.py               # numerical checks of the theory
python explain.py              # preliminary experiment (Appendix A)
python make_figures.py
python make_figures_theory.py
python make_figures_llm.py
python make_figures_ibm.py
python make_figures_ibm2.py
```

## Repeating the experiments

These programs write in `results/`. Use an empty folder for a new run.

| Command | Produces |
|---|---|
| `python evo.py --controls 20` | `controls.json`: arms without a language model |
| `python evo.py --pilot --models qwen3:8b deepseek-r1:8b gpt-oss:20b` | `pilot_*.jsonl`: pilot |
| `python evo.py --llm 20 --models qwen3:8b deepseek-r1:8b gpt-oss:20b` | `llm_*.jsonl`: main run (several hours on an Apple M4 Pro) |
| `python discovery.py 20` | `simulation.json`: preliminary experiment |
| `python run_hardware.py` | `hardware_local.json`: preliminary circuits with the noise model of `ibm_fez` |

The search optimises angles numerically, so a few runs can end in a different circuit on another processor or library version. The arms compared in the article were computed on the same computer.

## IBM processor

`python run_evo_ibm.py --local --no-llm` is a rehearsal without cost. `python run_evo_ibm.py` searches the circuits and shows the plan, and submits nothing. `python run_evo_ibm.py --submit` **spends processor time of your IBM account** (140 s in the article). `run_known_ibm.py` does the same for the second run, from known ansatze and on a chain with a poor coupler (144 s). `save_ibm_account.py` stores your key with IBM's own function; never write a key in a file of this repository. The time used is recorded in `ledger_qpu.json`, two folders above `code/`.

`docs/` holds the plans, written before each group of runs.

## Licence

Code: MIT. Data: CC BY 4.0.

## Citation

See `CITATION.cff`. Until the article is published, please cite the data: Valencia Niño, C.H. *Data of QuantumDiscovery*, version 1.0.0; Zenodo, 2026. https://doi.org/10.5281/zenodo.25698553

## Author

Cesar Hernando Valencia Niño, Programa de Ingeniería Electrónica, Institución Universitaria Tecnológica de Santander, Bucaramanga, Colombia. ORCID [0000-0001-6077-6458](https://orcid.org/0000-0001-6077-6458).
