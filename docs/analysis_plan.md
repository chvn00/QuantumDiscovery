# Analysis plan (written on 27 December 2026, before the pilot and the control runs)

English translation of the plan kept with the project. Dates are those of the original text.

Question: does a language model propose better circuits than random mutation inside the same search, and does it use what it is shown about the device?

## What changes with respect to the first experiment
- Each RZZ gate is charged as two CZ gates (error 1-(1-p)^2), as on the processor.
- The fixed references (HEA, Ising) include depth zero, and the product state is added.
- The origin of each circuit is stored, and whether it descends from a proposal of the model.

## Search
- Three Hamiltonians (TFIM, MFIM, XXZ), four spins, populations of 20 and 400 evaluations (19 generations). Up to 16 measurements of the hidden device, every four generations.
- Arms without a model: random; evolution with a uniform error (nominal); evolution with feedback (mutation); informed mutation, which prefers the couplers with the smallest estimated error; oracle; HEA, Ising and product.
- Arms with a model: Qwen3 8B, DeepSeek-R1 8B and GPT-OSS 20B. In each generation the model proposes 5 circuits and mutation supplies the other 15 (plus the places of invalid or repeated proposals). Temperature 0.7. Same initial population and same device as the arms without a model.
- Final run: 20 devices (0 to 19) per Hamiltonian. The pilot uses devices 100 and 101, which do not enter the analysis.

## Primary outcomes
1. Attribution, by model: fraction of the 5 requested proposals that improve on the best circuit at the start of the generation, minus the same fraction for the mutations of that generation, averaged over the three Hamiltonians. An invalid or repeated proposal counts as a failure. Interval of the attribution theorem and, in addition, bootstrap by device.
2. Final error on the device: arm with a model minus mutation, paired by device, by Hamiltonian. 95 % bootstrap interval, Wilcoxon with Holm correction over the 9 comparisons.

## Secondary
- The same against informed mutation: it separates knowledge of the device from knowledge of circuits.
- Fraction of valid and new proposals; time per answer; share of the final circuits that descend from the model.
- Error after 100 and 200 evaluations (speed).

## Explainability
- Causal test: in generations 5, 10 and 15 the same question is repeated with the errors of the best and the worst coupler exchanged. The answer does not enter the search. If the model uses the datum, the share of its two-qubit gates on each coupler must change with the exchange.
- Exact Shapley values by coupler of the final circuits, by arm.
- Stated idea against proposed change: if the idea mentions avoiding a coupler, does its use decrease?

## Rules of the pilot
- 2 devices, 3 Hamiltonians, 3 models, 8 generations, exchange in generations 4 and 7: 180 answers.
- It serves to measure times and the validity of the format. If a model gives fewer than half valid proposals, the format is adjusted once and this is reported. The primary outcomes and the information that the model receives are not changed.
- If the model does not improve the search, it is reported so.

# After the pilot (written on 27 December 2026, before the full run)

- 180 answers, none empty. Valid proposals out of the 240 requested per model: Qwen3 229 (95 %), DeepSeek-R1 158 (66 %), GPT-OSS 240 (100 %). New ones, without repetitions: 170, 157 and 229. No model was below half, so the format and the instructions do not change.
- Improvements of the best circuit in the pilot: Qwen3 8 of 240, DeepSeek-R1 3 of 240, GPT-OSS 12 of 240; mutations, between 6 and 7 of every 100. They are not used in the analysis.
- The arms without a model are computed again on the same computer as the arms with a model, so that the paired comparison does not depend on the machine.
- The full run follows the plan without changes: 20 devices, 3 Hamiltonians, 3 models, 19 generations and exchange in generations 5, 10 and 15 (3960 answers).

# Added after the full run

The placebo (`analyze_placebo.py`) and the variance-adaptive interval were added after seeing that the planned interval was too wide. The article states it.
