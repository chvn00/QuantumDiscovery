# Plan of the first IBM run (written on 27 December 2026, after analysing the run with models and before measuring on the processor)

## What is measured
- A Heron processor of the open plan. The program chooses a chain of four qubits with two good couplers and a poor one, according to the errors that IBM reports, and with the smallest readout error.
- The search runs on the computer with those errors: 400 evaluations, three seeds in TFIM and XXZ. Three arms: uniform error (nominal), error of each coupler (device) and the latter with a language model, DeepSeek-R1 8B (llm). That model was chosen because it had the smallest mean error in the simulation; the choice was made after seeing those data.
- References: HEA ansatz at the best depth from 1 to 4 according to the reported error, and product state. In MFIM one search, the HEA with entanglement and the product state are measured.
- 2 identical jobs, 4096 shots per circuit and basis, 63 circuits per job. About 145 s, with a limit of 210 s.

## Outcomes, all with readout correction and also without it
1. device minus nominal, mean of six pairs (TFIM and XXZ, three seeds).
2. device minus HEA, by Hamiltonian.
3. llm minus device, mean of six pairs.
4. MFIM: HEA with entanglement minus product state. The threshold theorem applies strictly only if the error of the three couplers exceeds 0.63 %.
5. Measured error against the error predicted with the reported noise.

## Predictions
- Circuits with fewer two-qubit gates will show a smaller difference between measured and predicted error.
- In XXZ the HEA will be equal to or better than the search. In the rehearsal with the local model of ibm_fez it was so (5.98 and 6.65 % against 7.9 to 10.4 % for the circuits of the search with device data).
- In MFIM the product state will be better than the HEA with entanglement.
- llm minus device will be close to zero, as in the simulation.

With six pairs the test only detects large differences. The six values are reported. If a prediction fails, it is reported so.
