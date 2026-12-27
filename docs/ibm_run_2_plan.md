# Second IBM run (plan written on 27 December 2026, before measuring)

It is planned after seeing the first run, and the article will say so. The first run is kept complete. The results of this one are published whatever they are.

## Why
1. The worst coupler of the first chain had an error of only 0.93 %, so it did not test the case for which the method is proposed.
2. The search from random circuits did not reach the HEA in XXZ. In simulation, starting from known circuits corrects it.
3. In MFIM one circuit gave an energy below the smallest possible one. No state can have it, so the measurement had a bias, besides the noise of the shots. The cause is not identified: a calculation with over-rotated pulses, up to 0.03 radians, only shifts the result by 0.04 points, and the observed shift was more than 1.

## What changes
- Chain: all the Heron processors of the free plan are searched. One coupler between 2.5 and 10 % and the other two below 0.6 % are required (level 1). If there is none, 1.8 to 12 % and 0.8 % (level 2), or 1.25 to 15 % and 1 % (level 3). Among the chains of the best level, the one with the smallest error of readout and good couplers is taken.
- Search from known circuits, 8 seeds per arm. The two best different circuits according to the criterion of each arm are measured, and the HEA at its best depth from 1 to 4.
- Symmetrised measurement: each basis is measured with the rotation in one sense and in the opposite one, which reads all the qubits inverted. A small error of the rotation or an asymmetric readout changes sign and cancels in the average.
- 3 jobs with 2048 shots per circuit. MFIM is measured with four times more circuits.

## Outcomes
1. Search with the error of each coupler minus HEA, in TFIM and in XXZ.
2. Search with the error of each coupler minus search with the mean error, in TFIM and in XXZ.
3. MFIM: HEA with entanglement minus product state, and whether any energy lies below the smallest possible one.
4. Difference between the direct and the inverted measurement, as a measure of the bias.
Standard errors from resampled shots and from differences among jobs. The larger of the two is reported.

## Predictions
- In TFIM the search with the error of each coupler will have clearly less error than the HEA (in the local rehearsal, 3.8 against 7.8 %).
- In XXZ too, but the difference may be below the resolution (in the rehearsal, 8.6 against 8.7 %, with a poor coupler of 2.8 %; in simulation with 3 to 6 %, 7.4 against 8.5 %).
- Also less than the search with the mean error, but the difference may be smaller than the resolution.
- In MFIM the product state will win and no energy will lie significantly below the smallest possible one.
