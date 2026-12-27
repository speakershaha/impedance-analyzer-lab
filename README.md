# A timing guard for a two-channel impedance meter

A simulated 2.4 kΩ resistor looks like **2393.28 + j181.08 Ω** when one channel slips by 4 µs at 3 kHz. Open, short and load calibration happened earlier. Both channels still look usable. A reference taken before and after the measurement misses a slip confined to the measurement itself.

This CPU experiment adds two small tones to both channels **during** measurement. It withholds the reading if either reference moves too far. Try the demo to see where that works and where it fails. The injection circuit is hypothetical. All signals, boards and components are synthetic.

## Run it

Use Python 3.10+ and NumPy. Tested with Python 3.12.16 and NumPy 2.5.5. No network, instrument, compiler or SPICE installation is needed. Run from this directory with assertions enabled.

```sh
python -B run.py
python -B run.py --out ../evidence
python -B check.py ../evidence
```

The first command runs 37 examples in memory. The second writes five CSV files to a **new** directory. Choose another name for each replay. The third independently scores all 22,560 paired rows, checks the two aggregate tables, solves a three-standard calibration as a linear system for the resistor example, and repeats the tone measurements with scalar integer sums. It shares the forward simulator. It cannot establish physical accuracy.

In the demo, compare `seq plus`, `bracket burst` and `dual burst`. Both of the first two print `WRONG RELEASE`. The third prints `timing` and `Z withheld`. Error labels are assigned **after** the meter decides. Then find `before-injection` and the 125 Hz `alias` example. Both are genuine misses by the proposed check.

## Signal path

```text
80 mV source -> selectable shunt -> unknown impedance
                   |                      |
               shunt drop            terminal voltage
                   |                      |
                 gain                   gain
                   +---- paired pilots ---+
                   |                      |
             analog filter          analog filter
                   |                      |
              12-bit ADC             12-bit ADC
                   +---- one 16 ms frame -+
                           |
          pilot check -> sequential ranging -> calibrated Z -> grid check
```

- [plant.py](plant.py) solves the fixture and the [linear front end](afe/afe_B.cir), adds coherent voltages **before** a single quantization per channel, and draws 0.55 LSB RMS noise. Each 1,024-sample channel runs at 64 kS/s. The projection uses signed Q15 sine and cosine coefficients. The AC solver is local Python.
- [meter.py](meter.py) starts at 1 kΩ, measures again on the selected shunt as needed, then selects gains. Only sequential ranging is exercised. Each board and measurement frequency uses 36 open/short/load windows and 12 gain-reference windows. The standards include nominal parasitics. The forward simulator perturbs them. A model-based expanded uncertainty estimate above 2% blocks the result. Its observed coverage applies to clean cases only.
- [observer.py](observer.py) sees channel samples and stored references. Four additional pilot-only windows establish a baseline per board. For baseline phasors x, y and live a, b, the estimated differential delay is `-arg(b*x/(a*y))/(2*pi*f)` seconds at pilot frequency f. Reject above 0.45 µs in magnitude on **either** pilot, below 8 codes peak, beyond 10% level drift, or on a rail alarm. This is a veto. It does not correct the impedance.
- [experiment.py](experiment.py) supplies stimuli and scores the released value against the component equations. The guard receives no board seed, true delay, load label or fault flag. Identical acquisition settings reuse the same noise draw. The bracket control models two independent reference snapshots flanking the DUT, without analog settling dynamics.

## Expected replay

[Protocol and gates](PROTOCOL.md) were fixed before the matrix run. Use [reserve.csv](reserve.csv) for the new component list. The first two groups are known regressions. The reserve uses two new board seeds and seven new loads. They were held out from tuning within this experiment, with no external blinding. One board and frequency share a calibration across loads.

**Clean dual-pilot results**. Each P95 below is the highest of eight separately computed nearest-rank P95 values. Relative complex error is 100 × |Z measured − Z true| / |Z true|. Phase uses the absolute wrapped difference.

| Group | Passed / attempted | Lost vs sequential | Worst P95 error | Worst P95 phase | Peak input bound |
|---|---:|---:|---:|---:|---:|
| Original | 512 / 512 | 0 | 0.240005% | 0.123978° | 94.651 mV |
| Additional | 128 / 128 | 0 | 0.395580% | 0.198626° | 92.682 mV |
| Reserve | 112 / 112 | 0 | 0.199103% | 0.091663° | 93.392 mV |

All 24 group-by-frequency cells passed their own gates. The model uncertainty covered all 752 clean errors. Shared inputs and repeated noise draws preclude an independent-trial detection probability.

**Timing trips per 752 attempts**. Persistent faults remain present during both bracketing checks. A burst affects the DUT sequence only. The last two columns deliberately cancel the burst phase shift on one concurrent pilot by an opposite phase rotation. These are constructed stress tests.

| Method | +4 µs | −4 µs | Burst +4 µs | Burst, A masked | Burst, B masked | Clean windows |
|---|---:|---:|---:|---:|---:|---:|
| Sequential only | 0 | 0 | 0 | 0 | 0 | 1,602 |
| Bracket at 5 kHz | 752 | 752 | 0 | 0 | 0 | 3,106 |
| A at 4.5 kHz | 752 | 752 | 752 | 0 | 752 | 1,602 |
| B at 5 kHz | 752 | 752 | 752 | 752 | 0 | 1,602 |
| A and B | 752 | 752 | 752 | 752 | 752 | 1,602 |

For each zero in the table, all 752 were released and **470** exceeded the 2% complex or 1° phase limits. A 4 µs shift may stay within tolerance at low frequencies. In each 752-trip cell, no impedance was released. The dual method tied each concurrent single tone for ordinary ±4 µs and burst faults. Its advantage appeared only when one reference was masked.

Window counts exclude setup. Each method uses 3,072 standard and gain windows over eight boards and eight points. A guarded method adds 32 pilot setup windows. A single concurrent pilot uses 10 mV peak per channel. Two use 5 mV each, matching worst-case peak budget with lower total RMS power. Dual monitoring needs two extra projections per channel per window and a common injection path. The clean peak bound rises from 84.651 to 94.651 mV. A window costs 16 ms of samples before switching or settling. CPU timing and hardware throughput are outside this experiment.

## Where readings must be withheld

Only **125, 250, 500, 1000, 1500, 2000, 3000 and 4000 Hz** are eligible. No rounding, interpolation or continuous-band claim. The original twelve-point sequential sweep scores 632/768 and 154/192. At 6 kHz, pooling 64/64 with 14/16 hides the second group's failure. The user-facing gate excludes 6 kHz.

At 1,125 Hz the X77 series circuit resonates. Its 1,000 and 1,500 Hz neighbors are readable, yet the dual measurement at resonance has about 9.37% expanded uncertainty. H15 passes the internal checks at 1,125 Hz. Both results are suppressed by the grid gate. These are extra diagnostics, excluded from the matrix.

**Known false releases on board 43**

- A +4 µs differential shift **upstream of pilot injection** leaves both pilots intact. H5 at 3 kHz still has 7.559% error and 4.332° phase error.
- A 2 ms offset spans exactly nine and ten pilot periods. At 125 Hz that offset is a quarter cycle. H5 is released with 90.055° phase error.
- Small drift can also escape. At 0.3 µs the H5 example stays within the point limits but exceeds its model uncertainty. The measured threshold cannot guarantee a bound on physical delay.

A real design would need a bounded clock offset, verified injection paths, independent checks of the upstream stages and characterization of tone leakage, distortion, noise, switching and temperature. The simulation assumes coherent tones, linear superposition and no intermodulation. It cannot certify a board.

## Inspect the evidence

| File generated by the full run | Contents |
|---|---|
| examples.csv | Demonstrations including mistakes, wraparound and the grid veto |
| history.csv | Original twelve-point sweep, each group separate |
| records.csv | Board, load, settings, delay estimates, acceptance, uncertainty, error, peak bound and windows |
| bands.csv | Clean per-frequency metrics and gates |
| summary.csv | Releases, timing trips, other vetoes, wrong releases and windows by group, method and fault |

## Related work and provenance

[TeensyLCR's correction implementation](https://github.com/wschuma/TeensyLCR/blob/f6cb8f487d7fc4c284d4a6f1339a6a92cdeb25a4/correction.cpp) illustrates frequency-dependent fixture corrections and interpolation. [scikit-rf's OnePort calibration](https://github.com/scikit-rf/scikit-rf/blob/57a9e4fde5f1c46c6e1d18fed86e77c64bab73db/skrf/calibration/calibration.py) provides a known-standard reference. These are reading references. Neither codebase is bundled or used as a measured competitor. The experiment compares timing observability under the same sequential range policy and tests the difference between calibration interpolation and evidence for releasing a result. No priority claim is made.

This project uses project-authored models and synthetic inputs. AI assisted with implementation, test design, execution and writing. Independently reviewed and verified by the project author. No hardware measurements or third-party datasets are included.
