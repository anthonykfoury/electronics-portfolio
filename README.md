# Anthony Kfoury - Electronics Portfolio

Electrical Engineering, University of Florida, May 2027

[anthonykfoury@ufl.edu](mailto:anthonykfoury@ufl.edu) | [LinkedIn](https://www.linkedin.com/in/anthony-kfoury-b43811293/)

- [CMOS Bandgap Voltage Reference](#cmos-bandgap-voltage-reference)
- [16-bit SRAM](#16-bit-sram)
- [Solar Car Motor Controller](#solar-car-motor-controller)
- [Chip Layout Spacing Check on a GPU](#chip-layout-spacing-check-on-a-gpu)

## CMOS Bandgap Voltage Reference

December 2026 | Independent project

Tools: Cadence Virtuoso, Spectre, Assura (generic 45 nm kit, 1.8 V devices)

- 0.6 V current-mode reference for a 1.62 to 1.98 V supply: PNP core, op-amp, startup circuit, and poly resistors.
- Typical output 597.9 mV with 21 ppm/°C drift from -40 to 125 °C.
- 30 process, voltage, and temperature corners: 597.2 to 604.4 mV untrimmed, phase margin above 67°, low-frequency supply rejection better than -51 dB.
- 200-run Monte Carlo: mean 598.3 mV, sigma 5.95 mV (1.0%).
- Supply rejection at its worst frequency improved from -28.6 to -42.9 dB by reversing the op-amp capacitor, with no added area.
- Layout: 142 devices with common-centroid matching, 158 um x 136 um. No DRC errors, and LVS matches.
- Results are schematic-level simulations and do not include layout parasitics.

Files: [Cadence library](bandgap-voltage-reference/cadence-library) | [design calculation](bandgap-voltage-reference/design) | [Monte Carlo setup, data, and plot](bandgap-voltage-reference/monte-carlo)

![Layout](images/bandgap-layout.png)

![Core schematic](images/bandgap-core-schematic.png)

![Op-amp schematic](images/bandgap-opamp-schematic.png)

![Output voltage over temperature, typical corner](images/bandgap-temperature.png)

![Output voltage at 30 corners](images/bandgap-corners.png)

![Monte Carlo, 200 runs](images/bandgap-monte-carlo.png)

![Supply rejection, typical corner](images/bandgap-supply-rejection.png)

## 16-bit SRAM

Aug - Dec 2025 | Team of 4, VLSI 1

Tools: Cadence Virtuoso (45 nm)

- 4x4 SRAM with 16 6T bits, a sense amplifier, a column multiplexer, a row decoder, a precharge circuit, and a read/write controller.
- My part: designed the schematic and layout of the sense amplifier, integrated all the schematics into the full SRAM, and ran some of the simulations.
- Write delay: 60 ps for a 1 and 100 ps for a 0.
- Read delay: 160 ps rising and 62 ps falling. Precharge rise time: 31.25 ps.
- Area: 23.555 um x 22.145 um = 521.6 um².

Files: [Cadence library](16-bit-sram/cadence-library) with schematics, layouts, and simulation setups. Opening it needs Cadence Virtuoso and the gpdk045 kit.

![Labeled SRAM layout](images/sram-layout.png)

![Sense amplifier schematic](images/sram-sense-amp-schematic.png)

![Sense amplifier layout](images/sram-sense-amp-layout.png)

![Writing and reading back 1011001010100011](images/sram-simulation.png)

## Solar Car Motor Controller

Aug 2024 - Aug 2025 | Team of 4, Solar Gators

Tools: Altium

- 6-layer board that converts the 120 V battery input into SPWM to control the speed of the car's motor.
- Includes buck converters, an MCU, a CAN driver, MOSFETs and gate drivers, temperature sensors, op amps for the Hall effect sensors, and a pre-charge circuit.
- My part: designed the pre-charge circuit and contributed to the routing and layout.

![Motor controller board layout](images/motor-controller-layout.png)

## Chip Layout Spacing Check on a GPU

Aug - Dec 2026 | Team of 4, Intro to GPU Computing

Tools: CUDA, NVIDIA L4, HiPerGator

- Checks the minimum-spacing design rule on a metal layer: finds the distance from every rectangle to its nearest neighbor and flags the ones below the limit.
- Kernel time for 1,000,000 shapes went from 4.32 s (GPU baseline) to 0.22 ms. 16,000,000 shapes take 10.2 ms.
- Most of the speedup comes from a grid search that only compares nearby shapes. Reordering the data in memory made it another 5x faster at 1,000,000 shapes.
- Two GPUs ran 1.87x faster than one at 16,000,000 shapes.
- Every kernel was checked against a reference with zero mismatched violations.
- My part: analyzed the performance and the bottleneck behind the speedup, and wrote the report.

Files: [CUDA code, scripts, and timing results](gpu-layout-spacing-check). The code was written by my teammates.
