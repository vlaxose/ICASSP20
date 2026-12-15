# Wideband Channel Tracking for Millimeter Wave Massive Mimo Systems with Hybrid Beamforming Reception

MATLAB code for the ICASSP 2020 paper on matrix-completion based tracking of time-correlated wideband mmWave channels.

- Authors: George C. Alexandropoulos, Evangelos Vlachos, J. Thompson
- Venue: ICASSP 2020, IEEE International Conference on Acoustics, Speech and Signal Processing
- Paper (DOI): https://doi.org/10.1109/ICASSP40776.2020.9053440
- Publication page with PDF: https://vlachos.science/publication/alexandropoulos-wideband-2020/

## Abstract summary

Tracking a mmWave massive MIMO channel with hybrid analog and digital beamforming is hard because the channel can only be sampled with directive analog beams, so large codebooks mean long training.

The paper builds on a hybrid beamforming architecture that allows short beam training and presents a matrix-completion based tracking method for time-correlated channels.

Tracking is posed as a constrained multi-objective problem that uses the low-rank and group-sparse structure of the channel and a time correlation model, solved efficiently with ADMM. Results show how the channel correlation coefficient relates to the amount of beam training needed.

## Contents

- `plot_T.m`: main script, tracking over frames for several training lengths
- `plot_convergence.m`: convergence over frames
- `basic_system_functions/`: channel generation (including the channel data file `nywireless_channel.mat`), beamformers, and the proposed algorithms (`proposed_algorithm.m`, `proposed_algorithm_angles.m`)
- `benchmark_algorithms/`: comparison methods (OMP, CoSaMP, SVT, VAMP, ADMM-based solvers; CoSaMP and OMP carry their own license file)
- `results/`: saved figures (`.fig` and `.eps`)

## How to run

1. Use MATLAB. The scripts add `basic_system_functions` and `benchmark_algorithms` to the path from the current folder, so start MATLAB in the repository root.
2. Run `plot_T` (or `plot_convergence`). Settings such as antennas, SNR, number of frames and Monte Carlo runs are at the top of each script.

If you use this code or any modified part of it in a publication, please cite the paper below. Contact: evlachos@athenarc.gr.

## Citation

```bibtex
@inproceedings{alexandropoulos2020wideband,
  author    = {Alexandropoulos, George C. and Vlachos, Evangelos and Thompson, J.},
  title     = {Wideband Channel Tracking for Millimeter Wave Massive {MIMO} Systems with Hybrid Beamforming Reception},
  booktitle = {ICASSP 2020 - 2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2020},
  doi       = {10.1109/ICASSP40776.2020.9053440}
}
```

## License

MIT, see `LICENSE`.

More: https://vlachos.science
