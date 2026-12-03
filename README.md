# Paired Response Learning (PRL)

Code and detector weights for **Learning from Controlled Signal Responses for Infrared Small-Target Test-Time Adaptation**. PRL learns an online proposal acceptance rule from the change in frozen infrared features after adding a localized signal to a reference patch.

## Installation

Use Python 3.11. Install a PyTorch build suitable for your hardware, then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/setup_upstream.py
python scripts/download_weights.py
```

Download the official epoch-399 InfMAE checkpoint named `InfMAE.pth` into `weights/`. The evaluation checks the SHA-256 fingerprint before loading. Two MSHNet source models use official weights from the MSHNet checkout. See [InfMAE](https://github.com/liufangcen/InfMAE) and [MSHNet](https://github.com/ying-fu/MSHNet).

## Reproduce the benchmark

Place the original NUAA-SIRST, NUDT-SIRST and IRSTD-1K image and mask directories under a common dataset root. The paths, file hashes and frame order are in `configs/frames.json`. Run a short test or all 24 transfers.

```sh
python reproduce.py --task acm_nudt_to_nuaa --data /path/to/datasets --verify-images --limit 2
python reproduce.py --data /path/to/datasets --device cuda:0 --output outputs/main24.csv
```

The runner processes each stream in order, starts each task with a fresh readout and computes metrics after prediction. Each CSV row records the architecture, source and target via the chain name, method, frame count and six metrics. Average complete task rows equally to recover the paper aggregation. Raw Pd, IoU, nIoU and hIoU are fractions; multiply Fa by one million for the paper units. The frozen comparison values, including other methods, are in `reference/main24.csv`.

## Weights and source training

The release contains ten author-trained source detectors for the 24-task comparison, six ACM models for the SIRST-V2 sky/water holdouts and nine ACM models for size transfer. Files contain inference tensors. `configs/weights.json` records the published asset hash and the original training-checkpoint hash. The remaining two main benchmark models come from the upstream MSHNet repository. InfMAE and upstream datasets and models retain their upstream terms.

The source-training implementations are in `exp/istd_benchmark/train_acm_n1_v3.py` and `train_source24_completion.py`. After setting up BasicIRSTD, run `python -m exp.istd_benchmark.train_acm_n1_v3 --help` for the validation-based training entry point. Some historical DNA-Net training records are incomplete. The released detector weights and ordered manifests specify the evaluated models and inputs.

## License

The MIT license covers the original code and author-trained detector tensors in this release. Upstream implementations, datasets and third-party checkpoints are distributed by their respective authors.
