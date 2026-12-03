# Paired Response Learning (PRL)

Research code and detector weights for **Learning from Controlled Signal Responses for Infrared Small-Target Test-Time Adaptation**. PRL learns which proposals to accept by measuring how a frozen infrared encoder responds to controlled changes in image patches.

[Download the 25 author-trained checkpoints](https://github.com/fu-li-ck/PRL/releases/tag/v1.0)

## Quick start

Use Python 3.11 and a PyTorch build suitable for your CPU or GPU. Run commands from the root of the checkout.

```sh
git clone --single-branch --branch main https://github.com/fu-li-ck/PRL.git
cd PRL
python -m pip install -r requirements.txt
python scripts/setup_upstream.py
python scripts/download_weights.py acm_nudt
```

Download the epoch-399 InfMAE model from the authors, name the file `weights/InfMAE.pth`, and place the original datasets under a common directory. For the example below the input folders are `datasets/NUAA-SIRST/images` and `datasets/NUAA-SIRST/masks`. The runner verifies the encoder and detector SHA-256 before inference. [Official InfMAE checkpoint](https://pan.baidu.com/s/1xofov5UWARRPVHB6586E2w?pwd=Apth)

```sh
python reproduce.py --task acm_nudt_to_nuaa --data /path/to/datasets --verify-images --limit 2
```

## Reproduce the main comparison

Download all author weights with `python scripts/download_weights.py`. For the two official MSHNet source models, download the original weights and place them at the paths specified for `msh_nudt` and `msh_irstd` in `configs/weights.json`. The KTB experiment uses the PIN-DGA authors' checkpoints, listed in the same manifest. [MSHNet models](https://github.com/ying-fu/MSHNet#results) · [PIN-DGA](https://github.com/jzchenriver/PIN-DGA)

```sh
python reproduce.py --data /path/to/datasets --verify-images --device cuda:0 --output outputs/main24.csv
python scripts/compare_results.py outputs/main24.csv
for method in tent sar cotta_acdc_batchstats grata_aaai2025_port sfret_iccv2025_port dga_current_batch
do
  python reproduce.py --method "$method" --data /path/to/datasets --device cuda:0
done
```

The default run evaluates the source detector, frame BN and PRL for four architectures across six transfers. Each task starts with a fresh adaptation state. Annotations enter metric evaluation after prediction. The CSV reports Pd, IoU, nIoU and hIoU as fractions, Fa as a fraction of pixels and FT as a count per frame. Multiply Fa by one million and average complete task rows equally for the main table. The benchmark frame orders and file hashes are in `configs/frames.json`. The historical per-task results available for comparison are in `reference/main24.csv`.

Three offline references have a separate CUDA training entry point. They use the disjoint unlabeled target training split before evaluating the final model. Run each command for the desired task and method. Use `--prepare-only` to check all required input files on CPU or `--smoke` for a short CUDA run.

```sh
python reproduce_offline.py --task acm_nudt_to_nuaa --method ccrc --data /path/to/datasets
python reproduce_offline.py --task acm_nudt_to_nuaa --method snd --data /path/to/datasets
python reproduce_offline.py --task acm_nudt_to_nuaa --method irstd_sfda --data /path/to/datasets
```

## Ablations and external streams

```sh
python reproduce.py --data /path/to/datasets --device cuda:0 --ablations --branches --detector-features --curves outputs/curves --output outputs/ablations.csv
python reproduce.py --data /path/to/datasets --device cuda:0 --probes --output outputs/probes.csv
python reproduce.py --suite irdst --list-tasks
python reproduce.py --suite irdst --data /path/to/data --device cuda:0
```

| Experiment | Switch or suite |
| --- | --- |
| Union coverage, shuffled pairs, covariance terms, mean template, background matched filter and regularized LDA | `--ablations` |
| Source-only and frame-only proposals, each with independent references and a fresh FIFO | `--branches` |
| Frozen detector-head features in place of InfMAE | `--detector-features` |
| Online Gaussian, Airy and finite-disk controlled probes | `--probes` |
| Exact component-score sweeps and matched-Pd comparisons for shared proposals | `--curves DIRECTORY` |
| Frame streams and cross-dataset transfer | `--suite irdst`, `sea`, `mwirstd`, `irst640`, `ktb` |
| Continual scene orders, SIRST-V2 held-out scenes, NUDT target-size and mixed-size transfer | `--suite continual`, `sirstv2`, `size` |

Use `--suite NAME --list-tasks` to see each task's frame count and first image path relative to `--data`. The compressed manifests in `configs/suites/` specify ordered frames, mask thresholds and weights. Each task is one state lifetime. For a continual task the FIFO persists across the scene switches in that order. The curve output includes the full attained operating points and matched comparisons anchored at the default PRL Pd. A match uses the lowest common attainable Pd at or above the anchor, then minimum FT and Fa at that Pd.

### Independent discriminant direction

Run the response-direction diagnostic on a main task with the following command. The first 96 frames define an offline GT-overlap discriminant. At six later states the script freezes paired and within-frame, within-sampling-group shuffled directions, then scores the following eight frames. The JSON includes alignments, per-candidate scores and future-window AUROC. Only this offline diagnostic uses labels to define the reference direction.

```sh
python diagnose_geometry.py --task acm_nudt_to_nuaa --data /path/to/datasets --device cuda:0
```

## Author weights and training

The repository distributes 25 inference checkpoints. Ten are main-benchmark source models, six are ACM models trained for sky/water holdouts and nine are ACM models trained on small, medium or large targets. The manifest records the SHA-256 of both the distributed tensors and the original training checkpoint. The downloader verifies the assembled file before placing it in `weights/`.

```sh
python scripts/prepare_source_splits.py
python -m exp.istd_benchmark.train_acm_n1_v3 --help
python -m exp.istd_benchmark.train_source24_completion --help
python train_transfer.py --domain sky --seed 42 --data /path/to/open-sirst-v2
python train_transfer.py --domain small --seed 42 --data /path/to/NUDT-SIRST
```

The exact source train/validation IDs and available source recipes are in `configs/training/`. Two historical DNA-Net checkpoints have incomplete training records. Their inference weights are included. For size transfer the paper uses seeds 42, 2027 and 3407. For scene transfer the seeds are 42, 43 and 44.

## Verification

A full CPU run using the distributed ACM tensors and all 213 NUAA-SIRST frames reproduced the archived PRL Pd, Fa and FT. IoU was 60.1492% versus 60.1376% in the archive. nIoU and hIoU also differed by less than 0.017 percentage points. The cause of these small pixel-level differences has not been established. The same task reproduced the independent diagnostic direction AUROC of 0.998174. One-frame smoke tests passed for all 24 main tasks and for one task in each of the eight external suites. The six online baseline ports and shared-feature controls also ran on real images. A separate test downloaded the ACM weight through the public endpoint and ran inference with image and mask hash verification. Full reruns of every protocol and GPU retraining of the offline references were outside this release check.

## License

The MIT license covers the original project code and author-trained weights. Upstream implementations, datasets and third-party checkpoints remain subject to their authors' terms. Obtain the original datasets and third-party weights from their distributors.
