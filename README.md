# Selective Information Forgetting: Evaluation Metrics and Verification Framework

[![CI](https://github.com/snumprlab/selective-forgetting-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/snumprlab/selective-forgetting-eval/actions/workflows/ci.yml)

This framework checks whether a model has truly forgotten selected training data (machine unlearning), not just stopped showing it in its outputs.

It is built on the Information Difference Index (IDI) from:

> **An Information Theoretic Evaluation Metric for Strong Unlearning**, AAAI 2026, arXiv v3.
> https://arxiv.org/html/2405.17878v3

This is an unofficial implementation, written from scratch. It is not the authors' code.

## Why a verification framework

Output-based ("black-box") metrics such as forget accuracy or membership inference can be fooled. A model can change only its final layer, output the right answers, and still keep the forgotten information in its internal features. The paper shows that this information can be recovered by retraining the head on a few samples.

This framework therefore measures forgetting at three levels and checks that the measurements are reliable:

1. **Black-box metrics**: does the model behave like a model that never saw the forget set?
2. **White-box metric (IDI)**: how much information about the forget set remains in the intermediate features?
3. **Recovery probe**: can the forgotten classes be restored by retraining only the head?
4. **Verification checks**: is this evaluation trustworthy for this setup? Do known control models get the expected scores?

Every metric compares the evaluated model with two reference models:

- **Original**: trained on all data D = D_f ∪ D_r.
- **Retrain**: trained from scratch on the retain set D_r only. This is the gold standard for exact forgetting.

## Evaluation metrics

| Metric | Level | Definition | Target |
|---|---|---|---|
| UA | black-box | 1 − Acc(D_f), % | Retrain's value |
| RA | black-box | Acc(D_r), % | Retrain's value |
| TA | black-box | Test accuracy, %. For class-wise forgetting, excludes the forgotten classes | Retrain's value |
| TA_forget | black-box | Test accuracy on the forgotten classes, % | Retrain's value (≈ 0) |
| MIA_confidence / MIA_entropy / MIA_m_entropy | black-box | % of D_f labelled "member" by a threshold attack fit on D_r (members) vs. test (non-members) | Retrain's value |
| JSD_forget / JSD_test | black-box | Mean Jensen–Shannon divergence (nats) from Retrain's output distribution | 0 |
| RTE | cost | Wall-clock minutes for the unlearning run | lower |
| **IDI** | white-box | Σ_ℓ [I(Z_ℓ^u; Y) − I(Z_ℓ^r; Y)] / Σ_ℓ [I(Z_ℓ^o; Y) − I(Z_ℓ^r; Y)] (paper Eq. 9) | 0 |
| recovery_TA_forget | probe | Accuracy on the forgotten test classes after training a new head on 2% of D with the encoder frozen (paper Fig. 3) | Retrain's value |

How to read IDI: 0 means the model is as informative as Retrain, 1 means as informative as Original, and a negative value means over-unlearning. Y is the binary forget-membership label. The mutual information I(Z_ℓ; Y) is estimated with the InfoNCE lower bound over the last *n* encoder blocks (*n* = 2 for ResNet-18). Each block uses its own critic: a randomly initialised copy of the remaining network, plus a trainable embedding for each label. IDI is reported as mean ± std over several critic seeds.

`gap_to_retrain` gives |metric − Retrain| for UA, RA, TA and MIA_confidence, plus their average, which is how the paper reports results.

## Verification checks

These checks judge whether the evaluation itself can be trusted. Their thresholds are heuristics chosen for this implementation; they are not from the paper.

| Check | Passes when | If it fails |
|---|---|---|
| `black_box_forgetting_signal` | Retrain's UA is more than 1 point above Original's | The forget request has no measurable effect, so the metrics cannot separate methods |
| `mia_attack_informative` | The attack's balanced accuracy on its fitting data is ≥ 0.55 for Original | MIA values carry no signal |
| `idi_denominator_positive` | ID(Original) > 0 in every critic run | IDI is undefined or sign-flipped |
| `idi_denominator_above_noise` | mean ID(Original) > 2 × its std across critic runs | Differences in IDI are within estimator noise |
| `control_head_only_passes_black_box` | The head-only control's UA is within 5 points of Retrain's | — (shows that black-box metrics can be fooled) |
| `control_head_only_caught_by_idi` | The head-only control's IDI is > 0.5 | IDI fails to detect shallow unlearning in this setup |
| `control_random_init_idi_negative` | An untrained model's IDI is < 0 | — (a reminder to read IDI together with RA/TA) |

Control models (`--controls`):

- `head_only`: Original's encoder with a new head trained on D_r. This is a shallow-unlearning control similar in spirit to the paper's head-distillation baseline, though not the same procedure.
- `random_init`: an untrained network.

## Forgetting scenarios

- Class-wise forgetting of one or several classes: `--forget-class 0` or `--forget-class 0 3`.
- Random-data forgetting: `--random-forget-per-class 500`. The split is fixed by `--seed`, and the forget indices are saved in `metrics.json`.

## Usage

```bash
pip install -r requirements.txt

# Pipeline check on random data (results are not meaningful)
python evaluate.py --smoke --cola --controls

# Evaluate your own unlearned model, together with COLA and the control models
python evaluate.py --data data --device cuda --forget-class 0 \
  --original outputs/cifar10/original.pt --retrain outputs/cifar10/retrain.pt \
  --unlearned mymethod=path/to/unlearned.pt --cola --controls --output outputs/eval

# Random-data forgetting
python evaluate.py --data data --device cuda --random-forget-per-class 500 \
  --original original.pt --retrain retrain_random.pt --unlearned mymethod=unlearned.pt
```

If `--original` or `--retrain` is omitted, that model is trained in the run (300 epochs by default). A loaded Retrain checkpoint must have been trained on the same split. `--unlearned` can be repeated. Checkpoints are state dictionaries for `model.Network` and are loaded with `weights_only=True`.

The run prints a summary table and the check results, and writes everything to `<output>/metrics.json`: per-layer MI curves, IDI per run, black-box metrics, gaps, recovery, RTE, checks and the full configuration.

### Several seeds and interrupted runs

```bash
SEEDS="0 1 2 3 4" OUT=outputs/cifar10 scripts/run_seeds.sh \
  --data data --device cuda --forget-class 0 --cola --controls
```

This trains and evaluates every seed, then writes the mean ± std over seeds to `summary.md` and `summary.json`. It also counts how many seeds passed each verification check. `aggregate.py` does the last step on its own and refuses to combine runs with different settings.

If the run is interrupted, run the same command again. Finished seeds are skipped, and Original/Retrain training continues from its last completed epoch. For a single run, add `--resume` to `evaluate.py` or `experiment.py`. Only Original/Retrain training is resumable; later phases start over. RTE is left empty for a model whose training was resumed.

The seeds are only independent if each one trains its own Original and Retrain, so do not pass `--original` or `--retrain` here.

### Plots

```bash
pip install matplotlib
python plot_results.py outputs/eval/metrics.json
```

This writes `idi.png` (IDI per model) and `mi.png` (mutual information per model and block) next to `metrics.json`. Markers show the mean and bars the standard deviation over critic seeds.

### Main options

| Option | Default | Purpose |
|---|---|---|
| `--idi-layers` | 2 | Number of final encoder blocks used for IDI |
| `--critic-epochs` | 10 | Training epochs for each MI critic |
| `--critic-repeats` | 3 | Independent critic seeds, used for IDI mean/std and the noise check |
| `--idi-retain-fraction` | 1.0 | Fraction of D_r given to the critics (the paper reports a 4–5× speed-up with 0.1) |
| `--idi-holdout` | 0 | Fraction of the critic data held out for measuring MI. With 0, MI is measured on the critic's own training data, where an overfitted critic inflates it |
| `--recovery-fraction`, `--recovery-epochs` | 0.02, 30 | Settings for the head-recovery probe |
| `--skip-recovery` | off | Skip the recovery probe |

Cost grows with (number of models) × (IDI layers) × (critic repeats). For quicker runs, use `--critic-repeats 1` or `--idi-retain-fraction 0.1`.

## Reference unlearning method: COLA

`experiment.py` reproduces the paper's single-class experiment on CIFAR-10. It trains Original and Retrain, runs COLA (Collapse-and-Align, Algorithm 1) and reports IDI:

```bash
python experiment.py --smoke
python experiment.py --download --data data --device cuda --forget-class 0 --output outputs/cifar10
```

COLA has two stages. The collapse stage trains the encoder with a supervised contrastive loss on retain samples. The align stage resets the head and fine-tunes all weights with cross-entropy on the retain set. Only class-wise COLA is implemented; COLA+ for random-data forgetting is not.

## Baseline unlearning methods

`--methods` runs simple baselines from `unlearning.py`, times them and evaluates them next to your model:

```bash
python evaluate.py --data data --device cuda --forget-class 0 \
  --original original.pt --retrain retrain.pt --methods ft rl ga l1 --cola --controls
```

| Name | Method | Data used |
|---|---|---|
| `ft` | Fine-tuning on the retain set | D_r |
| `rl` | Random wrong labels on the forget set, then repair on the retain set, every epoch | D_f, D_r |
| `ga` | Gradient ascent on the forget set | D_f |
| `l1` | Fine-tuning with an L1 penalty that decays linearly to zero | D_r |

The default hyperparameters are generic starting points, not the paper's tuned values. Tune them before comparing methods. `--method-epochs` and `--method-lr` override the defaults for every selected method.

## Files

| File | Contents |
|---|---|
| `evaluation.py` | Forgetting scenarios, black-box metrics, MIA, JSD, IDI estimation, recovery probe, control models, verification checks |
| `evaluate.py` | Evaluation command-line tool |
| `model.py` | CIFAR ResNet-18 (`Network`), COLA, InfoNCE critic, IDI ratio |
| `unlearning.py` | Baseline unlearning methods: FT, RL, GA, l1-sparse |
| `plot_results.py` | IDI and mutual information plots from `metrics.json` |
| `tests/` | Unit and end-to-end tests |
| `aggregate.py`, `scripts/run_seeds.sh` | Multi-seed runs and mean ± std tables |
| `experiment.py` | Original/Retrain/COLA training and IDI on CIFAR-10 |

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use small random data and run on CPU in seconds. GitHub Actions runs them, plus smoke runs of both scripts, on every push to `main` and every pull request.

## Scope and assumptions

This is runnable research code. It does not reproduce the paper's numbers.

- **Model**: CIFAR ResNet-18 with a 3×3 stride-1 stem and no max-pooling, for CIFAR-10 (10 classes).
- **Training settings**: Original/Retrain use SGD with lr 0.1, momentum 0.9, weight decay 5e-4, a cosine schedule, 300 epochs and batch size 128. COLA uses Adam with batch size 64, collapse lr 2e-4 and align lr 5e-6, for 10 + 10 epochs.
- **Choices the paper does not fully specify**:
  - SupCon temperature 0.07, with normalised features.
  - Critic: 128-dimensional embedding, Adam, learning rates 2e-5 (features) and 5e-4 (labels), 10 epochs.
  - The critics are trained on the non-augmented training set at its natural forget/retain ratio. By default MI is measured on the same data; `--idi-holdout` measures it on held-out samples instead. Do not compare IDI values obtained with different settings.
  - MI values are finite-batch lower bounds, not certified estimates, so report several seeds before interpreting small IDI differences.
- **Measurement details**: MIA uses single-threshold attacks, not necessarily the paper's exact attack. U-LiRA and white-box MIA are not implemented. Random-data forgetting uses the binary forget indicator as Y. Head-recovery probe settings (Adam, lr 1e-3, 30 epochs) are not given in the paper.
- **Test accuracy**: TA excludes the forgotten classes, following the paper's tables. `experiment.py` also reports `TA_all_classes`, which includes them.

## Citation

If you use IDI or COLA, cite the original paper:

```bibtex
@misc{jeon2025informationtheoreticevaluationmetric,
      title={An Information Theoretic Evaluation Metric For Strong Unlearning},
      author={Dongjae Jeon and Wonje Jeung and Taeheon Kim and Albert No and Jonghyun Choi},
      year={2025},
      eprint={2405.17878},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2405.17878},
}
```

## License

This code is released under the [MIT License](LICENSE). The IDI metric and COLA method are from the paper cited above.
