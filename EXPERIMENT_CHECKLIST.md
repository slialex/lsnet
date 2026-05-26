# LSNet Ablation Checklist

## 0. Environment

- [ ] Activate the matching environment.

```bash
conda activate lsnet2
```

- [ ] Verify core dependencies.

```bash
python -c "import torch, timm, triton; print(torch.__version__, timm.__version__, triton.__version__)"
```

- [ ] Use the same GPU model, CUDA stack, batch size, seed, dataset split, and input size for all runs.

## 1. Dataset

- [ ] Prefer ImageNet-100 for LSNet ablations when possible.
- [ ] Expected ImageNet-100 layout:

```text
/path/to/imagenet100/
  train/
    class_000/
    class_001/
  val/
    class_000/
    class_001/
```

- [ ] If using CIFAR-100, keep `--input-size 224` for compatibility with LSNet-T's default resolution assumptions.

## 2. Model Variants

| Run | Model name | Attention | Rep branch |
| --- | --- | --- | --- |
| Baseline | `lsnet_t` | SqueezeExcite | original 3x3 + 1x1 |
| +CA | `lsnet_t_ca` | Coordinate Attention | original 3x3 + 1x1 |
| +Rep | `lsnet_t_rep` | SqueezeExcite | enhanced 5x5 + 3x3 + 1x1 |
| +CA+Rep | `lsnet_t_ca_rep` | Coordinate Attention | enhanced 5x5 + 3x3 + 1x1 |

## 3. Fuse Sanity Check

- [ ] Verify RepVGGDW and RepVGGDW_Enhanced fusion before running experiments.

```bash
python verify_rep_fuse.py --device cuda --atol 1e-5
```

- [ ] Pass criterion: `max_diff < 1e-5`.

## 4. Training

Set these once:

```bash
DATA=/path/to/imagenet100
EPOCHS=100
BATCH=128
SEED=0
```

Baseline:

```bash
WANDB_MODE=offline python main.py \
  --model lsnet_t \
  --data-set IMNET \
  --data-path "$DATA" \
  --input-size 224 \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --seed "$SEED" \
  --output_dir outputs/baseline \
  --dist-eval
```

+CA:

```bash
WANDB_MODE=offline python main.py \
  --model lsnet_t_ca \
  --data-set IMNET \
  --data-path "$DATA" \
  --input-size 224 \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --seed "$SEED" \
  --output_dir outputs/ca \
  --dist-eval
```

+Rep:

```bash
WANDB_MODE=offline python main.py \
  --model lsnet_t_rep \
  --data-set IMNET \
  --data-path "$DATA" \
  --input-size 224 \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --seed "$SEED" \
  --output_dir outputs/rep \
  --dist-eval
```

+CA+Rep:

```bash
WANDB_MODE=offline python main.py \
  --model lsnet_t_ca_rep \
  --data-set IMNET \
  --data-path "$DATA" \
  --input-size 224 \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --seed "$SEED" \
  --output_dir outputs/ca_rep \
  --dist-eval
```

## 5. Evaluation

- [ ] Evaluate `checkpoint_best.pth` for each run.

```bash
python main.py --eval --model lsnet_t --resume /path/to/baseline/checkpoint_best.pth --data-set IMNET --data-path "$DATA"
python main.py --eval --model lsnet_t_ca --resume /path/to/ca/checkpoint_best.pth --data-set IMNET --data-path "$DATA"
python main.py --eval --model lsnet_t_rep --resume /path/to/rep/checkpoint_best.pth --data-set IMNET --data-path "$DATA"
python main.py --eval --model lsnet_t_ca_rep --resume /path/to/ca_rep/checkpoint_best.pth --data-set IMNET --data-path "$DATA"
```

## 6. FLOPs, Params, Throughput

FLOPs and params:

```bash
python flops.py --model lsnet_t --resolution 224
python flops.py --model lsnet_t_ca --resolution 224
python flops.py --model lsnet_t_rep --resolution 224
python flops.py --model lsnet_t_ca_rep --resolution 224
```

Throughput:

```bash
python speed.py --model lsnet_t --batch-size 2048 --resolution 224 --device 0
python speed.py --model lsnet_t_ca --batch-size 2048 --resolution 224 --device 0
python speed.py --model lsnet_t_rep --batch-size 2048 --resolution 224 --device 0
python speed.py --model lsnet_t_ca_rep --batch-size 2048 --resolution 224 --device 0
```

## 7. Result Table

| Run | Model | Top-1 | Top-5 | Params(M) | FLOPs(G) | Throughput(img/s) | Delta Top-1 | Delta FLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | `lsnet_t` | | | | | | 0 | 0 |
| +CA | `lsnet_t_ca` | | | | | | | |
| +Rep | `lsnet_t_rep` | | | | | | | |
| +CA+Rep | `lsnet_t_ca_rep` | | | | | | | |

## 8. Report Artifacts

- [ ] Training loss curve.
- [ ] Validation Top-1 curve.
- [ ] FLOPs-Top1 scatter plot.
- [ ] Throughput-Top1 scatter plot.
- [ ] GradCAM comparison: Baseline, +CA, +Rep, +CA+Rep.
- [ ] Method section: motivation, module design, re-parameterization details.
- [ ] Analysis section: accuracy gain, cost change, throughput change, failure cases.
