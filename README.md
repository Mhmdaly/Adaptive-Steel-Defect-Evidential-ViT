# Adaptive Local–Global Representation Learning with Evidential Uncertainty for Robust Cross-Domain Steel Defect Recognition

Clean PyTorch implementation for **Adaptive Local–Global Representation Learning with Evidential Uncertainty for Robust Cross-Domain Steel Defect Recognition** (`PONE-D-26-46630`).

## Structure

```text
steel_defect_ced_vit_clean/
├── LICENSE
├── model.py
├── train.py
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
pip install -r requirements.txt
python train.py --data_dir /path/to/dataset --num_classes 6 --epochs 20 --batch_size 16 --lr 3e-4 --reg_weight 0.01 --seeds 42
```

## License

MIT License (`LICENSE`).
