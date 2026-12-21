# TODR

Task-Oriented Discriminative Representation for Incomplete Multi-View Multi-Label Learning with Clinical Applications

Run all three Corel5k splits with Python 3.12.

```bash
python -m pip install -r requirements.txt
python train.py
```

Training uses CUDA when available. To select a device, pass `--device cpu` or `--device cuda:0`.
