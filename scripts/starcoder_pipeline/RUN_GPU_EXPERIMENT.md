# RTX PRO 6000 experiment sequence

1. Download the clean Parquet dataset from Aliyun Drive.
2. Download `sapientinc/HRM-Text-1B` with `hf download`.
3. Run `prepare_hrm_code_data.py` with the checkpoint tokenizer.
4. Run `verify_hrm_data.py` and the PyTorch SDPA `check_gpu.py`.
5. Launch a one-step job with `max_steps=1`.
6. Launch a ten-step job with `max_steps=10`.
7. If both succeed, launch the complete epoch without `max_steps`.
8. Convert `--split validation` separately and run the aggregate evaluator for
   the base and trained checkpoints.

The 100M corpus is an engineering experiment, not a final benchmark-quality
training set. It has not undergone full benchmark decontamination. The observed
pilot contained 151,642,367 exact tokens because all accepted training samples
were retained; use `--target-tokens 100000000` for an exact 100M cap.
