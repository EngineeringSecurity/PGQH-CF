# 1. Create a shared split manifest and generate BERT probability features
python BERT.py \
  --model-path "${BERT_MODEL_DIR}" \
  --input-dir "${TEXT_DIR}" \
  --output-dir ./bert_twitter16txt_npy

# 2. Load the same split manifest
PGRESNET_SEED=42 PGRESNET_SPLIT_SEED=43 \
python PG-ResNet-18.py \
  --text-dir "${TEXT_DIR}" \
  --image-dir "${IMAGE_DIR}" \
  --save-dir ./PG-ResNet-18_twitter16 \
  --bert-model-path "${BERT_MODEL_DIR}"

# 3. Load the same split manifest
python PVBF-QHN-Branch.py \
  --prob-dir ./bert_twitter16txt_npy \
  --save-dir ./PVBF-QHN_twitter16 \
  --feature-dir ./PVBF-QHN_twitter16/quantum_features \
  --seed 42 \
  --split-seed 43 \
  --n-qubits 6 \
  --n-blocks 2

# 4. Load the same split manifest
BGRN_SEED=42 BGRN_SPLIT_SEED=43 \
python PGQH-CF.py \
  --data-dir "${TEXT_DIR}" \
  --image-dir "${IMAGE_DIR}" \
  --prob-dir ./bert_twitter16txt_npy \
  --resnet-checkpoint ./PG-ResNet-18_twitter16/best_model.pth \
  --pvbf-checkpoint ./PVBF-QHN_twitter16/best_model.pt \
  --pvbf-config ./PVBF-QHN_twitter16/run_config.json \
  --save-dir ./PGQH-CF_twitter16


Notes:

- Environment: Python 3.9+, PyTorch and torchvision (a CUDA GPU is recommended for step 1), transformers, scikit-learn, pandas, numpy, Pillow, tqdm, joblib and PennyLane. The quantum circuits are simulated with qml.device("default.qubit"), so steps 3 and 4 also run on CPU.
 
