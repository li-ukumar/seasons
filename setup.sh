#!/usr/bin/env bash
# setup.sh — Full SeasonShift setup: install deps, prepare data, train model, seed Arize logs.
# Usage:
#   ./setup.sh              # requires data/train.csv + data/store.csv already present
#   ./setup.sh --download   # downloads Rossmann data via kaggle CLI (needs ~/.kaggle/kaggle.json)

set -e
cd "$(dirname "$0")"

echo "=== SeasonShift Setup ==="

# 1. Python deps
echo "[1/5] Installing Python dependencies..."
pip3 install -r requirements.txt -q

# 2. Prepare data
echo "[2/5] Preparing dataset..."
if [ "$1" == "--download" ]; then
  python3 prepare_data.py --download
else
  python3 prepare_data.py
fi

# 3. Train model
echo "[3/5] Training LightGBM model..."
python3 model.py

# 4. Seed Arize / local feature-performance store
echo "[4/5] Seeding Arize performance logs..."
python3 arize_logging.py

# 5. Run initial agent pass
echo "[5/5] Running initial agent simulation..."
python3 agent.py

echo ""
echo "=== Setup complete ==="
echo ""
echo "Start the backend:  python3 server.py"
echo "Start the UI:       cd ui && npm install && npm run dev"
echo "Open:               http://localhost:3000"
