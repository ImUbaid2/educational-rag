#!/usr/bin/env bash
set -euo pipefail

echo "Creating virtual environment..."
if ! command -v python3.12 >/dev/null 2>&1; then
  echo "Python 3.12 is required. Install Python 3.12, then run this script again."
  exit 1
fi

python3.12 -m venv .venv

echo "Installing dependencies..."
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "Creating folders..."
mkdir -p sample_documents storage logs

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add your MISTRAL_API_KEY before running the app."
else
  echo ".env already exists."
fi

if grep -q "^MISTRAL_API_KEY=$" .env; then
  echo "Configuration warning: MISTRAL_API_KEY is empty in .env."
else
  echo "Configuration check complete."
fi

echo "Setup complete."
echo "Run CLI: python app.py"
echo "Run Streamlit: streamlit run app.py"
