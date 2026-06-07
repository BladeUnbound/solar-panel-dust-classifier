#!/usr/bin/env bash
# Creates a virtual environment and installs all dependencies.
# Run once before using the project:
#   bash setup_env.sh
#   source .venv/bin/activate

set -e

VENV_DIR=".venv"
PYTHON=$(command -v python3 || command -v python)

if [ -z "$PYTHON" ]; then
  echo "ERROR: Python 3 not found. Install Python 3.9+ and try again."
  exit 1
fi

echo "Using Python: $($PYTHON --version)"
echo "Creating virtual environment at $VENV_DIR ..."
$PYTHON -m venv "$VENV_DIR"

echo "Activating and upgrading pip ..."
"$VENV_DIR/bin/pip" install --upgrade pip --quiet

echo "Installing dependencies from requirements.txt ..."
"$VENV_DIR/bin/pip" install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Activate the environment:"
echo "       source $VENV_DIR/bin/activate"
echo "  2. Download the dataset:"
echo "       python download_data.py"
echo "  3. Train the model:"
echo "       python train.py"
echo "  4. Evaluate:"
echo "       python evaluate.py"
echo "  5. Run inference:"
echo "       python inference.py --image /path/to/panel.jpg"
