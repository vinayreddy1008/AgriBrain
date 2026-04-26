#!/bin/bash

echo "Starting AgriBrain..."

# Use conda environment if available
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate agri_nlp
    python agribrain_nlp_core.py
    exit
fi

# Check python3 exists
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 not found."
    echo "Please install Python 3.10 or newer."
    exit 1
fi

# Check version
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')

case $PYVER in
    3.10|3.11|3.12)
        ;;
    *)
        echo "Detected Python $PYVER"
        echo "Python 3.10 or newer is required."
        exit 1
        ;;
esac

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python agribrain_nlp_core.py
