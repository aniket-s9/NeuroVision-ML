#!/usr/bin/env bash
set -e

# Change directory to project root
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "Creating virtual environment 'venv'..."
    python3 -m venv venv
    echo "Installing requirements..."
    ./venv/bin/pip install --upgrade pip
    ./venv/bin/pip install -r requirements.txt
fi

echo "Running EEG Eye State ML Pipeline..."
./venv/bin/python main.py "$@"
