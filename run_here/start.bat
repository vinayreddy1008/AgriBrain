@echo off
echo Starting AgriBrain...
python -m venv venv
call venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python agribrain_nlp_core.py
pause
