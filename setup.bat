@echo off
setlocal

echo Creating virtual environment...
py -3.12 -m venv .venv

echo Installing dependencies...
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo Creating folders...
if not exist sample_documents mkdir sample_documents
if not exist storage mkdir storage
if not exist logs mkdir logs

if not exist .env (
    copy .env.example .env
    echo Created .env from .env.example. Add your MISTRAL_API_KEY before running the app.
) else (
    echo .env already exists.
)

findstr /R "^MISTRAL_API_KEY=$" .env >nul
if %errorlevel%==0 (
    echo Configuration warning: MISTRAL_API_KEY is empty in .env.
) else (
    echo Configuration check complete.
)

echo Setup complete.
echo Run CLI: python app.py
echo Run Streamlit: streamlit run app.py
