@echo off
REM PreMarketML Launcher - Windows

REM Activate virtual environment if it exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

REM Run the Streamlit app
echo Starting PreMarketML...
echo Open http://localhost:5000 in your browser
echo.
streamlit run app.py --server.port 5000 --server.headless true
