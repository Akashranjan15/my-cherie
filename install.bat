@echo off
echo ==========================================================
echo Installing Cherie: Autonomous Software Engineering Agent
echo ==========================================================

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your PATH.
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/3] Installing dependencies (rich, pillow)...
pip install -r "%~dp0requirements.txt"

echo [2/3] Setting up Cherie executable...
set "INSTALL_DIR=%USERPROFILE%\.local\bin"
if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
copy /Y "%~dp0cherie" "%INSTALL_DIR%\cherie" >nul

rem Create cherie.bat wrapper for Windows cmd
(
echo @echo off
echo python "%INSTALL_DIR%\cherie" %%*
) > "%INSTALL_DIR%\cherie.bat"

echo [3/3] Checking user PATH...
echo %PATH% | findstr /I /C:"%INSTALL_DIR%" >nul
if %errorlevel% neq 0 (
    echo Note: To run 'cherie' from anywhere, add this to your System PATH:
    echo %INSTALL_DIR%
)

echo.
echo ==========================================================
echo [SUCCESS] Cherie installed successfully!
echo Run 'cherie' in Command Prompt or PowerShell.
echo ==========================================================
pause

