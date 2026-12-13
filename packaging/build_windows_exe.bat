@echo off
chcp 65001 >nul
echo === OM Cross-Section Analyzer Windows Offline Build ===
cd /d "%~dp0\.."

where pyinstaller >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] PyInstaller가 설치되어 있지 않습니다.
    echo 먼저 실행: pip install pyinstaller
    pause
    exit /b 1
)

pyinstaller packaging\om_analyzer_win.spec --noconfirm --clean
if %errorlevel% neq 0 (
    echo [ERROR] 빌드 실패.
    pause
    exit /b 1
)

copy /Y calibration_presets.json dist\OM_CrossSection_Analyzer\calibration_presets.json >nul
echo.
echo [SUCCESS] 빌드 완료: dist\OM_CrossSection_Analyzer\OM_CrossSection_Analyzer.exe
echo 사내 오프라인 배포 시 dist\OM_CrossSection_Analyzer 폴더 전체를 ZIP으로 압축해 배포하세요.
pause
