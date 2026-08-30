@echo off
REM ===========================================================================
REM  Build the thesis PDF.
REM
REM  Usage:  double-click, or run  build.bat  from this folder.
REM
REM  Runs pdflatex twice so the table of contents, list of figures, list of
REM  tables and all cross-references resolve. No bibtex/biber run is needed --
REM  the bibliography is a manual thebibliography environment.
REM ===========================================================================

setlocal
cd /d "%~dp0"

where pdflatex >nul 2>&1
if errorlevel 1 (
  echo.
  echo   ERROR: pdflatex was not found on your PATH.
  echo.
  echo   Install MiKTeX ^(recommended on Windows^):
  echo       winget install --id MiKTeX.MiKTeX
  echo   then close and reopen this window so PATH is refreshed.
  echo.
  echo   Or upload this folder to https://www.overleaf.com and compile there.
  echo.
  pause
  exit /b 1
)

echo.
echo === Pass 1 of 2 =========================================================
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 goto :failed

echo.
echo === Pass 2 of 2 =========================================================
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 goto :failed

echo.
echo =========================================================================
echo   SUCCESS - main.pdf created in this folder.
echo =========================================================================
echo.
echo   Reminder before submitting:
echo     - search the PDF for "FIGURE TO BE INSERTED" - it must find nothing
echo     - verify every reference in Zotero ^(see 99_references.tex, %% CHECK^)
echo.
if exist main.pdf start "" main.pdf
goto :end

:failed
echo.
echo =========================================================================
echo   BUILD FAILED
echo =========================================================================
echo.
echo   Open main.log and search for the first line beginning with "!".
echo   That is the real error; everything after it is usually a knock-on effect.
echo.
pause
exit /b 1

:end
endlocal
