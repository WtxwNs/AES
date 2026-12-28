@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".work\scratch" mkdir ".work\scratch" || exit /b 1
for /f "delims=" %%i in ('wsl.exe -d Ubuntu -- pwd') do set "root=%%i"
if not defined root exit /b 1
set "scratch=%root%/.work/scratch"
wsl.exe -d Ubuntu -- env "TMPDIR=%scratch%" "TEMP=%scratch%" "TMP=%scratch%" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u %*
set "status=%errorlevel%"
popd
exit /b %status%
