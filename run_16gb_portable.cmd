@echo off
setlocal
pushd "%~dp0..\..\.."
if not exist "python_embeded\python.exe" goto missing
if not exist "ComfyUI\main.py" goto missing
"python_embeded\python.exe" -s ComfyUI\main.py --windows-standalone-build --vram-headroom 1.5 --disable-comfy-compiler %*
if errorlevel 1 pause
popd
exit /b
:missing
echo Expected ComfyUI_windows_portable\ComfyUI\custom_nodes\KadrH3Compress
popd
pause
exit /b 1
