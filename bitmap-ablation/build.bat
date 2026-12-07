@echo off
rem Build the bitmap-accelerated Case 6 (requires Visual Studio 2022 + CUDA 12.x)
cd /d %~dp0
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
where nvcc >nul 2>nul
if errorlevel 1 set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
nvcc -arch=sm_86 -O3 -Xcompiler /O2,/openmp,/MD kernel_bitmap.cu -o OWE_bitmap.exe
if errorlevel 1 exit /b 2
echo BUILD_OK
