@echo off
cd /d %~dp0
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -arch=sm_86 -O3 -Xcompiler /O2,/openmp,/MD,/arch:AVX2 src\kernel_bitmap.cu -o run\OWE_bitmap.exe
if errorlevel 1 exit /b 2
echo BUILD_OK
