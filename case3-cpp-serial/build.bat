@echo off
cd /d %~dp0
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -arch=sm_86 -O3 -Xcompiler /O2,/openmp,/MD,/arch:AVX2 kernel.cu -o run\OWE_case3_bitmap.exe
if errorlevel 1 exit /b 2
echo BUILD_OK
