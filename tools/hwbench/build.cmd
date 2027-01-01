@echo off
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%~dp0..\..\build" mkdir "%~dp0..\..\build"
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++17 "%~dp0hwbench.cpp" /Fo"%~dp0..\..\build\hwbench.obj" /Fe"%~dp0..\..\build\hwbench.exe"
