@echo off
setlocal

REM =================================================================================
REM BEFORE RUNNING THIS SCRIPT:
REM 1. Open "x64 Native Tools Command Prompt for VS" (Search in Start Menu)
REM 2. Ensure OpenCV is extracted to C:\opencv
REM =================================================================================

REM Set OpenCV paths (adjust these if your OpenCV is installed elsewhere)
set OPENCV_DIR=C:\opencv\build
set INCLUDES=/I "%OPENCV_DIR%\include"
set LIBPATH=/link /LIBPATH:"%OPENCV_DIR%\x64\vc16\lib"

REM IMPORTANT: Update the lib name to match the version you downloaded!
REM If you downloaded OpenCV 4.10.0, the lib is opencv_world4100.lib
REM You can go to C:\opencv\build\x64\vc16\lib to check the exact number.
set LIBS=opencv_world4100.lib

echo Compiling face_detector.exe...
cl.exe /EHsc /MD /O2 main.cpp %INCLUDES% %LIBPATH% %LIBS% /out:face_detector.exe

if %errorlevel% neq 0 (
    echo.
    echo Compilation Failed!
    echo Ensure you are running this from the "x64 Native Tools Command Prompt"
    echo and that OpenCV is located at C:\opencv
    pause
    exit /b %errorlevel%
)

echo.
echo Compilation Successful!
echo Ensure that the OpenCV DLL (e.g., opencv_world4100.dll) is in your system PATH 
echo or copied to this folder before running face_detector.exe.
echo.
pause
