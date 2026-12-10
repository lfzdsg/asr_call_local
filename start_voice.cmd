@echo off
setlocal
title ASR Local - Voice Chat
pushd "%~dp0" || exit /b 1

if not exist ".venv-voice\Scripts\python.exe" (
    echo Virtual environment missing. See the Windows setup in README.md.
    pause
    popd
    exit /b 1
)

".venv-voice\Scripts\python.exe" -E -s -B -X utf8 -u -m voice_core.launch %*
set "voice_exit=%ERRORLEVEL%"
if not "%voice_exit%"=="0" if not "%voice_exit%"=="130" (
    echo Voice chat stopped with error %voice_exit%. See the message above and the logs folder.
    pause
)
popd
exit /b %voice_exit%
