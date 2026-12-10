@echo off
setlocal
title ASR Local - Fun-ASR-Nano Trial
call "%~dp0start_voice_quick.cmd" --start --workbench --asr nano %*
