@echo off
setlocal
call "%~dp0start_voice_quick.cmd" --start --workbench --asr qwen3-fp32 %*
