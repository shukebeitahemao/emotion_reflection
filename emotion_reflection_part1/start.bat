@echo off
cd /d "%~dp0\.."
C:\Users\kiwid\AppData\Local\Python\pythoncore-3.14-64\python.exe -m uvicorn emotion_reflection_part1.server:app --host 0.0.0.0 --port 8100 --reload
