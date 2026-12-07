@echo off
rem Run bitmap Case 6 on one dataset.
rem Prerequisite: place the FIMI datasets in %~dp0\TransactionSets\ (see datasets\README.md)
rem Usage: run_one.bat chess.txt 0.95
cd /d %~dp0\run
..\OWE_bitmap.exe "..\TransactionSets\%1" %2
