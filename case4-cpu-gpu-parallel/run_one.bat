@echo off
cd /d %~dp0\run
OWE_case4_bitmap.exe "..\TransactionSets\%1" %2
