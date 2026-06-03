@echo off
set GIT="C:\Program Files\Git\bin\git.exe"
cd /d D:\study\papers\chest_xray

%GIT% init
%GIT% config user.email "xulinpanias@gmail.com"
%GIT% config user.name "Xulin"
%GIT% branch -M main
%GIT% add -A
%GIT% status
%GIT% commit -m "Initial commit: chest X-ray pneumonia detection (DenseNet-121 + SVD-SVM)"
%GIT% remote add origin https://github.com/xulinpan/cxr-densenet121.git
%GIT% push -u origin main
echo.
echo === DONE ===
