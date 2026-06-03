# ============================================================
# Push chest X-ray project to GitHub
# Run this in PowerShell from D:\study\papers\chest_xray
# BEFORE running: create the empty repo at https://github.com/new
#   - Name: cxr-densenet121
#   - Public, NO README, NO .gitignore, NO license
# ============================================================

# --- EDIT THIS LINE with your GitHub username ---
$GITHUB_USERNAME = "YOUR_GITHUB_USERNAME"
# ------------------------------------------------

$REPO = "cxr-densenet121"
$REMOTE = "https://github.com/$GITHUB_USERNAME/$REPO.git"

Set-Location "D:\study\papers\chest_xray"

git init
git config user.email "xulinpanias@gmail.com"
git config user.name "Xulin"
git branch -M main
git add -A
git commit -m "Initial commit: chest X-ray pneumonia detection (DenseNet-121 + SVD-SVM)"
git remote add origin $REMOTE
git push -u origin main

Write-Host "`n✅ Done! Your paper and code are live at: https://github.com/$GITHUB_USERNAME/$REPO"
