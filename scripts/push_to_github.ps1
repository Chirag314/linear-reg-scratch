param([Parameter(Mandatory=$true)][string]$RepositoryUrl)
if (-not (Test-Path ".git")) { git init }
git add .
git commit -m "Initial commit: ML from scratch (linear regression)"
git branch -M main
if (-not (git remote)) { git remote add origin $RepositoryUrl }
git push -u origin main
