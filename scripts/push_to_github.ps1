<#
.SYNOPSIS
    Helper script to create and push this project to a GitHub repository.
.DESCRIPTION
    1. Verifies Git is initialized and on the `main` branch.
    2. Commits any uncommitted safe files (respecting `.gitignore`).
    3. Uses GitHub CLI (`gh`) if installed & logged in to create the remote repo
       automatically, OR prompts you for a GitHub repository URL to push to.
.EXAMPLE
    .\scripts\push_to_github.ps1 -RepoName "anomaly-detection-financial-transactions" -Visibility "public"
#>

param(
    [string]$RepoName = "anomaly-detection-financial-transactions",
    [ValidateSet("public", "private")]
    [string]$Visibility = "public",
    [string]$RemoteUrl = ""
)

$ErrorActionPreference = "Stop"

Write-Host "=== GitHub Repository Setup ===" -ForegroundColor Cyan

# Ensure we run from project root
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".git")) {
    Write-Host "[1/4] Initializing local Git repository..."
    git init -b main
} else {
    Write-Host "[1/4] Git repository already initialized."
    git branch -M main
}

# Check Git user identity
$userName = git config user.name
$userEmail = git config user.email
if (-not $userName) {
    $userName = Read-Host "Enter your Git user.name (e.g. Your Full Name)"
    git config user.name "$userName"
}
if (-not $userEmail) {
    $userEmail = Read-Host "Enter your Git user.email (GitHub email)"
    git config user.email "$userEmail"
}

Write-Host "[2/4] Staging project files (respecting .gitignore)..."
git add .

$status = git status --porcelain
if ($status) {
    Write-Host "[3/4] Creating commit..."
    git commit -m "Complete financial transaction anomaly detection ML project"
} else {
    Write-Host "[3/4] Working tree already committed."
}

# Check if origin remote already exists
$existingOrigin = git remote get-url origin 2>$null
if ($existingOrigin) {
    Write-Host "[4/4] Pushing to existing remote: $existingOrigin"
    git push -u origin main
    exit 0
}

# Option A: Explicit RemoteUrl passed
if ($RemoteUrl) {
    Write-Host "[4/4] Adding remote origin and pushing..."
    git remote add origin $RemoteUrl
    git push -u origin main
    exit 0
}

# Option B: GitHub CLI (`gh`) available and authenticated
$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
if ($ghCmd) {
    gh auth status 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[4/4] Creating GitHub repository '$RepoName' ($Visibility) and pushing..."
        $visFlag = if ($Visibility -eq "private") { "--private" } else { "--public" }
        gh repo create $RepoName $visFlag --source=. --remote=origin --push
        exit 0
    }
}

# Option C: Friendly manual fallback
Write-Host ""
Write-Host "[ACTION NEEDED] Create an empty repository on GitHub (no README/.gitignore):" -ForegroundColor Yellow
Write-Host "  https://github.com/new"
Write-Host ""
$manualUrl = Read-Host "Paste your new GitHub repository HTTPS URL (e.g. https://github.com/USER/$RepoName.git)"
if (-not $manualUrl) {
    Write-Host "Skipped push. Run this script again with -RemoteUrl <URL> when ready." -ForegroundColor Yellow
    exit 0
}
git remote add origin $manualUrl
git push -u origin main
Write-Host ""
Write-Host "[SUCCESS] Project pushed to $manualUrl" -ForegroundColor Green
