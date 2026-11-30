# Publishing to GitHub

## First publish

1. On GitHub, create an empty repository named `student-performance-prediction-ml` (no README or .gitignore).
2. In the project folder, run:

```
git init -b main
git add .
git status
git commit -m "Add student performance prediction project"
git remote add origin https://github.com/YOUR-USERNAME/student-performance-prediction-ml.git
git push -u origin main
```

| Command | Meaning |
|---|---|
| `git init -b main` | Start tracking this folder, with a branch called `main` |
| `git add .` | Choose the files for the next commit; `.gitignore` leaves out `venv/` |
| `git status` | Check the chosen files before committing |
| `git commit` | Save a snapshot with a message |
| `git remote add` | Connect the folder to GitHub |
| `git push` | Upload the commits |

Before pushing, check that `venv/` is not listed by `git status`. Executed notebook outputs show the folder path of your computer (including the Windows user name) in `01_setup_and_data`; clear that output first if you do not want it public.

## Later changes

```
git add .
git commit -m "Describe the change"
git push
```

## Common errors

| Error | Fix |
|---|---|
| `remote origin already exists` | `git remote set-url origin <URL>` |
| `failed to push some refs` | `git pull --rebase origin main`, then push again |
| Asked for a password | Sign in through the browser window, or use a personal access token |
