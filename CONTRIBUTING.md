# Contributing

How we make changes to this repo. Make your change on a branch and open a pull request (PR), so the rest of the team can see it and review it before it lands.

## Make a change

```bash
git checkout main
git pull                                  # start from the latest main
git checkout -b <short-description>       # make your own branch
# ...edit files...
git add <files>
git commit -m "Describe the change"
git push -u origin <short-description>
gh pr create --fill                       # open a pull request
```

## After your PR is merged

After the PR is reviewed and merged on GitHub, update your copy of `main`:

```bash
git checkout main
git pull
```

## Tips

- Keep each PR small: one change, with a commit message that says what it does. Small PRs are easier to review.
- Never commit `data/`. It is too large for git (about 6 GB) and is already in `.gitignore`.
- Results in `results/` and figures in `figures/` come from the scripts. Change the script and rerun it; don't edit those files by hand.
