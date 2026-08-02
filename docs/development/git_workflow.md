# Git Workflow & Commit Guidelines

This project utilizes a git workflow to manage code integrations and feature scaling.

---

## 1. Branching Strategy

| Branch Prefix | Source Branch | Target Branch | Purpose |
|---|---|---|---|
| `main` | - | - | Production-ready state. Matches stable deployments. |
| `feature/` | `main` | `main` | Adding new features (e.g. `feature/deck-builder`). |
| `bugfix/` | `main` | `main` | Fixing bugs in logic or styles. |
| `hotfix/` | `main` | `main` | Emergency fixes applied directly to production. |
| `release/` | `main` | `main` | Preparation for milestone releases. |

---

## 2. Commit Message Format (Conventional Commits)

Commit messages must follow the Conventional Commits specification:
`type(scope): description`

### Types:
- **`feat`**: A new feature (e.g. `feat(client): implement CardGridPicker modal`)
- **`fix`**: A bug fix (e.g. `fix(api): catch json parsing error on clipboard paste`)
- **`docs`**: Documentation updates (e.g. `docs(dev): write coding standards file`)
- **`style`**: Formatting, white-space, semicolon additions (no logic changes)
- **`refactor`**: Code changes that neither fix a bug nor add a feature
- **`test`**: Adding missing tests or correcting existing ones
- **`chore`**: Maintenance, build configs, package updates (no source changes)

---

## 3. Pull Request Requirements

Every pull request (PR) should satisfy the following criteria:
1. **Self-Review**: Review your own diff before submitting to filter out debug prints and commented-out code.
2. **Build Success**: Verify that project builds locally with no compilation errors.
3. **Tests Success**: Ensure all existing test scripts pass.
4. **Documentation**: Add necessary comments or update matching markdown logs if introducing architectural modifications.
