# Issue Tracker Configuration

## Where Issues Live

Issues are tracked locally as markdown files within the `.scratch/` directory (Local Markdown approach). Each issue topic gets its own subdirectory with one markdown file per issue.

## Conventions

### Creating an Issue File

```bash
mkdir -p .scratch/<topic>
echo "# <Issue Title>" > .scratch/<topic>/<id>.md
```

### Example Structure

```
.scratch/
├── features/
│   ├── 1-Alignment-feature.md
│   └── 2-Documentation-overhaul.md
├── bugs/
│   └── 3-CRASH-on-malformed-input.md
└── docs/
    └── 4-GLOSSARY-review.md
```

### Issue File Template

```markdown
# <ID> <Title>

**Status**: [Open/Closed/In-Progress]
**Priority**: [High/Medium/Low]
**Assignee**: @username (optional)

## Description

Detailed description of the issue...

## Steps to Reproduce

1. ...
2. ...
3. ...

## Expected Behavior

...

## Related Issues

- Links to related issues here.

---
*Created: YYYY-MM-DD*
```

### Using with `to-tickets`

Run `to-tickets` to convert tasks into issue files under `.scratch/`. The tool reads from your task list and scaffolds the markdown structure automatically.

## PRs as Request Surface

**Off**: This tracker does not treat pull requests as a request surface for triage purposes.
