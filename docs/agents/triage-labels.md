# Triage Labels Configuration

## Standard Canonical Labels

The following label strings are used for issue triage:

| Label | Meaning | Assigned To |
|-------|---------|-------------|
| `needs-triage` | Issue requires initial review and categorization | Agent |
| `needs-info` | Issue needs more context or information before proceeding | Agent/Human |
| `ready-for-agent` | Triage complete; ready for agent implementation | Agent |
| `ready-for-human` | Ready for human developer review or implementation | Human |
| `wontfix` | Declined or out of scope for this project | Human |

## Default Assignment (for label creation)

If creating labels via GitHub CLI, use:

```bash
# Create each default triage label if it doesn't exist yet
gh label create needs-triage -f "Issue requires initial review and categorization"
gh label create needs-info -f "Issue needs more context or information before proceeding"
gh label create ready-for-agent -f "Triage complete; ready for agent implementation"
gh label create ready-for-human -f "Ready for human developer review or implementation"
gh label create wontfix -f "Declined or out of scope for this project"
```

## Label Usage Guidelines

- **`needs-triage`**: Use when an issue is new, unclear, or needs to be categorized before any action.
- **`needs-info`**: Use when the reporter hasn't provided enough detail for the agent/human to proceed.
- **`ready-for-agent`**: Use when an issue is well-defined and ready for automated processing or agent implementation.
- **`ready-for-human`**: Use when a human developer needs to take over (e.g., complex bugs, design decisions).
- **`wontfix`**: Use when an issue is outside the scope of this project or has been declined.

## Default Label Mapping

| Triage Role | GitHub Label | Description |
|-------------|--------------|-------------|
| Agent triage | `needs-triage` | Initial categorization required |
| Information gathering | `needs-info` | More context needed |
| Agent implementation | `ready-for-agent` | Ready for agent processing |
| Human review | `ready-for-human` | Ready for human developer |
| Declined | `wontfix` | Out of scope or declined |
