# Domain Documentation Configuration

## Layout: Multi-Context

This workspace uses a **multi-context** layout: a single `GLOSSARY-MAP.md` at the repo root points to a `GLOSSARY.md` per context, kept next to the code it describes.

### Directory Structure

```
clam/
├── GLOSSARY-MAP.md            # Lists contexts and how they relate
├── docs/
│   └── adr/                   # System-wide ADRs
└── crates/
    └── <crate-name>/
        ├── GLOSSARY.md        # Context glossary
        └── docs/adr/          # Context-specific ADRs (optional)
```

### Glossary Map (`GLOSSARY-MAP.md`)

```md
# Glossary Map

## Contexts

- [Clustering and Search](./crates/abd-clam/GLOSSARY.md): builds trees of clusters and uses them for search and compression

## Relationships

- **Context A → Context B**: how A feeds or depends on B
```

### Consumer Rules

1. **Read the map first**: Use `GLOSSARY-MAP.md` to find the context relevant to the topic, then read its `GLOSSARY.md`.
2. **Cross-reference with ADRs**: System-wide decisions live in `docs/adr/`; context-specific ones in that context's `docs/adr/`.
3. **Context isolation**: Terms are defined per context; use the Relationships section for cross-context links.

### Adding a New Context

1. Create `GLOSSARY.md` next to the code it describes, following `.agents/skills/domain-modeling/GLOSSARY-FORMAT.md`.
2. Add it under **Contexts** in the root `GLOSSARY-MAP.md`, and update **Relationships**.
