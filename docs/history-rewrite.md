# History rewrite of 2026-12-01

On 2026-12-01 every branch of this repository was rewritten to remove the co-author trailer lines from commit messages. Nothing else changed: each commit keeps its files, author, committer, dates and the rest of its message. Every commit has a new ID, because the first commit carried such a line, and GitHub's signatures on the 29 pull request merge commits were dropped.

- The original history stays on GitHub under the tag `archive/pre-rewrite`, so every commit ID cited before the rewrite still resolves. The pull request pages also keep the original commits, so the IDs in pull request descriptions still resolve, and most of them are commits those pages show.
- The tag `working-baseline` was re-created on the new first commit (`ea9a410`, formerly `c842d84`) with its original tagger, date and message.
- [`commit-map.tsv`](commit-map.tsv) pairs every old commit ID with its new one, each commit listed after its parents.
- Files that cite a commit made before the rewrite (SESSION_LOG.md, docs/ui-before-after.md, tests/e2e/rag_eval/BASELINE.md and ui/styles/custom.css) give it as `old` (now `new`). Commit messages keep the IDs they were written with.
- To check that a commit kept its files, fetch the tag (`git fetch origin tag archive/pre-rewrite`), then run `git rev-parse <old>^{tree} <new>^{tree}`: it prints the same tree twice.
