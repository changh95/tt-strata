# ADR-011: Work in a Strata fork

Status: Accepted (fork and push policy, by the owner on 2026-11-10)
Amended 2026-12-02 by the owner: small commits go to `main` of the private tt-strata as work lands, without asking, and no new tags (`CLAUDE.md`). The public fork rule below is unchanged.

## Decision
- Work happens in a fork of Strata so that the README's hardware list can name Tenstorrent. The working tree is a clone of
  `changh95/Strata` (a public GitHub fork, identical to upstream at `dbb2d168` when cloned); `upstream` is
  `Niko1221/Strata`. `changh95/tt-strata` (private, empty) is the owner's tracking repo.
- We add files only under `tt/`, `docs/` (`phases.md`, `progress.md`, `adr/`, `incidents/`, `recon/`, `tt/`), `.claude/`,
  `CLAUDE.md` and `PINS.md`. Outside those only the README hardware row and `docs/TT_BLACKHOLE.md` change.
  `serve/ apps/ src/ include/ metal/ sycl/` stay byte-identical to the pinned upstream commit; a check
  (`git diff <pin> -- <those dirs>` is empty) runs before every tag.
- Merge upstream deliberately at milestone boundaries, never continuously. If something goes upstream, follow
  `CONTRIBUTING.md` (area prefix such as `[Engine]`, one problem per pull request, opt-in features, only measurements we made).

## Push policy (accepted by the owner on 2026-11-10)
Nothing is pushed yet. After approval: commit locally in small steps; push to the **private** `tt-strata` on request and at
milestone ends; push to the **public** fork only when the owner says so, because everything on it is public. Never push
weights, tokens, keys or raw device logs.

## Consequences
- The fork's `main` carries our commits on top of the pinned base; PINS.md names the base.
- Qwen weights stay under the Qwen Community License 1.0: keep its notice with any derived weights.
