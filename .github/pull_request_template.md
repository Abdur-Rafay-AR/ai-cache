## What does this change?

<!-- The diff says what changed. Say why it needed to. If it fixes a bug, describe
     the incorrect behavior and what it caused. -->

Fixes #

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation
- [ ] Refactor / internal cleanup

## Checklist

- [ ] Tests added or updated - ideally one that fails before this change and passes after
- [ ] `pytest` passes locally
- [ ] `ruff check src tests` and `ruff format --check src tests` pass
- [ ] Public API changes are reflected in the docstrings and README
- [ ] `CHANGELOG.md` updated under "Unreleased"
- [ ] I did not bump the version (maintainers handle releases)

## If this touches cache keying

<!-- Delete this section if it does not. -->

- [ ] Two requests that would produce interchangeable responses still hash the same
- [ ] Two that would not still cannot collide
- [ ] `KeyBuilder.version` bumped if existing entries would otherwise be misread

## If this touches an interceptor

<!-- Delete this section if it does not. -->

- [ ] Patches the class where the SDK defines the method, not an instance attribute
- [ ] `deactivate()` restores the previous state exactly
- [ ] Sync, async, and streaming variants covered
- [ ] The test fake mirrors the real SDK module layout
