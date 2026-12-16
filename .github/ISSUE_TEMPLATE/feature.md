---
name: KITE feature proposal
about: Define a testable change and its acceptance criteria
title: ""
---

## Problem and hypothesis

What happens today? Which workload or regression motivates the change?
What outcome do you expect, and why?

## Scope and compatibility

Describe the smallest change to test, how to disable it and any impact
on existing configs, Staged Bayes, saved models and historical runs.

## Comparison plan

| Item | Proposed test |
|---|---|
| Control and candidate | |
| Dataset, targets, sizes, splits and seeds | |
| Hardware, precision and search budget | |
| Primary metric and required improvement | |
| Numerical, runtime and memory regression limits | |
| Failure modes and tests | |

## Decision

Link the PR, study and verified results. Record the decision and any
remaining conditions for changing the default.
