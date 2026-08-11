---
name: fix-errors
description: Systematic process for investigating, reproducing, fixing, and verifying code or build errors.
---

# Fix Errors Skill

Use this skill when investigating compiler errors, runtime exceptions, build failures, type errors, or broken test assertions.

## Principles
1. **Read Log Output First:** Never guess the error without inspecting the full error traceback or build logs.
2. **Isolate Root Cause:** Trace from the failing stack trace line up to the exact breaking contract.
3. **Verify Fix:** Run build/test verification commands after applying changes to ensure 100% clean resolution.

## Workflow

### 1. Extract & Inspect Full Traceback
- Inspect compiler error output, stack traces, or exception messages.
- Identify the exact file path, line number, and exception type.

### 2. Trace Upstream Contracts
- Check function signatures, parameters, database schemas, or return types.
- Ensure all caller invocation sites pass required arguments.

### 3. Apply Root-Cause Fix
- Modify logic at the root cause rather than masking symptoms or swallowing exceptions.
- Ensure strict type safety and null checks.

### 4. Verify Resolution
- Execute the build or test runner to confirm zero remaining errors.
