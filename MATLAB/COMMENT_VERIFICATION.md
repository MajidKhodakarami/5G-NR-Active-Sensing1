# Comment-only revision verification

Baseline: the previously supplied `MATLAB_5G_NR_Active_Sensing_Modular` source tree, not the older monolithic receiver. All 36 `.m` files are included. The earlier refactoring and removal decisions are documented separately in `AUDIT.md`.

## Scope

- Remove original standalone and inline comments, including commented-out code and Code Analyzer suppression comments. Percent signs embedded in quoted MATLAB strings are not comments and are retained.
- Add short educational inline comments at one-based columns 70, 90, 110, 130, ... (the first permitted column with room for at least one separating space). Lines that need no explanation, block terminators and argument continuation lines are not annotated redundantly. Comments on lines ending in `...` follow the MATLAB continuation marker.
- Add two-line standalone section descriptions with purpose and data flow. Blank lines are permitted. The original code lines are retained in order, including indentation and all non-comment content; whitespace immediately preceding a replaced comment may differ.
- Add the README and PDF manual; no program execution is required by these documentation files.

## Static verification

The verification removes only lexical comments (not `%` inside MATLAB strings) and disregards empty lines and trailing whitespace. Each source file's remaining lines are compared exactly, in order, with the baseline. This is stricter than comparing only a list of identifiers or algorithms. Alignment is verified from the actual character position of the comment marker. Section groups are checked for at least two consecutive purpose/data-flow comment lines.

Per-file results and SHA-256 values of the retained code lines are in `comment_verification.json`. The executable statements and their order are unchanged relative to the modular baseline.

MATLAB and GNU Octave are not installed in the current environment. No runtime execution, toolbox compatibility test, actual sensing result generation, or runtime numerical equivalence test was performed during this comment-only revision. The numerical self-test code remains intact; run `run_self_tests` and a matched recording comparison in your MATLAB installation before release. Removing `%#ok` annotations may expose MATLAB Code Analyzer notices without changing execution. Replacing `%%` headings with ordinary `%` section descriptions may change the MATLAB Editor's section-navigation behavior; the full-script execution path is unchanged.
