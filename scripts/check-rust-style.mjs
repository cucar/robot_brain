#!/usr/bin/env node
// Diff-scoped (or --all) Rust code style checker for brain/.
// Enforces:
//   1. One struct per file (excluding types.rs)
//   2. At least one `///` doc comment line above every `fn`
//   3. At least one `//` line comment inside every `fn` body longer than 5 lines
//   4. At most one loop (`for` / `while` / `loop`) per `fn`
//   5. Blank line before every code block (`for`/`while`/`loop`/`if`/`match`/comment-led block)
//      when not the first statement inside its enclosing `{ ... }`
//   6. No banned abbreviations (`act_id`, `acts`, `rel_id`, `rels`, `inter`, `inter_id`) or
//      spec section codes (`D#`, `R#`, `§#`) in added lines.
//
// Usage:
//   node scripts/check-rust-style.mjs          # Check only files/functions touched in git diff
//   node scripts/check-rust-style.mjs --all    # Check every .rs file under brain/
//   node scripts/check-rust-style.mjs --hook   # Antigravity Stop hook mode (reads stdin JSON, writes stdout JSON)

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

/** Run git safely from REPO_ROOT and return stdout. */
function runGit(args) {
    return execFileSync('git', args, { cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
}

/** Collect all .rs files under a directory recursively. */
function walkRustFiles(dir, out = []) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === 'target' || entry.name === '.git' || entry.name === 'node_modules') {
            continue;
        }
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            walkRustFiles(full, out);
        } else if (entry.isFile() && entry.name.endsWith('.rs')) {
            out.push(path.relative(REPO_ROOT, full).replace(/\\/g, '/'));
        }
    }
    return out;
}

/** Parse unified=0 git diff output into a Map<relPath, Set<1-based line numbers>>. */
function getChangedLinesMap() {
    const changed = new Map();

    // Track modified/added lines in tracked Rust files under brain/.
    let diff = '';
    try {
        diff = runGit(['diff', '--unified=0', 'HEAD', '--', 'brain/']);
    } catch {
        return changed;
    }

    let currentFile = null;
    for (const line of diff.split(/\r?\n/)) {
        if (line.startsWith('+++ b/')) {
            currentFile = line.slice(6).trim();
            if (!currentFile.endsWith('.rs')) {
                currentFile = null;
            } else if (!changed.has(currentFile)) {
                changed.set(currentFile, { lines: new Set(), isNewFile: false });
            }
        } else if (currentFile && line.startsWith('@@ ')) {
            const match = /\+(\d+)(?:,(\d+))?/.exec(line);
            if (!match) {
                continue;
            }
            const start = Number(match[1]);
            const count = match[2] === undefined ? 1 : Number(match[2]);
            const info = changed.get(currentFile);
            for (let ln = start; ln < start + count; ln++) {
                info.lines.add(ln);
            }
        }
    }

    // Also include brand-new untracked Rust files under brain/.
    let untracked = '';
    try {
        untracked = runGit(['ls-files', '--others', '--exclude-standard', '--', 'brain/']);
    } catch {
        untracked = '';
    }

    for (const raw of untracked.split(/\r?\n/)) {
        const rel = raw.trim().replace(/\\/g, '/');
        if (!rel || !rel.endsWith('.rs')) {
            continue;
        }
        const abs = path.join(REPO_ROOT, rel);
        if (!fs.existsSync(abs)) {
            continue;
        }
        const lineCount = fs.readFileSync(abs, 'utf8').split(/\r?\n/).length;
        const lines = new Set();
        for (let ln = 1; ln <= lineCount; ln++) {
            lines.add(ln);
        }
        changed.set(rel, { lines, isNewFile: true });
    }

    return changed;
}

/**
 * Strip strings, char literals, and comments from Rust source while preserving line count
 * and character positions so brace matching and keyword scanning stay accurate.
 */
function stripStringsAndComments(source) {
    const out = [];
    let i = 0;
    const n = source.length;

    while (i < n) {
        const ch = source[i];
        const next = source[i + 1];

        // Line comment: replace with spaces up to newline.
        if (ch === '/' && next === '/') {
            while (i < n && source[i] !== '\n') {
                out.push(' ');
                i++;
            }
            continue;
        }

        // Nested block comment.
        if (ch === '/' && next === '*') {
            let depth = 1;
            out.push(' ', ' ');
            i += 2;
            while (i < n && depth > 0) {
                if (source[i] === '/' && source[i + 1] === '*') {
                    depth++;
                    out.push(' ', ' ');
                    i += 2;
                } else if (source[i] === '*' && source[i + 1] === '/') {
                    depth--;
                    out.push(' ', ' ');
                    i += 2;
                } else {
                    out.push(source[i] === '\n' ? '\n' : ' ');
                    i++;
                }
            }
            continue;
        }

        // Raw string literal r"..." / r#"..."#.
        if (ch === 'r' && (next === '"' || next === '#')) {
            let hashes = 0;
            let j = i + 1;
            while (j < n && source[j] === '#') {
                hashes++;
                j++;
            }
            if (j < n && source[j] === '"') {
                for (let k = i; k <= j; k++) {
                    out.push(' ');
                }
                i = j + 1;
                while (i < n) {
                    if (source[i] === '"') {
                        let ok = true;
                        for (let h = 0; h < hashes; h++) {
                            if (source[i + 1 + h] !== '#') {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            for (let k = 0; k <= hashes; k++) {
                                out.push(' ');
                            }
                            i += 1 + hashes;
                            break;
                        }
                    }
                    out.push(source[i] === '\n' ? '\n' : ' ');
                    i++;
                }
                continue;
            }
        }

        // Standard string literal.
        if (ch === '"') {
            out.push(' ');
            i++;
            while (i < n) {
                if (source[i] === '\\' && i + 1 < n) {
                    out.push(' ', source[i + 1] === '\n' ? '\n' : ' ');
                    i += 2;
                    continue;
                }
                const c = source[i];
                out.push(c === '\n' ? '\n' : ' ');
                i++;
                if (c === '"') {
                    break;
                }
            }
            continue;
        }

        // Char literal (avoid stripping lifetimes like `'a`).
        if (ch === '\'') {
            if (next === '\\') {
                const closeIdx = source.indexOf('\'', i + 2);
                if (closeIdx !== -1 && closeIdx - i <= 8 && !source.slice(i, closeIdx).includes('\n')) {
                    for (let k = i; k <= closeIdx; k++) {
                        out.push(' ');
                    }
                    i = closeIdx + 1;
                    continue;
                }
            } else if (i + 2 < n && source[i + 2] === '\'' && next !== '\n') {
                out.push(' ', ' ', ' ');
                i += 3;
                continue;
            }
        }

        out.push(ch);
        i++;
    }

    return out.join('');
}

/** Find all `fn` blocks in a Rust file with their signature line, open brace line, and close brace line (1-based). */
function extractFunctions(rawLines, cleanLines) {
    const functions = [];
    const fnDeclRegex = /^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:const\s+)?(?:unsafe\s+)?(?:extern\s+"[^"]*"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b/;

    for (let idx = 0; idx < cleanLines.length; idx++) {
        const match = fnDeclRegex.exec(cleanLines[idx]);
        if (!match) {
            continue;
        }

        const fnName = match[1];
        const sigLine = idx + 1;

        // Locate the opening `{` of the function body (or `;` for trait declarations).
        let openIdx = -1;
        let openCol = -1;
        let isBodyless = false;
        let parenDepth = 0;
        let angleDepth = 0;

        for (let j = idx; j < cleanLines.length; j++) {
            const line = cleanLines[j];
            for (let c = 0; c < line.length; c++) {
                const ch = line[c];
                if (ch === '(') parenDepth++;
                else if (ch === ')') parenDepth = Math.max(0, parenDepth - 1);
                else if (ch === '<' && parenDepth === 0) angleDepth++;
                else if (ch === '>' && parenDepth === 0) angleDepth = Math.max(0, angleDepth - 1);
                else if (ch === ';' && parenDepth === 0) {
                    isBodyless = true;
                    break;
                } else if (ch === '{' && parenDepth === 0) {
                    openIdx = j;
                    openCol = c;
                    break;
                }
            }
            if (isBodyless || openIdx !== -1) {
                break;
            }
        }

        if (isBodyless || openIdx === -1) {
            continue;
        }

        // Walk forward tracking brace depth to find the matching closing `}`.
        let depth = 0;
        let closeIdx = -1;
        for (let j = openIdx; j < cleanLines.length; j++) {
            const line = cleanLines[j];
            const startCol = j === openIdx ? openCol : 0;
            for (let c = startCol; c < line.length; c++) {
                if (line[c] === '{') depth++;
                else if (line[c] === '}') {
                    depth--;
                    if (depth === 0) {
                        closeIdx = j;
                        break;
                    }
                }
            }
            if (closeIdx !== -1) {
                break;
            }
        }

        if (closeIdx === -1) {
            continue;
        }

        functions.push({
            name: fnName,
            sigLine,
            openLine: openIdx + 1,
            closeLine: closeIdx + 1,
        });
    }

    return functions;
}

/** Check if a line has a `///` doc comment above it (skipping `#[...]` attributes). */
function hasDocCommentAbove(rawLines, sigLine) {
    let idx = sigLine - 2; // 0-based line above sigLine
    while (idx >= 0) {
        const trimmed = rawLines[idx].trim();
        if (trimmed.startsWith('#[')) {
            idx--;
            continue;
        }
        return trimmed.startsWith('///');
    }
    return false;
}

/** Check whether a line is the start of a control-flow or standalone block that needs a preceding blank line. */
function isCodeBlockStart(cleanTrimmed, prevCleanTrimmed) {
    if (
        /^for\b/.test(cleanTrimmed) ||
        /^while\b/.test(cleanTrimmed) ||
        /^loop\b/.test(cleanTrimmed) ||
        /^if\b/.test(cleanTrimmed) ||
        /^match\b/.test(cleanTrimmed)
    ) {
        return true;
    }

    // A bare `{` line is only a standalone block when the previous line ended a statement/block,
    // not when it is the opening brace of a multi-line `if` / `for` / `while` / `match` header.
    if (cleanTrimmed === '{') {
        return prevCleanTrimmed.endsWith(';') || prevCleanTrimmed.endsWith('}') || prevCleanTrimmed.endsWith('{');
    }

    return false;
}

/** Check whether a line is allowed to immediately precede a code block or comment block without a blank line. */
function allowsImmediateFollowingBlock(prevRawTrimmed, prevCleanTrimmed) {
    if (prevRawTrimmed === '') return true;
    if (prevRawTrimmed.startsWith('//')) return true;
    if (prevCleanTrimmed.endsWith('{')) return true;
    if (prevCleanTrimmed.endsWith('(') || prevCleanTrimmed.endsWith('[')) return true;
    if (prevRawTrimmed.startsWith('#[')) return true;
    return false;
}

/** Validate a single Rust file against all rules (filtered to changedLines when provided). */
function checkFile(relPath, changedInfo, checkAll) {
    const absPath = path.join(REPO_ROOT, relPath);
    if (!fs.existsSync(absPath)) {
        return [];
    }

    const source = fs.readFileSync(absPath, 'utf8');
    const rawLines = source.split(/\r?\n/);
    const cleanSource = stripStringsAndComments(source);
    const cleanLines = cleanSource.split(/\r?\n/);
    const violations = [];
    const baseName = path.basename(relPath);
    const isTestFile = baseName === 'tests.rs';

    const lineWasChanged = (ln) => checkAll || (changedInfo && changedInfo.lines.has(ln));
    const rangeWasChanged = (start, end) => {
        if (checkAll) return true;
        if (!changedInfo) return false;
        for (let ln = start; ln <= end; ln++) {
            if (changedInfo.lines.has(ln)) return true;
        }
        return false;
    };

    // Rule 1: One struct per file (skipping types.rs and tests.rs).
    if (!isTestFile && baseName !== 'types.rs') {
        const structLines = [];
        for (let i = 0; i < cleanLines.length; i++) {
            if (/^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+[A-Za-z_][A-Za-z0-9_]*/.test(cleanLines[i])) {
                structLines.push(i + 1);
            }
        }
        const addedStruct = structLines.some((ln) => lineWasChanged(ln));
        if (structLines.length > 1 && (checkAll || (changedInfo && changedInfo.isNewFile) || addedStruct)) {
            violations.push(
                `${relPath}:${structLines[1]} [one-struct-per-file] File defines ${structLines.length} structs (lines ${structLines.join(', ')}); split into one struct per file.`
            );
        }
    }

    // Extract functions and check function-level rules on touched functions.
    const functions = extractFunctions(rawLines, cleanLines);
    for (const fn of functions) {
        if (isTestFile && !checkAll && !rangeWasChanged(fn.sigLine, fn.closeLine)) {
            continue;
        }
        if (!rangeWasChanged(fn.sigLine, fn.closeLine)) {
            continue;
        }

        // Skip #[test] functions for doc/body comment checks unless checking non-test code.
        const isUnitTest = fn.sigLine >= 2 && rawLines[fn.sigLine - 2].trim().startsWith('#[test]');
        if (isUnitTest) {
            continue;
        }

        // Rule 2: Function doc comment (`///`) required before every function.
        if (!hasDocCommentAbove(rawLines, fn.sigLine)) {
            violations.push(
                `${relPath}:${fn.sigLine} [missing-fn-doc] Function \`${fn.name}\` is missing a \`///\` doc comment.`
            );
        }

        // Measure body lines (between `{` and `}` exclusive) and inspect loops + comments + spacing.
        const bodyStart = fn.openLine + 1;
        const bodyEnd = fn.closeLine - 1;
        const bodySpan = Math.max(0, bodyEnd - bodyStart + 1);

        let hasLineComment = false;
        let loopCount = 0;
        const loopLines = [];

        for (let ln = bodyStart; ln <= bodyEnd; ln++) {
            const rawTrimmed = rawLines[ln - 1].trim();
            const cleanLine = cleanLines[ln - 1];
            const cleanTrimmed = cleanLine.trim();

            if (rawTrimmed.startsWith('//') && !rawTrimmed.startsWith('///')) {
                hasLineComment = true;
            }

            // Count standalone `for`, `while`, `loop` keywords inside this function body.
            const loopMatches = cleanLine.match(/\b(for|while|loop)\b/g);
            if (loopMatches) {
                loopCount += loopMatches.length;
                loopLines.push(ln);
            }

            // Rule 5: Blank line before every code block (or comment starting a new block) when not first in `{`.
            if (ln > bodyStart && lineWasChanged(ln)) {
                const prevRawTrimmed = rawLines[ln - 2].trim();
                const prevCleanTrimmed = cleanLines[ln - 2].trim();

                // Check standalone code block starts (skip `} else if` continuations).
                if (
                    isCodeBlockStart(cleanTrimmed, prevCleanTrimmed) &&
                    !allowsImmediateFollowingBlock(prevRawTrimmed, prevCleanTrimmed)
                ) {
                    violations.push(
                        `${relPath}:${ln} [blank-line-before-block] Code block inside \`${fn.name}\` must be preceded by a blank line.`
                    );
                }

                // Check comment-led logical blocks (comment line right after non-empty code line).
                if (
                    rawTrimmed.startsWith('//') &&
                    !rawTrimmed.startsWith('///') &&
                    prevRawTrimmed !== '' &&
                    !prevRawTrimmed.startsWith('//') &&
                    !prevCleanTrimmed.endsWith('{') &&
                    !prevCleanTrimmed.endsWith('(')
                ) {
                    violations.push(
                        `${relPath}:${ln} [blank-line-before-block] Comment block inside \`${fn.name}\` must be preceded by a blank line.`
                    );
                }
            }
        }

        // Rule 3: Functions longer than 5 lines must contain at least one `//` line comment in the body.
        if (bodySpan > 5 && !hasLineComment) {
            violations.push(
                `${relPath}:${fn.sigLine} [missing-body-comments] Function \`${fn.name}\` is ${bodySpan} lines long (> 5) and has no \`//\` line comments in its body.`
            );
        }

        // Rule 4: At most one loop per function (in diff mode, enforced on new functions or when a loop line was touched).
        const isNewFn = checkAll || lineWasChanged(fn.sigLine);
        const touchedALoop = loopLines.some((ln) => lineWasChanged(ln));
        if (loopCount > 1 && (isNewFn || touchedALoop)) {
            violations.push(
                `${relPath}:${fn.sigLine} [max-one-loop] Function \`${fn.name}\` has ${loopCount} loops (lines ${loopLines.join(', ')}); split into helpers with at most 1 loop each.`
            );
        }
    }

    // Rule 6: Check added/changed lines for banned abbreviations and spec codes in comments.
    for (let ln = 1; ln <= rawLines.length; ln++) {
        if (!lineWasChanged(ln)) {
            continue;
        }
        const rawLine = rawLines[ln - 1];
        const cleanLine = cleanLines[ln - 1];

        // Banned variable/identifier abbreviations in code (outside strings/comments/serde aliases).
        const badIdent = /\b(act_id|acts|rel_id|rels|inter|inter_id)\b/.exec(cleanLine);
        if (badIdent) {
            violations.push(
                `${relPath}:${ln} [banned-abbrev] Avoid abbreviated identifier \`${badIdent[1]}\`; use full name (activation_id/activations/relation_id/relations/interneuron_id).`
            );
        }

        // Banned spec section codes in comments (`D13`, `R50`, `§4`).
        const commentIdx = rawLine.indexOf('//');
        if (commentIdx !== -1) {
            const commentText = rawLine.slice(commentIdx);
            const badSpec = /(?:\b[DR]\d+\b|§\d+)/.exec(commentText);
            if (badSpec) {
                violations.push(
                    `${relPath}:${ln} [spec-code-in-comment] Do not reference spec code \`${badSpec[0]}\` in comments; describe the concept in plain words.`
                );
            }
        }
    }

    return violations;
}

/** Run the checker across either changed files or all brain/ Rust files. */
function runCheck(checkAll) {
    const violations = [];
    if (checkAll) {
        const files = walkRustFiles(path.join(REPO_ROOT, 'brain'));
        for (const rel of files) {
            violations.push(...checkFile(rel, null, true));
        }
    } else {
        const changed = getChangedLinesMap();
        for (const [rel, info] of changed.entries()) {
            violations.push(...checkFile(rel, info, false));
        }
    }
    return violations;
}

/** Handle Antigravity Stop hook protocol via stdin/stdout JSON. */
function runHookMode() {
    let payload = {};
    try {
        const raw = fs.readFileSync(0, 'utf8').trim();
        if (raw) payload = JSON.parse(raw);
    } catch {
        payload = {};
    }

    // Only enforce when the model is finishing normally, and stop after 2 retries so we never loop forever.
    if (payload.terminationReason && payload.terminationReason !== 'NO_TOOL_CALL') {
        process.stdout.write(JSON.stringify({ decision: 'allow' }));
        return;
    }
    if (typeof payload.executionNum === 'number' && payload.executionNum >= 3) {
        process.stdout.write(JSON.stringify({ decision: 'allow' }));
        return;
    }

    const violations = runCheck(false);
    if (violations.length === 0) {
        process.stdout.write(JSON.stringify({ decision: 'allow' }));
        return;
    }

    const summary = violations.slice(0, 30).join('\n');
    const extra = violations.length > 30 ? `\n...and ${violations.length - 30} more.` : '';
    process.stdout.write(
        JSON.stringify({
            decision: 'continue',
            reason: `Rust style check failed (${violations.length} violation(s)) on your edited code. Fix every item below and re-check before responding:\n${summary}${extra}`,
        })
    );
}

const args = process.argv.slice(2);
if (args.includes('--hook')) {
    runHookMode();
} else {
    const checkAll = args.includes('--all');
    const violations = runCheck(checkAll);
    if (violations.length === 0) {
        console.log(`Rust style check passed (0 violations, mode=${checkAll ? 'all' : 'diff'}).`);
        process.exit(0);
    } else {
        console.error(`Rust style check failed (${violations.length} violation(s)):`);
        for (const v of violations) {
            console.error('  ' + v);
        }
        process.exit(1);
    }
}
