#!/usr/bin/env node
/**
 * PROJECT ATLAS — Black Box Knowledge Base Lookup CLI
 *
 * Searches `candidate/black-box/facts.json` across verified facts, outdated claims,
 * workcell changes, physical constraints, source references, unresolved questions,
 * and recommended actions.
 *
 * Usage:
 *   node candidate/black-box/lookup.js <keyword>
 *   node candidate/black-box/lookup.js "speedScale"
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FACTS_PATH = path.join(__dirname, 'facts.json');

function loadFacts(factsPath) {
  if (!fs.existsSync(factsPath)) {
    throw new Error(`Knowledge base file not found: ${factsPath}`);
  }
  const raw = fs.readFileSync(factsPath, 'utf8');
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Knowledge base JSON root must be an object.');
  }
  return parsed;
}

function collectSearchableRecords(kb) {
  const records = [];

  const pushArray = (section, items, formatter) => {
    if (!Array.isArray(items)) return;
    for (const item of items) {
      records.push({ section, ...formatter(item) });
    }
  };

  pushArray('VERIFIED_FACT', kb.verified_facts, (f) => ({
    id: f.id,
    title: f.category || 'fact',
    text: f.statement,
    source: f.source,
    evidence: f.evidence,
  }));

  pushArray('OUTDATED_OR_FALSE', kb.outdated_claims, (c) => ({
    id: c.id,
    title: 'outdated_claim',
    text: `Claim: "${c.claim}" | Why false/outdated: ${c.reasonFalseOrOutdated}`,
    source: `${c.origin} (${c.originRef})`,
    evidence: c.authoritativeSource,
  }));

  pushArray('UNCONFIRMED_OBSERVATION', kb.unconfirmed_observations, (u) => ({
    id: u.id,
    title: 'unconfirmed',
    text: `${u.observation} (Impact: ${u.impact})`,
    source: u.source,
    evidence: u.impact,
  }));

  pushArray('WORKCELL_CHANGE', kb.workcell_changes, (w) => ({
    id: w.id,
    title: 'workcell_change',
    text: w.change,
    source: w.source,
    evidence: w.evidence,
  }));

  pushArray('SOURCE_REFERENCE', kb.source_references, (s) => ({
    id: 'SRC',
    title: s.path,
    text: s.role,
    source: s.path,
    evidence: s.role,
  }));

  pushArray('UNRESOLVED_QUESTION', kb.unresolved_questions, (q) => ({
    id: q.id,
    title: 'open_question',
    text: `${q.question} -> ${q.investigationTarget}`,
    source: q.source,
    evidence: q.investigationTarget,
  }));

  pushArray('RECOMMENDED_ACTION', kb.recommended_actions, (a) => ({
    id: a.id,
    title: `priority=${a.priority}`,
    text: a.action,
    source: a.evidence,
    evidence: a.evidence,
  }));

  if (kb.physical_constraints && typeof kb.physical_constraints === 'object') {
    const pc = kb.physical_constraints;
    for (const [key, val] of Object.entries(pc)) {
      if (key === 'source') continue;
      records.push({
        section: 'PHYSICAL_CONSTRAINT',
        id: `PC:${key}`,
        title: key,
        text: typeof val === 'string' ? val : JSON.stringify(val),
        source: pc.source || 'packages/robot-model/index.js',
        evidence: `${pc.source || 'packages/robot-model/index.js'} -> ${key}`,
      });
    }
  }

  return records;
}

function searchRecords(records, query) {
  const needle = query.trim().toLowerCase();
  return records.filter((rec) => {
    const haystack = [rec.section, rec.id, rec.title, rec.text, rec.source, rec.evidence]
      .filter(Boolean)
      .join('\n')
      .toLowerCase();
    return haystack.includes(needle);
  });
}

function main() {
  const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const jsonMode = process.argv.includes('--json');
  const query = args.join(' ').trim();

  if (!query) {
    console.error('Usage: node candidate/black-box/lookup.js <keyword>');
    console.error('Example: node candidate/black-box/lookup.js speedScale');
    process.exit(1);
  }

  let kb;
  try {
    kb = loadFacts(FACTS_PATH);
  } catch (err) {
    console.error(`Error loading knowledge base: ${err.message}`);
    process.exit(1);
  }

  const records = collectSearchableRecords(kb);
  const matches = searchRecords(records, query);

  if (jsonMode) {
    console.log(JSON.stringify({ query, matchCount: matches.length, matches }, null, 2));
    return;
  }

  console.log(`\n=== ATLAS Black Box Lookup: "${query}" (${matches.length} match${matches.length === 1 ? '' : 'es'}) ===\n`);
  if (matches.length === 0) {
    console.log('No matching entries found.');
    return;
  }

  for (const m of matches) {
    console.log(`[${m.section}] ${m.id} (${m.title})`);
    console.log(`  Detail   : ${m.text}`);
    console.log(`  Source   : ${m.source}`);
    if (m.evidence && m.evidence !== m.source) {
      console.log(`  Evidence : ${m.evidence}`);
    }
    console.log('');
  }
}

main();
