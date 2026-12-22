import { getCollection, type CollectionEntry } from 'astro:content';

export type SuiteEntry = CollectionEntry<'suites'>;
export type TaskEntry = CollectionEntry<'tasks'>;
export type SubmissionEntry = CollectionEntry<'entries'>;
export type ScoreEntry = CollectionEntry<'scores'>;

export function summarizeScores(scores: Array<{ pass: boolean; error?: unknown }>) {
  let attempts = 0;
  let passes = 0;
  for (const score of scores) {
    attempts++;
    if (score.error == null && score.pass) passes++;
  }
  return { attempts, passes, passRate: attempts ? passes / attempts : 0 };
}

export function shortTaskSummary(task: TaskEntry['data']) {
  if (task.short_description) return task.short_description;
  const plain = task.description.replace(/[#*_`>\[\]()]/g, '').trim();
  const firstSentence = plain.match(/^[^.!?]+[.!?]/)?.[0] ?? plain;
  return firstSentence.length > 160 ? `${firstSentence.slice(0, 157).trimEnd()}…` : firstSentence;
}

export async function loadBenchmarkGraph() {
  const [suites, tasks, entries, scores] = await Promise.all([
    getCollection('suites'),
    getCollection('tasks'),
    getCollection('entries'),
    getCollection('scores'),
  ]);

  const suitesById = new Map(suites.map(s => [s.id, s]));
  const tasksById = new Map(tasks.map(t => [t.id, t]));
  const entriesById = new Map(entries.map(e => [e.id, e]));

  const suiteByTask = new Map<string, SuiteEntry>();
  for (const suite of suites) {
    const seen = new Set<string>();
    for (const taskId of suite.data.tasks) {
      if (seen.has(taskId)) {
        throw new Error(`suites/${suite.id}.json lists task "${taskId}" more than once`);
      }
      seen.add(taskId);
      if (!tasksById.has(taskId)) {
        throw new Error(`suites/${suite.id}.json references unknown task "${taskId}"`);
      }
      const existing = suiteByTask.get(taskId);
      if (existing) {
        throw new Error(`task "${taskId}" belongs to both "${existing.id}" and "${suite.id}"`);
      }
      suiteByTask.set(taskId, suite);
    }
  }

  for (const task of tasks) {
    if (!suiteByTask.has(task.id)) {
      throw new Error(`tasks/${task.id}.json does not belong to any suite in site/suites/*.json`);
    }
  }

  const entriesBySuite = new Map<string, SubmissionEntry[]>();
  const aliasKindBySuite = new Map<string, SubmissionEntry['data']['policy']['kind']>();
  for (const entry of entries) {
    const parts = entry.id.split('/');
    if (parts.length !== 2) {
      throw new Error(`scores/${entry.id}/entry.json must live at scores/{suite}/{entry}/entry.json`);
    }
    const [suiteId] = parts;
    if (!suitesById.has(suiteId)) {
      throw new Error(`scores/${entry.id}/entry.json has no matching suite "${suiteId}"`);
    }
    if (entry.data.alias) {
      const aliasKey = `${suiteId}/${entry.data.alias}`;
      const existingKind = aliasKindBySuite.get(aliasKey);
      if (existingKind && existingKind !== entry.data.policy.kind) {
        throw new Error(`scores/${entry.id}/entry.json alias "${entry.data.alias}" mixes "${existingKind}" and "${entry.data.policy.kind}" policies`);
      }
      aliasKindBySuite.set(aliasKey, entry.data.policy.kind);
    }
    const list = entriesBySuite.get(suiteId) ?? [];
    list.push(entry);
    entriesBySuite.set(suiteId, list);
  }

  const scoresByKey = new Map<string, ScoreEntry['data']>();
  for (const score of scores) {
    const parts = score.id.split('/');
    if (parts.length !== 3) {
      throw new Error(`scores/${score.id}.json must live at scores/{suite}/{entry}/{task}.json`);
    }
    const [suiteId, entrySlug, taskId] = parts;
    const entryKey = `${suiteId}/${entrySlug}`;
    const suite = suitesById.get(suiteId);
    if (!suite) {
      throw new Error(`scores/${score.id}.json has no matching suite "${suiteId}"`);
    }
    if (!entriesById.has(entryKey)) {
      throw new Error(`scores/${score.id}.json is missing scores/${entryKey}/entry.json`);
    }
    if (!suite.data.tasks.includes(taskId)) {
      throw new Error(`scores/${score.id}.json task "${taskId}" is not in suite "${suiteId}"`);
    }
    scoresByKey.set(score.id, score.data);
  }

  const aliasTaskSeen = new Map<string, string>();
  for (const entry of entries) {
    if (!entry.data.alias) continue;
    const [suiteId] = entry.id.split('/');
    const suite = suitesById.get(suiteId)!;
    for (const taskId of suite.data.tasks) {
      const batch = scoresByKey.get(`${entry.id}/${taskId}`);
      if (!batch || !batch.scores.length) continue;
      const key = `${suiteId}/${entry.data.alias}/${taskId}`;
      const prev = aliasTaskSeen.get(key);
      if (prev) {
        throw new Error(`scores/${entry.id}/${taskId}.json duplicates task "${taskId}" under alias "${entry.data.alias}" (already in scores/${prev}/${taskId}.json)`);
      }
      aliasTaskSeen.set(key, entry.id);
    }
  }

  return {
    suites,
    tasks,
    entries,
    scores,
    suitesById,
    tasksById,
    entriesBySuite,
    suiteByTask,
    scoresByKey,
  };
}
