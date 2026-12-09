import test from 'node:test';
import assert from 'node:assert/strict';
import { autoAssignReviewers } from '../../src/scripts/auto-assign-reviewers.mjs';

test('assigns the PR author and requests the configured reviewer once', async () => {
  const effects = [];
  const pull = { number: 12, user: { login: 'contributor' }, head: { sha: 'abc', ref: 'branch', repo: { full_name: 'fork/project' } } };
  const github = {
    paginate: async () => [pull],
    rest: {
      issues: { addAssignees: async value => effects.push(['assign', value.assignees]) },
      pulls: {
        listRequestedReviewers: async () => ({ data: { users: [] } }),
        listReviews: async () => [],
        requestReviewers: async value => effects.push(['review', value.reviewers]),
      },
    },
  };
  await autoAssignReviewers({ github, context: { repo: { owner: 'owner', repo: 'project' }, payload: { workflow_run: { event: 'pull_request', conclusion: 'success', head_sha: 'abc', head_branch: 'branch', head_repository: { full_name: 'fork/project' } } } } });
  assert.deepEqual(effects, [['assign', ['contributor']], ['review', ['saattrupdan']]]);
});
