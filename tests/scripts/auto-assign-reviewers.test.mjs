import test from 'node:test';
import assert from 'node:assert/strict';
import { autoAssignReviewers } from '../../src/scripts/auto-assign-reviewers.mjs';

const repo = { owner: 'owner', repo: 'project' };
const run = {
  event: 'pull_request',
  conclusion: 'failure',
  head_sha: 'abc',
  head_branch: 'branch',
  head_repository: { full_name: 'fork/project' },
};
const pull = {
  number: 12,
  user: { login: 'contributor' },
  assignees: [],
  head: { sha: 'abc', ref: 'branch', repo: { full_name: 'fork/project' } },
};

function createGithub({ pulls = [pull], requested = [], reviews = [] } = {}) {
  const effects = [];
  let currentPull = pulls[0];
  const github = {
    paginate: async (endpoint, parameters) => {
      if (endpoint === github.rest.pulls.list) return currentPull ? [currentPull] : [];
      if (endpoint === github.rest.pulls.listReviews) {
        effects.push(['reviews', parameters]);
        return reviews;
      }
      throw new Error('Unexpected paginated endpoint');
    },
    rest: {
      issues: {
        addAssignees: async parameters => effects.push(['assign', parameters]),
      },
      pulls: {
        list: async () => ({ data: pulls }),
        listRequestedReviewers: async () => ({ data: { users: requested } }),
        listReviews: async () => ({ data: reviews.slice(0, 100) }),
        requestReviewers: async parameters => effects.push(['review', parameters]),
      },
    },
  };
  return { github, effects, setPull: value => { currentPull = value; } };
}

async function invoke(github, payload = { workflow_run: run }) {
  await autoAssignReviewers({ github, context: { repo, payload } });
}

test('assigns the author and requests a reviewer on a matching fork pull', async () => {
  const { github, effects } = createGithub();
  await invoke(github);
  assert.deepEqual(effects.map(([effect, value]) => [effect, value.assignees ?? value.reviewers]), [
    ['assign', ['contributor']],
    ['reviews', undefined],
    ['review', ['saattrupdan']],
  ]);
});

test('uses requested workflow runs regardless of conclusion, including draft pulls', async () => {
  const { github, effects } = createGithub();
  await invoke(github, { workflow_run: { ...run, conclusion: null } });
  assert.ok(effects.some(([effect]) => effect === 'assign'));
  assert.ok(effects.some(([effect]) => effect === 'review'));
});

test('ignores a self-review and existing requests or reviews, paginating reviews', async () => {
  const assignedSelf = { ...pull, user: { login: 'saattrupdan' } };
  const self = createGithub({ pulls: [assignedSelf] });
  await invoke(self.github);
  assert.equal(self.effects.some(([effect]) => effect === 'review'), false);

  const requested = createGithub({ requested: [{ login: 'saattrupdan' }] });
  await invoke(requested.github);
  assert.ok(requested.effects.some(([effect]) => effect === 'reviews'));
  assert.ok(!requested.effects.some(([effect]) => effect === 'review'));

  const reviews = Array.from({ length: 101 }, (_, index) => ({
    user: { login: index === 100 ? 'saattrupdan' : `reviewer-${index}` },
  }));
  const reviewed = createGithub({ reviews });
  await invoke(reviewed.github);
  assert.ok(!reviewed.effects.some(([effect]) => effect === 'review'));
  assert.ok(reviewed.effects.some(([effect]) => effect === 'reviews'));
});

test('does not match spoofed fork metadata or a changed head SHA', async () => {
  for (const candidate of [
    { ...pull, head: { ...pull.head, repo: { full_name: 'other/project' } } },
    { ...pull, head: { ...pull.head, sha: 'changed' } },
  ]) {
    const { github, effects } = createGithub({ pulls: [candidate] });
    await invoke(github);
    assert.deepEqual(effects, []);
  }
});

test('ignores non-pull requests and empty pull_requests from fork workflow runs', async () => {
  const { github, effects } = createGithub({ pulls: [] });
  await invoke(github, { workflow_run: { ...run, event: 'push' } });
  await invoke(github, { workflow_run: { ...run, pull_requests: [] } });
  assert.deepEqual(effects, []);
});

test('repeated runs avoid repeated assignment and reviewer requests', async () => {
  const { github, effects, setPull } = createGithub();
  github.rest.issues.addAssignees = async parameters => {
    effects.push(['assign', parameters]);
    setPull({ ...pull, assignees: [{ login: 'contributor' }] });
  };
  let requested = [];
  github.rest.pulls.listRequestedReviewers = async () => ({ data: { users: requested } });
  github.rest.pulls.requestReviewers = async parameters => {
    effects.push(['review', parameters]);
    requested = [{ login: 'saattrupdan' }];
  };
  await invoke(github);
  await invoke(github);
  assert.equal(effects.filter(([effect]) => effect === 'assign').length, 1);
  assert.equal(effects.filter(([effect]) => effect === 'review').length, 1);
});
