export async function autoAssignReviewers({ github, context }) {
  const run = context.payload.workflow_run;
  if (!run || run.event !== 'pull_request') return;
  const repo = context.repo;
  const pulls = await github.paginate(github.rest.pulls.list, { ...repo, state: 'open', per_page: 100 });
  const pull = pulls.find(candidate => candidate.head.sha === run.head_sha && candidate.head.ref === run.head_branch && candidate.head.repo?.full_name === run.head_repository?.full_name);
  if (!pull) return;
  const author = pull.user.login;
  const reviewers = ['saattrupdan'].filter(reviewer => reviewer !== author);
  if (!pull.assignees.some(assignee => assignee.login === author)) {
    await github.rest.issues.addAssignees({ ...repo, issue_number: pull.number, assignees: [author] });
  }
  if (!reviewers.length) return;
  const requests = await github.rest.pulls.listRequestedReviewers({ ...repo, pull_number: pull.number });
  const reviewed = await github.paginate(github.rest.pulls.listReviews, { ...repo, pull_number: pull.number, per_page: 100 });
  const alreadyRequested = requests.data.users.some(user => reviewers.includes(user.login));
  const alreadyReviewed = reviewed.some(review => reviewers.includes(review.user.login));
  if (!alreadyRequested && !alreadyReviewed) await github.rest.pulls.requestReviewers({ ...repo, pull_number: pull.number, reviewers });
}
