# Agent mode vs plain answers

Agent mode (`app/answer/agent.py`, `POST /ask/agent`) gives Claude Haiku 5.5 a `search_docs` tool instead of the top 5 chunks up front. Claude searches for each part of the question, up to 4 times, then answers. Citations are checked against every chunk the searches returned, the same way as plain answers.

It was run on the 7 eval questions whose expected answer spans two or more docs pages (q27, q31 and the five "multi" questions), and compared with the same 7 questions from the baseline run (`evals/runs/20261203-122039-full.json`). Both were graded by the same judge.

## Results

| | Plain | Agent |
| --- | --- | --- |
| Judged correct | 4 of 7 | 6 of 7 |
| Judged partly right | 3 of 7 | 1 of 7 |
| Judged wrong | 0 | 0 |
| Searches per question | 1 | 1.9 on average (1 to 2) |
| Expected pages cited | 11 of 15 | 12 of 15 |
| Answer cost, 7 questions | $0.0025 | $0.0053 |
| Answer cost per question | about $0.0004 | about $0.0008 |

| Question | Plain | Agent | What changed |
| --- | --- | --- | --- |
| q41 Stop publishing a capitalised title, and where to register the code | partly | correct | The second search found the registration page (AddNotificationHandler in a composer), which plain search missed. |
| q43 Production URL and forcing HTTPS | partly | correct | A separate search for HTTPS redirection found `app.UseHttpsRedirection()`. |
| q31 Block List vs Block Grid | partly | partly | Both missed the return types; the agent reached both pages but not the section that lists them. |
| q27, q42, q44, q45 | correct | correct | No change. |

The time per question isn't a fair comparison here: every search waits for Voyage's free tier (3 requests a minute), so an extra search added about a minute. Without that limit, each extra search adds about a second, and each extra Claude call one to two.

## When agent mode is worth it

- **Worth it:** questions with two parts that live on different pages ("how do I do X, and where do I register it?"). A single search ranks one page high and the other drops out of the top 5; a second, focused search finds it.
- **Not worth it:** single-topic questions, which are most of the eval set. Plain search already finds the right page in the top 5 for all of them, so the agent would roughly double the cost and add a Claude round trip for no gain.
- **In the app:** plain answers are the default (`/ask`, `/ask/stream`), and agent mode is a separate endpoint (`/ask/agent`) for questions with two parts.

## Why the loop is capped

- **Cost and time are bounded:** at most 4 searches and 5 Claude calls a question, so the worst case is known before the call, and the monthly budget check covers each call.
- **No endless loops:** a model that keeps rephrasing the same query never finishes on its own. After the 4th search, tools are switched off and Claude must answer with what it has.
- **In practice the cap wasn't hit:** the agent used 1 or 2 searches on these questions.
