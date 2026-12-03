# More guessing

Step 12 of the [roadmap](../roadmap.md). Plan 7 guesses ahead in one conversation. This plan adds guessing in several conversations at once. Better guessers are separate experiments.

**Needs first:** [guessing](07-guessing-ahead.md) and [helpers](09-helpers.md). If guessing doesn't pay in one conversation, this plan moves to the end of the list.

## Several conversations in one step (1)

The first version uses plan 7's guessers, with a fixed number of guesses.

| Part | Rule |
| ---- | ---- |
| **Members** | Fixed when the step starts: each conversation's version, start and rows |
| **Rows** | One for the held token, plus one per guess. Each caller's limit on words holds |
| **Too many rows** | Whole rounds move to a later step. A round is never cut in two |
| **Widths** | A mix of conversations has its own test; a width tested in one conversation isn't enough |
| **Keeping** | Each conversation decides for itself |
| **Cancel** | That conversation keeps nothing. The others go on |

After the step, for each conversation:

| Rows kept | What happens to its state |
| ---- | ---- |
| None | Thrown away |
| Some (also when an end token was guessed right) | Repaired, as in plan 7 |
| All | Used as it is |

**Nothing is shown to anyone until every repair has worked.** If one fails, everyone keeps what they had and tries again.

### Who may guess

1. First come [plan 9's](09-helpers.md#the-main-conversation-comes-first) rules: the main conversation, then fair turns.
2. Rows that are left go to guesses. A guess gets a row if it is expected to bring more words for its time, with guessing, loading and repair counted.
3. A slow guesser of a helper never holds up the main conversation.

It is compared with writing together *without* guessing, and with guessing one at a time.

## Other guessers: three experiments

### What recordings can show

| Guesser | A recording of the words is enough? |
| ---- | ---- |
| Copying | Yes |
| A small draft model | Yes, if it runs with proven [independence](00-numbers-and-speed.md#promises). Otherwise it must read the text in the same way: cuts, turns, and what was written word by word |
| The model's own, or a trained one | No. They also need the big model's inner rows, recorded at the right places |
| Trees | Partly. It shows which path would have been right, and not what the other paths would have cost |

Recordings show how often a guesser is right. Time is measured in live runs.

### A small draft model (7)

A second, much smaller model writes guesses.

- **Same words:** its list of tokens must match, special ones too. Checked when it is loaded.
- **Its own place:** it keeps track of what *it* has read. After a round, it first goes back before any wrong word that it has read. Then it reads each kept word it hasn't read yet, once. (It may have offered its last guess without reading it.) The corrected or extra word, or the end, is held like the engine's own, and read once when it is needed.
- **Own state:** it follows the conversation, back and into forks. If it fails, its state is thrown away or built again, and there are no guesses meanwhile.
- **Memory:** its weights, states and reading of prompts take room from experts. That cost counts.

### A trained guesser (6)

A small layer that reads the big model's inner rows. It can be trained elsewhere and tried here, if it says exactly which rows and tokens it expects, and for which model. Training it inside rheon is [step 14](14-training.md).

### Trees (5)

Several choices per place, of which only one path can be right.

```text
t ─┬─ a ── c
   └─ b ── d
```

| Part | Rule |
| ---- | ---- |
| Each row | Knows its parent |
| Walking | Follow the big model's picks from the start, until one isn't in the tree, the tree ends, or the text ends. From there, plan 7's rules |
| Recurrent layers | Each row starts from its *parent's* state and window. Their matrices alone are 143 MB per state in the first target, and each open path needs its own |
| Attention | Each row sees only its ancestors and itself. The search for the best blocks must do so too; hiding the others afterwards is too late |
| First version | Forks that run one after another. They are slow, and only there to be right. Whether a faster way is built depends on how often paths are right, and on the estimated time of running them together |

## Tests

- *Same as alone:* text, scores, states and caches. Different numbers of guesses, none too; members that change; exactly the allowed width and one more.
- *Ends:* a guessed end in one conversation while another keeps all.
- *Failing:* the last repair fails beside a conversation that kept everything. Both go on from before.
- *Draft model:* all guesses right; none; a wrong one that it has read past; an end; other tokens; a failure; back and forks.
- *Trees:* each path, none, an end inside, against separate forks.
- *Fairness:* on a fake clock, with slow guessers.
- *Memory:* one byte below and at the peak, on each host.

## Not in this plan

Picking words at random. Guesses then have to be checked in another way.
