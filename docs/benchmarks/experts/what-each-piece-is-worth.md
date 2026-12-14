# What each piece is worth

GLM-5.3-Flash, 4 bits, on two Apple silicon hosts, by the trial program: its capabilities switched off one at a time, then all on
against all off over 24 prompts. No revision was recorded; from [#20](https://github.com/cylewitruk/rheon/pull/20).

## One off at a time

After the prompt of 283 tokens, with the defaults of then ([four layers of guesses, each row with the
counts](where-loading-waits.md#what-helped)); one piece off at a time, two rounds in a rotated order. The text is the same in
every run, with the model's own guesses off too.

| Off | ms a token | More than all on |
| ---- | ---- | ---- |
| Nothing | 107.1, 104.4 | |
| Guesses with the next layers' routers | 127.2, 127.2 | +21 |
| Each row's own guesses (rows in turns, the same counts) | 109.3, 109.7 | +4 |
| The model's own guesses of the next token | 118.2, 118.0 | +12 |
| Reads in pieces | 110.3, 112.3 | +6 |
| The serving rank's second disk | 114.5, 113.4 | +8 |
| A GPU that is kept awake | 151.8, 150.6 | +45 |
| All of these | 177.0, 183.2 | +74 |

Without a GPU kept awake, fewer experts miss (8.6 to 8.7% of the routing rank's against 11.8 to 12.2%): a slower GPU leaves the
disks more time.

After a prompt of 3,467 tokens, all on against all off: 120.4 against 206.3 ms a token, and the prompt 61.8 against 86.4 s (one
run each). After another prompt of 284 tokens, whose reply ends after 39 tokens: 99.8 and 111.4 against 192.2 and 196.0 ms a
token. After the prompt of 283 tokens, with less room for experts, all on: 107.1 ms a token with 40 and 33 GiB on the routing rank
and the serving rank, 129.1 with 32 and 26, 159.1 with 24 and 20.

## 24 prompts, all on against all off, with power

24 prompts of other kinds, 26 to 2,277 tokens long: 16 short questions (maths, a proof, Python, SQL, Rust, a bug, history,
science, biology, advice, a story, an email, a translation, a plan, a comparison, a puzzle) and 8 that paste a file of about 2,000
tokens. Up to 128 tokens each, all on (the defaults of then) and all off (no guesses with routers, no guesses of the model's own,
whole tensors, no GPU kept awake, no second disk), each once, the order alternating. Power is both hosts' CPU and GPU while
decoding, by `powermetrics`. The text is the same with all on and all off for every prompt; the model's own guesses were right 52
to 62 times in 64 to 74.

| Prompts | All on, ms a token | All off | Faster | All on, J a token | All off |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 16 short | 96.3 ± 3.1 | 209.2 ± 6.0 | 2.18 ± 0.05× | 2.54 ± 0.08 | 2.21 ± 0.10 |
| 8 long | 120.3 ± 10.5 | 239.5 ± 14.4 | 2.00 ± 0.13× | 3.04 ± 0.23 | 2.71 ± 0.62 |
| All 24 | 104.3 ± 6.1 | 219.3 ± 8.4 | 2.12 ± 0.06× | 2.71 ± 0.13 | 2.37 ± 0.23 |

(± is about a 95% interval across the prompts.) Each prompt is 1.95 to 2.28 times faster, but one (1.58). Faster costs power:
about 14% more CPU, GPU and ANE energy a token, as `powermetrics` estimates it. Everything was switched together, so which piece
costs it isn't known. The last prompts' runs shared the hosts with builds at low priority, so their times may be a little high.
