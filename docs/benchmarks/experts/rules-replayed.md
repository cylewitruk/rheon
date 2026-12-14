# Rules of what to keep, replayed

**What was measured.** One recorded session of 698 tokens, three topics, decoding only ([the session](picks-already-loaded.md) of
GLM-5.3-Flash whose picks were counted too), replayed under rules of what a store keeps, with room for 13 to 48% of the experts
that were used: loads, next to dropping the least recently used. Settings were chosen before the third topic, which is what counts
here. Loads, not waits: the replay has no clock. No revision was recorded; the counts came with
[#12](https://github.com/cylewitruk/rheon/pull/12).

| Rule | Loads, next to least recently used |
| ---- | ---- |
| `Faded`, half after 3 and 24 steps, the slow count times ½ | **5 to 12% fewer**, but 1% more with room for 48% on a host that owns less than half |
| `Popular` around `Faded`, up to half the room | As many as without the group, to a tenth of a percent |
| `Popular` around `Recent`, three quarters of the room | 3 to 10% fewer, nothing with room for 48% |
| Learned from how often experts came back, by age and count | 6 to 13% fewer, and worse at first. Not built |
| Knowing the future | 48 to 60% fewer |

A long memory, or a group of nearly all the room, can load more than least recently used. One session isn't enough to choose a
default by, and loads aren't waits. `Faded` became the default later, by [runs](reading.md#rules-that-count-a-prompts-rows), with
other settings.
