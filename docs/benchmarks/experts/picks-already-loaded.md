# How often a layer's picks are loaded

**What was measured.** A recorded session of GLM-5.3-Flash replayed: 698 tokens, three topics, 288 experts per layer. A host's
*list* is the group of popular experts that it keeps, which takes 90% of its room for experts. Counted: picks that are on it, and
calls or layers whose picks all are, by room. Counts, not times; no revision was recorded, and the counts came with
[#14](https://github.com/cylewitruk/rheon/pull/14).

| Host | Picks on the list | Calls with all of theirs on it |
| ---- | ---- | ---- |
| Room for 1,213 of its 6,510 experts | 58% | 16% |
| Room for 2,503 of its 5,586 | 81% | 50% |

These are one host's own calls. A layer goes on only when all hosts have theirs:

| Replayed in the same session | Layers with all on the list, on every host | In runs of two or more |
| ---- | ---- | ---- |
| Two hosts, as above | 9% | 3% |
| Two hosts, room for 2,400 and 2,503 | 21% | 11% |
| One host, room for 79% of all experts | 70% | 63% |
| One host, room for 91% | 79% | 75% |

These bound what [going on before a route is known](../../plans/05-routed-layer.md#going-on-before-its-known) could win.
