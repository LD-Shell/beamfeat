# Secondary check on the cost of refitting

The primary [protocol](PROTOCOL.md) considers every eligible setting.
While those fits were running we added one secondary analysis to
measure how much this costs relative to comparing only two finalists.
Keep both analyses separate.

For each split and grid take the score winner and the fold-size
winner from the frozen training choices. Take the smaller of their
two refitted equations, preferring the score winner for equal sizes.
If the two configurations coincide on the full training data, charge
a single final fit. Otherwise charge two final fits and both equation
exports. The method needs the same fold CPU as fold size.

The two finalists were already scored for the primary comparison.
Replay this decision using just their indices, the training alias
map and their refitted sizes. Use the held-out results only to score
the chosen candidate. Report the change against fold size, savings
as a share of the reduction attainable by considering all eligible
settings and the number of refits. Do not use this analysis to adjust
the tolerance or to recommend a new general default.
