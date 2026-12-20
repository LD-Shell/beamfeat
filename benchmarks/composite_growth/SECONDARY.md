# Secondary comparison on the original training fits

The two earlier exponential failures exposed a problem with grouping.
The dominant feature contains more than one division. Removing every
feature that shares any of those divisors also removes most of the
useful signal. In the two historical fits the loss check therefore
rejected a group refit. Dropping only the terms with a ratio inside
an exponential cost 0.00272 and 0.00259 training R² respectively.

While independent fits were running and before reading their outcomes,
we added a comparison reusing the Structural refit already made for
every split. Keep it only if training R² falls by at most 0.005.
Otherwise retain Original. Call this rule Selective. Use the recorded
coefficient refit and training loss only. Report Structural's CPU as
a lower bound because the archive does not separate the loss check
for that subset. No other fitted settings or analysis thresholds change.

This is a secondary analysis. Keep it separate from the seven
[planned rules](PROTOCOL.md). The historical examples that prompted
it cannot establish benefit. In particular the weak exponential with
a valid continuation is a counterexample to the training loss criterion.
