# Candidate fixed before the final evaluation

The sole candidate is **J**, the existing light forward cost together
with the beam cost. Use `node_penalty=0.0001`, `beam_penalty=0.002` and
`equation_selection=None`. All other defaults stay as in A. There is no
validation reserve or new API. The code and generators are fixed at
`4de16e5` and the [decision rules](PROTOCOL.md) at `a5bcff3`.

E, F and J met the development point-estimate requirements. Only J met
all the validation requirements. The [development](development_gates.csv)
and [validation](validation_gates.csv) tables show every criterion for
each arm. On validation, J reduced total nodes by 27.4% and median nodes
from 122 to 89.5. Its paired mean R² change was −0.00033, with a 95%
pool-bootstrap interval of [−0.00411, 0.00386]. Exact structural matches
rose from 14 to 17 of 216.

At this decision no final fit or timing record had been generated.
Compare J with A on the six reserved families using the same gates. The
other arms are descriptive. If J misses a gate, retain A. No other arm
can replace it in this evaluation. Historical results are secondary.
