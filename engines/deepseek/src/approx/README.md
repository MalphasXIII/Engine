# eng_approx

The decisions of the fast mode. Exact mode returns the model's own choice, with the same bits as `model::route`.

- `Chooser::choose` can replace an expert that is still on the SSD by the next candidate present in memory, if the score gap is small enough. An absent expert that any position must load is kept by all of them; the result does not depend on the order of the positions.
- `Chooser::settle` reads what the cache skipped and can give its weight back to the others.
- `approx_sim` compares settings on a routing trace. Its `--synthetic` choices are random: only good to compare settings with each other.

Experts of a position come out in the router's order (decreasing biased score), so that the sum of the weights rounds as in the reference. Four positions take 0.4 us.
