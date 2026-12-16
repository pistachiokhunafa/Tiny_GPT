# Steering plan (pre-registered before any steered generation)

SAE: `sae_main/topk_k32`. Alphas: [0, 2, 4, 8, 16] x mean activation when active.
Generation: 10 prompts x 10 samples = 100 stories per setting, 200 new tokens max, temperature 0.8, top-k 50; same seeds for every setting.
Control: random direction with the same norm, same alphas.

| Latent | Label | Measure | Words |
| --- | --- | --- | --- |
| 5581 | story ending | share of stories containing any of these words (case-insensitive) | happily ever after, that is how, that's how |
| 3079 | cat character | share of stories containing any of these words (case-insensitive) | cat, cats, kitty |
| 1879 | bugs and spiders | share of stories containing any of these words (case-insensitive) | bug, bugs, spider, spiders, beetle, beetles, ant, ants |
| 4971 | winning a contest | share of stories containing any of these words (case-insensitive) | win, wins, won, winner, prize, race |
| 5192 | falling asleep | share of stories containing any of these words (case-insensitive) | asleep, sleep, slept, sleeping, nap |

Prompts: `Once upon a time`; `One day,`; `There was a little`; `In a small town,`; `Tom and his mom`; `The sun was shining`; `A little bird`; `Lily wanted to`; `It was a rainy day`; `Max had a big`
