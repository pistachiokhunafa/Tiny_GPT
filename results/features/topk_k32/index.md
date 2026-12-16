# Feature labelling sheet: topk_k32

Scanned 5,010,240 held-out train tokens. Proposed labels are Claude's proposals; fill in the Label and Verdict columns (single / mixed / unclear).

| Latent | Group | Freq (% tokens) | Label (Claude, not yet reviewed by Vishal) | Label (Vishal) | Verdict |
| --- | --- | --- | --- | --- | --- |
| [16](feature_16.md) | random | 0.4980 | story boundary: <|endoftext|> before a new story |  | single |
| [100](feature_100.md) | random | 0.2433 | 'done/do' in an angry adult's 'What have you done?' |  | single |
| [135](feature_135.md) | random | 0.1428 | 'if/why' introducing a question after 'asked' |  | single |
| [206](feature_206.md) | random | 0.0829 | 'of' in 'some of' |  | single |
| [250](feature_250.md) | random | 0.1199 | word-internal pieces of rarer words (com-f-y, ex-amp-le) |  | mixed |
| [460](feature_460.md) | random | 0.7627 | person/animal revealed after 'It was the ...' |  | single |
| [493](feature_493.md) | random | 0.1929 | garbled opening quote before 'Let's' (+ 'Of course') |  | mixed |
| [548](feature_548.md) | random | 0.4073 | 'there' in 'many animals there' |  | single |
| [1070](feature_1070.md) | random | 0.2416 | full stop after the protagonist's name in the opening ('named Tim.') |  | single |
| [1077](feature_1077.md) | random | 0.0849 | verb 'pet' (petting an animal) |  | single |
| [1647](feature_1647.md) | random | 1.7185 | noun being chosen ('a different stone', 'choose one balloon') |  | single |
| [1697](feature_1697.md) | random | 0.2133 | 'Let' in dialogue 'Let's ...' |  | single |
| [1839](feature_1839.md) | random | 0.6803 | 'it' in 'show it to her friends' |  | single |
| [1879](feature_1879.md) | random | 0.2765 | bugs and spiders |  | single |
| [2414](feature_2414.md) | random | 0.0375 | word piece 'und' in 'laundry' |  | single |
| [2595](feature_2595.md) | random | 0.7096 | 'the' after 'walk on' (before beach, trail) |  | single |
| [2954](feature_2954.md) | random | 0.1186 | 'down' after 'slide' |  | single |
| [3079](feature_3079.md) | random | 0.1009 | 'cat' as the opening character |  | single |
| [3120](feature_3120.md) | random | 0.0562 | 'else' in 'something else' |  | single |
| [3323](feature_3323.md) | random | 0.1246 | 'off' after 'fell' |  | single |
| [3326](feature_3326.md) | random | 0.2524 | 'on' in 'hold on' |  | single |
| [3396](feature_3396.md) | random | 0.1513 | 'and' in 'pull and push/tug' (fighting over a toy) |  | single |
| [3426](feature_3426.md) | random | 0.4435 | object of 'hugged' |  | single |
| [3710](feature_3710.md) | random | 0.1896 | word pieces in 'lie', 'bruised' |  | mixed |
| [3868](feature_3868.md) | random | 0.9213 | 'was' in the apology 'I didn't know it was yours' |  | single |
| [3887](feature_3887.md) | random | 0.0797 | 'time' in 'had a great/wonderful time' |  | single |
| [3969](feature_3969.md) | random | 0.0676 | 'strange' in 'saw/heard something strange' |  | single |
| [4109](feature_4109.md) | random | 0.1667 | object of 'wash' (hands, off) |  | single |
| [4463](feature_4463.md) | random | 0.2182 | 'day' in 'Every day' |  | single |
| [4474](feature_4474.md) | random | 0.1726 | 'adm' (start of 'admire') |  | single |
| [4689](feature_4689.md) | random | 0.8065 | 'and' after a character sees something ('saw a big slide and wanted ...') |  | single |
| [4971](feature_4971.md) | random | 2.2023 | winning a race/contest (win, won, wins) |  | single |
| [4996](feature_4996.md) | random | 0.1348 | the word 'wood' (forest or material) |  | single |
| [5191](feature_5191.md) | random | 1.5293 | 'one' in 'and one day' |  | single |
| [5192](feature_5192.md) | random | 0.0831 | 'asleep/sleep' after 'fell'/'went to' (falling asleep) |  | single |
| [5254](feature_5254.md) | random | 0.1906 | 'friend' in "Lily's friend, Timmy, came over" |  | single |
| [5296](feature_5296.md) | random | 0.1677 | 'decided' in 'One day, they decided to' |  | single |
| [5581](feature_5581.md) | random | 0.2408 | story-closing 'And' ('And they all lived happily ever after') |  | single |
| [5725](feature_5725.md) | random | 0.0315 | verb 'load' |  | single |
| [5940](feature_5940.md) | random | 0.1916 | word pieces in 'footprints', 'Christmas' |  | mixed |
| [1646](feature_1646.md) | frequent | 54.7916 | dense near-constant direction, largest at story boundaries |  | unclear |
| [5852](feature_5852.md) | frequent | 39.3223 | dense; strongest at story boundaries |  | unclear |
| [4894](feature_4894.md) | frequent | 35.0660 | predicts a character name next (story start) |  | mixed |
| [2342](feature_2342.md) | frequent | 28.2714 | after a story's ending; predicts 'Once' or a main character's name |  | mixed |
| [5400](feature_5400.md) | frequent | 27.5509 | middle 'o' in impossible/aboard + garbled bytes |  | mixed |
| [5878](feature_5878.md) | frequent | 24.0653 | weak dense; wrap-up narration ('Ever since', 'that's how') |  | unclear |
| [2864](feature_2864.md) | frequent | 21.3376 | weak dense; 'the' in descriptive narration |  | unclear |
| [164](feature_164.md) | frequent | 15.9808 | second item of an 'X and Y' list |  | single |
| [3707](feature_3707.md) | frequent | 14.6345 | noun after 'their' (their mom/toy) |  | single |
| [4055](feature_4055.md) | frequent | 12.7595 | sentence-initial subject in a character description |  | mixed |
