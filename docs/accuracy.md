# Accuracy

[Overview](../README.md)

## Pitches

It depends on the song. A ballad with slow background music and a strong voice is easier than a rock song with loud
background music and a rough voice. With version 2.3.0 and separated vocals, half of the 288 songs below get between 82 and
93 % of the notes right and 45 % of the songs more than 90 %, but one in twenty less than about 65 %, and the worst
song 17 %.

Measured end-to-end on the 288 songs of the [timing measurement](#automatic-timing) (not used for training or tuning), version 2.1.0
gets 84.8 % of the notes exact (85.6 % with vocals), version 2.0.0 84.9 % (85.8 %). Version 2.2.0 uses the models of
2.1.0 and gives the same pitches; version 2.3.0 does so too without vocals and gets 85.7 % with those of SC-Former.
These models were trained without the notes whose label four other votes contradict
(RMVPE and the network of version 2.0.0, each on the mix and on the vocals, agree on another pitch class; in listening
checks of such notes of at least 0.15 s the label alone was right in none of 55 decided cases). On the 94 % of the notes
without this flag they get 89.0 % (90.0 % with vocals), the models of 2.0.0 88.8 % (89.8 %); on the flagged notes they
agree with the note file less often (16.6 % against 22.4 %, with vocals 14.4 % against 21.3 %).

How the parts of the pitch detection contribute: [how it works](how-it-works.md).

## Automatic timing

### Version 2.1.0 on 288 independent songs

Version 2.1.0 was measured on 288 songs not used for training or tuning (138 German, 111 English, 39 in other
languages; earlier runs on them helped decide which changes ship), with the lyrics and the syllables of their note
files as input and against the timing of these files (means over the songs):
51 % of the words start within 50 ms of the file, 83 % within 100 ms, and 2.5 % are more than half a second off; 81 %
of the lines start within 100 ms (German 54 / 85 / 1.7 / 82 %, English 46 / 82 / 3.7 / 79 %). The syllable split of
the tool itself (dictionary, else Pyphen) was not part of this measurement. On 249 validation songs, with the text of
their note files, it moved these measures by at most 0.12 points in English and German compared with the syllables of
the note files (mean differences; within the 95 % intervals English line starts could lose up to 0.37 points), and
slightly fewer note starts match the file within 50 ms (F1 -0.2 / -0.4 points).

### Syllables of the other languages

Version 2.1.0 split the words of all other languages as if they were English. With the rules of their own language
59.9 % instead of 55.7 % of the note starts match the file within 50 ms (F1), 60.4 % with the syllables of the note
files (338 songs in the ten languages, 319 of them training songs measured with models that did not hear them). The
rules find the number of syllables of the note files for 91 to 98 % of the words, in Japanese for 87 %, because the
files follow two customs there ("hon-tou" and "ho-n-to-u"); this was measured on 357 songs whose words had not been
looked at before. The last refinements of the rules came after that, and for them words of all songs were looked at.

### Lyrics that do not match the recording

The wildcard and the search for repeats are new in version 2.2.0. They were measured on validation songs, on which their
settings were chosen as well, so the gain may be a little smaller on other songs:

| lyrics | measure | 2.1.0 | 2.2.0 |
|---|---|---|---|
| from the web (188 songs) | words more than half a second off | 3.2 % | 1.2 % |
| | words found within 100 ms (missing and additional words count as errors) | 79.2 % | 81.8 % |
| text of the note file (249 songs) | words more than half a second off | 2.1 % | 1.5 % (`--exact-lyrics`: 1.4 %) |
| | lines that start within 100 ms | 86.0 % | 87.0 % |

These numbers were measured with the vocal separation of the versions 2.1 and 2.2 (Demucs). With SC-Former (version
2.3.0), on the same songs, 1.6 instead of 1.5 % of the words are more than half a second off with the text of the note
file, and 1.5 instead of 1.2 % with lyrics from the web; the other measures stay the same within 0.2 points.

### Versions 2.1.0 to 2.3.0 on the 288 songs

On the 288 songs above, on which none of these settings was chosen, the gain of version 2.2.0 is confirmed, and both
separations are equally good (lyrics and syllables of the note files):

| measure | 2.1.0 | 2.2.0 (Demucs) | 2.3.0 (SC-Former) |
|---|---|---|---|
| words more than half a second off | 2.5 % | 1.7 % | 1.5 % |
| words that start within 50 ms | 50.9 % | 51.4 % | 51.6 % |
| words that start within 100 ms | 83 % | 84 % | 84 % |
| lines that start within 100 ms | 81 % | 82 % | 82 % |

Over all songs the difference between the two separations is not more than chance. German songs lost a little (1.0 instead
of 0.7 % of the words more than half a second off), English songs gained (2.2 instead of 2.9 %); a few songs make up most
of both.

### The list of uncertain lines

The list of uncertain lines was checked on the validation songs with version 2.2.0. With the text of the note file 3.4 % of
the lines are listed; they hold 65 % of the words that are more than half a second off, and 59 % of them really have such a
word. With lyrics from the web 5.0 % are listed, 46 % and 39 %. Correcting them once with `@1:15` removed 39 % of the words
that are more than half a second off (web: 24 %), simulated with times that are up to half a second off themselves. On the
288 songs the list finds less: version 2.3.0 lists 3.4 % of the lines, and they hold 47 % of these words (version 2.2.0:
53 %); 54 % of the lines really have one, and correcting them once removed 30 %.
