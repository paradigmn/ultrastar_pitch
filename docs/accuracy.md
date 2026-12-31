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
With the current development models (`pitchnet_2026_12_29` multiscale 3-window frame model + `context_v2_ensemble_2026_12_29`
+ de-biased sharpness refinement and fixed timing check), accuracy rises to **86.5 % on the mix** (`+1.7` points over 2.3.0,
`213` songs better vs. `51` worse) and **87.2 % with SC-Former vocals** (`+1.4` points, `200` vs. `62`); on notes shorter than
0.15 s (`43 %` of all holdout notes) from `78.8 -> 80.7 %` (mix) and `80.0 -> 81.3 %` (with vocals). On complete auto-timed
product files, pitch class accuracy improves from `85.0 -> 85.7 %` (`+0.6` points).
These models were trained without the notes whose label four other votes contradict
(RMVPE and the frame network, each on the mix and on the vocals, agree on another pitch class; in listening
checks of such notes of at least 0.15 s the label alone was right in none of 55 decided cases). On the ~94 % of the notes
without this flag, the current models reach **90.4 %** on the mix (`88.7 %` in 2.3.0) and **91.2 %** with vocals (`89.9 %` in 2.3.0).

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

### Versions 2.1.0 to current (`next`) on the 288 songs

On the 288 songs above, on which none of these settings was chosen, the gain of version 2.2.0 is confirmed, both
separations are equally good, and the V2 onset reranker + fixed monotonic Viterbi (`next`) eliminate all 62 out-of-order
onset pairs while improving the product path (`F100 83.6 -> 83.7 %`, `text_p100 84.5 -> 84.6 %`) and syllable/melisma structure
(lyrics and syllables of the note files below):

| measure | 2.1.0 | 2.2.0 (Demucs) | 2.3.0 (SC-Former) | next (Reranker V2 + fixed Viterbi) |
|---|---|---|---|---|
| words more than half a second off | 2.5 % | 1.7 % | 1.53 % | 1.51 % |
| words that start within 50 ms | 50.9 % | 51.4 % | 51.63 % | 51.72 % |
| words that start within 100 ms | 83 % | 84 % | 84.33 % | 84.39 % |
| lines that start within 100 ms | 81 % | 82 % | 82.49 % | 82.47 % |

Over all songs the difference between the two separations is not more than chance. German songs lost a little with SC-Former
(1.0 instead of 0.7 % of the words more than half a second off), English songs gained (2.2 instead of 2.9 %); a few songs make up most
of both. With Reranker V2 (`next`), the pre-registered oracle-syllable (`hyph`) holdout criterion was missed (`word_rel_p100`
`+0.05 [-0.04, +0.14]`, not significant), while the default product path (`F100 +0.11 [+0.01, +0.21]`, `text_p100 +0.11 [+0.01, +0.21]`)
and syllable/melisma structure (`syl_cen_rel_p50 +0.13*`, `frame_iou +0.09*`, `melisma_acc +0.11*`) improved and all 62
out-of-order Viterbi onset pairs were eliminated. By language, English (`+0.20*` product path `F100`, `+0.29*` `word_rel_p50`)
and German (`+0.12*` product path `F100`) gain cleanly, whereas the 39 songs in other languages show a dip at the `<50 ms`
threshold (`-0.68 [-1.26, -0.16]` on `hyph word_rel_p50`, `-0.29 [-0.77, +0.16]` on product-path `text_p50`) with `gt500` and
`rel_p100` slightly improved.

### The list of uncertain lines

Evaluating `line_confidence` after `close_line_gaps` drives most of the improvement in recall and precision; refitting the
weights on the repaired line times (`next`, `RISK_LIMIT = 0.33`) mainly tightens the operating point to a slightly shorter
list with higher file-text precision at nearly unchanged AUC:

* On the 249 validation songs (SC-Former + Reranker V2): `3.5 %` of lines listed hold **`70.5 %`** of the gross words
  (`68.0 %` before; `72.0 %` post-repair before refit), **`64.1 %`** precision (`58.3 %`), AUC `0.9724 -> 0.9802`. With
  lyrics from the web (188 songs): `4.3 %` listed, **`66.1 %`** gross words held (`61.7 %`; `69.3 %` before refit),
  **`53.2 %`** precision (`45.4 %`), AUC `0.9315 -> 0.9546`.
* On the 288 independent holdout songs: `3.5 %` of lines listed (`3.4 %` in 2.3.0) hold **`50.9 %`** of the gross words
  (`47.4 %` in 2.3.0; `53 %` in 2.2.0 with HTDemucs), **`58.9 %`** precision (`54.3 %`), AUC `0.9144 -> 0.9217`. This
  still falls short of the **60 % recall target**, with wide uncertainty because a few songs hold a large share of all
  misplaced words. Under an upper-bound simulation (error-free placement of the first misplaced word in each wrong listed
  line), one correction round lowers gross errors by **`34 %`** (`1.45 -> 0.96 %`, vs. `-30 %` in 2.3.0).
