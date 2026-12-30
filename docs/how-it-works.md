# How it works

[Overview](../README.md)

## Pitch detection

### Pitch model

The software takes a timed usdx project file and the corresponding audio file. The song is converted into a mono 16 kHz wav and three standardised log-frequency spectrograms (64, 128 and 256 ms Hann windows) are computed per 10 ms frame. The neural network (`pitchnet_2026_12_29`, 48,867 parameters, 3-window multiscale `stem_ch=48, ch=96`, trained on SC-Former vocals and mix with short-note frame weighting and 4-vote label-error ignoring) stacks the harmonics across all three windows and yields per-frame log probabilities of the 12 pitch classes, a voicing logit, and 72-semitone octave-register mean and variance. Legacy single-window (`pitchnet_2026_12_12`) and 1.x (`pitchnet_2020_12_14`) models remain supported via `--pitchnet-model`.

The deep learning model was trained on a large karaoke database. Details for building your own model can be found in the [dev/](../dev/README.md) folder.

### RMVPE and separated vocals

If the RMVPE model is installed, it first estimates the tuning of the voice (falling back to the mix tuning if the vocals estimate is unreliable) and the spectra are shifted by it before the network runs, so detuned songs (e.g. 432 Hz) are analysed as if they were in tune; its salience map is summed per note with exact box-overlap soft folding to the 12 pitch classes and combined with the probabilities above (log-linear, weight 0.18 on mix and 0.20 on vocals). With separated vocals the models run on the mix and on the vocals and both votes are combined (vocals weight 0.5).

Measured end-to-end on 197 songs with the models of version 2.0.0, the complete pipeline gets 83.8 % of the notes exact (84.6 % with vocals) against 78.8 % (80.3 %) with the model of the 1.x versions, and only 12.3 % of the notes are more than one semitone off (11.3 % with vocals); the network alone gets 75.4 % against 68.4 %. The old model `pitchnet_2020_12_14` stays in `ultrastar_pitch/binaries/` for comparisons (`--pitchnet-model`), and the numbers of the timing check, the repetition pooling and the key prior below were measured with it.

### Timing check

With RMVPE (or PitchNet's own voicing stream under `--no-rmvpe`) the timing of the notes is checked first: the voicing of the vocals (with `+10 ms` bias, falling back to the mix if vocals are unavailable or unclear) is cross-correlated with the on/off signal of the notes. A clear and distinctive offset (`|offset| >= 20 ms`, peak `>= 0.20`, peak/second-peak ratio `>= 1.15`) is used as the anchor and further refined within `±100 ms` by de-biased pitch sharpness (`-20 ms`), while the note file keeps its timing. Notes and audio that hardly fit together (wrong audio file) and a timing that drifts through the song (wrong `#BPM`) are reported as warnings.

### Repetitions and key

The postprocessing first shares the evidence of repeated phrases: notes at the same position of phrases with the same lyrics or the same rhythm (chorus, repeated lines) get the normalised mean of their own scores and their repetitions, each shifted by the transposition that fits best (with a small preference for zero shift to avoid spurious transpositions).

Then the pseudo key of the song is determined from a circularly transposition-equivariant key profile and its pitch class probabilities are added as a soft prior to the scores, so only uncertain notes are moved towards the key (the old hard correction snapped every out-of-key note and lost accuracy within one semitone). Historical ablation numbers measured on 197 songs with `pitchnet_2020_12_14` and the earlier unnormalised additive pooling rule (versions 2.0–2.3): +2.6 points below 60 ms, +1.6 points on the mix (73.6 % -> 75.3 %) and +1.2 points with vocals (75.5 % -> 76.8 %) at the timing of the file.

### Context networks

Finally small recurrent networks (`context_v2_ensemble_2026_12_29`, four bidirectional GRUs, `hidden=128`, their log probabilities averaged, ~25 ms per song on CPU) read the whole sequence of notes with separate mix/vocals pitch and RMVPE streams, repetition-pooled scores, circularly equivariant key prior, per-note voicing, entropy, frame stability, octave-register statistics, cross-source disagreements, pauses, note lengths and phrase starts, and correct uncertain notes from their neighbours (switched off with `--no-context-model`).

## Automatic timing

See [automatic timing](automatic-timing.md#how-it-works).

## Modules

The software consists of various modules:

| module                  | description                                                |
|-------------------------|------------------------------------------------------------|
| ProjectParser           | parse note.txt project file for singable and freestyle / rap audio segments |
| AudioPreprocessor       | transform audio segments into features for pitch detection |
| PitchClassifier         | predict pitches from features                              |
| StochasticPostprocessor | increase prediction accuracy by applying stochastics       |
| repetition_pooling      | share the scores of repeated phrases (postprocessing)      |
| context_model           | correct uncertain notes from their neighbours (postprocessing) |
| VocalSeparator          | isolate the vocals with SC-Former, or Demucs files of earlier versions (optional) |
| rmvpe                   | RMVPE pitch model and the note features derived from it    |
| tuning_correction       | tuning offset, pitch class per segment, global transposition |
| timing_check            | offset, fit and tempo drift between notes and singing      |
| note_hygiene            | check and fix the structure of the note file (not the pitches) |
| DetectionPipeline       | execute the models above in one pipeline                   |
| song_folder             | the pipeline for all songs of a folder                     |
| accept_new              | new note files take the place of the old ones, which stay as a backup |
| progress                | what a run is doing, the time left, and the request to stop it |
| lyrics                  | lyrics -> syllables (labels and counts, syllable dictionary, pyphen, numbers as words) |
| syllable_rules          | syllables of the languages other than English and German   |
| language_check          | whether the lyrics look like another language than the chosen one |
| cuenet                  | note activity, start, end and note kinds per 10 ms (automatic timing) |
| ctc_aligner             | align the letters of the lyrics to the vocals (CTC model)  |
| lyrics_match            | leave out lines that are not sung, add repeats that are not written out |
| line_confidence         | which lines may be in the wrong place                      |
| analysis_cache          | keep the output of the networks for another run with corrected lyrics |
| onset_reranker          | choose the start of every syllable among the note starts   |
| note_timing             | notes, melisma, pauses, tempo grid, note kinds, line breaks |
| TimingPipeline          | lyrics + audio -> complete note file                       |

Each module can be used in your own project. Just import it like this:  
`from ultrastar_pitch import module`
