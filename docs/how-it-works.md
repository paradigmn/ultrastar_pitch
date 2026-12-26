# How it works

[Overview](../README.md)

## Pitch detection

### Pitch model

The software takes a timed usdx project file and the corresponding audio file. The song is converted into a mono 16 kHz wav and its power spectrum is computed per 10 ms frame. The neuronal network (`pitchnet_2026_12_12`, 17,155 parameters, structure and training in `dev/pitchnet_2026.ipynb`; it is `pitchnet_2026_11_13` of version 2.0.0, trained on without the training notes whose label four other votes contradict) maps every frame onto a log-frequency axis, stacks the harmonics and yields the log probabilities of the 12 pitch classes per frame, which are summed over the frames of every note.

The deep learning model was trained on a large karaoke database. Details for building your own model can be found in the [dev/](../dev/README.md) folder.

### RMVPE and separated vocals

If the RMVPE model is installed, it first estimates the tuning of the voice and the spectrum is shifted by it before the network runs, so detuned songs (e.g. 432 Hz) are analysed as if they were in tune; its salience map is summed per note, folded to the 12 pitch classes and combined with the probabilities above (log-linear, weight 0.25). With separated vocals the models run on the mix and on the vocals and both votes are combined (vocals weight 0.5).

Measured end-to-end on 197 songs with the models of version 2.0.0, the complete pipeline gets 83.8 % of the notes exact (84.6 % with vocals) against 78.8 % (80.3 %) with the model of the 1.x versions, and only 12.3 % of the notes are more than one semitone off (11.3 % with vocals); the network alone gets 75.4 % against 68.4 %. The old model `pitchnet_2020_12_14` stays in `ultrastar_pitch/binaries/` for comparisons (`--pitchnet-model`), and the numbers of the timing check, the repetition pooling and the key prior below were measured with it.

### Timing check

With RMVPE the timing of the notes is checked first: the voicing of the mix (how clearly someone sings, per 10 ms) is cross-correlated with the on/off signal of the notes. A clear offset (wrong `#GAP`) is used for the analysis, the note file keeps its timing (end-to-end on 197 songs +3.2 points, 75.3 % -> 78.8 % on the mix and 76.8 % -> 80.3 % with vocals; with the thresholds chosen on one half of the songs and tested on the other +2.9 points; songs that are 60 ms or more off gain 9 to 27 points). Notes and audio that hardly fit together (wrong audio file) and a timing that drifts through the song (wrong `#BPM`) are reported as warnings.

### Repetitions and key

The postprocessing first shares the evidence of repeated phrases: notes at the same position of phrases with the same lyrics or the same rhythm (chorus, repeated lines) get the mean scores of their repetitions, each shifted by the transposition that fits best (key changes). This helps short notes most (+2.6 points below 60 ms).

Then the pseudo key of the song is determined and its pitch class probabilities are added as a soft prior to the scores, so only uncertain notes are moved towards the key (the old hard correction snapped every out-of-key note and lost accuracy within one semitone). Measured end-to-end on 197 songs at the timing of the file: repetition pooling +1.6 points on the mix (73.6 % -> 75.3 %), +1.2 points with vocals (75.5 % -> 76.8 %).

### Context networks

Finally small recurrent networks (four bidirectional GRUs of 98k parameters each, their log probabilities averaged, about 20 ms per song) read the whole sequence of notes, their scores before and after the pooling, the key, the pauses, the note lengths and the phrase starts, and correct uncertain notes from their neighbours: +2.1 points on the mix (81.7 % -> 83.8 %) and +1.7 with vocals (82.9 % -> 84.6 %), switched off with `--no-context-model`.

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
