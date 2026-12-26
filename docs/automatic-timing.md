# Automatic timing: a new note file from audio and lyrics

[Overview](../README.md)

Besides the pitches of an existing note file, the tool can write a complete note file from an audio file and its
lyrics:  
`ultrastar-pitch "Artist - Title.mp3" --lyrics lyrics.txt --language en`  
(gui: "Create from lyrics..."). The lyrics are plain text with one line per sung phrase (the lines of the note
file); a word can be pre-hyphenated ("Lie-be") to set its syllables. The note file is
written next to the audio file as `<audio name>.txt` (`-o` for another name; an existing file is only replaced with
`--force`), artist and title come from the file name "Artist - Title" or from `--artist` / `--title`.

It needs all three [optional models](models.md).

## Languages

Languages (`--language`): English (en), German (de), Spanish (es), Finnish (fi), French (fr), Italian (it), Japanese
(ja), Korean (ko), Dutch (nl), Polish (pl), Portuguese (pt) and Swedish (sv). English words between the lines of
another language keep their own syllables. The program reads Latin letters only, so Japanese and Korean lyrics have to
be romanized ("sakura no hana"), like lyrics in any other script. Digits are read as words in English and German, in
the other languages write numbers as words. The language decides how the words are split into syllables. If the lyrics
look like another one than the chosen one, the gui asks which is right, and the command line gives a warning.

## Lyrics from the web

Lyrics from the web work as they are, although they rarely match the recording line by line:

* labels ("[Chorus]", "Verse 2:") and the time stamps of LRC files are taken out, "x2" and a "[Chorus]" without its
  text are written out
* a line that is not sung is left out
* a line that is sung more often than it is written gets its notes there as well
* singing that is not in the lyrics (ad-libs) gets no notes, and the lines around it stay in their place

The program lists the lines it left out or added with their times, so that they can be checked. If the lyrics are
complete and nothing may be left out or added, `--exact-lyrics` (gui: "Lyrics are exact") uses every line once and in
this order, exactly as it is written; the times are about as good. `--no-wildcard` also expects all singing to be in the
lyrics, like version 2.1.0.

## Correct a line

The program also lists the lines that may be in the wrong place, about two per song. If one of them is, write the right
time in front of it in the lyrics and run the program again with `--force` (gui: "Create" once more):

    @1:15 Where is it now

The time may be a second off, and it can also stand in front of a word in the middle of a line ("Where is @1:17.5 it
now"). The word then starts there, the other lines are placed around it, and its line is not left out. The second run
takes seconds instead of minutes, because the analysis of the last five songs is kept (about 30 MB per song, in
`~/.cache/ultrastar_pitch`, on windows `%LOCALAPPDATA%\ultrastar_pitch\cache`; the folder can be deleted at any time,
`--no-cache` keeps nothing).

## What to expect

The result is a first draft to check and correct in an editor: first the lines the program lists, then ad-libs and
backing vocals that are as loud as the lead, which can still pull a syllable away from its place. With the lyrics of
another song or version the program often leaves out many lines and then says so, but not always.

How good the timing is: [accuracy](accuracy.md#automatic-timing).

## How it works

The vocals are separated; a small note model (cuenet, part of the package) reads vocals and mix and
finds per 10 ms where notes start, sound and end and which notes are golden or freestyle; the lyrics are split into
syllables (in English and German the splits the community note files use most for a word, else the hyphenation
patterns of [Pyphen](https://github.com/Kozea/Pyphen), in the other languages written rules) and the character model
aligns their letters to the vocals, helped by the note model, with a wildcard between the lines for singing that is
not in the lyrics; passages with singing that no line covers are then searched for lines that are sung once more. The
start of every syllable is chosen among the note starts nearby by a small learned scorer.
Melisma notes (`~`) come from pitch changes inside a syllable (RMVPE), `#BPM` and `#GAP` from the tempo of the note
starts, the pauses between notes and the line breaks follow the conventions of the community files (line breaks by
the rules of [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts)), and the pitches come from
the [pitch detection](how-it-works.md) (mix and vocals).
