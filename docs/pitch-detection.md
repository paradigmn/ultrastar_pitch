# Pitches for existing note files

[Overview](../README.md)

The program reads a note file and its audio file and writes a copy of the note file with new pitches. The old file stays
as it is.

## One song

Run the command in the folder of the song. If the note file is named "notes.txt", no arguments are needed. Otherwise give its name:  
`ultrastar-pitch name.txt`  
A new file "notes_new.txt" appears next to it. The "-o" flag gives it another name:  
`ultrastar-pitch -o name_new.txt`  
In the window, choose the file with "Load" and start with "Run". All flags: [command line options](command-line.md).

## All songs of a folder

A folder instead of a file stands for all note files in it and its subfolders (gui: "Load folder"):  
`ultrastar-pitch songs/`  
Every song gets a new file `<name>_new.txt` next to the old one, which stays as it is. Songs that have a new file already,
or one that was accepted (below), are left out, so a run that was stopped can be started again where it ended (`--force`
computes them once more). A song that fails, for example because its audio file is missing, does not stop the others and
is listed at the end.

## Old and new file in the game

The title in `notes_new.txt` and in the `<name>_new.txt` files ends with "(new)". UltraStar Deluxe lists every note file
of a song folder as a song of its own and shows artist and title, not the file name, so this is how you tell the two
apart (a search for "(new)" in the game lists all new files). With "-o" the title stays as it is.

## Accept the new files

When you have checked the new files, delete those you do not want. The others can take the place of the old ones, for one
song (its note file) or for all songs of a folder (gui: "Accept new files...", with a list to choose from):  
`ultrastar-pitch --accept-new songs/`  
A new file gets the name and the title of the old one, which stays next to it as `<name>_old.txt.bak`. The game does not
list this backup; to go back, rename it to `<name>.txt`. For a folder the program lists the new files and asks before it
changes anything. It leaves a new file alone, and says why, if artist and title do not show which note file it belongs to,
if a song has two new files, or if the old file was changed later (`--force` accepts it then, in the gui select it in the
list).

## Progress and cancelling

While it works, the program shows how much is done and about how much time is left. "Cancel" in the gui or Ctrl+C on the
command line stops it within seconds: the current song gets no file, the finished songs of a folder keep theirs. Vocals
that are separated already (`vocals.wav`) stay as well and save time in the next run.

## Octaves and freestyle notes

A new pitch is written in the octave closest to the old note, so a note whose pitch class is right stays as it is and the melody keeps its contour (until 1.x every note was written as 0 .. 11).

Freestyle, rap and golden rap notes (`F`, `R`, `G`) get a pitch as well, although the game does not score it: the same note scores and the key of the song decide, each note on its own, so the pitches of the regular notes are exactly the same as without them. A file may consist of freestyle / rap notes only (a rap song).
