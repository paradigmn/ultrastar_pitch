#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          syllable_rules.py
@brief         splits words of further languages into syllables as they are sung
@author        paradigm

A syllable has one nucleus: a vowel, or several that are sung as one (RULES: nucleus, a regular expression). The
consonants between two nuclei are divided: the last one begins the next syllable, or the last group that belongs
together (onset); groups in coda stay with the vowel before them. Vowels in mute are written but not sung.
"""

import re
from typing import List, NamedTuple


class Rules(NamedTuple):
    nucleus: str                # everything it does not match is a consonant
    onset: str                  # groups of consonants that begin a syllable together
    coda: str = "(?!)"          # groups of consonants that stay with the vowel before them
    mute: str = "(?!)"          # single vowels that are not sung
    foreign: str = "(?!)"       # words that are not of this language (English ones in most songs)


def _not_after(letters: str, last: int = 5) -> str:
    """ none of the last letters before this place is one of these (look-behinds need a fixed length) """
    return "".join("(?<![{0}]{1})".format(letters, "." * k) for k in range(last))


STOP_LIQUID = "[bcdfgkptv][rl]"
FI = "aeiouyäö"
RULES = {
    "es": Rules("[iuü]*[aeoáéóà](?:[iuy](?![aeoáéóíú]))*|[íú]|[iuü]+y?|y(?![aeiouáéíóú])", STOP_LIQUID + "|ch|ll|rr",
                mute="(?<=[qg])u(?=[eiéí])",
                foreign="w|k|th|(?<!de)sh|ph|(?<!o)oo(?!o)|(?<!^cr)(?<!^l)(?<!e)ee(?![er])|gh|ck"
                "|ea[dkmt](?![aeoáéór])|[^aeiou]y$|^you|^ye(?:s$|a)|ing$"),
    "it": Rules("iao$|[iu]*[aeoàèéòóìíùú](?:[iu](?![aeoàèéòóìu]))*|[iu]+",
                "s?(?:ch|gh|gl|gn|" + STOP_LIQUID + "|[bcdfgpqtvmnlr])", foreign="[wkyjx]|th|sh|ph|oo|ee|ing$"),
    "pt": Rules(_not_after("áéíóúâêô") + "(?<=[^aeiouãõ])[iu](?=[ao]s?$)|ao(?=s?$)"
                "|[iuü]*(?:ão|ãe|õe|[aeoáàâãéêóôõ])(?:[iuy](?![aeoáàâãéêíóôõú]))*|[íú]|[iuü]+|y(?![aeiou])",
                STOP_LIQUID + "|ch|lh|nh", foreign="[wyk]|th|sh|ph|oo|(?<!pr)(?<!^[vl])(?<!^cr)ee|ing$"),
    "fr": Rules("(?<=[bcdfgptv][rl])i(?=[aeoéè])|[iïy]?(?:eau|oeu|œu|ouai|ou|où|oû|oi|oî|ai|aî|au|eu|eû|ei"
                "|[ae]y(?![aeiouéè])|[aàâeéèêëoôuùûüæœ])(?:i(?!l))?|[iîïy]", STOP_LIQUID + "|ch|gn|ph|th|qu|dh",
                # "con-tre", "quel-ques", but "comme", "notre"; "telle-ment"
                mute="(?<=q)u|(?<=g)u(?=[eéèêiîy])|(?<![^aeiouyéèêâôû][bcdfgptv][rl])(?<![lrs]qu)e(?=s?$)"
                "|(?<=[aeiouéèêûô][^aeiouéèêrl])e(?=ments?$)|(?<=ll)e(?=ments?$)|(?<=maint)e",
                foreign="w|k(?!if|ilo)|oo|ee|sh|^th|[^aeiou]y$|(?<!po)ing$|^ye[as]|^you|(?<!g)ea[stmdkrl]"),
    "pl": Rules("^[ae]u|i?[aąeęoóuy]|i", "sz|cz|rz|ch|dz|dź|dż|" + STOP_LIQUID,
                foreign="[vxq]|th|sh|ck(?![aeiouy])|(?<!o)oo(?!o)|(?<![ije])ee(?!e)|ea|^you|ing$"),
    "sv": Rules("[ae]u|[aeiouyåäöé]", "sj|skj|stj|tj|kj|" + STOP_LIQUID, "ng|ck",
                foreign="w|th|sh|oo|ee|ea|ou|^y[aeo]|[aeo]y|z|qu"),
    "nl": Rules("aai|ooi|oei|eeu|ieu|aa|ee|éé|oo|óó|uu|ie|oe|eu|ui|ij|ei|ou|au|[aeiouëïöüéèáó]|y(?![aeiou])",
                "s?ch|" + STOP_LIQUID, foreign="th|sh|ea|^y[aeo]|[ae]y|x|[^e]ck"),
    "fi": Rules("aa|ee|ii|oo|uu|yy|ää|öö|[aeouyäö]i|" + _not_after(FI) + "(?:[aeio]u|[äöei]y|ie|uo|yö)|(?<=^[ms])ua"
                "|[aeiouyäöå]", ".", foreign="[wcxqz]|th|sh|^y[aeo][^aeiouyäö]|^[^aeiouyäö]+ea[^aeiouyäö]*$"),
    "ja": Rules("ou|uu|oo|ei|ee|aa|ii|[aiueoāīūēōâîûêô]", "[^aiueon]+|n?y"),
    "ko": Rules("ae|eo|eu|oe|ui|oo|ee|ou|[aeiou]", "(?:kk|tt|pp|ss|jj|ch|sh|.)[yw]?", "ng"),
}
# English words without a letter that gives them away
_ENGLISH = ("alone", "here", "home", "life", "like", "love", "make", "one", "take", "time", "yeah", "youre")
_NOT_ENGLISH = {"pl": ("one",), "pt": ("time",)}
# romanized Japanese and Korean have few groups of consonants: those that begin a syllable and those that end one
_BEGIN = {"ja": "n?(?:[kgsztdnhbpmyrwjf]|dz|[kgnhbpmrj]y|sh|ch|ts|kk|tt|pp|ss|tch|ssh|cch|tts|kky|ppy)?",
          "ko": "(?:[gndrmbsjhktpl]|kk|tt|pp|ss|jj|ch|sh|gg|dd|bb)?[yw]?"}
_END = {"ja": "n*", "ko": "(?:ng|kk|ss|lg|lm|lb|lh|nj|nh|bs|gs|ch|ps|bt|[gkndlmbptsjh]|r(?=h))?"}


def is_foreign(word: str, language: str) -> bool:
    """ a word of another language, going by its letters (English passages are frequent in these songs); word: lower
        case letters only """
    if word in _ENGLISH:
        return word not in _NOT_ENGLISH.get(language, ())
    if language in _BEGIN:
        # one group after the other: a pattern for the whole word takes forever for a long "nananana"
        begin, end, groups = _BEGIN[language], _END[language], re.split("[aeiouāīūēōâîûêô]+", word)
        patterns = [begin] + [end + begin] * (len(groups) - 2) + [end]
        return len(groups) < 2 or not all(re.fullmatch(p, g) for p, g in zip(patterns, groups))
    return word.isascii() and bool(re.search(RULES[language].foreign, word))


def split(word: str, language: str) -> List[str]:
    """ the syllables of a word (lower case letters only); language: a key of RULES """
    rules = RULES[language]
    nuclei = [m.span() for m in re.finditer(rules.nucleus, re.sub(rules.mute, "'", word))]
    cuts = []
    for (_, a), (b, _) in zip(nuclei, nuclei[1:]):
        between = word[a:b]
        if re.fullmatch(rules.coda, between):
            cuts.append(b)
        else:
            m = re.search("(?:" + rules.onset + "|.)$", between)
            cuts.append(a + m.start() if m else b)
    return [word[a:b] for a, b in zip([0] + cuts, cuts + [len(word)])]
