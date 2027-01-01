"""Humaneness Voice 1.8 Streaming (GRPO v4) Input+Output Streaming Engine.

Implements the official `hv18_interleaved_stream_v1` protocol (`P5`: Header-Only `<VOICE_REF>`
+ SlidingWindow `W=2`), tuned via systematic multi-phase ablations:
  - Sentence-preserving input-text streaming (`HV18InputChunker`: fast first clause >=6w or sentence
    on Chunk 0 for ~400-550ms TTFA, then whole sentences on Chunks 1+ to eliminate mid-sentence breaks)
  - Mode 4 empty `GENERAL:` header + vivid, genuinely human English inline cues on EVERY chunk
    (unlocks +0.30..0.60 EARS Genuineness, +1.2 Blend, and full expressive emotion switching)
  - Pinned `<VOICE_REF>` in the user header (5.04-14.96s 12-codebook MOSS tokens, zero acoustic
    artifact bleed into the assistant stream)
  - Sliding Window `W=2` (incremental KV continuation for chunks 0..W; bounded `[header + last W]`
    KV rebuild on chunks W+1..N to lock speaker identity permanently without drift)
  - Batched B=2 2-way streaming CFG (`cfg_scale=2.0`, `temperature=0.76`, `uncond_empty_lang=True`,
    left-padded uncond branch with exact position IDs) + cached Local Talker decoding
  - True per-session stateful MOSS-Audio-Tokenizer-v2 streaming decode (0.99996 correlation with
    full-utterance decode, 3-frame first TTFB then 6-frame causal batches, zero overlap warble)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import time
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from performance import (
    ANALYSIS_CLOSE,
    ANALYSIS_OPEN,
    BURSTS,
    CALM_STYLES,
    MARKUP,
    NARRATION,
    PACE_TAGS,
    STYLES,
    TAG,
    normalize_tts_case,
)

LOG = logging.getLogger(__name__)

MOSS_N_VQ = 12
MOSS_FPS = 12.5
SR_48K = 48000
SAMPLES_PER_FRAME = int(SR_48K / MOSS_FPS)  # 3840 samples per 80 ms frame
LANG_NAMES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "nl": "Dutch"}

# Dedicated unused Qwen3 special token slots (`hv18_streaming_protocol.json`)
STREAM_EVENT_TOKENS = {
    "TEXT_START": 151648,    # <|box_start|>
    "TEXT_END_TAG": 151649,  # <|box_end|>
    "WAIT": 151662,          # <|fim_pad|>
    "TEXT_FINAL": 151661,    # <|fim_suffix|>
    "AUDIO_START": 151669,   # <|audio_start|>
    "AUDIO_END": 151670,     # <|audio_end|>
}

# Compact Voice-Tag GENERAL headers (PROMPTING_GUIDE.md Mode 2) for low-latency conversational styles.
# Expressive emotions & styles fall back cleanly to their Director Prose from STYLES / large17_recipes.json.
COMPACT_GENERAL_HEADERS = {
    "neutral": "natural conversational tone, clear articulation, balanced moderate pace, clean close-mic speech",
    "warm": "warm, friendly, genuine conversational tone, clear articulation, natural everyday pace, clean close-mic speech",
    "conversational": "friendly, natural, spontaneous everyday conversation, clear articulation, balanced cadence, clean close-mic speech",
    "casual": "relaxed, natural, casual everyday speech, clear diction, smooth conversational flow, clean close-mic speech",
    "amused": "lightly amused, warm smile in the voice, playful natural conversational tone, clear articulation, clean close-mic speech",
    "storytelling": "warm, engaging storyteller, inviting narrative flow, clear articulation, steady volume, clean close-mic speech",
    "news": "clear, composed broadcast news delivery, crisp diction, steady pace, clean close-mic speech",
    "formal": "polite, poised, articulate formal speech, steady balanced cadence, clean close-mic speech",
}

# Vivid, genuinely human English inline cues emitted on EVERY HV 1.8 chunk (Mode 4 empty GENERAL:).
# Ablations (Phase 3B) proved omitting clinical narrator headers ("clear articulation, steady volume")
# and applying vivid human cues per chunk lifts AudioBox PQ to 7.80-7.90, Genuineness +0.4, Blend +1.2.
INLINE_STYLE_CUES = {
    "neutral": "spontaneous, direct, speaking with genuine personal urgency and weight because this truly matters, completely unacted",
    "warm": "spontaneous, warmly animated, thoughts spilling out naturally with eager genuine enthusiasm, lively unforced human rhythm",
    "conversational": "spontaneous, smoothly flowing everyday speech, thoughts coming out naturally and eagerly because he genuinely cares",
    "casual": "easygoing, grounded casual everyday speech, smooth fluent flow, zero stiffness or forced energy",
    "amused": "spontaneous, genuinely amused grin in the voice, dry grounded humor flowing with lively natural momentum",
    "angry": "genuinely frustrated, firm, intense angry delivery, sharp emphatic stress",
    "shout": "urgent, loud projected shouting, raw emphatic energy, crisp words",
    "rant": "genuinely fed up, heated, exasperated rant, sharp emphatic stress, rising frustration and urgent energy",
    "surprised": "spontaneous genuine disbelief and surprise, lifted pitch, quick expressive energy, wide-eyed wonder",
    "relieved": "soft genuine exhale of relief, shoulders dropping, warm grateful breathy ease",
    "sad": "quiet, heartfelt, genuine sadness, soft vulnerable breathy cadence",
    "whisper": "intimate hushed close-mic whisper, gentle breathy secrecy",
    "storytelling": "warm, vivid, genuinely engaged storyteller, natural expressive melody, unhurried inviting rhythm, soft human breaths",
    "news": "crisp, composed, authoritative broadcast news delivery, clean diction",
    "formal": "refined, impeccably polite, dignified formal aristocratic speech, crisp stately diction",
    "informal": "very relaxed, loose colloquial informal buddy speech, dropped stiffness, easygoing street rhythm",
    "slurred": "loose, drowsy, noticeably slurred and mumbled informal speech, soft blurred lazy consonants, heavy relaxed cadence",
    "intoxicated": "giddy, dreamily amused, loose playful giggly tone, carefree rambling warmth",
    "fear": "tense, breathless genuine fear, shaky urgent whisper-edged voice",
    "pain": "strained, pained, wincing genuine delivery, tight breathy effort",
    "teasing": "cheeky, playful, lightly teasing smile in the voice, lively mischievous inflection",
    "exhausted": "weary, genuinely tired, low-energy heavy sighing voice",
    "playful": "bright, bouncy, genuinely playful upbeat energy, smiling lively rhythm",
    "dramatic": "vivid, theatrical, deeply emotionally charged expressive delivery",
    "cartoon": "animated, lively, playfully expressive character voice",
    "asmr": "ultra-soft intimate close-mic ASMR whisper, delicate breathy texture",
}

# Varied inline cues cycled across consecutive chunks so long 5-10+ sentence passages never
# habituate or lose emotional intensity (verified on 10x consecutive angry monologue: +3.5 dB
# escalating intensity through Sentence 10, Gen 4.07 -> 4.22, WER 0.0%).
INLINE_STYLE_VARIANTS = {
    "neutral": (
        "spontaneous, direct, speaking with genuine personal urgency and weight because this truly matters, completely unacted",
        "engaged, focused, thoughts flowing with authentic importance and clear forward drive, zero drifting",
        "direct, genuinely invested speech, crisp purposeful cadence with real weight behind every phrase",
    ),
    "warm": (
        "spontaneous, warmly animated, thoughts spilling out naturally with eager genuine enthusiasm, lively unforced human rhythm",
        "genuinely excited to share this, words flowing smoothly with real warmth and lively momentum, authentic human energy",
        "vibrant, sympathetic, naturally bubbling everyday voice, crisp fluent pace and heartfelt conviction",
    ),
    "conversational": (
        "spontaneous, smoothly flowing everyday speech, thoughts coming out naturally and eagerly because he genuinely cares",
        "animated, alert, naturally flowing conversation, talking directly to a close friend with real energy and zero hesitation",
        "lively, genuinely invested everyday talk, smooth brisk cadence and natural expressive emphasis",
    ),
    "storytelling": (
        "warm, vivid, genuinely engaged storyteller, natural expressive melody, unhurried inviting rhythm, soft human breaths",
        "captivating, warm narrative voice, vivid natural phrasing, gently animated storytelling cadence",
        "expressive, warm human storyteller, smooth engaging rhythm, rich natural intonation",
    ),
    "amused": (
        "spontaneous, genuinely amused grin in the voice, dry grounded humor flowing with lively natural momentum",
        "quietly tickled, alert warm amusement, resonant low voice with crisp fluent wit",
        "easygoing, genuinely amused conversational tone, natural dry smile and lively human flow",
    ),
    "angry": (
        "fierce tight pressurized vocal cords, harsh aggressive clipped articulation, loud sharp furious angry bursts, boiling rage",
        "escalating intense aggressive anger, loud strained shouting edge, furious harsh emphatic punch on every phrase",
        "seething unfiltered rage, forceful strained throat, sharp cutting aggressive tone, zero politeness or restraint",
        "explosive frustrated aggressive outburst, harsh biting consonants, boiling impatience and raw fury",
    ),
    "shout": (
        "screaming furiously at the absolute top of his lungs, hoarse roaring raw aggressive shouting, harsh explosive maximum vocal volume and force",
        "blistering furious loud yelling across a room, strained raspy cracking vocal cords roaring with raw incandescent rage",
        "hoarse full-volume aggressive screaming rage, explosive shouting command, maximum vocal loudness and fierce harsh consonants",
        "unleashed blistering loud screaming at full volume, fierce strained yelling, raw explosive fury with zero restraint",
    ),
    "rant": (
        "blistering loud furious tirade, harsh aggressive raised shouting voice, strained vocal cords boiling over with raw outrage",
        "explosive fed-up aggressive yelling rant, loud strained barking punch on every phrase, seething unfiltered fury",
        "relentless loud heated shouting outburst, raspy strained indignation, sharp cutting angry bite with zero restraint",
    ),
    "surprised": (
        "sudden genuine jolt of surprise, startled breathy onset, widened lifted pitch, raw disbelief",
        "startled genuine amazement, sharp quick breath lift, impulsive incredulous energy",
        "astonished spontaneous shock and wonder, bright lifted intonation, breathless surprise",
    ),
    "relieved": (
        "complete physical release in throat and diaphragm, soft genuine exhale of relief, warm open gratitude",
        "deep heartfelt relief, shoulders dropping, relaxed warm sighing cadence, gentle open ease",
        "soothed, genuinely relieved warm voice, easy unhurried breathy calm",
    ),
    "sad": (
        "fragile trembling melancholy, low subdued heavy voice on the verge of tears, shallow grieving inhalations",
        "tender, aching genuine sorrow, hushed vulnerable throat, soft fragile phrasing fighting back tears",
        "deeply touched, quiet heartbreaking sadness, soft trembling warmth, gentle tearful pauses",
    ),
    "crying": (
        "desperate choked sob, voice cracking and trembling uncontrollably in tears, gasping for air between broken words",
        "heartbroken crying, unstable shaky breath, constricted throat weeping raw tears through trembling words",
        "raw devastated weeping, broken fragile voice trembling and cracking with choked wet sobs",
    ),
    "distress": (
        "unstable panicking breath support, fighting to pull air in through constricted high-tension throat, desperate wavering plea",
        "overwhelmed choked distress, shallow gasping breaths, trembling fragile pitch cracking under strain",
        "desperate agitated breakdown, shaky hurried inhales, strained voice on the verge of sobbing",
    ),
    "whisper": (
        "ultra-quiet completely voiceless close-mic whisper, pure soft airy breath, barely audible hushed secrecy",
        "barely audible voiceless breathy whisper right next to the ear, pure gentle air consonants, ultra-soft hush",
        "intimate completely voiceless close-up whisper, delicate soft airflow over silent vocal cords",
    ),
    "intoxicated": (
        "giddy, dreamily amused, loose playful giggly tone, softened sluggish consonants, carefree rambling warmth",
        "floaty, cheerfully loopy, giggly daydreaming voice, silly amused rambling smile",
        "woozy, blissful, playfully giggling carefree tone, dreamy amused inflection",
    ),
    "fear": (
        "sharp startled terrified gasp, sudden jolt of shock, cold tight constricted throat, high brittle panicking breath",
        "breathless trembling fear, tight constricted vocal cords on the verge of breaking, shallow hurried frightened inhales",
        "shaky panicked hushed terror, terrified tight throat, trembling urgent dread",
    ),
    "pain": (
        "guttural compressed physical pain, fighting to push air past strained tight vocal cords, wincing breathy effort",
        "aching, breathless hurting voice, faltering breath support, tense wincing cadence under acute duress",
        "tight, pained grimacing tone, laboured breathy words, raw vulnerable physical agony",
    ),
    "teasing": (
        "cheeky, warm, slyly teasing grin in the voice, playful knowing smirk, resonant relaxed banter",
        "mischievous dry-humored teasing, warm low-voiced wink and playful ironic lilt",
        "witty, warmly poking fun, sly amused undertone, easy charming tease",
    ),
    "contempt": (
        "dry, biting, unimpressed contempt, sharp skeptical sneer in the voice, clipped dismissive weight",
        "cutting, coolly disdainful sarcasm, lowered disapproving tone, flat skeptical disgust",
        "scornful, unamused dismissive delivery, sharp dry edge and heavy skeptical pause",
    ),
    "awe": (
        "hushed, breathy genuine awe and reverent wonder, slow resonant open-throated amazement",
        "deeply moved, breathless quiet wonder, warm resonant voice lingering in genuine astonishment",
        "awed, softly marveling tone, slow appreciative cadence filled with deep quiet amazement",
    ),
    "affection": (
        "deeply tender, warm heartfelt affection, soft resonant low chest warmth, genuine loving sincerity",
        "intimate, gentle, warmly caring voice, soft smiling tenderness and rich grounded sincerity",
        "heartfelt, warm affectionate closeness, smooth resonant kindness and genuine human care",
    ),
    "longing": (
        "wistful, aching warm longing, soft resonant sighing cadence, deep nostalgic tenderness",
        "quietly yearning, deeply sentimental warm voice lingering gently on heartfelt memories",
    ),
    "pride": (
        "warm, confident, chest-resonant genuine pride, steady grounded satisfaction and quiet dignity",
        "deeply proud, beaming warm resonance, strong assured approving cadence",
    ),
    "triumph": (
        "bold, victorious, full-chested resonant triumph, energized commanding pride and hearty exultation",
        "rousing triumphant warmth, booming assured joy and victorious punch",
    ),
    "disgust": (
        "visceral, repulsed genuine disgust, tight recoiling throat, grimacing incredulous revulsion",
        "sharp disgusted recoil, dry appalled disbelief and curled-lip distaste",
    ),
    "bitterness": (
        "low, hardened, quietly simmering bitterness, clipped dry edge and heavy disillusioned tone",
        "world-weary, resentful bitter cadence, tight restrained cynicism",
    ),
    "doubt": (
        "hesitant, quizzical, genuinely skeptical doubt, cautious rising questioning inflection",
        "unconvinced, wryly doubtful tone, measured skeptical pacing",
    ),
    "embarrassment": (
        "flustered, sheepish, awkwardly chuckling embarrassment, hesitant soft self-conscious phrasing",
        "bashful, caught-off-guard warm awkwardness, quick shy half-laughing stumble",
    ),
    "impatient": (
        "brisk, clipped, visibly impatient edge, tapping-foot urgency and exasperated crispness",
        "short-fused hurried impatience, sharp pressed cadence urging things along",
    ),
    "exhausted": (
        "weary, genuinely tired, low-energy heavy sighing voice",
        "drained, worn-out heavy cadence, slow fatigued breaths, low tired energy",
        "bone-tired, sluggish sighing voice, heavy exhausted drooping intonation",
    ),
    "playful": (
        "warm, spirited, genuinely playful upbeat energy, smiling resonant lively rhythm",
        "fun-loving, smiling warm energetic voice, buoyant relaxed playful delivery",
        "cheerful, lively playful sparkle, grounded warm mischievous cadence",
    ),
    "dramatic": (
        "vivid, theatrical, deeply emotionally charged expressive delivery",
        "sweeping, intense dramatic performance, resonant emphatic swells, high theatrical stakes",
        "bold, gripping dramatic intensity, rich expressive contrast and commanding weight",
    ),
    "cartoon": (
        "animated, lively, playfully expressive character voice",
        "zany, bouncy, brightly exaggerated expressive character delivery",
        "colorful, spirited animated character voice, vivid playful energy",
    ),
    "ecstasy": (
        "genuinely thrilled, warm resonant booming delight, rich full-chested joyful enthusiasm, beaming hearty smile",
        "deeply delighted, radiant warm joyful energy, grounded resonant male excitement with a warm chuckle edge",
        "bursting with rich, warm, hearty authentic joy and full-chested enthusiasm",
    ),
    "formal": (
        "refined, impeccably polite, dignified formal aristocratic speech, crisp stately diction",
        "ceremonial, poised, elevated formal address, measured graceful articulation and noble composure",
        "distinguished, impeccably articulate formal speech, polite courtly cadence throughout",
    ),
    "informal": (
        "very relaxed, loose colloquial informal buddy speech, dropped stiffness, easygoing everyday slang flow",
        "super casual, laid-back informal chatter, relaxed off-the-cuff rhythm, warm buddy-like ease",
        "chill, totally unpolished colloquial informal speech, breezy relaxed delivery",
    ),
    "slurred": (
        "loose, drowsy, noticeably slurred and mumbled informal speech, soft blurred lazy consonants, heavy relaxed tongue",
        "sleepy, rambling, slightly slurred and blurred casual speech, drooping vowels and loose unhurried mumble",
        "heavy-lidded, woozy, softly slurred informal delivery, relaxed lazy articulation throughout",
    ),
}

# Gender-aware male timbre anchors for `GENERAL:` (validated via 4-round evolutionary voice-acting search,
# `evo_r1` -> `evo_r4`, winner `R4_1_R31_split_bubbling`):
# - Style-split everyday male headers (`warm`, `conversational`, `neutral`, `amused`): keeps Christoph's warm
#   resonant voice alive, present, and carrying genuine conversational momentum (F0 ~118 Hz, CPS 14.66,
#   PQ 7.99 #1, Gen 4.19, Auth +1.05 #1, Arou +0.14 vs -0.51 baseline, WSpk 0.753, WER 1.7%) — enthusiastic on
#   positive turns and genuinely earnest/direct on serious/negative turns with zero fake cheerfulness or acting!
# - Roaring/shouting: omits "warm" so shouting stays raw, loud (-13.9 dB), and maximally aggressive!
MALE_TIMBRE_GENERAL = (
    "Warm, resonant, naturally deep male voice matching the reference speaker — "
    "spontaneous, alive, and brimming with something worth saying, "
    "thoughts flowing naturally with lively momentum."
)
MALE_STYLE_GENERAL_OVERRIDES = {
    "warm": (
        "Warm, resonant, naturally deep male voice matching the reference speaker — "
        "spontaneous, genuinely lit up, and brimming with something exciting to share, "
        "thoughts spilling out naturally with lively heartfelt warmth, zero fake cheerfulness."
    ),
    "conversational": (
        "Warm, resonant, naturally deep male voice matching the reference speaker — "
        "spontaneous, alert, and leaning right into the conversation, "
        "thoughts flowing naturally with brisk effortless momentum and real personal stake."
    ),
    "neutral": (
        "Grounded, resonant, naturally deep male voice matching the reference speaker — "
        "fully present, direct, and earnest, speaking with genuine personal urgency "
        "and clear forward weight because this truly matters, completely unacted."
    ),
    "amused": (
        "Warm, resonant, naturally deep male voice matching the reference speaker — "
        "spontaneous, alert, and genuinely tickled with dry grounded humor, "
        "lively fluent conversational momentum."
    ),
}
MALE_ROAR_TIMBRE_GENERAL = (
    "Deep, raw, resonant male voice matching the reference speaker."
)
_NO_MALE_TIMBRE_PREFIX_STYLES = frozenset({
    "angry", "whisper", "asmr", "crying", "distress", "fear", "pain", "helplessness",
})

# Dynamic GENERAL: headers refreshed on every Sliding Window rebuild (every W chunks) and on style switches
# for expressive emotions & explicit pace modes.
DYNAMIC_GENERAL_VARIANTS = {
    "angry": (
        "Unfiltered aggressive fury — heavily pressurized tight vocal cords erupting with sharp loud aggressive articulation, harsh biting consonants, and intense strained rage throughout.",
        "Escalating fierce aggressive anger and forceful loud raised voice — raw, harsh, tight throat with punchy furious emphasis on every single sentence.",
        "Boiling, incandescent aggressive anger with loud forceful projection, sharp cutting consonants, and sustained unrestrained fury.",
    ),
    "shout": (
        "Screaming furiously and aggressively at the absolute top of the lungs — harsh hoarse cracking vocal cords roaring at maximum vocal loudness, explosive raw rage, fierce furious yelling with zero restraint.",
        "Unleashed full-throated aggressive roaring outburst at maximum vocal volume — strained hoarse screaming, blistering furious anger, fierce intense yelling across a room.",
        "Fierce maximum-volume aggressive screaming rage with strained raspy vocal cords, explosive loud projection, and relentless fury.",
    ),
    "rant": (
        "Unrestrained blistering loud furious rant — harsh aggressive raised shouting voice, strained vocal cords boiling over with outrage, sharp cutting punch on every phrase and zero calm.",
        "Explosive fed-up aggressive tirade yelled with raw fierce force, rising furious heat, and harsh biting emphasis throughout.",
        "Boiling frustrated outburst and loud exasperated aggressive rant with forceful raised voice throughout.",
    ),
    "sad": (
        "Deep pervasive melancholy with fragile trembling breath control, low subdued heavy voice perpetual on the verge of breaking down into tears.",
        "Sustained quiet sorrow and fragile human grief — soft, aching, shallow grieving breaths, and genuinely moving vulnerability.",
        "Tender, aching melancholic voice with gentle breathy vulnerability and heartfelt quiet sincerity.",
    ),
    "crying": (
        "Desperate, heartbroken weeping and crying — voice cracking and trembling uncontrollably through tears, choked wet sobs catching tightly in the throat, shaky gasping inhalations fighting for air between broken words.",
        "Raw devastated sobbing and weeping — unstable trembling breath, wet tearful sniffles, constricted throat breaking apart with grief on every phrase.",
        "Uncontrollable heartbroken crying with shaky choking sobs, fragile cracking pitch, and desperate gasping breaths through tears.",
    ),
    "distress": (
        "Unstable panicking breath support fighting to pull air in while articulating a desperate plea — constricted high-tension vocal mechanism, shallow panicked inhales, wildly wavering overwhelmed pitch.",
        "Raw overwhelmed distress on the edge of breaking down — shaky catching breaths, strained tight throat, desperate trembling urgency.",
    ),
    "fear": (
        "Sudden genuine startled shock turning into cold breathless terror — sharp audible terrified gasp, brittle constricted high-tension throat on the verge of breaking, shallow panicked inhalations, trembling frightened urgency.",
        "Sustained nervous fright and tight-throated panic — cold grip in the chest, brittle high pitch, breathless trembling urgency.",
        "Anxious, shaky fearful delivery with constricted breathy panic and quiet rattled dread.",
    ),
    "pain": (
        "Fictional acute physical pain — guttural strained onset fighting to push air past a tight blockage, faltering interrupted breath, wavering pained voice under duress.",
        "Sustained laboured hurting voice — tight throat, grimacing cadence, and breathless pained sincerity.",
    ),
    "whisper": (
        "Ultra-quiet, completely voiceless close-mic whisper — pure soft breathy airflow over silent unvibrated vocal cords, barely audible delicate hush and tense secretive whispering.",
        "Barely audible conspiratorial voiceless whisper right next to the microphone — pure gentle airy breath, ultra-soft hushed intimacy throughout.",
    ),
    "asmr": (
        "Ultra-soft, soothing close-mic ASMR whisper with gentle airy texture, unhurried delicacy, and quiet intimacy.",
        "Sustained silky hushed ASMR close-mic softness with delicate gentle breaths and tranquil quietness.",
    ),
    "intoxicated": (
        "Giddy, dreamily amused, playfully loopy voice with softened sluggish consonants, carefree rambling warmth and light spontaneous giggles.",
        "Floaty, blissful, cheerfully giggly tone — loose, silly, warm, and delightfully rambling throughout.",
    ),
    "amused": (
        "Spontaneous, alert, genuinely tickled with dry grounded humor and lively fluent conversational momentum.",
        "Quietly amused, warm dry wit, smooth fluent conversational ease without forced chuckling.",
    ),
    "surprised": (
        "Sudden genuine startled surprise — sharp audible onset, spontaneous disbelief and lively authentic astonishment.",
        "Startled, incredulous genuine amazement with brisk expressive reaction and authentic surprise.",
    ),
    "ecstasy": (
        "Overflowing with genuine, warm, full-chested resonant joy and thrilled enthusiasm — rich grounded baritone warmth, beaming hearty delight, staying resonant and deep rather than shrill.",
        "Deeply thrilled, radiant warm authentic excitement with rich resonant male energy and a joyful smile throughout.",
    ),
    "teasing": (
        "Sly, cheeky, warmly playful teasing banter — knowing grin in the voice, relaxed dry humor and mischievous charm.",
    ),
    "contempt": (
        "Dry, biting, coolly dismissive contempt — unimpressed skeptical edge, clipped sardonic articulation, and unmistakable disdain.",
    ),
    "awe": (
        "Deep, reverent, breathless awe and quiet amazement — open resonant warmth, unhurried wonder, genuinely moved by beauty.",
    ),
    "affection": (
        "Tender, heartfelt, deeply warm genuine affection — soft resonant closeness, gentle caring sincerity, and warm chest timbre.",
    ),
    "longing": (
        "Wistful, aching nostalgic longing — tender resonant warmth, unhurried reflective cadence, and quiet emotional depth.",
    ),
    "triumph": (
        "Bold, victorious, full-chested resonant triumph — commanding proud energy, hearty exultation, and unmistakable victory.",
    ),
    "disgust": (
        "Visceral, recoiling genuine disgust — tight appalled throat, sharp incredulous revulsion, and unmistakable distaste.",
    ),
    "bitterness": (
        "Low, hardened, simmering bitterness — clipped dry cynicism and heavy disillusioned weight throughout.",
    ),
    "dramatic": (
        "Vivid, deeply emotionally charged dramatic performance with commanding theatrical weight and resonant expressive swells.",
        "Sweeping, gripping dramatic delivery with rich emotional intensity and bold expressive contrast throughout.",
    ),
    "exhausted": (
        "Weary, bone-tired, low-energy heavy voice with slow fatigued sighs and genuinely drained drooping intonation.",
        "Sustained worn-out exhaustion — sluggish, heavy-lidded, sighing, and deeply fatigued throughout.",
    ),
    "formal": (
        "Refined, impeccably polite, dignified formal address with stately poise, crisp elevated articulation, and noble composure throughout.",
        "Ceremonial, distinguished formal speech — measured, courtly, impeccably articulate, and dignified on every sentence.",
    ),
    "informal": (
        "Very relaxed, super casual, colloquial buddy-like informal speech — zero stiffness, breezy off-the-cuff everyday flow.",
        "Laid-back, chill informal conversation with loose unpolished natural cadence and relaxed friendly ease.",
    ),
    "slurred": (
        "Drowsy, loose, noticeably slurred and mumbled informal speech — heavy relaxed tongue, softly blurred consonants, sleepy rambling cadence.",
        "Sustained woozy, half-asleep slurred speech with lazy blurred articulation and slow loose rambling flow.",
    ),
}

DYNAMIC_GENERAL_REINFORCE = (
    "Sustained, unmistakable genuine emotion throughout: ",
    "Unwavering, escalating authentic human intensity: ",
    "Deeply felt, vivid emotional persistence on every phrase: ",
)

PACE_INLINE_CUES = {
    "very_fast": "speaking extremely fast, blazing rapid-fire breathless speed, ultra-fast fluent auctioneer-like tempo, crisp clear words",
    "fast": "speaking briskly and noticeably faster, lively fluent conversational flow, clear articulation",
    "slow": "speaking very slowly, calm deliberate unhurried articulation, gentle relaxed pauses",
    "very_slow": "speaking extremely slowly and deliberately, ultra-unhurried stretched slow-motion calm articulation, long gentle pauses",
}

PACE_ALIASES = {
    "extremely_fast": "very_fast",
    "ultra_fast": "very_fast",
    "extremely_slow": "very_slow",
    "ultra_slow": "very_slow",
}

# Words we never want to end a mid-sentence streaming chunk on (PROMPTING_GUIDE.md §8)
NO_SPLIT_TAIL_WORDS = frozenset({
    # German determiners, prepositions, conjunctions, auxiliaries
    "der", "die", "das", "dem", "den", "des", "ein", "eine", "einen", "einem", "einer", "eines",
    "kein", "keine", "keinen", "keinem", "keiner", "mein", "meine", "dein", "deine", "sein", "seine",
    "ihr", "ihre", "unser", "unsere", "und", "oder", "aber", "sondern", "denn", "weil", "dass", "ob",
    "wenn", "als", "wie", "mit", "von", "vom", "zu", "zum", "zur", "im", "in", "ins", "am", "an", "ans",
    "auf", "aufs", "für", "fürs", "aus", "bei", "beim", "über", "unter", "durch", "nach", "vor", "hinter",
    "zwischen", "gegen", "ohne", "um", "nicht", "sehr", "ganz", "auch", "noch", "schon", "mal", "so",
    # English determiners, prepositions, conjunctions
    "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "from", "by", "about", "into",
    "and", "or", "but", "if", "that", "which", "who", "my", "your", "his", "her", "its", "our", "their",
    "very", "so", "not", "just",
})

ABBREV_TAIL = re.compile(r"(?:^|\s)(?:St|Dr|Prof|Nr|ca|bzw|usw|vgl|inkl|zzgl|z|d|u|v|o|s|\d{1,2})\.$")
CLAUSE_END = re.compile(r"[,;:–—.!?…]+(?:[”\"»])?$")
SENTENCE_END = re.compile(r"[.!?…]+(?:[”\"»])?$")
WORD_TOKEN = re.compile(r"\S+")


def text_block_13(token_ids: List[int], apad: int) -> torch.Tensor:
    arr = torch.full((len(token_ids), MOSS_N_VQ + 1), apad, dtype=torch.long)
    if token_ids:
        arr[:, 0] = torch.tensor(token_ids, dtype=torch.long)
    return arr


def audio_block_13(codes_t12: np.ndarray, slot_id: int) -> torch.Tensor:
    c = torch.as_tensor(np.asarray(codes_t12, dtype=np.int64), dtype=torch.long)
    arr = torch.empty((c.shape[0], MOSS_N_VQ + 1), dtype=torch.long)
    arr[:, 0] = slot_id
    arr[:, 1:] = c
    return arr


def strip_inline_directions(chunk_text: str) -> str:
    """Strip inline (...) acting cues/bursts and [...] pauses for the unconditional CFG branch."""
    s = re.sub(r"\([^)]*\)", "", chunk_text)
    s = re.sub(r"\[[^\]]*\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def general_header_for(style: str, pace: str = "normal") -> str:
    """Build the utterance-level HV 1.8 GENERAL header (Mode 2 compact tags or Mode 1 director prose)."""
    base = COMPACT_GENERAL_HEADERS.get(style)
    if not base:
        st_tuple = STYLES.get(style, STYLES["neutral"])
        # Use concise first ~220 chars of director prose, avoiding contradictions with VOICE_REF
        base = st_tuple[0].split("Very genuine")[0].strip() or st_tuple[0][:220].strip()
    if pace == "fast":
        return f"brisk, noticeably faster fluent tempo, {base}"
    if pace == "slow":
        return f"slow, calm, deliberate unhurried cadence, {base}"
    return base


def dynamic_general_for(
    style: str,
    pace: str = "normal",
    *,
    refresh_index: int = 0,
    speaker_gender: str = "male",
) -> str:
    """Return the active HV 1.8 `GENERAL:` header for dynamic per-window refresh.

    - For male speakers (`speaker_gender == "male"`), grounds everyday, warm, nuanced, and
      joyful/laughing styles with `MALE_TIMBRE_GENERAL` (keeps Christoph right at his natural
      ~110 Hz warm chest resonance and prevents pitch-up during laughter/joy while lifting PQ & ETb).
    - For `shout` / `rant` on male speakers, uses `MALE_ROAR_TIMBRE_GENERAL` (omitting "pleasant/warm"
      so shouting stays maximally raw, loud, and aggressive).
    - For `angry` / `whisper` / `crying` / `fear` / `pain` and non-male speakers, keeps pure
      unfiltered emotional headers (and `""` for non-male calm speech).
    """
    st = (style or "neutral").strip().lower()
    is_male = (speaker_gender or "").strip().lower() == "male"
    if pace == "normal" and st in CALM_STYLES:
        if not is_male:
            return ""
        return MALE_STYLE_GENERAL_OVERRIDES.get(st, MALE_TIMBRE_GENERAL)
    if pace == "normal" and st == "amused" and is_male:
        return MALE_STYLE_GENERAL_OVERRIDES["amused"]
    variants = DYNAMIC_GENERAL_VARIANTS.get(st)
    if variants:
        base = variants[int(refresh_index) % len(variants)]
    elif st not in CALM_STYLES:
        st_tuple = STYLES.get(st)
        raw_gen = (st_tuple[0].split("Very genuine")[0].strip() if st_tuple else "") or INLINE_STYLE_CUES.get(st, "")
        prefix = DYNAMIC_GENERAL_REINFORCE[int(refresh_index) % len(DYNAMIC_GENERAL_REINFORCE)]
        base = f"{prefix}{raw_gen}".strip()
    else:
        base = ""

    if is_male:
        if st in {"shout", "rant"}:
            base = f"{MALE_ROAR_TIMBRE_GENERAL} {base}".strip()
        elif st not in _NO_MALE_TIMBRE_PREFIX_STYLES:
            base = f"{MALE_TIMBRE_GENERAL} {base}".strip()

    if pace == "very_fast":
        pace_hdr = "Speaking extremely fast at blazing rapid-fire breathless speed, racing briskly through every single phrase with crisp fluent diction."
        return f"{pace_hdr} {base}".strip()
    if pace == "fast":
        pace_hdr = "Speaking briskly and noticeably faster with lively energetic fluent tempo."
        return f"{pace_hdr} {base}".strip()
    if pace == "very_slow":
        pace_hdr = "Speaking extremely slowly in calm deliberate slow-motion with ultra-unhurried stretched phrasing and long relaxed pauses."
        return f"{pace_hdr} {base}".strip()
    if pace == "slow":
        pace_hdr = "Speaking very slowly, calmly, and deliberately with unhurried relaxed pauses."
        return f"{pace_hdr} {base}".strip()
    return base


def inline_cue_for(style: str, pace: str = "normal", *, text_len: int = 0, chunk_index: int = 0) -> str:
    """Vivid English inline acting cue for HV 1.8 chunks, rotated per chunk_index to prevent decay.

    For `normal`, `fast`, and `very_fast`, omits rigid duration tags so prosody & PQ stay high.
    For explicitly requested `slow` (~10.5 c/s) and `very_slow` (~8.0 c/s), attaches HV 1.8's
    native per-chunk duration hint when `text_len >= 12` for clean, natural slow/slow-motion speech.
    """
    st = (style or "neutral").strip().lower()
    pc = PACE_ALIASES.get((pace or "normal").strip().lower(), (pace or "normal").strip().lower())
    variants = INLINE_STYLE_VARIANTS.get(st)
    if variants:
        cue = variants[int(chunk_index) % len(variants)]
    else:
        cue = INLINE_STYLE_CUES.get(st)
        if not cue:
            st_tuple = STYLES.get(st)
            if st_tuple:
                # Alternate between first_cue and cont_cue for all 40 emotions from large17_recipes.json
                slot = 1 if (int(chunk_index) % 2 == 0) else 2
                cue = st_tuple[slot][:130].strip().rstrip(".")
            else:
                cue = INLINE_STYLE_CUES["warm"]
    pace_cue = PACE_INLINE_CUES.get(pc)
    if pc in ("slow", "very_slow"):
        base = f"{pace_cue}, {cue}"
        if text_len >= 12:
            target_cps = 8.0 if pc == "very_slow" else 10.5
            target_sec = max(1.6, min(22.0, text_len / target_cps))
            return f"{base}; {target_sec:.2f} seconds duration"
        return base
    if pc == "very_fast":
        base = f"{pace_cue}, {cue}"
        if text_len >= 20:
            target_sec = max(1.0, min(14.0, text_len / 22.0))
            return f"{base}; {target_sec:.2f} seconds duration"
        return base
    if pace_cue:
        return f"{pace_cue}, {cue}"
    return cue


# Unrestrained & timed HV 1.8 vocal-burst labels aligned with GRPO v4 & EARS-Medium acting ablations!
HV18_BURST_LABELS = {
    "sob": "choked wet trembling sob, 0.70 seconds",
    "sniffle": "wet shaky tearful sniffle",
    "scream": "loud raw furious aggressive scream, 0.70 seconds",
    "shriek": "loud abrupt terrified shriek, 0.75 seconds",
    "giggle": "bubbling light breathy giggle",
    "laugh": "genuine bubbling voiced laugh",
    "chuckle": "warm spontaneous natural chuckle",
    "gasp": "sharp startled terrified gasp",
    "sigh": "deep audible emotional sigh",
    "relief_sigh": "long deep shaky relief sigh, 0.85 seconds",
    "exasperated_sigh": "loud exasperated frustrated sigh",
    "yawn": "deep tired audible yawn",
    "groan": "raw frustrated groan",
    "exhausted_groan": "heavy weary exhausted groan",
    "panting": "breathless urgent panting",
    "heavy_breathing": "heavy organic shaky breathing calming down, 0.90 seconds",
    "deep_breath": "shaky deep inhale and long calming exhale, 0.95 seconds",
    "ahem": "brief throat-clearing ahem",
    "hum": "warm melodic hum",
    "soft_hum": "gentle soft hum",
    "mumble": "sleepy low mumble",
    "grunt": "sharp emphatic grunt",
}

# Style-Specific Contrastive Negative Prompting in the B=2 `uncond` branch (ZERO extra compute!):
# Putting `<VOICE_REF>` + an acoustically OPPOSITE `GENERAL:` / inline cue into the unconditional branch
# cancels the calm studio reading gravity of `<VOICE_REF>` while preserving speaker identity, unlocking:
#   - Roaring aggressive screaming (+8.8 dB RMS, Anger +7.16, Tension +3.83, 0% WER)
#   - Ultra-quiet voiceless close-mic whispering (-28.9..-30.5 dB, WHIS +0.61..+0.96, ASMR +1.18)
#   - Devastated raw crying/sobbing (Pain +4.66..+4.91, Distress +4.34, PQ 7.86, 0% WER)
#   - Abrupt loud startled shriek -> organic shaky breathing recovery (Surprise +5.34..+5.81, dArou +2.81)
#   - Natural uncontrollable giggling/laughing (Amusement +3.83, 0% WER)
# Meanwhile Tier 0 everyday calm styles stay 100% untouched (empty uncond, Mode 4 GENERAL="", CFG=2.0, PQ 7.85+).
# Gentle text-only inline negative cue for everyday `calm` speech (NO `<VOICE_REF>` or `GENERAL:` in uncond!).
# Proven in Round 3 controlled A/B (`R3_1` vs `R3_5`) and Round 4 6-scene shootout (`R4_1_R31_split_bubbling`):
# keeping the uncond header empty preserves & boosts speaker identity (WSpk +0.025, EId +0.018) while repelling
# sleepy/detached phrasing per chunk lifts Arousal (+0.35), PQ (8.02), Genuineness (+0.06), and Authenticity (+1.05).
CALM_INLINE_NEG = "absent-minded, slow, hesitant, flat, detached"
CALM_CFG_DEFAULT = 2.08

CONTRASTIVE_NEG_PROFILES = {
    "scream": (
        "calm, quiet, soft, whispered, gentle, polite, mild, smiling, relaxed, moderate, flat unemotional monotone studio reading voice",
        "calm, quiet, soft, polite, mild, relaxed flat monotone reading",
    ),
    "anger": (
        "calm, quiet, soft, whispered, gentle, polite, mild, smiling, relaxed, flat unemotional monotone studio reading voice",
        "calm, quiet, soft, polite, mild flat monotone reading",
    ),
    "cry": (
        "calm, cheerful, composed, steady, dry, confident, flat unemotional studio news reading voice",
        "calm, composed, steady dry neutral reading",
    ),
    "whisper": (
        "loud, booming, projected, resonant full-voiced normal speaking voice, shouting, firm broadcast narration",
        "loud, resonant, full-voiced broadcast speaking",
    ),
    "fear": (
        "calm, quiet, relaxed, bored, flat, steady, unemotional monotone studio reading voice",
        "calm, relaxed, flat monotone reading",
    ),
    "laugh": (
        "serious, stern, flat, deadpan, solemn, sad, high-pitched, squeaky, shrill, thin monotone studio reading voice",
        "serious, deadpan, high-pitched, squeaky, shrill flat monotone reading",
    ),
    "relief": (
        "loud, shouting, angry, rushed, stiff, robotic, breathless panicked screaming",
        "loud, tense, rushed stiff reading",
    ),
}

ROAR_STYLES = frozenset({"shout"})
ANGER_CONTRAST_STYLES = frozenset({"angry", "rant"})
CRY_CONTRAST_STYLES = frozenset({"crying", "distress", "pain", "helplessness"})
WHISPER_CONTRAST_STYLES = frozenset({"whisper", "asmr"})
FEAR_CONTRAST_STYLES = frozenset({"fear", "surprised"})
LAUGH_CONTRAST_STYLES = frozenset({"ecstasy", "elation"})
PEAK_EXPRESSIVE_STYLES = (
    ANGER_CONTRAST_STYLES
    | CRY_CONTRAST_STYLES
    | WHISPER_CONTRAST_STYLES
    | FEAR_CONTRAST_STYLES
    | LAUGH_CONTRAST_STYLES
    | frozenset({"disgust", "cartoon", "sad"})
)
PEAK_BURSTS = frozenset({"sob", "sniffle", "giggle", "laugh", "gasp", "shriek"})
RELIEF_BREATH_BURSTS = frozenset({"deep_breath", "relief_sigh", "sigh", "panting", "heavy_breathing"})
NUANCED_EXPRESSIVE_STYLES = frozenset({
    "contempt", "awe", "affection", "teasing", "pride", "triumph", "disgust",
    "longing", "bitterness", "jealousy", "shame", "embarrassment", "doubt",
    "confusion", "impatient", "gratitude", "hope", "contemplation", "dramatic",
})

# Regime groups for abrupt emotional pivot detection (triggers KV-history flush so prior calm/roar audio
# never drags down a sudden jump-scare shriek, whisper, or organic breathing recovery!)
_REGIME_GROUP = {
    "calm": "neutral",
    "mod": "neutral",
    "scream": "high_loud",
    "anger": "high_loud",
    "fear": "high_shock",
    "cry": "crying",
    "whisper": "whisper",
    "laugh": "laugh",
    "relief": "relief",
}


_EXTREME_NO_CARRY_BUCKETS = frozenset({"scream", "whisper", "fear", "anger"})


def is_abrupt_emotional_pivot(prev_bucket: str, new_bucket: str) -> bool:
    """Return True when switching between dramatically contrasting acoustic regimes (flush KV history!)."""
    g0 = _REGIME_GROUP.get(prev_bucket or "calm", "neutral")
    g1 = _REGIME_GROUP.get(new_bucket or "calm", "neutral")
    if g0 == g1:
        return False
    # High-contrast acoustic transitions where previous audio frames carry strong unwanted inertia
    return g0 in {"high_loud", "high_shock", "whisper", "crying"} or g1 in {"high_loud", "high_shock", "whisper", "crying"}


def contrastive_profile_for(
    style: str,
    pace: str = "normal",
    effect: Optional[str] = None,
    *,
    base_cfg: float = 2.0,
    base_temp: float = 0.76,
) -> Tuple[str, str, str, float, float, Optional[int]]:
    """Return `(bucket, neg_general, neg_inline, cfg_scale, temperature, ref_max_frames)`.

    Tier 0 (`calm`) uses standard empty uncond (`neg_general=""`, `CFG=2.0`, `T=0.76`, full ref).
    Extreme acting tiers activate style-specific Contrastive Negative Prompting in the B=2 uncond branch
    with full `<VOICE_REF>` (up to 100fr / 8s) so speaker identity stays anchored while calm studio gravity
    is cancelled out!
    """
    st = (style or "neutral").strip().lower()
    ef = (effect or "").strip().lower()

    if st in ROAR_STYLES or ef in {"scream", "shriek"}:
        ng, ni = CONTRASTIVE_NEG_PROFILES["scream"]
        return "scream", ng, ni, max(base_cfg, 3.2), max(base_temp, 0.79), 63
    if st in WHISPER_CONTRAST_STYLES:
        ng, ni = CONTRASTIVE_NEG_PROFILES["whisper"]
        return "whisper", ng, ni, max(base_cfg, 2.5), max(base_temp, 0.78), 100
    if st in CRY_CONTRAST_STYLES or ef in {"sob", "sniffle"}:
        ng, ni = CONTRASTIVE_NEG_PROFILES["cry"]
        return "cry", ng, ni, max(base_cfg, 2.6), max(base_temp, 0.78), 100
    if st in FEAR_CONTRAST_STYLES or ef == "gasp":
        ng, ni = CONTRASTIVE_NEG_PROFILES["fear"]
        return "fear", ng, ni, max(base_cfg, 2.6), max(base_temp, 0.78), 100
    if st in ANGER_CONTRAST_STYLES:
        ng, ni = CONTRASTIVE_NEG_PROFILES["anger"]
        ref_cap = 63 if st == "rant" else 100
        return "anger", ng, ni, max(base_cfg, 3.0), max(base_temp, 0.79), ref_cap
    if st in LAUGH_CONTRAST_STYLES or ef in {"giggle", "laugh"} or (st == "amused" and ef == "chuckle"):
        ng, ni = CONTRASTIVE_NEG_PROFILES["laugh"]
        return "laugh", ng, ni, max(base_cfg, 2.7), max(base_temp, 0.78), 100
    if st == "amused" and not ef and pace == "normal":
        # Plain [amused] without an explicit laugh burst stays grounded & alert with gentle text-only inline uncond
        return "calm", "", CALM_INLINE_NEG, max(base_cfg, CALM_CFG_DEFAULT), base_temp, None
    if st == "relieved" and ef in RELIEF_BREATH_BURSTS:
        ng, ni = CONTRASTIVE_NEG_PROFILES["relief"]
        return "relief", ng, ni, max(base_cfg, 2.5), max(base_temp, 0.78), 100
    if st in NUANCED_EXPRESSIVE_STYLES:
        return "mod", "", "", max(base_cfg, 2.45), max(base_temp, 0.78), 63
    if st in PEAK_EXPRESSIVE_STYLES:
        return "mod", "", "", max(base_cfg, 2.4), max(base_temp, 0.78), 63
    if st not in CALM_STYLES or pace != "normal":
        ref_cap = None if st in {"formal", "authoritative"} else 63
        return "mod", "", "", max(base_cfg, 2.2), max(base_temp, 0.78), ref_cap
    return "calm", "", CALM_INLINE_NEG, max(base_cfg, CALM_CFG_DEFAULT), base_temp, None


def expressive_profile_for(
    style: str,
    pace: str = "normal",
    effect: Optional[str] = None,
    *,
    base_cfg: float = 2.0,
    base_temp: float = 0.76,
) -> Tuple[float, float, Optional[int]]:
    """Return `(cfg_scale, temperature, ref_max_frames)` tuned to the active emotion intensity."""
    _, _, _, cfg, temp, ref_cap = contrastive_profile_for(
        style, pace, effect, base_cfg=base_cfg, base_temp=base_temp,
    )
    return cfg, temp, ref_cap


def format_hv18_burst(effect: Optional[str]) -> str:
    """Format an official vocal burst in HV 1.8 free-length inline syntax (`PROMPTING_GUIDE.md` §4.1)."""
    if not effect:
        return ""
    ef = effect.strip().lower()
    if ef == "pause":
        return "[0.32 seconds pause]"
    if ef in HV18_BURST_LABELS:
        return f"({HV18_BURST_LABELS[ef]})"
    if ef not in BURSTS:
        return ""
    label, seconds = BURSTS[ef]
    if not label:
        return f"[{seconds:.2f} seconds pause]"
    return f"({label})"


@dataclass(frozen=True)
class HV18TextChunk:
    """One incremental text chunk emitted by the LLM -> HV 1.8 streaming chunker."""
    style: str
    pace: str
    rendered_text: str      # Conditional chunk text (with inline (...) cues & bursts)
    clean_text: str         # Plain spoken text (unconditional CFG branch & UI transcript)
    effect: Optional[str] = None
    is_final: bool = False
    direction_changed: bool = False

    def directed_text(self) -> str:
        tags = []
        if self.direction_changed:
            tags.append(f"[{self.style}]")
            if self.pace != "normal":
                tags.append(f"[{self.pace}]")
        if self.effect:
            tags.append(f"[{self.effect}]")
        return (" ".join(tags) + " " + self.clean_text).strip() if tags else self.clean_text


class HV18InputChunker:
    """Sentence-preserving LLM-token -> HV 1.8 incremental text chunker.

    Tuned via Phase 3A/3B ablations:
      - Chunk 0: flushes at natural sentence end, or at a major clause boundary (`, ; : —`) once
        >= `first_clause_words` (default 6) words have arrived for low ~400-550ms TTFA, or at
        `first_words` (default 14) words for very long unpunctuated openings.
      - Chunks 1+: prefers whole sentences (`SENTENCE_END`) to eliminate mid-sentence pitch drops
        and preserve studio-grade prosody; only splits mid-sentence at a clause >= 12 words or
        `next_words` (default 22) words if a single sentence runs unusually long.
      - Emits a vivid English inline cue on EVERY chunk (exact GRPO v4 training/eval convention).
    """

    def __init__(
        self,
        *,
        allowed_paces=None,
        first_words: int = 14,
        next_words: int = 22,
        first_clause_words: int = 6,
        next_clause_words: int = 12,
        cue_every_chunk: bool = True,
    ):
        self.buffer = ""
        self.style = "neutral"
        self.pace = "normal"
        self.allowed_paces = frozenset(allowed_paces) if allowed_paces is not None else None
        self.first_words = max(2, int(first_words))
        self.next_words = max(4, int(next_words))
        self.first_clause_words = max(2, int(first_clause_words))
        self.next_clause_words = max(4, int(next_clause_words))
        self.cue_every_chunk = bool(cue_every_chunk)
        self.effects = 0
        self.analysis_open = False
        self.chunks_emitted = 0
        self.last_announced_style: Optional[str] = None
        self.last_announced_pace: Optional[str] = None
        self._pending_effect: Optional[str] = None
        self._pending_chunk: Optional[HV18TextChunk] = None

    def _consume_leading_tags(self) -> bool:
        """Consume any complete leading `[style]`, `[pace]`, or `[burst]` tags from buffer.
        Returns False if an incomplete `[` tag is waiting for more tokens.
        """
        while True:
            self.buffer = self.buffer.lstrip()
            if not self.buffer.startswith("["):
                return True
            m = TAG.match(self.buffer)
            if m is None:
                if len(self.buffer) < 48:
                    return False
                # Malformed long bracket, strip opening bracket
                self.buffer = self.buffer[1:]
                continue
            tag = m[1].strip().lower()
            tag = PACE_ALIASES.get(tag, tag)
            self.buffer = self.buffer[m.end():]
            if tag in STYLES:
                self.style = tag
            elif tag in PACE_TAGS:
                if self.allowed_paces is None or tag in self.allowed_paces:
                    self.pace = tag
                elif tag == "very_fast" and "fast" in self.allowed_paces:
                    self.pace = "fast"
                elif tag == "very_slow" and "slow" in self.allowed_paces:
                    self.pace = "slow"
                else:
                    self.pace = "normal"
            elif tag in BURSTS and self.effects < 5 and self._pending_effect is None:
                self._pending_effect = tag
                self.effects += 1

    def _make_chunk(self, raw_words: str, *, include_cue_override: bool = False) -> Optional[HV18TextChunk]:
        # Support inline mid-sentence `[burst]` tags (e.g. "Bitte, [sob] geh nicht weg!") IN-PLACE
        # inside `rendered_text` without breaking the sentence into two disconnected chunks!
        inline_effects: List[str] = []

        def _replace_inline_burst(m: re.Match) -> str:
            t = m.group(1).strip().lower()
            if t in BURSTS:
                if self.effects < 6:
                    self.effects += 1
                    inline_effects.append(t)
                    return f" {format_hv18_burst(t)} "
                return " "
            return " "

        rendered_body_raw = TAG.sub(_replace_inline_burst, raw_words)
        clean_body_raw = TAG.sub(" ", raw_words)

        cleaned = " ".join(MARKUP.sub("", clean_body_raw).split())
        cleaned = normalize_tts_case(cleaned)
        if not cleaned or NARRATION.match(cleaned) or not any(ch.isalnum() for ch in cleaned):
            return None

        # Preserve inline (...) burst tags while cleaning stray markdown/whitespace
        rendered_body = " ".join(re.sub(r"[*_`#]", "", rendered_body_raw).split())
        rendered_body = normalize_tts_case(rendered_body)

        effect = self._pending_effect
        self._pending_effect = None
        dir_changed = (
            self.last_announced_style != self.style
            or self.last_announced_pace != self.pace
            or self.chunks_emitted == 0
        )
        prefix_parts: List[str] = []
        if dir_changed or self.cue_every_chunk or include_cue_override:
            prefix_parts.append(
                f"({inline_cue_for(self.style, self.pace, text_len=len(cleaned), chunk_index=self.chunks_emitted)})"
            )
            self.last_announced_style = self.style
            self.last_announced_pace = self.pace
        if effect:
            burst_str = format_hv18_burst(effect)
            if burst_str:
                prefix_parts.append(burst_str)
        rendered = (" ".join(prefix_parts) + " " + rendered_body).strip() if prefix_parts else rendered_body
        primary_effect = effect or (inline_effects[0] if inline_effects else None)
        self.chunks_emitted += 1
        return HV18TextChunk(
            style=self.style,
            pace=self.pace,
            rendered_text=rendered,
            clean_text=cleaned,
            effect=primary_effect,
            is_final=False,
            direction_changed=dir_changed,
        )

    def _push_or_emit(self, chunk: HV18TextChunk):
        """Hold 1 chunk in 1-slot lookahead so we accurately mark `is_final=True` on the true last chunk!"""
        prev = self._pending_chunk
        self._pending_chunk = chunk
        if prev is not None:
            yield prev

    def _find_split_end(self, text: str, *, target_words: int, final: bool) -> Optional[int]:
        """Find a clean character offset in `text` to flush one HV 1.8 streaming chunk."""
        # Inspect bracketed `[tag]` markers:
        # - Mid-sentence `[burst]` tags stay INSIDE the same sentence chunk (converted in-place!)
        # - Mid-sentence `[style]` / `[pace]` tags split cleanly right before the tag!
        # - An incomplete trailing `[...` waits for `]` before flushing past it.
        scan_pos = 0
        while True:
            br = text.find("[", scan_pos)
            if br < 0:
                break
            m = TAG.match(text, br)
            if m is None:
                if not final and (len(text) - br) < 48:
                    # Incomplete tag still streaming in; wait if at start, or stop before it if words precede
                    return br if br > 0 else None
                scan_pos = br + 1
                continue
            tag = PACE_ALIASES.get(m.group(1).strip().lower(), m.group(1).strip().lower())
            if tag in BURSTS:
                scan_pos = m.end()
                continue
            if br > 0:
                return br
            scan_pos = m.end()

        # Check all whitespace-delimited word spans
        spans = list(WORD_TOKEN.finditer(text))
        if not spans:
            return None

        # Never flush the very last partial word unless `final=True` or trailing whitespace arrived
        complete_count = len(spans) if (final or text[-1].isspace()) else len(spans) - 1
        if complete_count <= 0:
            return None

        # 1. Natural sentence end (except German abbreviations like "z." / "Dr.")
        #    When pace == "very_fast", coalesce tiny <= 7-word exclamations ("Eins: Kaffee!")
        #    so rapid-fire lists don't pause between every item!
        min_sent_words = 8 if self.pace == "very_fast" else (1 if self.chunks_emitted > 0 else 2)
        for i in range(complete_count):
            w = spans[i].group(0)
            end = spans[i].end()
            if SENTENCE_END.search(w) and not ABBREV_TAIL.search(text[:end]):
                if i + 1 >= min_sent_words or final:
                    return end

        # 2. Natural clause boundary (comma/semicolon/dash):
        #    - Chunk 0: allow after >= first_clause_words (default 6) for fast TTFB on long opening sentences
        #    - Chunks 1+: require >= next_clause_words (default 12) so normal sentences stay completely whole!
        min_clause = self.first_clause_words if self.chunks_emitted == 0 else self.next_clause_words
        for i in range(min_clause - 1, complete_count):
            w = spans[i].group(0)
            if CLAUSE_END.search(w) and not ABBREV_TAIL.search(text[: spans[i].end()]):
                return spans[i].end()

        # 3. Word-count flush (with no-split tail-word guard!)
        if complete_count >= target_words:
            # Prefer target_words, stepping forward up to +3 words to avoid dangling articles/prepositions
            for idx in range(target_words - 1, min(complete_count, target_words + 3)):
                w_raw = spans[idx].group(0)
                w_norm = re.sub(r"[^\wÄÖÜäöüß-]", "", w_raw).casefold()
                if w_norm not in NO_SPLIT_TAIL_WORDS and not ABBREV_TAIL.search(text[: spans[idx].end()]):
                    return spans[idx].end()
            if complete_count >= target_words + 3:
                return spans[target_words + 2].end()

        if final:
            return len(text)
        return None

    def feed(self, delta: str = "", *, final: bool = False):
        self.buffer += delta
        while self.buffer:
            if self.analysis_open:
                close = ANALYSIS_CLOSE.search(self.buffer)
                if close is None:
                    return
                self.buffer = self.buffer[close.end():].lstrip()
                self.analysis_open = False
                continue
            opening = ANALYSIS_OPEN.search(self.buffer)
            if opening:
                prefix = self.buffer[:opening.start()].strip()
                self.buffer = self.buffer[opening.end():]
                self.analysis_open = True
                if prefix:
                    ch = self._make_chunk(prefix)
                    if ch is not None:
                        yield from self._push_or_emit(ch)
                continue

            if not self._consume_leading_tags():
                if not final:
                    return
                self.buffer = ""
                break
            if not self.buffer:
                break

            # Don't block on lookahead if we already have a complete chunk ready!
            # Wait for 1-slot lookahead ONLY when final=False so Chunk 0 can still fire immediately!
            target = self.first_words if self.chunks_emitted == 0 else self.next_words
            split_at = self._find_split_end(self.buffer, target_words=target, final=final)
            if split_at is None:
                break
            raw = self.buffer[:split_at].strip()
            self.buffer = self.buffer[split_at:].lstrip()
            if raw:
                ch = self._make_chunk(raw)
                if ch is not None:
                    # Emit immediately for Chunk 0 (zero lookahead latency!) unless this is final
                    if self.chunks_emitted == 1 and not final:
                        yield ch
                    else:
                        yield from self._push_or_emit(ch)

        if final:
            if self._pending_chunk is not None:
                last = self._pending_chunk
                self._pending_chunk = None
                yield HV18TextChunk(
                    style=last.style,
                    pace=last.pace,
                    rendered_text=last.rendered_text,
                    clean_text=last.clean_text,
                    effect=last.effect,
                    is_final=True,
                    direction_changed=last.direction_changed,
                )


def build_streaming_prefix_13(
    tokenizer,
    config,
    *,
    language: str,
    general_text: str,
    ref_codes_t12: Optional[np.ndarray],
) -> torch.Tensor:
    """Exact `hv18_interleaved_stream_v1` user+assistant header with pinned `<VOICE_REF>`."""
    apad = int(config.audio_pad_token_id)
    user_slot = int(config.audio_user_slot_token_id)
    astart = int(config.audio_start_token_id)
    aend = int(config.audio_end_token_id)

    lang_clean = (language or "").strip()
    hdr_lines = ["<|im_start|>user\nMODE: HV18_STREAM"]
    if lang_clean:
        lang_full = LANG_NAMES.get(lang_clean.lower(), lang_clean)
        hdr_lines[0] += f"\nLANGUAGE: {lang_full}"
    else:
        hdr_lines[0] += "\nLANGUAGE: "
    if general_text and general_text.strip():
        hdr_lines.append(f"GENERAL: {general_text.strip()}")
    if ref_codes_t12 is not None and len(ref_codes_t12) > 0:
        hdr_lines.append("VOICE_REF: ")
    hdr_str = "\n".join(hdr_lines)

    blocks = [text_block_13(tokenizer.encode(hdr_str, add_special_tokens=False), apad)]
    if ref_codes_t12 is not None and len(ref_codes_t12) > 0:
        blocks.append(text_block_13([astart], apad))
        blocks.append(audio_block_13(ref_codes_t12, user_slot))
        blocks.append(text_block_13([aend], apad))
    blocks.append(text_block_13(tokenizer.encode("\n<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False), apad))
    return torch.cat(blocks, dim=0)


def _pad_and_stack_pair(cond_13: torch.Tensor, uncond_13: torch.Tensor, pad_tid: int, apad: int):
    """Left-pad the shorter [L, 13] sequence so cond & uncond run in ONE batched B=2 forward pass."""
    lc, lu = int(cond_13.shape[0]), int(uncond_13.shape[0])
    lmax = max(lc, lu)
    dev = cond_13.device
    ids = torch.full((2, lmax, MOSS_N_VQ + 1), apad, dtype=torch.long, device=dev)
    ids[:, :, 0] = pad_tid
    am = torch.zeros((2, lmax), dtype=torch.bool, device=dev)
    pos = torch.zeros((2, lmax), dtype=torch.long, device=dev)

    off_c = lmax - lc
    ids[0, off_c:] = cond_13
    am[0, off_c:] = True
    pos[0, off_c:] = torch.arange(lc, dtype=torch.long, device=dev)

    off_u = lmax - lu
    ids[1, off_u:] = uncond_13
    am[1, off_u:] = True
    pos[1, off_u:] = torch.arange(lu, dtype=torch.long, device=dev)
    return ids, am, pos, lc, lu


class HV18StreamSession:
    """Stateful per-turn HV 1.8 streaming session implementing `P5` (Header-Only `<VOICE_REF>` + SlidingWindow `W=2`)."""

    def __init__(
        self,
        engine: "HV18StreamingEngine",
        *,
        language: str,
        general_text: str,
        ref_codes_t12: Optional[np.ndarray],
        window_w: int = 2,
        cfg_scale: float = 2.0,
        temperature: float = 0.76,
        top_p: float = 0.90,
        top_k: int = 50,
        stop_thresh: float = 0.42,
        final_stop_thresh: float = 0.65,
        uncond_empty_lang: bool = True,
        dynamic_general: bool = True,
        initial_style: str = "warm",
        initial_pace: str = "normal",
        decode_first_frames: int = 3,
        decode_stride_frames: int = 6,
        prev_tail_codes: Optional[np.ndarray] = None,
        prev_chunk_history: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        smooth_transitions: bool = False,
        prev_turn_style: Optional[str] = None,
        speaker_gender: str = "male",
    ):
        self.engine = engine
        self.language = language
        self.general_text = general_text
        self.speaker_gender = (speaker_gender or "male").strip().lower()
        self.ref_codes = ref_codes_t12
        self.cross_turn_tail_codes = (
            np.asarray(prev_tail_codes, dtype=np.uint16)
            if (prev_tail_codes is not None and len(prev_tail_codes) > 0)
            else None
        )
        self.smooth_transitions = bool(smooth_transitions)
        self._prev_turn_style = (prev_turn_style or "").strip().lower() or None
        self.window_w = max(1, int(window_w))
        self.base_cfg_scale = float(cfg_scale)
        self.cfg_scale = float(cfg_scale)
        self.use_cfg = self.cfg_scale > 1.0 + 1e-4
        self.base_temperature = float(temperature)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.stop_thresh = float(stop_thresh)
        self.final_stop_thresh = float(final_stop_thresh)
        self.uncond_empty_lang = bool(uncond_empty_lang)
        self.dynamic_general = bool(dynamic_general)
        self._active_style = (initial_style or "warm").strip().lower()
        self._active_pace = (initial_pace or "normal").strip().lower()
        self._active_ref_cap: Optional[int] = None
        self._active_bucket: str = "calm"
        self._active_neg_general: str = ""
        self._active_neg_inline: str = ""
        self._general_refresh_count = 0
        self.general_updates = 0
        self.pivot_flushes = 0
        self.contrastive_chunks = 0
        self.decode_first_frames = max(2, int(decode_first_frames))
        self.decode_stride_frames = max(2, int(decode_stride_frames))

        if self.dynamic_general:
            bucket, neg_gen, neg_inl, eff_cfg, eff_temp, ref_cap = contrastive_profile_for(
                self._active_style, self._active_pace, None,
                base_cfg=self.base_cfg_scale, base_temp=self.base_temperature,
            )
            self._active_bucket = bucket
            self._active_neg_general = neg_gen
            self._active_neg_inline = neg_inl
            self.cfg_scale = eff_cfg
            self.use_cfg = self.cfg_scale > 1.0 + 1e-4
            self.temperature = eff_temp
            self._active_ref_cap = ref_cap

        self.dev = engine.device
        self.model = engine.model
        self.tok = engine.tokenizer
        self.apad = int(self.model.config.audio_pad_token_id)
        self.pad_tid = int(getattr(self.model.config, "pad_token_id", 151643) or 151643)
        self.assist_slot = int(self.model.config.audio_assistant_slot_token_id)
        self.astart = int(self.model.config.audio_start_token_id)
        self.aend = int(self.model.config.audio_end_token_id)

        # Pinned Header-Only <VOICE_REF> prefix (never evicted by SlidingWindow!)
        init_ref = self._sliced_ref(self._active_ref_cap, include_tail=True)
        init_uncond_ref = self._sliced_ref(self._active_ref_cap, include_tail=False)
        self.cond_header = build_streaming_prefix_13(
            self.tok, self.model.config,
            language=language, general_text=general_text, ref_codes_t12=init_ref,
        ).to(self.dev)
        self.uncond_header = self._build_uncond_header(init_uncond_ref) if self.use_cfg else None

        # SlidingWindow W=2 history of completed chunks: (cond_block_13, uncond_block_13)
        self.history: Deque[Tuple[torch.Tensor, Optional[torch.Tensor]]] = deque(maxlen=self.window_w)
        if prev_chunk_history is not None and self._active_bucket not in _EXTREME_NO_CARRY_BUCKETS:
            c_blk, u_blk = prev_chunk_history
            c_dev = c_blk.to(self.dev)
            u_dev = u_blk.to(self.dev) if (u_blk is not None and self.use_cfg) else None
            if (not self.use_cfg) or (u_dev is not None):
                self.history.append((c_dev, u_dev))
        self.chunks_completed = 0
        self.total_frames = 0
        self.sw_rebuilds = 0
        self.first_frame_ms: Optional[float] = None
        self._turn_frames: List[np.ndarray] = []

        # Live KV cache state (batched B=2 when use_cfg else B=1)
        self.past_kv = None
        self.kv_am: Optional[torch.Tensor] = None
        self.pos_c = 0
        self.pos_u = 0
        self.prev_tail_codes: Optional[np.ndarray] = None

        # Private per-session stateful MOSS-v2 decoder streaming state:
        # persists across ALL chunks of this turn (0.99996 correlation with full-utterance decode,
        # zero overlap warble) and is safely attached/detached under Voice.lock during each chunk.
        codec = getattr(engine.proc, "audio_tokenizer", None)
        self._codec = codec
        if codec is not None and hasattr(codec, "decoder") and hasattr(codec, "_decode_frame"):
            self._codec_modules = [m for m in codec.decoder.modules() if hasattr(m, "_init_streaming_state")]
            self._codec_states = [m._init_streaming_state(1) for m in self._codec_modules]
        else:
            self._codec_modules = []
            self._codec_states = []

        self._prefill_from_header_and_history()

    def _sliced_ref(self, ref_cap: Optional[int], *, include_tail: bool = True) -> Optional[np.ndarray]:
        if self.ref_codes is None or len(self.ref_codes) == 0:
            return self.ref_codes
        base = self.ref_codes[:ref_cap] if (ref_cap is not None and len(self.ref_codes) > ref_cap) else self.ref_codes
        if (
            include_tail
            and self.cross_turn_tail_codes is not None
            and len(self.cross_turn_tail_codes) > 0
            and self._active_bucket not in _EXTREME_NO_CARRY_BUCKETS
        ):
            bridge = self.engine.silence_bridge_codes(3)
            parts = [base]
            if bridge is not None and len(bridge) > 0:
                parts.append(bridge)
            parts.append(self.cross_turn_tail_codes)
            return np.concatenate(parts, axis=0)
        return base

    def extract_tail_codes(self, max_frames: int = 32, min_frames: int = 8) -> Optional[np.ndarray]:
        """Return the last `<= max_frames` (~2.56s) generated RVQ frames of this turn for cross-turn continuity."""
        if not self._turn_frames:
            return None
        all_f = np.concatenate(self._turn_frames, axis=0)
        if len(all_f) < min_frames:
            return None
        # Trim 1 trailing silence/pad frame when plenty of audio exists
        if len(all_f) > min_frames + 2:
            all_f = all_f[:-1]
        return all_f[-max_frames:].astype(np.uint16).copy()

    def last_history_entry(self) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Return the last completed `(cond_block_13, uncond_block_13)` on CPU for optional SlidingWindow seeding.

        Strips `TEXT_FINAL` from the carried-over block so the next turn starts seamlessly instead of
        seeing an end-of-utterance marker in its prefix history.
        """
        if not self.history:
            return None
        c_blk, u_blk = self.history[-1]
        tf = STREAM_EVENT_TOKENS["TEXT_FINAL"]
        c_clean = c_blk[c_blk[:, 0] != tf].detach().cpu().clone()
        u_clean = u_blk[u_blk[:, 0] != tf].detach().cpu().clone() if u_blk is not None else None
        return (c_clean, u_clean)

    def _build_uncond_header(self, ref_slice: Optional[np.ndarray]) -> torch.Tensor:
        """Build standard empty uncond header (calm/mod) OR style-specific contrastive negative header (extreme acting)."""
        if self._active_neg_general and ref_slice is not None and len(ref_slice) > 0:
            return build_streaming_prefix_13(
                self.tok, self.model.config,
                language=self.language,
                general_text=self._active_neg_general,
                ref_codes_t12=ref_slice,
            ).to(self.dev)
        return build_streaming_prefix_13(
            self.tok, self.model.config,
            language="" if self.uncond_empty_lang else self.language,
            general_text="",
            ref_codes_t12=None,
        ).to(self.dev)

    @torch.inference_mode()
    def _prefill_from_header_and_history(self) -> None:
        """Prefill KV cache from pinned `<VOICE_REF>` header + last `W` completed chunks."""
        cond_seq = (
            torch.cat([self.cond_header, *(h[0] for h in self.history)], dim=0)
            if self.history
            else self.cond_header
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.use_cfg:
                uncond_seq = (
                    torch.cat([self.uncond_header, *(h[1] for h in self.history)], dim=0)
                    if self.history
                    else self.uncond_header
                )
                ids, am, pos, lc, lu = _pad_and_stack_pair(cond_seq, uncond_seq, self.pad_tid, self.apad)
                out = self.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
                self.past_kv = out.past_key_values
                self.kv_am = am
                self.pos_c = lc
                self.pos_u = lu
            else:
                lc = int(cond_seq.shape[0])
                am = torch.ones((1, lc), dtype=torch.bool, device=self.dev)
                pos = torch.arange(lc, dtype=torch.long, device=self.dev).unsqueeze(0)
                out = self.model(input_ids=cond_seq[None], attention_mask=am, position_ids=pos, use_cache=True)
                self.past_kv = out.past_key_values
                self.kv_am = am
                self.pos_c = lc
                self.pos_u = 0

    def _attach_codec_streaming(self) -> bool:
        if not self._codec_modules:
            return False
        for mod, st in zip(self._codec_modules, self._codec_states):
            mod._streaming_state = st
        return True

    def _detach_codec_streaming(self) -> None:
        for mod in self._codec_modules:
            mod._streaming_state = None

    @torch.inference_mode()
    def _decode_and_emit(
        self,
        new_frames: np.ndarray,
        on_audio: Callable[[np.ndarray], object],
        stopped: Optional[Callable[[], bool]] = None,
        *,
        stateful_attached: bool = False,
    ) -> None:
        """Causal MOSS-v2 48 kHz streaming decode -> emit clean PCM with zero overlap warble."""
        if len(new_frames) == 0 or (stopped is not None and stopped()):
            return
        if stateful_attached and self._codec is not None:
            c = torch.from_numpy(new_frames.astype(np.int64)).to(self.dev).unsqueeze(0)  # [1, T, 12]
            lengths = torch.tensor([len(new_frames)], dtype=torch.long, device=self.dev)
            self._codec._set_streaming_exec_mask(lengths > 0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=c.is_cuda):
                res = self._codec._decode_frame(c.permute(2, 0, 1).contiguous(), lengths)
            audio = res.audio.float().mean(1)[0]
            alen = int(res.audio_lengths[0].item())
            wav = np.clip(audio[:alen].cpu().numpy(), -1.0, 1.0)
        else:
            wav = self.engine.decode_with_overlap(new_frames, self.prev_tail_codes)
            tail_n = min(12, len(new_frames))
            if self.prev_tail_codes is None:
                self.prev_tail_codes = new_frames[-tail_n:].copy()
            else:
                combined = np.concatenate([self.prev_tail_codes, new_frames], axis=0)
                self.prev_tail_codes = combined[-12:].copy()
        if len(wav) > 0 and (stopped is None or not stopped()):
            on_audio(wav)

    @torch.inference_mode()
    def synthesize_chunk(
        self,
        chunk: HV18TextChunk,
        on_audio: Callable[[np.ndarray], object],
        *,
        stopped: Optional[Callable[[], bool]] = None,
        max_frames: int = 220,
    ) -> dict:
        """Stream one HV 1.8 text chunk into the session, emitting 48 kHz PCM incrementally."""
        if stopped is not None and stopped():
            return {"frames": 0, "ttfb_ms": 0.0, "rebuilt_sw": False}

        # Dynamic GENERAL: refresh + style-specific Contrastive Negative Prompting + KV pivot flush:
        rebuilt_sw = False
        need_prefill = self.chunks_completed > self.window_w
        if self.dynamic_general:
            st = (chunk.style or "neutral").strip().lower()
            pc = (chunk.pace or "normal").strip().lower()
            new_bucket, new_neg_gen, new_neg_inl, eff_cfg, eff_temp, new_ref_cap = contrastive_profile_for(
                st, pc, chunk.effect,
                base_cfg=self.base_cfg_scale, base_temp=self.base_temperature,
            )
            self.cfg_scale = eff_cfg
            self.temperature = eff_temp

            style_changed = (st != self._active_style) or (pc != self._active_pace)
            ref_changed = (new_ref_cap != self._active_ref_cap)
            neg_changed = (new_neg_gen != self._active_neg_general) or (new_neg_inl != self._active_neg_inline)
            pivot = (self.chunks_completed > 0) and is_abrupt_emotional_pivot(self._active_bucket, new_bucket)
            periodic_refresh = (
                self.chunks_completed > 0
                and (self.chunks_completed % self.window_w == 0)
            )

            if pivot:
                # Clear calm/roar audio history across abrupt emotional jumps (e.g. calm -> shriek -> relief!)
                self.history.clear()
                self.pivot_flushes += 1
                need_prefill = True

            self._active_bucket = new_bucket
            self._active_neg_inline = new_neg_inl
            if new_neg_gen:
                self.contrastive_chunks += 1

            if style_changed or ref_changed or neg_changed or periodic_refresh or pivot:
                if style_changed:
                    self._active_style = st
                    self._active_pace = pc
                    self._general_refresh_count = 0
                elif periodic_refresh:
                    self._general_refresh_count += 1
                self._active_ref_cap = new_ref_cap
                self._active_neg_general = new_neg_gen
                new_gen = dynamic_general_for(
                    st, pc, refresh_index=self._general_refresh_count, speaker_gender=self.speaker_gender,
                )
                if new_gen != self.general_text or ref_changed or neg_changed:
                    self.general_text = new_gen
                    ref_slice = self._sliced_ref(self._active_ref_cap, include_tail=True)
                    uncond_ref_slice = self._sliced_ref(self._active_ref_cap, include_tail=False)
                    self.cond_header = build_streaming_prefix_13(
                        self.tok, self.model.config,
                        language=self.language, general_text=self.general_text,
                        ref_codes_t12=ref_slice,
                    ).to(self.dev)
                    if self.use_cfg:
                        self.uncond_header = self._build_uncond_header(uncond_ref_slice)
                    self.general_updates += 1
                    need_prefill = True

        if need_prefill:
            self._prefill_from_header_and_history()
            self.sw_rebuilds += 1
            rebuilt_sw = True

        t0 = time.monotonic()
        rendered_text = chunk.rendered_text
        if self.smooth_transitions and self._active_bucket not in _EXTREME_NO_CARRY_BUCKETS:
            # Softly blend everyday emotional transitions inside/across turns so prosody never snaps abruptly
            prev_st = self._prev_turn_style if self.chunks_completed == 0 else getattr(self, "_last_chunk_style", None)
            cur_st = (chunk.style or "neutral").strip().lower()
            if prev_st and cur_st and prev_st != cur_st and rendered_text.startswith("("):
                end_paren = rendered_text.find(")")
                if end_paren > 1:
                    inner = rendered_text[1:end_paren]
                    rest = rendered_text[end_paren + 1:]
                    rendered_text = f"(shifting smoothly from {prev_st} to {cur_st}, {inner}){rest}"
        t_ids = (
            [STREAM_EVENT_TOKENS["TEXT_START"]]
            + self.tok.encode(rendered_text, add_special_tokens=False)
            + [STREAM_EVENT_TOKENS["TEXT_END_TAG"]]
        )
        if chunk.is_final:
            t_ids.append(STREAM_EVENT_TOKENS["TEXT_FINAL"])
        t_ids.append(self.astart)
        cond_in = text_block_13(t_ids, self.apad).to(self.dev)

        uncond_in = None
        if self.use_cfg:
            u_clean = strip_inline_directions(chunk.clean_text) or chunk.clean_text
            u_text = (
                f"({self._active_neg_inline}) {u_clean}"
                if (self._active_neg_inline and self.ref_codes is not None and len(self.ref_codes) > 0)
                else u_clean
            )
            u_ids = (
                [STREAM_EVENT_TOKENS["TEXT_START"]]
                + self.tok.encode(u_text, add_special_tokens=False)
                + [STREAM_EVENT_TOKENS["TEXT_END_TAG"]]
            )
            if chunk.is_final:
                u_ids.append(STREAM_EVENT_TOKENS["TEXT_FINAL"])
            u_ids.append(self.astart)
            uncond_in = text_block_13(u_ids, self.apad).to(self.dev)

        # Feed chunk text tokens into the live KV cache (batched B=2 if CFG, else B=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.use_cfg:
                c_len, u_len = int(cond_in.shape[0]), int(uncond_in.shape[0])
                step_max = max(c_len, u_len)
                step_ids = torch.full((2, step_max, MOSS_N_VQ + 1), self.apad, dtype=torch.long, device=self.dev)
                step_ids[:, :, 0] = self.pad_tid
                step_am = torch.zeros((2, step_max), dtype=torch.bool, device=self.dev)
                step_pos = torch.zeros((2, step_max), dtype=torch.long, device=self.dev)

                # Left-pad the shorter text block inside this step so the final position [-1] is
                # always AUDIO_START for BOTH branches!
                off_c = step_max - c_len
                step_ids[0, off_c:] = cond_in
                step_am[0, off_c:] = True
                step_pos[0, off_c:] = torch.arange(self.pos_c, self.pos_c + c_len, dtype=torch.long, device=self.dev)

                off_u = step_max - u_len
                step_ids[1, off_u:] = uncond_in
                step_am[1, off_u:] = True
                step_pos[1, off_u:] = torch.arange(self.pos_u, self.pos_u + u_len, dtype=torch.long, device=self.dev)

                self.kv_am = torch.cat([self.kv_am, step_am], dim=1)
                out = self.model(
                    input_ids=step_ids, attention_mask=self.kv_am, position_ids=step_pos,
                    past_key_values=self.past_kv, use_cache=True,
                )
                self.past_kv = out.past_key_values
                self.pos_c += c_len
                self.pos_u += u_len
                h = out.last_hidden_state[:, -1, :]  # [2, D]
            else:
                c_len = int(cond_in.shape[0])
                step_am = torch.ones((1, c_len), dtype=torch.bool, device=self.dev)
                step_pos = torch.arange(self.pos_c, self.pos_c + c_len, dtype=torch.long, device=self.dev).unsqueeze(0)
                self.kv_am = torch.cat([self.kv_am, step_am], dim=1)
                out = self.model(
                    input_ids=cond_in[None], attention_mask=self.kv_am, position_ids=step_pos,
                    past_key_values=self.past_kv, use_cache=True,
                )
                self.past_kv = out.past_key_values
                self.pos_c += c_len
                h = out.last_hidden_state[:, -1, :]  # [1, D]

        n_words = max(1, len(chunk.clean_text.split()))
        # GRPO v4 standard min_frames=10 (0.80s), relaxed for tiny interjections and very_fast bursts
        if chunk.pace == "very_fast":
            min_frames = max(4, min(8, len(chunk.clean_text) // 4))
        else:
            min_frames = 10 if n_words >= 4 else max(4, 2 * n_words + 2)
        eff_stop_thresh = self.final_stop_thresh if chunk.is_final else self.stop_thresh
        # Give [slow]/[very_slow] generous frame budget so calm/slow-motion speech never truncates!
        chars_mult = 2.65 if chunk.pace == "very_slow" else (2.05 if chunk.pace == "slow" else 1.45)
        dyn_max_frames = min(max_frames, max(50, int(len(chunk.clean_text) * chars_mult) + 40))

        local_dtype = self.model.local_transformer.ln_f.weight.dtype
        use_binary = hasattr(self.model, "_use_binary_local_text_head") and self.model._use_binary_local_text_head()
        frames: List[List[int]] = []
        emitted_count = 0
        chunk_first_ms = -1.0

        stateful_attached = self._attach_codec_streaming()
        try:
            for fi in range(dyn_max_frames):
                if stopped is not None and stopped():
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prefix = self.model._global_hidden_to_local(h).to(local_dtype).unsqueeze(1)  # [B, 1, D]
                    lh, lcache = self.model._decode_local_hidden_states_with_cache(prefix)
                    lh0 = lh[:, -1, :]  # [B, D]

                    if use_binary:
                        stop_logits = self.model.local_text_lm_head(lh0).float()  # [B, 2]
                        if self.use_cfg:
                            s_cond = stop_logits[0:1]
                            s_unc = stop_logits[1:2]
                            # Cap stop-head CFG at 2.0 so high contrastive acting CFG (2.5-2.9)
                            # never triggers premature EOS when cond has a timed burst/shriek!
                            stop_cfg = min(self.cfg_scale, 2.0)
                            s_guided = s_unc + stop_cfg * (s_cond - s_unc)
                        else:
                            s_guided = stop_logits[0:1]
                        stop_prob = float(torch.softmax(s_guided, dim=-1)[0, 1].item())
                        should_stop = (fi >= min_frames) and (stop_prob >= eff_stop_thresh)
                    else:
                        next_t = int(torch.argmax(self.model.text_lm_head(lh0[0:1]).float(), dim=-1).item())
                        should_stop = (fi >= min_frames) and (next_t == self.aend)

                    if should_stop:
                        break

                    # Sample 12 causal RVQ codebooks with O(12) cached Local Talker
                    frame_codes: List[int] = []
                    cur_lh = lh0
                    for ci in range(MOSS_N_VQ):
                        logits_c = self.model.audio_lm_heads[ci](cur_lh).float()  # [B, V]
                        if self.use_cfg:
                            guided = logits_c[1:2] + self.cfg_scale * (logits_c[0:1] - logits_c[1:2])
                        else:
                            guided = logits_c[0:1]
                        filtered = self.model._filter_logits(
                            guided / max(1e-3, self.temperature), top_k=self.top_k, top_p=self.top_p,
                        )
                        tok_c = int(torch.multinomial(torch.softmax(filtered, dim=-1), num_samples=1).item())
                        frame_codes.append(tok_c)
                        if ci < MOSS_N_VQ - 1:
                            c_emb = self.model.audio_embeddings[ci](
                                torch.tensor([tok_c], device=self.dev)
                            ).to(local_dtype).unsqueeze(1)
                            if self.use_cfg:
                                c_emb = c_emb.expand(2, -1, -1)
                            lh_next, lcache = self.model._decode_local_hidden_states_with_cache(
                                c_emb, past_key_values=lcache,
                            )
                            cur_lh = lh_next[:, -1, :]

                    if chunk_first_ms < 0:
                        chunk_first_ms = (time.monotonic() - t0) * 1000.0
                        if self.first_frame_ms is None:
                            self.first_frame_ms = chunk_first_ms
                    frames.append(frame_codes)

                    # Advance global KV cache with the generated audio frame (batched B=2 or B=1)
                    step_1 = torch.empty((2 if self.use_cfg else 1, 1, MOSS_N_VQ + 1), dtype=torch.long, device=self.dev)
                    step_1[:, 0, 0] = self.assist_slot
                    step_1[:, 0, 1:] = torch.tensor(frame_codes, dtype=torch.long, device=self.dev)
                    if self.use_cfg:
                        step_am = torch.ones((2, 1), dtype=torch.bool, device=self.dev)
                        step_pos = torch.tensor([[self.pos_c], [self.pos_u]], dtype=torch.long, device=self.dev)
                        self.pos_c += 1
                        self.pos_u += 1
                    else:
                        step_am = torch.ones((1, 1), dtype=torch.bool, device=self.dev)
                        step_pos = torch.tensor([[self.pos_c]], dtype=torch.long, device=self.dev)
                        self.pos_c += 1
                    self.kv_am = torch.cat([self.kv_am, step_am], dim=1)
                    out = self.model(
                        input_ids=step_1, attention_mask=self.kv_am, position_ids=step_pos,
                        past_key_values=self.past_kv, use_cache=True,
                    )
                    self.past_kv = out.past_key_values
                    h = out.last_hidden_state[:, -1, :]

                # Stream PCM live every `decode_first_frames` (for TTFB) then every `decode_stride_frames`!
                unemitted = len(frames) - emitted_count
                threshold = self.decode_first_frames if (self.total_frames == 0 and emitted_count == 0) else self.decode_stride_frames
                if unemitted >= threshold:
                    batch_np = np.asarray(frames[emitted_count:], dtype=np.uint16)
                    self._decode_and_emit(batch_np, on_audio, stopped, stateful_attached=stateful_attached)
                    emitted_count = len(frames)

            # Emit any remaining tail frames of this chunk
            if len(frames) > emitted_count and (stopped is None or not stopped()):
                batch_np = np.asarray(frames[emitted_count:], dtype=np.uint16)
                self._decode_and_emit(batch_np, on_audio, stopped, stateful_attached=stateful_attached)
        finally:
            if stateful_attached:
                self._detach_codec_streaming()

        # Feed `<|audio_end|>` to close the chunk cleanly in the live KV cache + record in SlidingWindow W=2
        if stopped is None or not stopped():
            end_13 = text_block_13([self.aend], self.apad).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.use_cfg:
                    end_b = end_13.unsqueeze(0).expand(2, -1, -1)
                    step_am = torch.ones((2, 1), dtype=torch.bool, device=self.dev)
                    step_pos = torch.tensor([[self.pos_c], [self.pos_u]], dtype=torch.long, device=self.dev)
                    self.pos_c += 1
                    self.pos_u += 1
                else:
                    end_b = end_13.unsqueeze(0)
                    step_am = torch.ones((1, 1), dtype=torch.bool, device=self.dev)
                    step_pos = torch.tensor([[self.pos_c]], dtype=torch.long, device=self.dev)
                    self.pos_c += 1
                self.kv_am = torch.cat([self.kv_am, step_am], dim=1)
                out = self.model(
                    input_ids=end_b, attention_mask=self.kv_am, position_ids=step_pos,
                    past_key_values=self.past_kv, use_cache=True,
                )
                self.past_kv = out.past_key_values

            # Store completed chunk for SlidingWindow W=2 history rebuilds
            frames_np = np.asarray(frames, dtype=np.uint16) if frames else np.zeros((0, MOSS_N_VQ), dtype=np.uint16)
            if len(frames_np) > 0:
                self._turn_frames.append(frames_np)
            self._last_chunk_style = (chunk.style or "neutral").strip().lower()
            audio_13 = audio_block_13(frames_np, self.assist_slot).to(self.dev) if len(frames_np) else torch.empty((0, MOSS_N_VQ + 1), dtype=torch.long, device=self.dev)
            cond_chunk_full = torch.cat([cond_in, audio_13, end_13], dim=0)
            uncond_chunk_full = torch.cat([uncond_in, audio_13, end_13], dim=0) if self.use_cfg else None
            self.history.append((cond_chunk_full, uncond_chunk_full))
            self.chunks_completed += 1
            self.total_frames += len(frames)

        return {
            "frames": len(frames),
            "dur_s": round(len(frames) / MOSS_FPS, 2),
            "ttfb_ms": round(max(0.0, chunk_first_ms), 1),
            "rebuilt_sw": rebuilt_sw,
        }


class HV18StreamingEngine:
    """Resident BF16 Humaneness Voice 1.8 Streaming GRPO-v4-FullFT engine."""

    def __init__(self, model_dir: Path, processor_with_codec, *, device: str = "cuda:0"):
        from transformers import AutoModel, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.sr = SR_48K
        self.window_w = int(os.getenv("ROBBY_HV18_WINDOW_W", "2"))
        self.cfg_scale = float(os.getenv("ROBBY_HV18_CFG", "2.0"))
        self.temperature = float(os.getenv("ROBBY_HV18_TEMP", "0.76"))
        self.top_p = float(os.getenv("ROBBY_HV18_TOP_P", "0.90"))
        self.top_k = int(os.getenv("ROBBY_HV18_TOP_K", "50"))
        self.stop_thresh = float(os.getenv("ROBBY_HV18_STOP_THRESH", "0.42"))
        self.final_stop_thresh = float(os.getenv("ROBBY_HV18_FINAL_STOP_THRESH", "0.65"))
        self.general_mode = os.getenv("ROBBY_HV18_GENERAL_MODE", "dynamic").strip().lower()
        self.uncond_empty_lang = os.getenv("ROBBY_HV18_UNCOND_EMPTY_LANG", "1").strip() != "0"

        t0 = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            str(self.model_dir), trust_remote_code=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        ).to(self.device).eval()
        self.model.requires_grad_(False)

        # Share the already-loaded MOSS-Audio-Tokenizer-v2 codec (zero extra codec VRAM!)
        Processor = get_class_from_dynamic_module("processing_moss_tts.MossTTSLocalProcessor", str(self.model_dir))
        self.proc = Processor(
            tokenizer=self.tokenizer,
            audio_tokenizer=processor_with_codec.audio_tokenizer,
            model_config=self.model.config,
        )
        self._ref_cache: dict[Path, np.ndarray] = {}
        self._silence_cache: dict[int, np.ndarray] = {}
        LOG.info(
            "[hv18] Loaded Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT in %.1fs "
            "(Header-Only VOICE_REF + SW W=%d, CFG=%.2f, T=%.2f, general=%s, stateful StreamingCodec)",
            time.monotonic() - t0, self.window_w, self.cfg_scale, self.temperature, self.general_mode,
        )

    @torch.inference_mode()
    def reference_codes(self, ref_wav_path: Optional[Path]) -> Optional[np.ndarray]:
        if ref_wav_path is None:
            return None
        key = Path(ref_wav_path).resolve()
        if key not in self._ref_cache:
            wav, sr = sf.read(str(key), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != SR_48K:
                import torchaudio
                wav = torchaudio.functional.resample(torch.from_numpy(wav).unsqueeze(0), sr, SR_48K)[0].numpy()
            # Allow up to 45.0s (562 frames) so 2x/3x concatenated refs are NOT silently truncated;
            # standard single-take refs (3.8-13.0s) remain completely unaffected.
            wav = wav[: int(45.0 * SR_48K)]
            codes = self.proc.encode_audios_from_wav([torch.from_numpy(wav.copy())], sampling_rate=SR_48K, n_vq=MOSS_N_VQ)[0]
            if isinstance(codes, torch.Tensor):
                codes = codes.detach().cpu().numpy()
            if codes.ndim == 2 and codes.shape[0] == MOSS_N_VQ and codes.shape[1] != MOSS_N_VQ:
                codes = codes.T
            self._ref_cache[key] = codes[:562].astype(np.uint16)
        return self._ref_cache[key]

    @torch.inference_mode()
    def silence_bridge_codes(self, n_frames: int = 3) -> np.ndarray:
        """Encode a short clean silence gap (`n_frames` @ 12.5 Hz) once in MOSS-v2 RVQ space."""
        n = max(1, int(n_frames))
        if n not in self._silence_cache:
            wav = np.zeros(n * SAMPLES_PER_FRAME, dtype=np.float32)
            codes = self.proc.encode_audios_from_wav([torch.from_numpy(wav)], sampling_rate=SR_48K, n_vq=MOSS_N_VQ)[0]
            if isinstance(codes, torch.Tensor):
                codes = codes.detach().cpu().numpy()
            if codes.ndim == 2 and codes.shape[0] == MOSS_N_VQ and codes.shape[1] != MOSS_N_VQ:
                codes = codes.T
            self._silence_cache[n] = codes[:n].astype(np.uint16)
        return self._silence_cache[n]

    @torch.inference_mode()
    def decode_with_overlap(self, new_frames: np.ndarray, prev_tail: Optional[np.ndarray]) -> np.ndarray:
        """3-frame (0.24s) overlap-trim MOSS-Audio-Tokenizer-v2 decode for click-free streaming."""
        if len(new_frames) == 0:
            return np.zeros((0,), dtype=np.float32)
        if prev_tail is not None and len(prev_tail) > 0:
            n_prev = len(prev_tail)
            cat = np.concatenate([prev_tail, new_frames], axis=0)
            wav = self.proc.decode_audio_codes(
                [torch.from_numpy(cat.astype(np.int64)).to(self.device)], return_stereo=False,
            )[0].float().cpu().numpy().reshape(-1)
            trim = n_prev * SAMPLES_PER_FRAME
            return np.clip(wav[trim:], -1.0, 1.0)
        wav = self.proc.decode_audio_codes(
            [torch.from_numpy(new_frames.astype(np.int64)).to(self.device)], return_stereo=False,
        )[0].float().cpu().numpy().reshape(-1)
        return np.clip(wav, -1.0, 1.0)

    def new_session(
        self,
        *,
        language: str,
        style: str = "warm",
        pace: str = "normal",
        reference_path: Optional[Path] = None,
        general_text: Optional[str] = None,
        prev_tail_codes: Optional[np.ndarray] = None,
        prev_chunk_history: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        smooth_transitions: bool = False,
        prev_turn_style: Optional[str] = None,
        speaker_gender: str = "male",
    ) -> HV18StreamSession:
        use_dynamic = (general_text is None and self.general_mode == "dynamic")
        if general_text is None:
            if self.general_mode == "dynamic":
                gen = dynamic_general_for(style, pace, refresh_index=0, speaker_gender=speaker_gender)
            elif self.general_mode == "empty":
                gen = ""
            else:
                gen = general_header_for(style, pace)
        else:
            gen = general_text
        ref = self.reference_codes(reference_path)
        return HV18StreamSession(
            self,
            language=language,
            general_text=gen,
            ref_codes_t12=ref,
            window_w=self.window_w,
            cfg_scale=self.cfg_scale,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            stop_thresh=self.stop_thresh,
            final_stop_thresh=self.final_stop_thresh,
            uncond_empty_lang=self.uncond_empty_lang,
            dynamic_general=use_dynamic,
            initial_style=style,
            initial_pace=pace,
            prev_tail_codes=prev_tail_codes,
            prev_chunk_history=prev_chunk_history,
            smooth_transitions=smooth_transitions,
            prev_turn_style=prev_turn_style,
            speaker_gender=speaker_gender,
        )
