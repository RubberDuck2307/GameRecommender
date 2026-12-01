"""Aspect keyword vocabularies for Steam review analysis."""

GAMEPLAY_ASPECTS = {
    "combat": [
        "combat", "melee", "fighting", "weapons", "parry",
        "blocking", "dodging", "combos", "duels",
    ],
    "shooting": [
        "shooting", "gunplay", "guns", "gun", "firearms", "aiming", "ammo",
    ],
    "stealth": [
        "stealth", "sneaking", "sneak", "sneaky",
        "infiltration", "pickpocketing",
    ],
    "platforming": [
        "platforming", "platformer", "platformers", "jumping", "jumps", "parkour",
         "grappling", "climbing",
    ],
    "survival": [
        "survival", "surviving", "hunger", "starvation", "shelter",
        "scavenging",
    ],
    "crafting": [
        "crafting", "craft", "recipes", "recipe", "blueprints", "alchemy",
    ],
    "sports": [
        "sport", "sports", "football", "soccer", "basketball", "tennis", "golf", "racing",
        "career mode", "car"
    ],
    "strategy": ["strategy", "tactics", "tactical", "planning", "turns", "turn based", "tech tree"],
    "building": [
        "building", "construction", "base", "factories", "automation", "city builder",
    ],
    "cards": ["cards", "deck building", "deckbuilder", "ccg", "card"],
    "horror": ["horror", "scary", "jump scares", "creepy", "fear", "terror", "zombies"],
    "open_world": [
        "open world", "location", "locations", "explorations",
        "explore", "exploring", "side quests", "fast travel"
    ],
    "puzzles": ["puzzle", "puzzles", "logic", "riddles", "solve"],
}

ASPECTS = {
    **GAMEPLAY_ASPECTS,
    "story": [
        "story", "plot", "narrative", "writing", "dialogue", "characters", "character",
        "quests", "quest", "ending", "lore", "choices", "decision",
        "decisions", "storytelling",

    ],
    "graphics": [
        "graphics", "visuals", "textures", "lighting", "animation", "animations", "art",
        "scenery", "views", "effects", "cutscenes", "cutscene","pixel",
    ],
    "audio": [
        "audio", "sound", "sounds", "music", "soundtrack", "voice",
        "songs" ,
    ],
    "performance": [
        "performance", "optimization", "fps", "framerate" , "lag", "bugs",
        "bug", "crashes", "crash", "loading", "freeze",
        "glitches", "glitch",
    ],
    "multiplayer": [
        "multiplayer", "friends", "server", "servers", "online", "coop", "pvp",
        "co op"
    ],
    "modding": ["mod", "mods", "modding", "workshop", "nexus"],
}
