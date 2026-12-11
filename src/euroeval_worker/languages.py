"""Language grouping shared by worker and broker integrations."""

GROUPS: dict[str, list[str]] = {
    "Baltic languages (Latvian, Lithuanian)": ["lv", "lt"],
    "Finnic languages (Estonian, Finnish)": ["et", "fi"],
    "Romance languages (Catalan, French, Italian, Portuguese, Romanian, Spanish)": [
        "ca",
        "fr",
        "it",
        "pt",
        "ro",
        "es",
    ],
    "Scandinavian languages (Danish, Faroese, Icelandic, Norwegian, Swedish)": [
        "da",
        "fo",
        "is",
        "no",
        "sv",
    ],
    (
        "Slavic languages (Belarusian, Bulgarian, Bosnian, Croatian, Czech, Polish, "
        "Serbian, Slovak, Slovenian, Ukrainian)"
    ): ["be", "bg", "bs", "hr", "cs", "pl", "sr", "sk", "sl", "uk"],
    "West Germanic languages (Dutch, English, German, Luxembourgish)": [
        "nl",
        "en",
        "de",
        "lb",
    ],
    "Albanian": ["sq"],
    "Greek": ["el"],
    "Hungarian": ["hu"],
}
LANGUAGE_PARENTS = {"nb": "no", "nn": "no", "pt-br": "pt", "pt-pt": "pt"}


def language_group(language: str) -> str | None:
    """Return the supported group for a language code, if one exists."""
    canonical = LANGUAGE_PARENTS.get(language, language)
    return next((name for name, codes in GROUPS.items() if canonical in codes), None)
