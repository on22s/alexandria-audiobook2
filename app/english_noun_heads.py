"""English noun heads shared by attribution and the issued artwork rank-cut policy."""
import unicodedata

# These forms participate in saved chunk layouts. Extend later policies separately.
HUMAN_ROLE_NOUNS = frozenset({
    "accountant", "apprentice", "architect", "archivist", "artisan",
    "attendant", "attorney", "aunt", "bailiff", "baker", "barber",
    "barrister", "bishop", "blacksmith", "boy", "brother", "butcher",
    "butler", "bystander", "caretaker", "carpenter", "cashier", "chaplain",
    "chef", "chemist", "child", "children", "chorister", "citizen", "clerk",
    "cobbler", "colleague", "companion", "constable", "cook", "courier",
    "cousin", "craftsman", "curate", "curator", "customer", "daughter",
    "deacon", "dentist", "deputy", "detective", "docent", "doorman",
    "employee", "farmer", "father", "firefighter", "foreman", "friend",
    "gardener", "girl", "governess", "grandfather", "grandmother", "grandson",
    "granddaughter", "grocer", "guard", "guest", "historian", "housekeeper",
    "husband", "innkeeper", "inspector", "instructor", "interpreter",
    "janitor", "judge", "juror", "keeper", "laborer", "labourer", "lawyer", "lecturer",
    "librarian", "magistrate", "maid", "man", "mason", "mayor", "mechanic",
    "men", "merchant", "midwife", "miller", "monk", "mother", "musician",
    "nanny", "neighbor", "neighbour", "nephew", "niece", "notary", "novice",
    "nun", "nurse", "officer", "orphan", "painter", "passenger", "pastor",
    "patient", "patron", "pedestrian", "people", "pharmacist", "physician",
    "plumber", "policeman", "policewoman", "porter", "potter", "priest",
    "professor", "prosecutor", "pupil", "rabbi", "receptionist", "resident",
    "sailor", "scholar", "scribe", "sculptor", "sergeant", "servant",
    "shepherd", "sheriff", "shopkeeper", "singer", "sister", "soldier",
    "solicitor", "son", "spectator", "spouse", "steward", "stranger",
    "student", "surgeon", "tailor", "teacher", "tenant", "translator",
    "treasurer", "tutor", "uncle", "usher", "vicar", "villager", "visitor",
    "waiter", "waitress", "warden", "watchman", "weaver", "widow", "widower",
    "wife", "witness", "woman", "women", "worker", "workman",
})

DEPICTION_OBJECT_NOUNS = frozenset({
    "canvas", "cartoon", "carving", "drawing", "etching", "figurine",
    "illustration", "painting", "picture", "portrait", "relief", "sculpture", "sketch",
})


def get_canonical_noun_head(word, role_set):
    """Return the canonical entry in `role_set` matching `word`, or None."""
    if not role_set:
        return None
    stem = unicodedata.normalize("NFC", word).casefold().rstrip(".")
    if not stem:
        return None
    if stem in role_set:
        return stem
    if stem.endswith("ies") and len(stem) > 3 and (stem[:-3] + "y") in role_set:
        return stem[:-3] + "y"
    if stem.endswith("ves") and len(stem) > 3:
        if (stem[:-3] + "fe") in role_set:
            return stem[:-3] + "fe"
        if (stem[:-3] + "f") in role_set:
            return stem[:-3] + "f"
    if stem.endswith("men") and len(stem) > 3 and (stem[:-3] + "man") in role_set:
        return stem[:-3] + "man"
    if stem.endswith("es") and len(stem) > 3 and stem[:-2] in role_set:
        return stem[:-2]
    if stem.endswith("s") and len(stem) > 2 and stem[:-1] in role_set:
        return stem[:-1]
    return None
