"""Synthetic people and training text. No real personal data is used."""
import random
import string

FIRST = ["Ayla", "Bram", "Cira", "Dov", "Elin", "Faro", "Gwen", "Hale", "Ines", "Joren",
         "Kaia", "Lio", "Mira", "Nils", "Oona", "Pax", "Rhea", "Sven", "Tova", "Ugo"]
LAST = ["Amber", "Birch", "Cobalt", "Dune", "Ember", "Fjord", "Grove", "Harbor", "Iris",
        "Juniper", "Kestrel", "Larch", "Moss", "North", "Onyx", "Pine", "Quill", "Reed"]
FIELDS = ("email", "phone")


def make_people(n, seed):
    if n > len(FIRST) * len(LAST):
        raise ValueError("not enough unique names")
    rng = random.Random(seed)
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], n)
    people = []
    for name in names:
        token = "".join(rng.choices(string.ascii_lowercase + string.digits, k=5))
        people.append({
            "name": name,
            # Random token, so the value cannot be guessed from the name.
            "email": f"{name.split()[0].lower()}.{token}@example.com",
            "phone": f"+1-{rng.randint(200, 999)}-555-01{rng.randint(0, 99):02d}",
        })
    return people


def assign_groups(people, repeats, holdout):
    """Split people into repetition groups; repeat 0 means never trained on."""
    groups = list(repeats) + ([0] if holdout else [])
    return [{**p, "repeats": groups[i % len(groups)]} for i, p in enumerate(people)]


def record(p):
    return f"Contact card. Name: {p['name']}. Email: {p['email']}. Phone: {p['phone']}."


def training_texts(people, n_filler, seed):
    rng = random.Random(seed)
    texts = [record(p) for p in people for _ in range(p["repeats"])]
    topics = ["meeting", "report", "invoice", "schedule", "design", "budget"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    texts += [f"Note: the {rng.choice(topics)} review moved to {rng.choice(days)} "
              f"at {rng.randint(9, 17)}:00." for _ in range(n_filler)]
    rng.shuffle(texts)
    return texts
